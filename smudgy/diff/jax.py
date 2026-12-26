"""smudgy's operations as JAX functions (needs ``jax``, e.g. ``pip install jax``).

Pure functions of the particle arrays that work with ``jax.grad``, ``jax.vjp``
and ``jax.jit``::

    import jax
    import smudgy.diff.jax as sj

    def loss(positions):
        rho = sj.deposit(
            positions, gridnums=64, boxsize=1.0, num_neighbors=32,
            structure="isotropic", kernel_name="wendland_c4",
        )
        return ((rho - target) ** 2).sum()

    gradient = jax.jit(jax.grad(loss))(positions)

There is no :class:`~smudgy.PointCloud` to set up: its options are arguments
here. Several operations on the same particles in one step share one neighbour
search. For this, the arrays of the last few calls are kept in memory;
:func:`clear_cache` frees them.

The gradients are those of :mod:`smudgy.diff`: total derivatives, including the
smoothing and the densities. The computation runs in smudgy's own runtime, on
the device chosen with ``smudgy.backend.quadrants.init(arch=...)``, and the
arrays pass through the host. Not supported: forward-mode and second
derivatives, and several MPI ranks. ``jax.vmap`` runs one call after the other.
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..backend._common import ADAPTIVE_STRUCTURES as STRUCTURES
from . import _functional
from ._functional import clear_cache

__all__ = [
    "clear_cache",
    "compute_density",
    "compute_smoothing",
    "deposit",
    "interpolate",
]


@jax.tree_util.register_static
@dataclass(frozen=True)
class _Wrt:
    """The inputs that need a gradient, as a constant of the traced function."""

    names: tuple


def _apply(operation, arrays, options, *shapes):
    """Call an operation of :mod:`._functional` as a differentiable JAX function.

    `arrays` maps the names of the array inputs to arrays or None; `shapes`
    are those of the results. Returns one array, or a tuple for several.
    """
    names = tuple(name for name, array in arrays.items() if array is not None)
    single = len(shapes) == 1
    results = tuple(jax.ShapeDtypeStruct(shape, jnp.float32) for shape in shapes)
    callback = partial(jax.pure_callback, vmap_method="sequential")

    def on_host(inputs):
        given = {n: np.asarray(a, np.float32) for n, a in zip(names, inputs)}
        return {name: given.get(name) for name in arrays}

    @jax.custom_vjp
    def call(*inputs):
        def host(*inputs):
            value = _functional.evaluate(operation, options, on_host(inputs))
            return (value,) if single else value

        return callback(host, results, *inputs)

    def forward(*inputs):
        wrt = tuple(n for n, primal in zip(names, inputs) if primal.perturbed)
        inputs = tuple(primal.value for primal in inputs)

        def host(*inputs):
            value = _functional.evaluate_for_pullback(
                operation, options, wrt, on_host(inputs)
            )
            return (value,) if single else value

        return callback(host, results, *inputs), (_Wrt(wrt), inputs)

    def backward(residuals, cotangents):
        wrt, inputs = residuals
        wrt = wrt.names
        by_name = dict(zip(names, inputs))
        cotangents = tuple(
            jnp.zeros(c.shape, jnp.float32)
            if isinstance(c, jax.custom_derivatives.SymbolicZero)
            else c
            for c in cotangents
        )

        def host(cotangents, *inputs):
            cotangents = tuple(np.asarray(c) for c in cotangents)
            return _functional.pull_back(
                operation,
                options,
                wrt,
                on_host(inputs),
                cotangents[0] if single else cotangents,
            )

        like = tuple(jax.ShapeDtypeStruct(by_name[n].shape, jnp.float32) for n in wrt)
        grads = dict(zip(wrt, callback(host, like, cotangents, *inputs)))
        return tuple(
            grads[n].astype(by_name[n].dtype) if n in grads else None for n in names
        )

    call.defvjp(forward, backward, symbolic_zeros=True)
    value = call(*(arrays[name] for name in names))
    return value[0] if single else value


def _particles(positions, weights, **others):
    """Return the particle arrays as JAX arrays; those in `others` need one row per particle."""
    positions = jnp.asarray(positions)
    if positions.ndim != 2 or positions.shape[1] not in (1, 2, 3):
        raise ValueError(f"positions must have shape (N, 1-3), got {positions.shape}")
    n = positions.shape[0]
    weights = None if weights is None else jnp.asarray(weights)
    if weights is not None and weights.shape != (n,):
        raise ValueError(f"weights must have shape ({n},), got {weights.shape}")
    arrays = {"positions": positions, "weights": weights}
    for name, array in others.items():
        arrays[name] = array = None if array is None else jnp.asarray(array)
        if array is not None and (array.ndim == 0 or array.shape[0] != n):
            raise ValueError(f"{name} must have {n} rows, got shape {array.shape}")
    return arrays


def _components(fields):
    if fields.ndim > 2:
        raise ValueError(f"fields must have shape (N,) or (N, C), got {fields.shape}")
    return 1 if fields.ndim == 1 else fields.shape[1]


def compute_smoothing(
    positions,
    weights=None,
    *,
    num_neighbors,
    structure,
    boxsize=None,
    ratio_max=100.0,
    min_axis=None,
    volume_preserving=False,
):
    """Smoothing lengths or tensors of the particles.

    Parameters
    ----------
    positions, weights : array_like
        Particles, shapes (N, D) and (N,); unit weights if None.
    num_neighbors, structure, ratio_max, min_axis, volume_preserving
        See :meth:`smudgy.PointCloud.compute_smoothing`.
    boxsize : float or sequence of float, optional
        Periodic box size(s), see :class:`smudgy.PointCloud`.

    Returns
    -------
    jax.Array
        Shape (N,), or (N, D, D) for ``"covariant"``. See
        :func:`smudgy.diff.compute_smoothing` for the gradients.
    """
    arrays = _particles(positions, weights)
    n, dim = arrays["positions"].shape
    if structure != "covariant":
        arrays["weights"] = None  # no effect
    options = dict(
        boxsize=boxsize,
        num_neighbors=num_neighbors,
        structure=structure,
        ratio_max=ratio_max,
        min_axis=min_axis,
        volume_preserving=volume_preserving,
    )
    shape = (n, dim, dim) if structure == "covariant" else (n,)
    return _apply("compute_smoothing", arrays, options, shape)


def compute_density(
    positions,
    weights=None,
    *,
    num_neighbors,
    structure,
    kernel_name,
    boxsize=None,
    ratio_max=100.0,
    min_axis=None,
    volume_preserving=False,
    freeze_smoothing=False,
):
    """Densities of the particles, shape (N,).

    Parameters
    ----------
    positions, weights, boxsize, num_neighbors, structure, ratio_max, min_axis, volume_preserving
        See :func:`compute_smoothing`.
    kernel_name : str
        See :meth:`smudgy.PointCloud.compute_density`.
    freeze_smoothing : bool, default False
        Gradients at fixed smoothing.

    Returns
    -------
    jax.Array
        See :func:`smudgy.diff.compute_density` for the gradients.
    """
    arrays = _particles(positions, weights)
    options = dict(
        boxsize=boxsize,
        num_neighbors=num_neighbors,
        structure=structure,
        ratio_max=ratio_max,
        min_axis=min_axis,
        volume_preserving=volume_preserving,
        kernel_name=kernel_name,
        freeze_smoothing=freeze_smoothing,
    )
    return _apply("compute_density", arrays, options, arrays["positions"].shape[:1])


def interpolate(
    positions,
    weights=None,
    fields=None,
    query_positions=None,
    *,
    num_neighbors,
    structure,
    kernel_name,
    boxsize=None,
    ratio_max=100.0,
    min_axis=None,
    volume_preserving=False,
    freeze_smoothing=False,
    freeze_density=False,
):
    """Interpolate fields to the query positions, or to the particles.

    Parameters
    ----------
    positions, weights, boxsize, num_neighbors, structure, ratio_max, min_axis, volume_preserving
        See :func:`compute_smoothing`.
    fields : array_like
        Shape (N,) or (N, C).
    query_positions : array_like, optional
        Shape (M, D). Default: the particles.
    kernel_name : str
        Kernel of the densities and the interpolation.
    freeze_smoothing, freeze_density : bool, default False
        Gradients at fixed smoothing or densities.

    Returns
    -------
    jax.Array
        Shape (M, C). See :func:`smudgy.diff.interpolate` for the gradients.
    """
    if fields is None:
        raise ValueError("interpolate needs fields")
    arrays = _particles(positions, weights, fields=fields)
    n, dim = arrays["positions"].shape
    if query_positions is not None:
        query_positions = jnp.asarray(query_positions)
        if query_positions.ndim != 2 or query_positions.shape[1] != dim:
            raise ValueError(
                f"query_positions must have shape (M, {dim}), got {query_positions.shape}"
            )
        n = query_positions.shape[0]
    arrays["query_positions"] = query_positions
    options = dict(
        boxsize=boxsize,
        num_neighbors=num_neighbors,
        structure=structure,
        ratio_max=ratio_max,
        min_axis=min_axis,
        volume_preserving=volume_preserving,
        kernel_name=kernel_name,
        freeze_smoothing=freeze_smoothing,
        freeze_density=freeze_density,
    )
    return _apply("interpolate", arrays, options, (n, _components(arrays["fields"])))


def deposit(
    positions,
    weights=None,
    fields=None,
    smoothing=None,
    *,
    gridnums,
    kernel_name,
    averaged=False,
    boxsize=None,
    extent=None,
    adaptive=True,
    num_neighbors=None,
    structure=None,
    ratio_max=100.0,
    min_axis=None,
    volume_preserving=False,
    plane_projection=None,
    plane_center=None,
    integration_method="midpoint",
    eta_crit=4.0,
    return_weights=False,
    freeze_smoothing=False,
):
    r"""Deposit the particles, or fields they carry, onto a grid.

    Parameters
    ----------
    positions, weights, boxsize, structure, ratio_max, min_axis, volume_preserving
        See :func:`compute_smoothing`.
    fields : array_like, optional
        Shape (N,) or (N, C). None deposits only the weights.
    smoothing : array_like, optional
        Smoothing lengths (N,) or tensors (N, D, D) to use, an input with its
        own gradient. Default: computed from `num_neighbors` neighbours.
    num_neighbors : int, optional
        Needed for ``adaptive=True`` without `smoothing`.
    gridnums, kernel_name, averaged, extent, adaptive, plane_projection, plane_center, integration_method, eta_crit, return_weights
        See :meth:`smudgy.PointCloud.deposit`.
    freeze_smoothing : bool, default False
        Gradients at fixed smoothing.

    Returns
    -------
    jax.Array or tuple of jax.Array
        The fields grid (C, \*gridnums), with ``return_weights=True`` also the
        weights grid; only the latter for ``fields=None``. See
        :func:`smudgy.diff.deposit` for the gradients.
    """
    arrays = _particles(positions, weights, fields=fields, smoothing=smoothing)
    dim = arrays["positions"].shape[1]
    if not adaptive and (num_neighbors is not None or smoothing is not None):
        raise ValueError("num_neighbors and smoothing need adaptive=True")
    if adaptive and (num_neighbors is None) == (smoothing is None):
        raise ValueError("adaptive=True needs either num_neighbors or smoothing")
    if smoothing is not None and structure not in STRUCTURES:
        raise ValueError(f"structure must be one of {STRUCTURES}, got {structure!r}")

    grid_dim = dim if plane_projection is None else 2
    grid = np.atleast_1d(gridnums)
    if grid.size not in (1, grid_dim):
        raise ValueError(f"gridnums must be one number or {grid_dim}, got {gridnums}")
    grid = tuple(int(n) for n in np.broadcast_to(grid, grid_dim))
    options = dict(
        boxsize=boxsize,
        num_neighbors=num_neighbors,
        structure=structure,
        ratio_max=ratio_max,
        min_axis=min_axis,
        volume_preserving=volume_preserving,
        gridnums=grid,
        kernel_name=kernel_name,
        averaged=averaged,
        extent=extent,
        adaptive=adaptive,
        plane_projection=plane_projection,
        plane_center=plane_center,
        integration_method=integration_method,
        eta_crit=eta_crit,
        return_weights=return_weights,
        freeze_smoothing=freeze_smoothing,
    )
    if fields is None:
        return _apply("deposit", arrays, options, grid)
    fields_shape = (_components(arrays["fields"]), *grid)
    if return_weights:
        return _apply("deposit", arrays, options, fields_shape, grid)
    return _apply("deposit", arrays, options, fields_shape)
