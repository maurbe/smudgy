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


_operations = _functional.Operations(jnp.asarray, _apply)
compute_smoothing = _operations.compute_smoothing
compute_density = _operations.compute_density
interpolate = _operations.interpolate
deposit = _operations.deposit
