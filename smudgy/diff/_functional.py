"""Operations as pure functions of the particle arrays, for autodiff frameworks.

A framework calls the forward and the backward pass separately, and every
operation on the same particles again needs their neighbours. The last few
point clouds and pullbacks are therefore kept and found again by comparing the
input arrays, which is much cheaper than a neighbour search. A result that was
dropped in the meantime is computed again.
"""

import threading
from collections import deque
from functools import partial

import numpy as np

from ..backend._common import ADAPTIVE_STRUCTURES as STRUCTURES
from ..backend._common import check_interpolation_mode
from ..backend.quadrants.device import DeviceCopies
from ..pointcloud import PointCloud
from . import compute_density, compute_smoothing, deposit, interpolate

_SMOOTHING_OPTIONS = (
    "num_neighbors",
    "structure",
    "ratio_max",
    "min_axis",
    "volume_preserving",
)


class _Memo:
    """The last `size` results, found by their input arrays and options."""

    def __init__(self, size):
        self._entries = deque(maxlen=size)

    def get(self, arrays, options, compute):
        """Return the stored result, or that of ``compute(arrays)``."""
        for entry in self._entries:
            if entry[1] == options and _same_arrays(entry[0], arrays):
                self._entries.remove(entry)
                self._entries.append(entry)  # most recently used
                return entry[2]
        # copies: the framework may reuse the memory of its arrays
        arrays = {k: None if a is None else np.array(a) for k, a in arrays.items()}
        result = compute(arrays)
        self._entries.append(_Entry((arrays, options, result)))
        return result

    def clear(self):
        self._entries.clear()


class _Entry(tuple):
    """A tuple that is compared by identity, since its arrays cannot be."""

    __slots__ = ()
    __eq__ = object.__eq__
    __hash__ = object.__hash__


def _same_arrays(a, b):
    return a.keys() == b.keys() and all(
        a[k] is b[k]
        or (a[k] is not None and b[k] is not None and np.array_equal(a[k], b[k]))
        for k in a
    )


_clouds = _Memo(2)
_pullbacks = _Memo(8)
# frameworks may call from several threads; the runtime and the clouds are shared
_lock = threading.RLock()


def clear_cache():
    """Free the point clouds and pullbacks kept for the next calls."""
    with _lock:
        _clouds.clear()
        _pullbacks.clear()


def freeze(value):
    """`value` with arrays and lists as nested tuples, to compare options by ``==``."""
    if isinstance(value, (str, bool, int, float, type(None))):
        return value
    if isinstance(value, dict):
        return tuple((k, freeze(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return freeze(np.asarray(value).tolist())


def _cloud(positions, weights, boxsize, smoothing_options):
    """Return the point cloud, with smoothing if `smoothing_options` are given.

    Also returns the :class:`.DeviceCopies` shared by all operations on it.
    """

    def compute(arrays):
        pc = PointCloud(**arrays, boxsize=boxsize, verbose=False)
        if pc.size > 1:
            raise NotImplementedError(
                "the wrappers for autodiff frameworks run on a single MPI rank; "
                "use the functions of smudgy.diff on several"
            )
        copies = DeviceCopies()
        if smoothing_options:
            with copies:
                pc.compute_smoothing(**smoothing_options)
        return pc, copies

    arrays = {"positions": positions, "weights": weights}
    return _clouds.get(arrays, freeze([boxsize, smoothing_options]), compute)


def _run(operation, options, wrt, arrays):
    """Value and pullback of an operation; the pullback is None if `wrt` is empty."""
    options = dict(options)
    boxsize = options.pop("boxsize")
    smoothing_options = {k: options.pop(k) for k in _SMOOTHING_OPTIONS if k in options}
    has_neighbors = smoothing_options.get("num_neighbors") is not None
    pc, copies = _cloud(
        arrays["positions"],
        arrays["weights"],
        boxsize,
        smoothing_options if has_neighbors else {},
    )
    with copies:  # the functions of smudgy.diff keep using them
        return _run_on(pc, operation, options, smoothing_options, wrt, arrays)


def _run_on(pc, operation, options, smoothing_options, wrt, arrays):
    """:func:`_run` for a given point cloud, without the options used for it."""
    structure = smoothing_options.get("structure")
    smoothing = arrays.get("smoothing")
    if operation == "compute_smoothing":
        name = "smoothing_tensors" if structure == "covariant" else "smoothing_lengths"
        if not wrt:
            return getattr(pc.smoothing, name), None
        value, pullback = compute_smoothing(pc, **smoothing_options)
        return value, lambda cot: {k: g for k, g in pullback(cot).items() if k in wrt}

    if operation == "deposit":
        if smoothing is not None:
            name = "tensors" if structure == "covariant" else "lengths"
            pc.set_smoothing(structure, **{f"smoothing_{name}": smoothing})
        args = (arrays["fields"], options.pop("averaged"), options.pop("gridnums"))
        options["structure"] = structure
        if not wrt:
            options.pop("freeze_smoothing")
            return pc.deposit(*args, **options), None
        names = {"smoothing": f"smoothing_{name}"} if smoothing is not None else {}
        value, pullback = deposit(
            pc, *args, wrt=[names.get(k, k) for k in wrt], **options
        )
        return value, lambda cot: dict(zip(wrt, pullback(cot).values()))

    kernel_name = options.pop("kernel_name")
    if operation == "compute_density":
        if not wrt:
            pc.compute_density(kernel_name, structure)
            return getattr(pc.smoothing, f"density_{structure}"), None
        return compute_density(pc, kernel_name, structure, wrt=wrt, **options)

    if pc.smoothing.density_kernel.get(structure) != kernel_name:
        pc.compute_density(kernel_name, structure)
    args = (arrays["fields"], arrays["query_positions"])
    if not wrt:
        return pc.interpolate(*args, options["mode"], structure), None
    return interpolate(pc, *args, structure=structure, wrt=wrt, **options)


def _copy(value):
    # the value may be an array of the point cloud, which must not change
    if isinstance(value, tuple):
        return tuple(np.array(part) for part in value)
    return np.array(value)


def evaluate(operation, options, arrays):
    """Value of an operation.

    Parameters
    ----------
    operation : str
        Name of a function of :mod:`smudgy.diff`.
    options : dict
        Its options and those of the point cloud and the smoothing.
    arrays : dict
        ``"positions"``, ``"weights"`` and further array inputs, or None.
    """
    with _lock:
        return _copy(_run(operation, options, (), arrays)[0])


def differentiate(operation, options, wrt, arrays):
    """Value and pullback of an operation, for frameworks that can keep the pullback.

    ``pullback(cotangent)`` returns a dict of gradients. It does not depend on
    later changes of `arrays`.
    """
    with _lock:
        arrays = {k: None if a is None else np.array(a) for k, a in arrays.items()}
        value, pullback = _run(operation, options, wrt, arrays)

    def locked_pullback(cotangent):
        with _lock:
            return pullback(cotangent)

    return _copy(value), locked_pullback


def _differentiate(operation, options, wrt, arrays):
    run = partial(_run, operation, options, wrt)
    return _pullbacks.get(arrays, freeze([operation, options, wrt]), run)


def evaluate_for_pullback(operation, options, wrt, arrays):
    """Value of an operation, keeping its pullback for :func:`pull_back`."""
    with _lock:
        return _copy(_differentiate(operation, options, wrt, arrays)[0])


def pull_back(operation, options, wrt, arrays, cotangent):
    """Gradients with respect to the arrays named in `wrt`, as a tuple."""
    with _lock:
        grads = _differentiate(operation, options, wrt, arrays)[1](cotangent)
        return tuple(grads[name] for name in wrt)


def _interpolated_shape(mode, n, components, dim):
    """Shape of the result of `interpolate` at `n` points."""
    check_interpolation_mode(mode, dim)
    if mode == "field":
        return n, components
    if mode == "gradient":
        return n, components, dim
    if components != dim:
        raise ValueError(
            f"mode={mode!r} needs one vector field of shape (N, {dim}), got "
            f"{components} component(s)"
        )
    return (n, 1, 3) if mode == "curl" and dim == 3 else (n, 1)


def _components(fields):
    if fields.ndim > 2:
        raise ValueError(f"fields must have shape (N,) or (N, C), got {fields.shape}")
    return 1 if fields.ndim == 1 else fields.shape[1]


class Operations:
    """The operations for one framework.

    Parameters
    ----------
    asarray : callable
        Converts the array inputs to arrays of the framework.
    apply : callable
        ``apply(operation, arrays, options, *shapes)`` calls an operation on
        `arrays`, a dict with None for those not given, as a differentiable
        function of the framework. `shapes` are those of the results. Returns
        one array, or a tuple for several.
    """

    def __init__(self, asarray, apply):
        self._asarray = asarray
        self._apply = apply

    def _particles(self, positions, weights, **others):
        """Return the particle arrays as arrays of the framework.

        Those in `others` need one row per particle.
        """
        positions = self._asarray(positions)
        if positions.ndim != 2 or positions.shape[1] not in (1, 2, 3):
            raise ValueError(
                f"positions must have shape (N, 1-3), got {positions.shape}"
            )
        n = positions.shape[0]
        weights = None if weights is None else self._asarray(weights)
        if weights is not None and weights.shape != (n,):
            raise ValueError(f"weights must have shape ({n},), got {weights.shape}")
        arrays = {"positions": positions, "weights": weights}
        for name, array in others.items():
            arrays[name] = array = None if array is None else self._asarray(array)
            if array is not None and (array.ndim == 0 or array.shape[0] != n):
                raise ValueError(f"{name} must have {n} rows, got shape {array.shape}")
        return arrays

    def compute_smoothing(
        self,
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
        array
            Shape (N,), or (N, D, D) for ``"covariant"``. See
            :func:`smudgy.diff.compute_smoothing` for the gradients.
        """
        arrays = self._particles(positions, weights)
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
        return self._apply("compute_smoothing", arrays, options, shape)

    def compute_density(
        self,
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
        array
            See :func:`smudgy.diff.compute_density` for the gradients.
        """
        arrays = self._particles(positions, weights)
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
        return self._apply(
            "compute_density", arrays, options, arrays["positions"].shape[:1]
        )

    def interpolate(
        self,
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
        mode="field",
        freeze_smoothing=False,
        freeze_density=False,
    ):
        """Interpolate fields to the query positions, or to the particles.

        Parameters
        ----------
        positions, weights, boxsize, num_neighbors, structure, ratio_max, min_axis, volume_preserving
            See :func:`compute_smoothing`.
        fields : array_like
            Shape (N,) or (N, C); one vector field, (N, D), for ``"divergence"``
            and ``"curl"``.
        query_positions : array_like, optional
            Shape (M, D). Default: the particles.
        kernel_name : str
            Kernel of the densities and the interpolation.
        mode : {"field", "gradient", "divergence", "curl"}
            See :meth:`smudgy.PointCloud.interpolate`.
        freeze_smoothing, freeze_density : bool, default False
            Gradients at fixed smoothing or densities.

        Returns
        -------
        array
            Shape (M, C) for ``"field"``, (M, C, D) for ``"gradient"``, (M, 1) for
            ``"divergence"`` and the 2D ``"curl"``, (M, 1, 3) for the 3D one. See
            :func:`smudgy.diff.interpolate` for the gradients.
        """
        if fields is None:
            raise ValueError("interpolate needs fields")
        arrays = self._particles(positions, weights, fields=fields)
        n, dim = arrays["positions"].shape
        if query_positions is not None:
            query_positions = self._asarray(query_positions)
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
            mode=mode,
            freeze_smoothing=freeze_smoothing,
            freeze_density=freeze_density,
        )
        shape = _interpolated_shape(mode, n, _components(arrays["fields"]), dim)
        return self._apply("interpolate", arrays, options, shape)

    def deposit(
        self,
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
        array or tuple of arrays
            The fields grid (C, \*gridnums), with ``return_weights=True`` also the
            weights grid; only the latter for ``fields=None``. See
            :func:`smudgy.diff.deposit` for the gradients.
        """
        arrays = self._particles(positions, weights, fields=fields, smoothing=smoothing)
        dim = arrays["positions"].shape[1]
        if not adaptive and (num_neighbors is not None or smoothing is not None):
            raise ValueError("num_neighbors and smoothing need adaptive=True")
        if adaptive and (num_neighbors is None) == (smoothing is None):
            raise ValueError("adaptive=True needs either num_neighbors or smoothing")
        if smoothing is not None and structure not in STRUCTURES:
            raise ValueError(
                f"structure must be one of {STRUCTURES}, got {structure!r}"
            )

        grid_dim = dim if plane_projection is None else 2
        grid = np.atleast_1d(gridnums)
        if grid.size not in (1, grid_dim):
            raise ValueError(
                f"gridnums must be one number or {grid_dim}, got {gridnums}"
            )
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
            return self._apply("deposit", arrays, options, grid)
        fields_shape = (_components(arrays["fields"]), *grid)
        if return_weights:
            return self._apply("deposit", arrays, options, fields_shape, grid)
        return self._apply("deposit", arrays, options, fields_shape)
