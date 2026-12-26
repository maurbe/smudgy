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
    """Return the point cloud, with smoothing if `smoothing_options` are given."""

    def compute(arrays):
        pc = PointCloud(**arrays, boxsize=boxsize, verbose=False)
        if pc.size > 1:
            raise NotImplementedError(
                "the wrappers for autodiff frameworks run on a single MPI rank; "
                "use the functions of smudgy.diff on several"
            )
        if smoothing_options:
            pc.compute_smoothing(**smoothing_options)
        return pc

    arrays = {"positions": positions, "weights": weights}
    return _clouds.get(arrays, freeze([boxsize, smoothing_options]), compute)


def _run(operation, options, wrt, arrays):
    """Value and pullback of an operation; the pullback is None if `wrt` is empty."""
    options = dict(options)
    boxsize = options.pop("boxsize")
    smoothing_options = {k: options.pop(k) for k in _SMOOTHING_OPTIONS if k in options}
    structure = smoothing_options.get("structure")
    smoothing = arrays.get("smoothing")
    has_neighbors = smoothing_options.get("num_neighbors") is not None
    pc = _cloud(
        arrays["positions"],
        arrays["weights"],
        boxsize,
        smoothing_options if has_neighbors else {},
    )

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
        return pc.interpolate(*args, structure=structure), None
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
