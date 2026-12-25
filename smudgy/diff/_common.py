"""Input handling shared by the differentiable operations."""

import numpy as np

_INPUTS = ("positions", "weights", "fields", "smoothing_lengths", "smoothing_tensors")
# the smoothing input of each structure (None: fixed grid)
_SMOOTHING = {
    None: None,
    "separable": "smoothing_lengths",
    "isotropic": "smoothing_lengths",
    "covariant": "smoothing_tensors",
}


def _check_supported(pc):
    """Raise NotImplementedError for what has no adjoint yet."""
    if pc.backend != "quadrants":
        raise NotImplementedError("smudgy.diff needs the 'quadrants' backend")
    if pc.size > 1:
        raise NotImplementedError("smudgy.diff does not support several MPI ranks yet")


def _resolve_wrt(wrt, kernel_name, has_fields, structure, extra=()):
    """Return the validated tuple of the inputs to differentiate with respect to.

    `has_fields` is None for operations that take no fields; `extra` names
    further inputs of the operation.
    """
    smoothing = _SMOOTHING[structure]
    if wrt is None:
        candidates = (
            "positions",
            "weights",
            "fields" if has_fields else None,
            *extra,
            smoothing,
        )
        wrt = [name for name in candidates if name is not None]
    wrt = (wrt,) if isinstance(wrt, str) else tuple(wrt)
    allowed = (*_INPUTS, *extra)
    unknown = [name for name in wrt if name not in allowed]
    if unknown:
        raise ValueError(f"unknown 'wrt' entries {unknown}; expected any of {allowed}")
    if "fields" in wrt and not has_fields:
        if has_fields is None:
            raise ValueError("'fields' in 'wrt', but this operation takes no fields")
        raise ValueError("'fields' in 'wrt' needs fields, but fields=None")
    for name in wrt:
        if name in _SMOOTHING.values() and name != smoothing:
            needed = [k for k, v in _SMOOTHING.items() if v == name]
            adaptive = "adaptive=True and " if structure is None else ""
            raise ValueError(f"{name!r} in 'wrt' needs {adaptive}structure in {needed}")
    # the separable tophat is integrated exactly over the cells: no steps
    stepwise = kernel_name == "ngp" or (
        kernel_name == "tophat" and structure != "separable"
    )
    if stepwise and {"positions", "query_positions", smoothing} & {*wrt}:
        raise ValueError(
            f"{kernel_name!r} has no useful gradient with respect to positions and "
            "smoothing (zero almost everywhere): use a smoother kernel, or "
            "only the other inputs in 'wrt'"
        )
    return wrt


def _cotangent(array, shape, name):
    """`array` as a float32 cotangent of the given shape; None means zero."""
    if array is None:
        return np.zeros(shape, dtype=np.float32)
    array = np.asarray(array, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(
            f"the cotangent of the {name} must have shape {shape}, got {array.shape}"
        )
    return array


def _split_fields(grad, fields, sizes):
    """Gradient of the stacked components (N, C) in the structure of `fields`."""
    parts = np.split(grad, np.cumsum(sizes)[:-1], axis=1)
    if isinstance(fields, list):
        return parts
    one_dimensional = isinstance(fields, np.ndarray) and fields.ndim == 1
    return parts[0][:, 0] if one_dimensional else parts[0]
