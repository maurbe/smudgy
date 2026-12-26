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


def _resolve_wrt(
    wrt, kernel_name, has_fields, structure, extra=(), chain=None, derivative=False
):
    """Return the validated tuple of the inputs to differentiate with respect to.

    `has_fields` is None for operations that take no fields; `extra` names
    further inputs of the operation. With a `chain` (from
    :func:`._chain.smoothing_chain`) the smoothing is no independent input.
    `derivative` marks results that contain the kernel's gradient.
    """
    smoothing = _SMOOTHING[structure]
    if wrt is None:
        candidates = (
            "positions",
            "weights",
            "fields" if has_fields else None,
            *extra,
            smoothing if chain is None else None,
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
    if chain is not None and smoothing in wrt:
        raise ValueError(
            f"{smoothing!r} in 'wrt' needs freeze_smoothing=True: the smoothing was "
            "computed from the particles, so its gradient is part of theirs"
        )
    # the separable tophat is integrated exactly over the cells: no steps
    stepwise = kernel_name == "ngp" or (
        kernel_name == "tophat" and structure != "separable"
    )
    # the gradient of the spherical tsc kernel jumps at its edge
    stepwise = stepwise or (derivative and kernel_name == "tsc")
    through_smoothing = chain.inputs if chain is not None else ()
    if stepwise and {"positions", "query_positions", smoothing, *through_smoothing} & {
        *wrt
    }:
        raise ValueError(
            f"{kernel_name!r} has no useful gradient with respect to positions and "
            "smoothing (the result changes in steps): use a smoother kernel, or "
            "only other inputs in 'wrt' (weights also change covariant "
            "smoothing, unless freeze_smoothing=True)"
        )
    return wrt


def _on_all_ranks(pc, function, *args):
    """Call `function` on this rank; if it fails on any rank, raise on all of them.

    A rank that stopped alone would leave the others waiting for it.
    """
    if pc.size == 1:
        return function(*args)
    result = message = None
    try:
        result = function(*args)
    except (TypeError, ValueError) as err:
        message = str(err)
    pc._raise_together(message)
    return result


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
    """Gradient of the stacked components (N, C) or (N, F, D), split like `fields`."""
    grad = grad.reshape(len(grad), sum(sizes))
    parts = np.split(grad, np.cumsum(sizes)[:-1], axis=1)
    if isinstance(fields, list):
        return parts
    one_dimensional = isinstance(fields, np.ndarray) and fields.ndim == 1
    return parts[0][:, 0] if one_dimensional else parts[0]
