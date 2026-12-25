"""Differentiable :meth:`smudgy.PointCloud.deposit`."""

import numpy as np

_INPUTS = ("positions", "weights", "fields")
_AVERAGE_EPS = 1e-10  # as in PointCloud.deposit


def _check_supported(pc, adaptive, extent, plane_projection):
    """Raise NotImplementedError for what has no adjoint yet."""
    if pc.backend != "quadrants":
        raise NotImplementedError("smudgy.diff needs the 'quadrants' backend")
    if pc.size > 1:
        raise NotImplementedError("smudgy.diff does not support several MPI ranks yet")
    if adaptive:
        raise NotImplementedError(
            "only fixed-grid deposition is differentiable so far: pass adaptive=False"
        )
    if extent is not None or plane_projection is not None:
        raise NotImplementedError(
            "'extent' and 'plane_projection' are not differentiable yet"
        )


def _resolve_wrt(wrt, kernel_name, has_fields):
    """Return the validated tuple of the inputs to differentiate with respect to."""
    if wrt is None:
        wrt = _INPUTS if has_fields else _INPUTS[:2]
    wrt = (wrt,) if isinstance(wrt, str) else tuple(wrt)
    unknown = [name for name in wrt if name not in _INPUTS]
    if unknown:
        raise ValueError(f"unknown 'wrt' entries {unknown}; expected any of {_INPUTS}")
    if "fields" in wrt and not has_fields:
        raise ValueError("'fields' in 'wrt' needs fields, but fields=None")
    if kernel_name == "ngp" and "positions" in wrt:
        raise ValueError(
            "'ngp' has no useful position gradient (zero almost everywhere): use "
            "'cic' or a higher order, or wrt=('weights', 'fields')"
        )
    return wrt


def _cotangent(array, shape, name):
    """`array` as a float32 cotangent of the given shape; None means zero."""
    if array is None:
        return np.zeros(shape, dtype=np.float32)
    array = np.asarray(array, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(
            f"the cotangent of the {name} grid must have shape {shape}, "
            f"got {array.shape}"
        )
    return array


def _average_vjp(cot_fields, cot_weights, averaged, mean, weights_grid):
    """Cotangents of the summed grids, from those of the averaged ones.

    Adjoint of ``mean = summed / (weights_grid + eps)`` for the components
    `averaged`; `mean` holds only those. Cells without weight get zero:
    the average is undefined there.
    """
    inv = np.zeros_like(weights_grid)
    np.divide(1.0, weights_grid + _AVERAGE_EPS, out=inv, where=weights_grid != 0)
    cot_fields = cot_fields.copy()
    cot_fields[averaged] *= inv
    cot_weights = cot_weights - np.sum(cot_fields[averaged] * mean, axis=0)
    return cot_fields, cot_weights


def _split_fields(grad, fields, sizes):
    """Gradient of the stacked components (N, C) in the structure of `fields`."""
    parts = np.split(grad, np.cumsum(sizes)[:-1], axis=1)
    if isinstance(fields, list):
        return parts
    one_dimensional = isinstance(fields, np.ndarray) and fields.ndim == 1
    return parts[0][:, 0] if one_dimensional else parts[0]


def deposit(
    pc,
    fields,
    averaged,
    gridnums,
    *,
    extent=None,
    adaptive=True,
    kernel_name=None,
    plane_projection=None,
    return_weights=False,
    wrt=None,
):
    """Deposit like :meth:`smudgy.PointCloud.deposit` and return its pullback.

    So far only fixed-grid deposition (``adaptive=False``) onto the full box,
    on a single rank with the ``"quadrants"`` backend.

    Parameters
    ----------
    pc : PointCloud
        The particles.
    fields, averaged, gridnums, extent, adaptive, kernel_name, plane_projection, return_weights
        See :meth:`smudgy.PointCloud.deposit`.
    wrt : str or sequence of str, optional
        Inputs to differentiate with respect to: any of ``"positions"``,
        ``"weights"`` and ``"fields"``. Default: all of them (without
        ``"fields"`` if ``fields=None``). ``"ngp"`` has no position gradient.

    Returns
    -------
    value
        Exactly what :meth:`smudgy.PointCloud.deposit` returns.
    pullback : callable
        ``pullback(cotangent)`` returns a dict with one float32 gradient per
        entry of `wrt`, each shaped like its input and in the order of
        ``pc.positions``; ``"fields"`` is a list if `fields` is one.
        `cotangent` holds the derivatives of a scalar loss with respect to
        `value` and has its structure: an array, or a pair ``(fields,
        weights)`` with ``return_weights=True``, where None stands for zero.
        It can be called repeatedly. The particle arrays are not copied: do
        not modify them in place before the last call.

    Notes
    -----
    ``"cic"`` weights have kinks, so the position gradient jumps where a
    particle crosses a cell centre plane; it is continuous from ``"tsc"`` on.

    With `averaged`, a cell's value jumps from zero to the particle's field
    value when a particle touches an empty cell. The gradient does not see
    these jumps, and it can be large for particles that barely touch a cell
    holding little other weight (at the edge of the particle distribution).

    Examples
    --------
    Gradient of a squared difference to a target map::

        rho, pullback = smudgy.diff.deposit(
            pc, None, False, 64, adaptive=False, kernel_name="tsc"
        )
        gradient = pullback(2 * (rho - target))["positions"]

    """
    from ..backend.quadrants.deposition_adjoint import deposit_fixed_vjp

    _check_supported(pc, adaptive, extent, plane_projection)
    kernel_name, _ = pc._resolve_deposition_options(adaptive, kernel_name, None)
    weights_only = fields is None
    wrt = _resolve_wrt(wrt, kernel_name, not weights_only)

    grids = pc.deposit(
        fields=fields,
        averaged=averaged,
        gridnums=gridnums,
        adaptive=False,
        kernel_name=kernel_name,
        return_weights=True,
    )
    positions, weights = (
        pc.decomposition.local_positions,
        pc.decomposition.local_weights,
    )
    if weights_only:
        weights_grid = grids
        stacked, sizes = np.empty((positions.shape[0], 0), dtype=np.float32), []
        value = weights_grid
        average = np.zeros(0, dtype=bool)
    else:
        fields_grid, weights_grid = grids
        stacked, sizes = pc._resolve_fields(fields, dtype=np.float32)
        value = (fields_grid, weights_grid) if return_weights else fields_grid
        average = pc._resolve_averaged(averaged, sizes)

    # copies, since the caller may modify the returned grids
    mean = saved_weights_grid = None
    if average.any():
        mean, saved_weights_grid = fields_grid[average], weights_grid.copy()

    grid_shape = weights_grid.shape
    fields_shape = (stacked.shape[1], *grid_shape)

    def pullback(cotangent):
        if weights_only:
            cot_fields, cot_weights = None, cotangent
        elif return_weights:
            if not isinstance(cotangent, (tuple, list)) or len(cotangent) != 2:
                raise ValueError(
                    "with return_weights=True the cotangent is a pair (fields, weights)"
                )
            cot_fields, cot_weights = cotangent
        else:
            cot_fields, cot_weights = cotangent, None
        cot_fields = _cotangent(cot_fields, fields_shape, "fields")
        cot_weights = _cotangent(cot_weights, grid_shape, "weights")
        if mean is not None:
            cot_fields, cot_weights = _average_vjp(
                cot_fields, cot_weights, average, mean, saved_weights_grid
            )

        grad_positions, grad_fields, grad_weights = deposit_fixed_vjp(
            positions,
            stacked,
            weights,
            np.broadcast_to(pc.boxsize, (pc.dim,)),
            cot_fields,
            cot_weights,
            kernel_name=kernel_name,
            periodic=True,  # no extent: the grid is the periodic box
        )
        grads = {"positions": grad_positions, "weights": grad_weights}
        if "fields" in wrt:
            grads["fields"] = _split_fields(grad_fields, fields, sizes)
        return {name: grads[name] for name in wrt}

    return value, pullback
