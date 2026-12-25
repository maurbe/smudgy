"""Differentiable :meth:`smudgy.PointCloud.deposit`."""

import warnings

import numpy as np

from .. import execution
from ..backend._common import plane_basis

_INPUTS = ("positions", "weights", "fields", "smoothing_lengths", "smoothing_tensors")
# the smoothing input of each structure (None: fixed grid)
_SMOOTHING = {
    None: None,
    "separable": "smoothing_lengths",
    "isotropic": "smoothing_lengths",
    "covariant": "smoothing_tensors",
}
_AVERAGE_EPS = 1e-10  # as in PointCloud.deposit


def _check_supported(pc):
    """Raise NotImplementedError for what has no adjoint yet."""
    if pc.backend != "quadrants":
        raise NotImplementedError("smudgy.diff needs the 'quadrants' backend")
    if pc.size > 1:
        raise NotImplementedError("smudgy.diff does not support several MPI ranks yet")


def _resolve_wrt(wrt, kernel_name, has_fields, structure):
    """Return the validated tuple of the inputs to differentiate with respect to."""
    smoothing = _SMOOTHING[structure]
    if wrt is None:
        candidates = (
            "positions",
            "weights",
            "fields" if has_fields else None,
            smoothing,
        )
        wrt = [name for name in candidates if name is not None]
    wrt = (wrt,) if isinstance(wrt, str) else tuple(wrt)
    unknown = [name for name in wrt if name not in _INPUTS]
    if unknown:
        raise ValueError(f"unknown 'wrt' entries {unknown}; expected any of {_INPUTS}")
    if "fields" in wrt and not has_fields:
        raise ValueError("'fields' in 'wrt' needs fields, but fields=None")
    for name in wrt:
        if name in _SMOOTHING.values() and name != smoothing:
            needed = [k for k, v in _SMOOTHING.items() if v == name]
            raise ValueError(
                f"{name!r} in 'wrt' needs adaptive=True and structure in {needed}"
            )
    # the separable tophat is integrated exactly over the cells: no steps
    stepwise = kernel_name == "ngp" or (
        kernel_name == "tophat" and structure != "separable"
    )
    if stepwise and {"positions", smoothing} & {*wrt}:
        raise ValueError(
            f"{kernel_name!r} has no useful gradient with respect to positions and "
            "smoothing (zero almost everywhere): use a smoother kernel, or "
            "wrt=('weights', 'fields')"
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


def _smoothing_inputs(prepared, structure):
    """Arrays that `prepared` passes to the backend as smoothing, as a tuple."""
    if structure == "covariant":
        names = ("particle_hmat_eigvecs", "particle_hmat_eigvals")
    else:
        names = ("particle_hsml",)
    return tuple(prepared.kwargs[name] for name in names)


def _lift_positions(grad, plane):
    """Gradient with respect to the full positions, from that in the plane."""
    if plane is None:
        return grad
    return (grad @ plane_basis(plane)).astype(np.float32)


def _expand(grad, index, n):
    """Per-particle gradient of all `n` particles, zero for those not deposited."""
    if isinstance(index, slice):
        return grad
    full = np.zeros((n, *grad.shape[1:]), dtype=grad.dtype)
    full[index] = grad
    return full


def deposit(
    pc,
    fields,
    averaged,
    gridnums,
    *,
    extent=None,
    adaptive=True,
    kernel_name=None,
    structure=None,
    plane_projection=None,
    plane_center=None,
    integration_method="midpoint",
    eta_crit=4.0,
    return_weights=False,
    wrt=None,
):
    """Deposit like :meth:`smudgy.PointCloud.deposit` and return its pullback.

    So far on a single rank, with the ``"quadrants"`` backend.

    Parameters
    ----------
    pc : PointCloud
        The particles.
    fields, averaged, gridnums, extent, adaptive, kernel_name, structure
        See :meth:`smudgy.PointCloud.deposit`.
    plane_projection, plane_center, integration_method, eta_crit, return_weights
        See :meth:`smudgy.PointCloud.deposit`.
    wrt : str or sequence of str, optional
        Inputs to differentiate with respect to: any of ``"positions"``,
        ``"weights"``, ``"fields"`` (if given), ``"smoothing_lengths"``
        (isotropic, separable) and ``"smoothing_tensors"`` (covariant).
        Default: all that apply. ``"ngp"`` and the isotropic and covariant
        ``"tophat"`` only allow ``"weights"`` and ``"fields"``.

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
    Adaptive deposition: positions and smoothing count as independent inputs,
    i.e. ``"positions"`` is the gradient at fixed smoothing.

    ``"smoothing_tensors"`` is the gradient with respect to H itself (semi-axes
    as eigenvalues), shape (N, D, D): the symmetric G with ``dL = sum_ab G_ab
    dH_ab`` for a symmetric change dH. For ``H = B B^T`` the gradient with
    respect to B is ``2 G B``.

    Isotropic and covariant particles whose kernel is narrower than `eta_crit`
    cells are deposited through a sample table, which is piecewise constant in
    positions and smoothing: their gradients with respect to both are zero,
    and a warning gives their fraction. Weights and fields are not affected.

    With `extent`, particles outside get zero gradients. The map jumps when a
    particle's centre crosses the edge, which the gradient does not see.
    With `plane_projection`, positions and smoothing tensors still are the 3D
    ones; without a third row in a tilted plane's `extent`, the position
    gradient along the line of sight is zero.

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
    from ..backend.quadrants import deposition_adjoint as adjoint

    _check_supported(pc)
    prepared = pc._prepare_deposit(
        fields,
        averaged,
        gridnums,
        extent=extent,
        adaptive=adaptive,
        kernel_name=kernel_name,
        structure=structure,
        plane_projection=plane_projection,
        plane_center=plane_center,
        integration_method=integration_method,
        eta_crit=eta_crit,
    )
    inputs = prepared.kwargs
    kernel_name, structure = inputs["kernel_name"], inputs["structure"]
    weights_only, average = prepared.weights_only, prepared.averaged
    wrt = _resolve_wrt(wrt, kernel_name, not weights_only, structure)

    grids = execution._dispatch("deposit", backend=pc.backend, **inputs)
    fields_grid, weights_grid = grids
    value = pc._finish_deposit(grids, prepared, return_weights)

    # copies, since the caller may modify the returned grids
    mean = saved_weights_grid = None
    if average.any():
        mean, saved_weights_grid = fields_grid[average], weights_grid.copy()

    grid_shape = weights_grid.shape
    n_particles, plane = pc.positions.shape[0], prepared.plane
    particles = (
        inputs["particle_positions"],
        inputs["particle_fields"],
        inputs["particle_weights"],
    )
    boxsizes = inputs["boxsizes"]
    options = dict(kernel_name=kernel_name, periodic=inputs["periodic"])
    tensors = None  # 3D smoothing tensors, if they are projected
    if adaptive:
        smoothing = _smoothing_inputs(prepared, structure)
        if structure == "covariant" and plane is not None:
            tensors = pc.smoothing.smoothing_tensors[prepared.index]
    if structure in ("isotropic", "covariant"):
        options["eta_crit"] = eta_crit
        sampled = adjoint.sampled_fraction(smoothing, boxsizes, grid_shape, **options)
        if sampled and {"positions", _SMOOTHING[structure]} & {*wrt}:
            warnings.warn(
                f"{100 * sampled:.2g}% of the particles have kernels narrower than "
                f"eta_crit={eta_crit:g} cells: their gradients with respect to "
                "positions and smoothing are zero. Use a coarser grid or "
                "more neighbours to avoid this.",
                stacklevel=2,
            )
        options["integration_method"] = integration_method
        options["projected"] = plane is not None
    fields_shape = (average.size, *grid_shape)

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

        rest = (boxsizes, cot_fields, cot_weights)
        if not adaptive:
            grad_positions, grad_fields, grad_weights = adjoint.deposit_fixed_vjp(
                *particles, *rest, **options
            )
            grad_smoothing = None
        elif structure == "separable":
            grad_positions, grad_fields, grad_weights, grad_smoothing = (
                adjoint.deposit_separable_vjp(*particles, *smoothing, *rest, **options)
            )
            grad_smoothing = grad_smoothing.sum(axis=1)  # one h for all axes
        else:
            grad_positions, grad_fields, grad_weights, grad_smoothing = (
                adjoint.deposit_radial_vjp(*particles, smoothing, *rest, **options)
            )
            if tensors is not None and "smoothing_tensors" in wrt:
                vecs, vals = smoothing
                grad_smoothing = adjoint.project_2d_vjp(
                    tensors, grad_smoothing, vals, vecs, plane
                )

        grads = {
            "positions": _lift_positions(grad_positions, plane),
            "weights": grad_weights,
            "fields": grad_fields,
            _SMOOTHING[structure]: grad_smoothing,
        }
        grads = {
            name: _expand(grads[name], prepared.index, n_particles) for name in wrt
        }
        if "fields" in wrt:
            grads["fields"] = _split_fields(
                grads["fields"], fields, prepared.fields_sizes
            )
        return grads

    return value, pullback
