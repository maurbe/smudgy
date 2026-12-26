"""Differentiable :meth:`smudgy.PointCloud.deposit`."""

import warnings

import numpy as np

from .. import execution
from ..backend._common import divide_or_zero, plane_basis
from ._chain import smoothing_chain
from ._common import (
    _SMOOTHING,
    _check_supported,
    _cotangent,
    _on_all_ranks,
    _resolve_wrt,
    _split_fields,
)


def _average_vjp(cot_fields, cot_weights, averaged, mean, weights_grid):
    """Cotangents of the summed grids, from those of the averaged ones.

    Adjoint of ``mean = summed / weights_grid`` for the components
    `averaged`; `mean` holds only those. Cells without weight get zero:
    the average is undefined there.
    """
    cot_fields = cot_fields.copy()
    cot_fields[averaged] = divide_or_zero(cot_fields[averaged], weights_grid)
    cot_weights = cot_weights - np.sum(cot_fields[averaged] * mean, axis=0)
    return cot_fields, cot_weights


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
    gather_to_root=True,
    root=0,
    wrt=None,
    freeze_smoothing=False,
):
    """Deposit like :meth:`smudgy.PointCloud.deposit` and return its pullback.

    Needs the ``"quadrants"`` backend.

    Parameters
    ----------
    pc : PointCloud
        The particles.
    fields, averaged, gridnums, extent, adaptive, kernel_name, structure
        See :meth:`smudgy.PointCloud.deposit`.
    plane_projection, plane_center, integration_method, eta_crit, return_weights
        See :meth:`smudgy.PointCloud.deposit`.
    gather_to_root, root
        See :meth:`smudgy.PointCloud.deposit`; they also set where the
        pullback reads the cotangent (see below).
    wrt : str or sequence of str, optional
        Inputs to differentiate with respect to: any of ``"positions"``,
        ``"weights"``, ``"fields"`` (if given), ``"smoothing_lengths"``
        (isotropic, separable) and ``"smoothing_tensors"`` (covariant); the
        last two only if they are independent inputs, i.e. frozen or assigned
        by ``set_smoothing``. Default: all that apply. ``"ngp"`` and the isotropic and covariant
        ``"tophat"`` only allow ``"weights"`` and ``"fields"``.
    freeze_smoothing : bool, default False
        Gradients at fixed smoothing. By default, ``"positions"`` (and
        ``"weights"``, for covariant smoothing) include the effect on smoothing
        from ``compute_smoothing``.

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

        On several MPI ranks, `cotangent` is only read on `root`. With
        ``gather_to_root=False`` every rank passes the same array: the
        derivatives of the one loss, not of a part of it.

    Notes
    -----
    Adaptive deposition: the gradients are total derivatives, including the
    smoothing if it was computed from the particles; ``freeze_smoothing=True``
    leaves that part out. See :func:`smudgy.diff.compute_smoothing` for its
    limits.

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

    On several MPI ranks, every rank holds the full grids during the pullback.

    Examples
    --------
    Gradient of a squared difference to a target map::

        rho, pullback = smudgy.diff.deposit(
            pc, None, False, 64, adaptive=False, kernel_name="tsc"
        )
        gradient = pullback(2 * (rho - target))["positions"]

    """
    from ..backend.quadrants import deposition_adjoint as adjoint
    from ..backend.quadrants.device import current_copies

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
    chain = None if freeze_smoothing else smoothing_chain(pc, structure)
    wrt = _resolve_wrt(wrt, kernel_name, not weights_only, structure, chain=chain)
    chained = chain is not None and chain.needed(wrt)
    needs_smoothing = chained or _SMOOTHING[structure] in wrt

    copies = current_copies()
    with copies:
        grids = pc._deposit_grids(prepared, gather_to_root, root)
    fields_grid, weights_grid = grids
    value = pc._finish_deposit(grids, prepared, return_weights)

    # copies, since the caller may modify the returned grids
    mean = saved_weights_grid = None
    has_grids = weights_grid is not None  # only on root, with gather_to_root
    if has_grids and average.any():
        mean, saved_weights_grid = fields_grid[average], weights_grid.copy()

    grid_shape = tuple(int(n) for n in inputs["gridnums"])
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
        n_deposited = len(smoothing[0])
        sampled = n_deposited * adjoint.sampled_fraction(
            smoothing, boxsizes, grid_shape, **options
        )
        sampled, n_deposited = np.sum(pc.comm.allgather((sampled, n_deposited)), axis=0)
        sampled = sampled / max(n_deposited, 1)
        if pc.rank == 0 and sampled and (needs_smoothing or "positions" in wrt):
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

    def grid_cotangents(cotangent):
        """Cotangents of the summed fields and weights grids."""
        if not has_grids:
            return None, None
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
        cot_fields = _cotangent(cot_fields, fields_shape, "fields grid")
        cot_weights = _cotangent(cot_weights, grid_shape, "weights grid")
        if mean is not None:
            cot_fields, cot_weights = _average_vjp(
                cot_fields, cot_weights, average, mean, saved_weights_grid
            )
        return cot_fields, cot_weights

    def pullback(cotangent):
        cot_fields, cot_weights = _on_all_ranks(pc, grid_cotangents, cotangent)
        if gather_to_root:
            cot_fields = execution._bcast_array(
                pc.comm, cot_fields, fields_shape, np.float32, root
            )
            cot_weights = execution._bcast_array(
                pc.comm, cot_weights, grid_shape, np.float32, root
            )
        with copies:
            return gradients(cot_fields, cot_weights)

    def gradients(cot_fields, cot_weights):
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
            if tensors is not None and needs_smoothing:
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
        index = prepared.index
        grads = {name: _expand(grads[name], index, n_particles) for name in wrt}
        if chained:
            chain.add(grads, _expand(grad_smoothing, index, n_particles))
        if "fields" in wrt:
            grads["fields"] = _split_fields(
                grads["fields"], fields, prepared.fields_sizes
            )
        return grads

    return value, pullback
