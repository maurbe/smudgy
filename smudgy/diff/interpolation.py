"""Differentiable :meth:`smudgy.PointCloud.interpolate`."""

import numpy as np

from .. import execution
from ..backend._common import divide_or_zero
from ..ghosts import add_from_ghosts
from ._chain import smoothing_chain
from ._common import (
    _SMOOTHING,
    _check_supported,
    _cotangent,
    _on_all_ranks,
    _resolve_wrt,
    _split_fields,
)


def interpolate(
    pc,
    fields,
    query_positions=None,
    mode="field",
    structure=None,
    *,
    wrt=None,
    freeze_smoothing=False,
    freeze_density=False,
):
    """Interpolate like :meth:`smudgy.PointCloud.interpolate`, with pullback.

    Needs the ``"quadrants"`` backend.

    Parameters
    ----------
    pc : PointCloud
        The particles, after ``compute_smoothing`` and ``compute_density``.
    fields, query_positions, mode, structure
        See :meth:`smudgy.PointCloud.interpolate`.
    wrt : str or sequence of str, optional
        Inputs to differentiate with respect to: any of ``"positions"`` (of
        the particles), ``"weights"``, ``"fields"``, ``"query_positions"``
        (if given), ``"density"`` (if frozen), and ``"smoothing_lengths"``
        (isotropic) or ``"smoothing_tensors"`` (covariant), if frozen or
        assigned by ``set_smoothing``. Default: all that apply. ``"tophat"``,
        and ``"tsc"`` for modes other than ``"field"``, only allow weights,
        fields and density.
    freeze_smoothing : bool, default False
        Gradients at fixed smoothing. By default, ``"positions"`` (and
        ``"weights"``, for covariant smoothing) include the effect on smoothing
        from ``compute_smoothing``.
    freeze_density : bool, default False
        Gradients at fixed densities. By default, ``"positions"``,
        ``"weights"`` and the smoothing gradient include the effect on the
        densities from ``compute_density``.

    Returns
    -------
    value : np.ndarray
        Exactly what :meth:`smudgy.PointCloud.interpolate` returns, for
        ``mode="field"`` of shape (M, C). On several MPI ranks, the rows of the
        query points on this rank.
    pullback : callable
        ``pullback(cotangent)`` takes the derivatives of a scalar loss with
        respect to `value` and returns a dict with one float32 gradient per
        entry of `wrt`, each shaped like its input; ``"fields"`` is a list if
        `fields` is one. It can be called repeatedly. The particle arrays are
        not copied: do not modify them in place before the last call. The
        gradient of ``"query_positions"`` has the row order of `value`: on
        several ranks, collect both with ``pc.gather_queries`` before the next
        call with query positions.

    Notes
    -----
    The gradients are total derivatives, including the densities and, if it was
    computed from the particles, the smoothing. ``freeze_density=True`` and
    ``freeze_smoothing=True`` leave these parts out.
    Without `query_positions` the particles are the query points, and
    ``"positions"`` includes that part.

    ``"smoothing_tensors"`` is the symmetric gradient with respect to H, as in
    :func:`smudgy.diff.deposit`. The neighbour indices are constants: the
    value jumps slightly where a query point's outermost neighbour changes,
    which the gradient does not see.

    The modes ``"gradient"``, ``"divergence"`` and ``"curl"`` need the second
    derivative of the kernel. It has kinks for ``"cubic_spline"``; the Wendland
    kernels are smoother.

    Examples
    --------
    ::

        pc.compute_smoothing(num_neighbors=32, structure="isotropic")
        pc.compute_density("wendland_c4", "isotropic")
        value, pullback = smudgy.diff.interpolate(
            pc, temperature, queries, structure="isotropic"
        )
        gradient = pullback(2 * (value - target))["positions"]

    """
    from ..backend.quadrants.device import current_copies
    from ..backend.quadrants.interpolation_adjoint import density_vjp, interpolate_vjp

    _check_supported(pc)
    at_particles = not pc._has_query_positions(query_positions)
    if at_particles and wrt is not None and "query_positions" in np.atleast_1d(wrt):
        raise ValueError("'query_positions' in 'wrt', but query_positions=None")
    structure = pc._resolve_structure(structure)
    inputs, ghosts = pc._interpolation_inputs(fields, query_positions, mode, structure)
    chain = None if freeze_smoothing else smoothing_chain(pc, structure)
    if not freeze_density and wrt is not None and "density" in np.atleast_1d(wrt):
        raise ValueError(
            "'density' in 'wrt' needs freeze_density=True: the densities are computed "
            "from the particles, so their gradient is part of theirs"
        )
    extra = [] if at_particles else ["query_positions"]
    if freeze_density:
        extra.append("density")
    kernel_name = inputs["kernel_name"]
    wrt = _resolve_wrt(
        wrt, kernel_name, True, structure, extra, chain, derivative=mode != "field"
    )
    smoothing_name = _SMOOTHING[structure]
    chained = chain is not None and chain.needed(wrt)
    needs_smoothing = chained or smoothing_name in wrt
    through_density = not freeze_density and (
        needs_smoothing or bool({"positions", "weights"} & {*wrt})
    )
    if through_density:
        density_inputs = pc._density_inputs(kernel_name, structure)
        density_ghosts = pc.smoothing.ghosts

    copies = current_copies()
    with copies:
        value = execution._dispatch("interpolate", backend=pc.backend, **inputs)
    shape = value.shape
    density = getattr(pc.smoothing, f"density_{structure}")
    volumes = inputs["weights"][: density.shape[0]]  # without the ghosts
    _, sizes = pc._resolve_fields(fields)
    options = dict(
        with_queries=("positions" if at_particles else "query_positions") in wrt,
        with_positions="positions" in wrt,
        with_smoothing=needs_smoothing,
        with_linear=through_density or bool({"weights", "fields", "density"} & {*wrt}),
    )

    def pullback(cotangent):
        cotangent = _on_all_ranks(pc, _cotangent, cotangent, shape, "value")
        with copies:
            return gradients(cotangent)

    def gradients(cotangent):
        grad_queries, *grads = interpolate_vjp(cotangent, **inputs, **options)
        grad_positions, grad_volumes, grad_fields, grad_smoothing = (
            add_from_ghosts(pc.comm, ghosts, grad) for grad in grads
        )
        # volumes = weights / density
        grad_weights = divide_or_zero(grad_volumes, density)
        grads = {
            "positions": grad_positions + grad_queries
            if at_particles
            else grad_positions,
            "query_positions": grad_queries,
            "weights": grad_weights,
            "density": -grad_weights * volumes,
            "fields": grad_fields,
            smoothing_name: grad_smoothing,
        }
        if through_density:
            queries, positions, weights, smoothing = density_vjp(
                grads["density"], **density_inputs
            )
            positions = add_from_ghosts(pc.comm, density_ghosts, positions)
            weights = add_from_ghosts(pc.comm, density_ghosts, weights)
            grads["positions"] = grads["positions"] + queries + positions
            grads["weights"] = grads["weights"] + weights
            grads[smoothing_name] = grad_smoothing = grad_smoothing + smoothing
        grads = {name: grads[name].astype(np.float32, copy=False) for name in wrt}
        if chained:
            chain.add(grads, grad_smoothing)
        if "fields" in wrt:
            grads["fields"] = _split_fields(grads["fields"], fields, sizes)
        return grads

    return value, pullback
