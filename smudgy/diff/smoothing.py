"""Differentiable :meth:`smudgy.PointCloud.compute_smoothing`."""

from ._common import _check_supported, _cotangent


def compute_smoothing(
    pc,
    num_neighbors=None,
    structure=None,
    *,
    ratio_max=100.0,
    min_axis=None,
    volume_preserving=False,
):
    """Compute smoothing like :meth:`smudgy.PointCloud.compute_smoothing`, with pullback.

    So far on a single rank, with the ``"quadrants"`` backend, and only at the
    particles (no ``query_positions``).

    Parameters
    ----------
    pc : PointCloud
        The particles. The smoothing data are also stored there, as by the
        method.
    num_neighbors, structure, ratio_max, min_axis, volume_preserving
        See :meth:`smudgy.PointCloud.compute_smoothing`.

    Returns
    -------
    smoothing : np.ndarray
        Smoothing lengths, shape (N,), or the tensors H of ``"covariant"``,
        shape (N, D, D).
    pullback : callable
        ``pullback(cotangent)`` takes the derivatives of a scalar loss with
        respect to `smoothing` and returns a dict of float32 gradients:
        ``"positions"``, shape (N, D), and for ``"covariant"`` also
        ``"weights"``, shape (N,). It can be called repeatedly. The particle
        arrays are not copied: do not modify them in place before the last
        call.

    Notes
    -----
    The other functions of :mod:`smudgy.diff` return ``"positions"`` and
    ``"weights"`` at fixed smoothing. Passing their ``"smoothing_lengths"`` or
    ``"smoothing_tensors"`` gradient to this pullback and adding the result
    gives the total derivative, for smoothing that follows the particles.

    The neighbour indices are constants. A smoothing length changes
    continuously when another particle becomes the last neighbour, but its
    gradient then switches to that particle. A smoothing tensor jumps (by up to
    10 % for 32 neighbours), which the gradient does not see.

    Examples
    --------
    Total gradient of a map with respect to the positions::

        h, smoothing_pullback = smudgy.diff.compute_smoothing(pc, 32, "isotropic")
        rho, pullback = smudgy.diff.deposit(
            pc, None, False, 64, kernel_name="wendland_c4", structure="isotropic"
        )
        grads = pullback(2 * (rho - target))
        gradient = (
            grads["positions"]
            + smoothing_pullback(grads["smoothing_lengths"])["positions"]
        )

    With several operations, add up their smoothing gradients first.

    """
    from ..backend.quadrants.smoothing_adjoint import hmat_vjp, hsml_vjp

    _check_supported(pc)
    structure = pc._resolve_structure(structure)
    options = dict(
        ratio_max=ratio_max, min_axis=min_axis, volume_preserving=volume_preserving
    )
    pc.compute_smoothing(num_neighbors=num_neighbors, structure=structure, **options)
    covariant = structure == "covariant"
    smoothing = (
        pc.smoothing.smoothing_tensors if covariant else pc.smoothing.smoothing_lengths
    )
    shape, nn_inds, boxsize = smoothing.shape, pc.smoothing.nn_inds, pc.boxsize
    positions = pc.decomposition.local_positions
    if covariant:
        weights = pc.decomposition.local_weights
        if volume_preserving:
            options["hsml"] = pc.smoothing.nn_dists[:, -1]

    def pullback(cotangent):
        cotangent = _cotangent(cotangent, shape, "smoothing")
        if covariant:
            grad_queries, grad_positions, grad_weights = hmat_vjp(
                cotangent, positions, positions, weights, nn_inds, boxsize, **options
            )
            return {
                "positions": grad_queries + grad_positions,
                "weights": grad_weights,
            }
        grad_queries, grad_positions = hsml_vjp(
            cotangent, positions, positions, nn_inds, boxsize
        )
        return {"positions": grad_queries + grad_positions}

    return smoothing, pullback
