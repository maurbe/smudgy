"""Differentiable :meth:`smudgy.PointCloud.compute_smoothing`."""

from ._common import _check_supported, _cotangent


def compute_smoothing(pc, num_neighbors=None, structure=None):
    """Compute smoothing like :meth:`smudgy.PointCloud.compute_smoothing`, with pullback.

    So far on a single rank, with the ``"quadrants"`` backend, for smoothing
    lengths (``"isotropic"`` and ``"separable"``) at the particles.

    Parameters
    ----------
    pc : PointCloud
        The particles. The smoothing data are also stored there, as by the
        method.
    num_neighbors, structure
        See :meth:`smudgy.PointCloud.compute_smoothing`.

    Returns
    -------
    smoothing_lengths : np.ndarray
        Smoothing length of every particle, shape (N,).
    pullback : callable
        ``pullback(cotangent)`` takes the derivatives of a scalar loss with
        respect to the smoothing lengths and returns ``{"positions":
        gradient}``, float32 of shape (N, D). It can be called repeatedly.
        The particle arrays are not copied: do not modify them in place
        before the last call.

    Notes
    -----
    The other functions of :mod:`smudgy.diff` return ``"positions"`` at fixed
    smoothing. Passing their ``"smoothing_lengths"`` gradient to this pullback
    and adding the result gives the total derivative, for smoothing lengths
    that follow the particles.

    A smoothing length is the distance to the last neighbour. It changes
    continuously when another particle takes that place, but its gradient
    then switches to the new neighbour.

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

    With several operations, add up their ``"smoothing_lengths"`` gradients
    first.

    """
    from ..backend.quadrants.smoothing_adjoint import hsml_vjp

    _check_supported(pc)
    structure = pc._resolve_structure(structure)
    if structure == "covariant":
        raise NotImplementedError(
            "smudgy.diff.compute_smoothing does not support 'covariant' yet"
        )
    pc.compute_smoothing(num_neighbors=num_neighbors, structure=structure)
    h = pc.smoothing.smoothing_lengths
    shape, nn_inds, boxsize = h.shape, pc.smoothing.nn_inds, pc.boxsize
    positions = pc.decomposition.local_positions

    def pullback(cotangent):
        cotangent = _cotangent(cotangent, shape, "smoothing lengths")
        grad_queries, grad_positions = hsml_vjp(
            cotangent, positions, positions, nn_inds, boxsize
        )
        return {"positions": grad_queries + grad_positions}

    return h, pullback
