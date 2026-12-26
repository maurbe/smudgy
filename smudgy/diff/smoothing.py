"""Differentiable :meth:`smudgy.PointCloud.compute_smoothing`."""

from ._chain import smoothing_chain
from ._common import _SMOOTHING, _check_supported, _cotangent, _on_all_ranks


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

    Needs the ``"quadrants"`` backend; only at the particles (no
    ``query_positions``).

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
        shape (N, D, D). A copy of the stored ones.
    pullback : callable
        ``pullback(cotangent)`` takes the derivatives of a scalar loss with
        respect to `smoothing` and returns a dict of float32 gradients:
        ``"positions"``, shape (N, D), and for ``"covariant"`` also
        ``"weights"``, shape (N,). It can be called repeatedly. The particle
        arrays are not copied: do not modify them in place before the last
        call.

    Notes
    -----
    The other functions of :mod:`smudgy.diff` include this step by default:
    their ``"positions"`` and ``"weights"`` are total derivatives. This one is
    for losses that depend on the smoothing itself, or to chain by hand after
    ``freeze_smoothing=True`` (do not combine both, that counts it twice).

    The neighbour indices are constants. A smoothing length changes
    continuously when another particle becomes the last neighbour, but its
    gradient then switches to that particle. A smoothing tensor jumps (by up to
    10 % for 32 neighbours), which the gradient does not see.

    Examples
    --------
    Move particles towards equal smoothing lengths::

        h, pullback = smudgy.diff.compute_smoothing(pc, 32, "isotropic")
        gradient = pullback(2 * (h - h.mean()) / h.size)["positions"]

    """
    from ..backend.quadrants.device import current_copies

    _check_supported(pc)
    structure = pc._resolve_structure(structure)
    copies = current_copies()
    with copies:
        pc.compute_smoothing(
            num_neighbors=num_neighbors,
            structure=structure,
            ratio_max=ratio_max,
            min_axis=min_axis,
            volume_preserving=volume_preserving,
        )
    # a copy: the caller may modify it, but the point cloud still needs its own
    smoothing = getattr(pc.smoothing, _SMOOTHING[structure]).copy()
    chain = smoothing_chain(pc, structure)
    shape = smoothing.shape

    def pullback(cotangent):
        cotangent = _on_all_ranks(pc, _cotangent, cotangent, shape, "smoothing")
        with copies:
            return chain.pullback(cotangent)

    return smoothing, pullback
