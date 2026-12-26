"""Differentiable :meth:`smudgy.PointCloud.compute_density`."""

from ..ghosts import add_from_ghosts
from ._chain import smoothing_chain
from ._common import (
    _SMOOTHING,
    _check_supported,
    _cotangent,
    _on_all_ranks,
    _resolve_wrt,
)


def compute_density(
    pc, kernel_name=None, structure=None, *, wrt=None, freeze_smoothing=False
):
    """Compute densities like :meth:`smudgy.PointCloud.compute_density`, with pullback.

    Needs the ``"quadrants"`` backend.

    Parameters
    ----------
    pc : PointCloud
        The particles, after ``compute_smoothing``. The densities are also
        stored there, as by the method.
    kernel_name, structure
        See :meth:`smudgy.PointCloud.compute_density`.
    wrt : str or sequence of str, optional
        Inputs to differentiate with respect to: any of ``"positions"``,
        ``"weights"``, and ``"smoothing_lengths"`` (isotropic) or
        ``"smoothing_tensors"`` (covariant); the last two only if they are
        independent inputs, i.e. frozen or assigned by ``set_smoothing``.
        Default: all that apply. ``"tophat"`` only allows ``"weights"``.
    freeze_smoothing : bool, default False
        Gradients at fixed smoothing. By default, ``"positions"`` (and
        ``"weights"``, for covariant smoothing) include the effect on smoothing
        from ``compute_smoothing``.

    Returns
    -------
    density : np.ndarray
        Density of every particle, shape (N,), a copy of the stored one.
    pullback : callable
        ``pullback(cotangent)`` takes the derivatives of a scalar loss with
        respect to `density` and returns a dict with one float32 gradient per
        entry of `wrt`, each shaped like its input. It can be called
        repeatedly. The particle arrays are not copied: do not modify them in
        place before the last call.

    Notes
    -----
    The gradients are total derivatives, including the smoothing if it was
    computed from the particles; ``freeze_smoothing=True`` leaves that part
    out. See :func:`smudgy.diff.compute_smoothing` for its limits.

    ``"smoothing_tensors"`` is the symmetric gradient with respect to H, as in
    :func:`smudgy.diff.deposit`. The neighbour indices are constants.

    Examples
    --------
    ::

        pc.compute_smoothing(num_neighbors=32, structure="isotropic")
        rho, pullback = smudgy.diff.compute_density(pc, "wendland_c4", "isotropic")
        gradient = pullback(2 * (rho - target))["positions"]

    """
    from ..backend.quadrants.device import current_copies
    from ..backend.quadrants.interpolation_adjoint import density_vjp

    _check_supported(pc)
    inputs = pc._density_inputs(kernel_name, structure)
    kernel_name, structure = inputs["kernel_name"], inputs["structure"]
    chain = None if freeze_smoothing else smoothing_chain(pc, structure)
    wrt = _resolve_wrt(wrt, kernel_name, None, structure, chain=chain)
    copies = current_copies()
    with copies:
        pc.compute_density(kernel_name, structure)
    # a copy: the caller may modify it, but the point cloud still needs its own
    density = getattr(pc.smoothing, f"density_{structure}").copy()
    smoothing_only = not {"positions", "weights"} & {*wrt}
    shape, ghosts = density.shape, pc.smoothing.ghosts

    def pullback(cotangent):
        cotangent = _on_all_ranks(pc, _cotangent, cotangent, shape, "density")
        with copies:
            return gradients(cotangent)

    def gradients(cotangent):
        grad_queries, grad_positions, grad_weights, grad_smoothing = density_vjp(
            cotangent, smoothing_only=smoothing_only, **inputs
        )
        grad_positions = add_from_ghosts(pc.comm, ghosts, grad_positions)
        grad_weights = add_from_ghosts(pc.comm, ghosts, grad_weights)
        grads = {
            "positions": grad_queries + grad_positions,  # the queries are the particles
            "weights": grad_weights,
            _SMOOTHING[structure]: grad_smoothing,
        }
        grads = {name: grads[name] for name in wrt}
        if chain is not None and chain.needed(wrt):
            chain.add(grads, grad_smoothing)
        return grads

    return density, pullback
