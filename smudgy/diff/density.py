"""Differentiable :meth:`smudgy.PointCloud.compute_density`."""

from ._common import _SMOOTHING, _check_supported, _cotangent, _resolve_wrt


def compute_density(pc, kernel_name=None, structure=None, *, wrt=None):
    """Compute densities like :meth:`smudgy.PointCloud.compute_density`, with pullback.

    So far on a single rank, with the ``"quadrants"`` backend.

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
        ``"smoothing_tensors"`` (covariant). Default: all that apply.
        ``"tophat"`` only allows ``"weights"``.

    Returns
    -------
    density : np.ndarray
        Density of every particle, shape (N,).
    pullback : callable
        ``pullback(cotangent)`` takes the derivatives of a scalar loss with
        respect to `density` and returns a dict with one float32 gradient per
        entry of `wrt`, each shaped like its input. It can be called
        repeatedly. The particle arrays are not copied: do not modify them in
        place before the last call.

    Notes
    -----
    Positions and smoothing count as independent inputs, i.e. ``"positions"``
    is the gradient at fixed smoothing. After ``compute_smoothing`` the
    smoothing follows the positions, and that part of the total derivative is
    missing here, although it can be as large as this one: add it with
    :func:`smudgy.diff.compute_smoothing`.

    ``"smoothing_tensors"`` is the symmetric gradient with respect to H, as in
    :func:`smudgy.diff.deposit`. The neighbour indices are constants.

    Examples
    --------
    ::

        pc.compute_smoothing(num_neighbors=32, structure="isotropic")
        rho, pullback = smudgy.diff.compute_density(pc, "wendland_c4", "isotropic")
        gradient = pullback(2 * (rho - target))["weights"]

    """
    from ..backend.quadrants.interpolation_adjoint import density_vjp

    _check_supported(pc)
    inputs = pc._density_inputs(kernel_name, structure)
    kernel_name, structure = inputs["kernel_name"], inputs["structure"]
    wrt = _resolve_wrt(wrt, kernel_name, None, structure)
    pc.compute_density(kernel_name, structure)
    density = getattr(pc.smoothing, f"density_{structure}")
    smoothing_only = not {"positions", "weights"} & {*wrt}
    shape = density.shape

    def pullback(cotangent):
        grad_queries, grad_positions, grad_weights, grad_smoothing = density_vjp(
            _cotangent(cotangent, shape, "density"),
            smoothing_only=smoothing_only,
            **inputs,
        )
        grads = {
            "positions": grad_queries + grad_positions,  # the queries are the particles
            "weights": grad_weights,
            _SMOOTHING[structure]: grad_smoothing,
        }
        return {name: grads[name] for name in wrt}

    return density, pullback
