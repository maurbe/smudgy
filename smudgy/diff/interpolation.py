"""Differentiable :meth:`smudgy.PointCloud.interpolate`."""

import numpy as np

from .. import execution
from ._common import (
    _SMOOTHING,
    _check_supported,
    _cotangent,
    _resolve_wrt,
    _split_fields,
)

_DENSITY_EPS = 1e-8  # as in PointCloud._combined_volumes_and_h


def interpolate(
    pc, fields, query_positions=None, mode="field", structure=None, *, wrt=None
):
    """Interpolate like :meth:`smudgy.PointCloud.interpolate`, with pullback.

    So far on a single rank, with the ``"quadrants"`` backend and
    ``mode="field"``.

    Parameters
    ----------
    pc : PointCloud
        The particles, after ``compute_smoothing`` and ``compute_density``.
    fields, query_positions, mode, structure
        See :meth:`smudgy.PointCloud.interpolate`.
    wrt : str or sequence of str, optional
        Inputs to differentiate with respect to: any of ``"positions"`` (of
        the particles), ``"weights"``, ``"fields"``, ``"density"``,
        ``"query_positions"`` (if given), and ``"smoothing_lengths"``
        (isotropic) or ``"smoothing_tensors"`` (covariant). Default: all that
        apply. ``"tophat"`` only allows weights, fields and density.

    Returns
    -------
    value : np.ndarray
        Interpolated fields, shape (M, C).
    pullback : callable
        ``pullback(cotangent)`` takes the derivatives of a scalar loss with
        respect to `value` and returns a dict with one float32 gradient per
        entry of `wrt`, each shaped like its input; ``"fields"`` is a list if
        `fields` is one. It can be called repeatedly. The particle arrays are
        not copied: do not modify them in place before the last call.

    Notes
    -----
    All inputs count as independent: ``"positions"`` and ``"weights"`` are
    the gradients at fixed density and smoothing. To include the density,
    pass its gradient on to :func:`smudgy.diff.compute_density` (see below);
    likewise for the smoothing and :func:`smudgy.diff.compute_smoothing`.
    Without `query_positions` the particles are the query points, and
    ``"positions"`` includes that part.

    ``"smoothing_tensors"`` is the symmetric gradient with respect to H, as in
    :func:`smudgy.diff.deposit`. The neighbour indices are constants: the
    value jumps slightly where a query point's outermost neighbour changes,
    which the gradient does not see.

    Examples
    --------
    Gradient with respect to the weights, including their effect on the
    density::

        rho, density_pullback = smudgy.diff.compute_density(pc)
        value, pullback = smudgy.diff.interpolate(pc, temperature, queries)
        grads = pullback(2 * (value - target))
        gradient = grads["weights"] + density_pullback(grads["density"])["weights"]

    """
    from ..backend.quadrants.interpolation_adjoint import field_vjp

    _check_supported(pc)
    if mode != "field":
        raise NotImplementedError("smudgy.diff.interpolate only supports mode='field'")
    at_particles = query_positions is None
    if at_particles and wrt is not None and "query_positions" in np.atleast_1d(wrt):
        raise ValueError("'query_positions' in 'wrt', but query_positions=None")
    structure = pc._resolve_structure(structure)
    inputs = pc._interpolation_inputs(fields, query_positions, mode, structure)
    extra = ("density",) if at_particles else ("density", "query_positions")
    wrt = _resolve_wrt(wrt, inputs["kernel_name"], True, structure, extra)

    value = execution._dispatch("interpolate", backend=pc.backend, **inputs)
    shape = value.shape
    volumes = inputs["weights"]
    density = getattr(pc.smoothing, f"density_{structure}")
    _, sizes = pc._resolve_fields(fields)
    options = dict(
        with_positions="positions" in wrt,
        with_smoothing=_SMOOTHING[structure] in wrt,
        with_linear=bool({"weights", "fields", "density"} & {*wrt}),
    )

    def pullback(cotangent):
        grad_queries, grad_positions, grad_volumes, grad_fields, grad_smoothing = (
            field_vjp(_cotangent(cotangent, shape, "value"), **inputs, **options)
        )
        # volumes = weights / (density + eps)
        grad_weights = grad_volumes / (density + _DENSITY_EPS)
        grads = {
            "positions": grad_positions + grad_queries
            if at_particles
            else grad_positions,
            "query_positions": grad_queries,
            "weights": grad_weights,
            "density": -grad_weights * volumes,
            "fields": grad_fields,
            _SMOOTHING[structure]: grad_smoothing,
        }
        grads = {name: grads[name].astype(np.float32, copy=False) for name in wrt}
        if "fields" in wrt:
            grads["fields"] = _split_fields(grads["fields"], fields, sizes)
        return grads

    return value, pullback
