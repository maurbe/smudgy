"""Adjoints (vector-Jacobian products) of particle-to-grid deposition.

Hand-written: the deposition kernels cannot be differentiated with
Quadrants' reverse mode. Given the cotangents of the output grids (the
derivatives of a scalar loss with respect to every cell value), an adjoint
kernel returns the derivatives with respect to the particle quantities. It
gathers from the grid instead of scattering onto it, so every particle only
writes its own result and no atomics are needed.
"""

import numpy as np
import quadrants as qd

from .._common import as_f32, check_fixed_grid_kernel
from . import check_index_limits
from .deposition import _FIXED_STENCILS, _brick_index, _grid_spec, _load_grid_spec


# -----------------------------------------------------------------------------
# Derivatives dw/dg of the 1D stencils in deposition.py. `t` is the offset
# (gx - ix there) from the stencil's base cell; g is in cell units.
# -----------------------------------------------------------------------------
@qd.func
def _ngp_derivative(t: qd.f32):
    return qd.Vector([0.0])


@qd.func
def _cic_derivative(t: qd.f32):
    return qd.Vector([-1.0, 1.0])


@qd.func
def _tsc_derivative(t: qd.f32):
    return qd.Vector([t - 0.5, -2.0 * t, t + 0.5])


@qd.func
def _bspline4_derivative(t: qd.f32):
    return qd.Vector(
        [
            -0.5 * (1.0 - t) ** 2,
            1.5 * t**2 - 2.0 * t,
            0.5 + t - 1.5 * t**2,
            0.5 * t**2,
        ]
    )


@qd.func
def _bspline5_derivative(t: qd.f32):
    a = 1.0 + t
    b = 1.0 - t
    return qd.Vector(
        [
            -((1.0 - 2.0 * t) ** 3) / 48.0,
            (20.0 - 240.0 * a + 240.0 * a**2 - 64.0 * a**3) / 96.0,
            t**3 - 1.25 * t,
            -(20.0 - 240.0 * b + 240.0 * b**2 - 64.0 * b**3) / 96.0,
            (1.0 + 2.0 * t) ** 3 / 48.0,
        ]
    )


@qd.func
def _bspline6_derivative(t: qd.f32):
    b = 1.0 - t
    return qd.Vector(
        [
            -(b**4) / 24.0,
            -((2.0 - t) ** 4 - 6.0 * b**4) / 24.0,
            -((3.0 - t) ** 4 - 6.0 * (2.0 - t) ** 4 + 15.0 * b**4) / 24.0,
            ((2.0 + t) ** 4 - 6.0 * (1.0 + t) ** 4 + 15.0 * t**4) / 24.0,
            ((1.0 + t) ** 4 - 6.0 * t**4) / 24.0,
            t**4 / 24.0,
        ]
    )


_STENCIL_DERIVATIVES = {
    "ngp": _ngp_derivative,
    "cic": _cic_derivative,
    "tsc": _tsc_derivative,
    "bspline4": _bspline4_derivative,
    "bspline5": _bspline5_derivative,
    "bspline6": _bspline6_derivative,
}


def _make_fixed_grid_adjoint(dim, stencil_fn, derivative_fn, K, SHIFT):
    """Build the adjoint of the fixed-grid kernel for one (stencil, dim).

    Same loop structure as :func:`.deposition._make_fixed_grid_kernel`. With
    I_c the particle's share in cell c and the combined cotangent
    ``g_c = cot_weights_c + sum_f field_f cot_fields_cf``:

    - weights: ``sum_c g_c I_c``
    - field f: ``weight * sum_c cot_fields_cf I_c``
    - positions: ``weight * sum_c g_c dI_c/dx``
    """
    last = dim - 1
    n_outer = K**last

    @qd.kernel
    def kernel(
        periodic: qd.template(),
        particle_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
        particle_fields: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, F)
        particle_weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,)
        boxsizes: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (D,)
        grid_spec: qd.types.ndarray(dtype=qd.i32, ndim=2),  # (2, D)
        cot_fields: qd.types.ndarray(dtype=qd.f32, ndim=dim + 1),  # (*grid, F)
        cot_weights: qd.types.ndarray(dtype=qd.f32, ndim=dim),  # grid
        grad_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D), output
        grad_fields: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, F), zeroed output
        grad_weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,), output
    ):
        N, off = _load_grid_spec(grid_spec, dim)
        inv_dx = qd.Vector.zero(qd.f32, dim)
        for d in qd.static(range(dim)):
            inv_dx[d] = N[d] / boxsizes[d]

        for p in range(particle_positions.shape[0]):
            idx = qd.Matrix.zero(qd.i32, dim, K)
            wgt = qd.Matrix.zero(qd.f32, dim, K)
            dwgt = qd.Matrix.zero(qd.f32, dim, K)
            ok = qd.Matrix.zero(qd.i32, dim, K)
            for d in qd.static(range(dim)):
                g = particle_positions[p, d] * inv_dx[d]
                base, w1d = stencil_fn(g)
                dw1d = derivative_fn((g - 0.5) - base)
                for o in qd.static(range(K)):
                    i, valid = _brick_index(base + o - SHIFT, N[d], off[d], periodic)
                    ok[d, o] = valid
                    idx[d, o] = i
                    wgt[d, o] = w1d[o]
                    dwgt[d, o] = dw1d[o]

            w_particle = particle_weights[p]
            grad_x = qd.Vector.zero(qd.f32, dim)
            grad_w = 0.0

            for s in range(n_outer):  # outer axes, last axis varies fastest
                cell = qd.Vector.zero(qd.i32, dim)
                inside = 1
                w_outer = 1.0
                dw_outer = qd.Vector.one(qd.f32, dim)  # [d]: w_outer, axis d derived
                for d in qd.static(range(last)):
                    o = (s // (K ** (last - 1 - d))) % K
                    inside = inside & ok[d, o]
                    cell[d] = idx[d, o]
                    w_outer *= wgt[d, o]
                    for e in qd.static(range(last)):
                        if qd.static(e == d):
                            dw_outer[e] *= dwgt[d, o]
                        else:
                            dw_outer[e] *= wgt[d, o]
                if inside:
                    row = 0.0  # sum over the last axis of g_c w
                    drow = 0.0  # and of g_c dw
                    for oz in qd.static(range(K)):
                        if ok[last, oz]:
                            c = cell
                            c[last] = idx[last, oz]
                            cot = cot_weights[c]
                            w = w_particle * w_outer * wgt[last, oz]
                            for f in range(particle_fields.shape[1]):
                                cot_f = cot_fields[c, f]
                                cot += particle_fields[p, f] * cot_f
                                # plain store: only this iteration writes row p
                                grad_fields[p, f] = grad_fields[p, f] + w * cot_f
                            row += cot * wgt[last, oz]
                            drow += cot * dwgt[last, oz]
                    grad_w += w_outer * row
                    for d in qd.static(range(last)):
                        grad_x[d] += dw_outer[d] * row
                    grad_x[last] += w_outer * drow

            grad_weights[p] = grad_w
            for d in qd.static(range(dim)):
                grad_positions[p, d] = w_particle * inv_dx[d] * grad_x[d]

    return kernel


_FIXED_GRID_ADJOINTS = {
    (name, dim): _make_fixed_grid_adjoint(dim, fn, _STENCIL_DERIVATIVES[name], K, SHIFT)
    for name, (fn, K, SHIFT) in _FIXED_STENCILS.items()
    for dim in (1, 2, 3)
}


def deposit_fixed_vjp(
    particle_positions,
    particle_fields,
    particle_weights,
    boxsizes,
    cot_fields,
    cot_weights,
    *,
    kernel_name,
    periodic,
):
    """Adjoint of :func:`.deposition.deposit` with ``adaptive=False``.

    Parameters
    ----------
    particle_positions, particle_fields, particle_weights, boxsizes
        The inputs of the forward call: (N, D), (N, F), (N,) and (D,).
    cot_fields, cot_weights : np.ndarray
        Cotangents of the two output grids, (F, *gridnums) and (*gridnums,).
    kernel_name : str
        Fixed-grid stencil of the forward call.
    periodic : bool
        As in the forward call.

    Returns
    -------
    grad_positions, grad_fields, grad_weights : np.ndarray
        float32 arrays of shape (N, D), (N, F) and (N,). The position
        gradient is that of the piecewise polynomial stencil: zero for
        ``"ngp"`` and one-sided at the kinks of ``"cic"``.

    """
    positions = as_f32(particle_positions)
    fields = as_f32(particle_fields)
    weights = as_f32(particle_weights)
    cot_weights = as_f32(cot_weights)
    cot_fields = as_f32(np.moveaxis(np.asarray(cot_fields), 0, -1))
    check_fixed_grid_kernel(kernel_name, None)
    check_index_limits(particle_fields=fields, cot_fields=cot_fields)

    n, dim = positions.shape
    spec, _, _ = _grid_spec(cot_weights.shape, periodic)
    grad_positions = np.zeros((n, dim), dtype=np.float32)
    grad_fields = np.zeros(fields.shape, dtype=np.float32)
    grad_weights = np.zeros(n, dtype=np.float32)
    if n:
        _FIXED_GRID_ADJOINTS[(kernel_name, dim)](
            bool(periodic),
            positions,
            fields,
            weights,
            as_f32(boxsizes),
            spec,
            cot_fields,
            cot_weights,
            grad_positions,
            grad_fields,
            grad_weights,
        )
    return grad_positions, grad_fields, grad_weights
