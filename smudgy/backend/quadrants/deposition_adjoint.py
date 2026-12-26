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

from .._common import as_f32, check_fixed_grid_kernel, plane_basis
from . import check_index_limits
from .deposition import (
    _FIXED_STENCILS,
    _box_count,
    _brick_index,
    _grid_spec,
    _last_axis_norm2,
    _load_grid_spec,
    _next_cell,
    _next_offset,
    _quadrature_lines,
    _round_up_stencil,
    _row_chords,
    _row_extents,
    _row_index,
)
from .device import as_input
from .kernels import (
    _separable_integrate_1d,
    build_kernel_sample_grid,
    create_separable_kernel,
    create_spherical_kernel,
)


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
            as_input(positions),
            as_input(fields),
            as_input(weights),
            as_f32(boxsizes),
            spec,
            cot_fields,
            cot_weights,
            grad_positions,
            grad_fields,
            grad_weights,
        )
    return grad_positions, grad_fields, grad_weights


# =============================================================================
# Separable kernel
# =============================================================================
@qd.kernel
def _separable_adjoint(
    F_1d_fn: qd.template(),
    evaluate_1d_fn: qd.template(),
    sigma_fn: qd.template(),
    kernel_support: qd.f32,
    dim: qd.template(),
    periodic: qd.template(),
    positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
    fields: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, F)
    smoothing_lengths: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
    particle_weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,)
    cell_size_inv: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (D,)
    max_support: qd.f32,
    MAX_STENCIL: qd.template(),
    grid_spec: qd.types.ndarray(dtype=qd.i32, ndim=2),  # (2, D)
    cot_fields: qd.types.ndarray(dtype=qd.f32),  # (*grid, F)
    cot_weights: qd.types.ndarray(dtype=qd.f32),  # grid
    grad_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D), output
    grad_fields: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, F), zeroed output
    grad_weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,), output
    grad_h: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D), output
):
    """Adjoint of :func:`.deposition._separable`.

    The share of a cell is ``sigma prod_d a_d`` with ``a = F(q_r) - F(q_l)``
    on every axis, q_l and q_r the cell's faces in units of h. As F' = W:

    - ``da/dx = -(W(q_r) - W(q_l)) / h``
    - ``da/dh = -(q_r W(q_r) - q_l W(q_l)) / h``

    There is no renormalisation and no sample table.
    """
    sig = sigma_fn(dim)
    N, off = _load_grid_spec(grid_spec, dim)
    inv = qd.Vector.zero(qd.f32, dim)
    for d in qd.static(range(dim)):
        inv[d] = cell_size_inv[d]

    for p in range(positions.shape[0]):
        h = qd.Vector.zero(qd.f32, dim)
        for d in qd.static(range(dim)):
            h[d] = smoothing_lengths[p, d]
        h_max = h[0]
        d_max = 0
        for d in qd.static(range(1, dim)):
            if h[d] > h_max:
                h_max = h[d]
                d_max = d
        cap = 1.0  # all h are scaled by it: support at most half the box
        if qd.static(periodic):
            if h_max > max_support:
                cap = max_support / h_max
                h *= cap

        a = qd.Matrix.zero(qd.f32, dim, MAX_STENCIL)
        da_dx = qd.Matrix.zero(qd.f32, dim, MAX_STENCIL)
        da_dh = qd.Matrix.zero(qd.f32, dim, MAX_STENCIL)
        lo = qd.Vector.zero(qd.i32, dim)
        ext = qd.Vector.zero(qd.i32, dim)
        for d in qd.static(range(dim)):
            x_cell = positions[p, d] * inv[d]
            h_cell = h[d] * inv[d]
            inv_h = 1.0 / h_cell
            support_cell = kernel_support * h_cell
            i_min = qd.cast(qd.floor(x_cell - support_cell), qd.i32)
            i_max = qd.cast(qd.ceil(x_cell + support_cell), qd.i32) - 1
            if qd.static(not periodic):
                i_min = qd.max(i_min, 0)
                i_max = qd.min(i_max, N[d] - 1)
            lo[d] = i_min
            ext[d] = i_max - i_min + 1
            for si in range(ext[d]):
                q_left = (i_min + si - x_cell) * inv_h
                q_right = ((i_min + si + 1) - x_cell) * inv_h
                w_left = evaluate_1d_fn(q_left, dim)
                w_right = evaluate_1d_fn(q_right, dim)
                a[d, si] = _separable_integrate_1d(
                    F_1d_fn, kernel_support, dim, q_left, q_right
                )
                # per unit length, not per cell: inv_h * inv = 1 / h
                da_dx[d, si] = (w_left - w_right) * inv_h * inv[d]
                da_dh[d, si] = (q_left * w_left - q_right * w_right) * inv_h * inv[d]

        grad_w = 0.0
        g_x = qd.Vector.zero(qd.f32, dim)
        g_h = qd.Vector.zero(qd.f32, dim)
        w_particle = particle_weights[p]
        s = qd.Vector.zero(qd.i32, dim)
        for _ in range(_box_count(ext, dim)):
            cell = qd.Vector.zero(qd.i32, dim)
            share = sig
            others = qd.Vector.one(qd.f32, dim)  # [e]: product without axis e
            for d in qd.static(range(dim)):
                c, _ok = _brick_index(lo[d] + s[d], N[d], off[d], periodic)
                cell[d] = c
                share *= a[d, s[d]]
                for e in qd.static(range(dim)):
                    if qd.static(e != d):
                        others[e] *= a[d, s[d]]
            g = _combined_cotangent(cot_fields, cot_weights, fields, p, cell)
            grad_w += g * share
            for d in qd.static(range(dim)):
                g_x[d] += g * others[d] * da_dx[d, s[d]]
                g_h[d] += g * others[d] * da_dh[d, s[d]]
            for f in range(fields.shape[1]):
                # plain store: only this iteration writes row p
                grad_fields[p, f] = (
                    grad_fields[p, f] + w_particle * share * cot_fields[cell, f]
                )
            s = _next_offset(s, ext, dim)

        grad_weights[p] = grad_w
        along = 0.0
        if cap < 1.0:  # h_capped = h max_support / h_max: only ratios matter
            for d in qd.static(range(dim)):
                along += g_h[d] * h[d] / h_max
        for d in qd.static(range(dim)):
            grad_positions[p, d] = w_particle * sig * g_x[d]
            g_d = cap * g_h[d]
            if d == d_max:
                g_d -= along
            grad_h[p, d] = w_particle * sig * g_d


def deposit_separable_vjp(
    particle_positions,
    particle_fields,
    particle_weights,
    particle_hsml,
    boxsizes,
    cot_fields,
    cot_weights,
    *,
    kernel_name,
    periodic,
):
    """Adjoint of :func:`.deposition.deposit` with ``structure="separable"``.

    Parameters as in :func:`deposit_fixed_vjp`, plus the per-axis smoothing
    lengths (N, D).

    Returns
    -------
    grad_positions, grad_fields, grad_weights, grad_hsml : np.ndarray
        float32 arrays of shape (N, D), (N, F), (N,) and (N, D). Positions and
        smoothing lengths are independent inputs here.

    """
    positions = as_f32(particle_positions)
    fields = as_f32(particle_fields)
    hsml = as_f32(particle_hsml)
    cot_weights = as_f32(cot_weights)
    cot_fields = as_f32(np.moveaxis(np.asarray(cot_fields), 0, -1))
    check_index_limits(particle_fields=fields, cot_fields=cot_fields)

    n, dim = positions.shape
    gridnums = cot_weights.shape
    kspec = create_separable_kernel(kernel_name)
    _, inv, max_support = _radial_geometry(kspec.support, boxsizes, gridnums)
    spec, _, _ = _grid_spec(gridnums, periodic)

    grad_positions = np.zeros((n, dim), dtype=np.float32)
    grad_fields = np.zeros(fields.shape, dtype=np.float32)
    grad_weights = np.zeros(n, dtype=np.float32)
    grad_hsml = np.zeros((n, dim), dtype=np.float32)
    if n:
        # widest per-axis stencil, as in the forward pass
        max_stencil = _round_up_stencil(
            int(np.ceil(np.max(2 * kspec.support * hsml.max(axis=0) * inv))) + 2
        )
        _separable_adjoint(
            kspec.F_1d,
            kspec.evaluate_1d,
            kspec.sigma,
            kspec.support,
            dim,
            bool(periodic),
            as_input(positions),
            as_input(fields),
            as_input(hsml),
            as_input(particle_weights),
            np.array(inv, dtype=np.float32),
            max_support,
            max_stencil,
            spec,
            cot_fields,
            cot_weights,
            grad_positions,
            grad_fields,
            grad_weights,
            grad_hsml,
        )
    return grad_positions, grad_fields, grad_weights, grad_hsml


# =============================================================================
# Isotropic kernel
# =============================================================================
@qd.func
def _combined_cotangent(
    cot_fields: qd.template(),
    cot_weights: qd.template(),
    fields: qd.template(),
    p,
    cell,
) -> qd.f32:
    """``cot_weights_c + sum_f field_f cot_fields_cf`` of particle `p` in cell `cell`."""
    g = cot_weights[cell]
    for f in range(fields.shape[1]):
        g += fields[p, f] * cot_fields[cell, f]
    return g


@qd.func
def _sample_table_adjoint(
    p,
    E,
    ev,
    w_particle: qd.f32,
    inv,
    N,
    off,
    dim: qd.template(),
    periodic: qd.template(),
    positions: qd.template(),
    fields: qd.template(),
    sample_coords: qd.template(),
    sample_integrals: qd.template(),
    num_samples: qd.i32,
    cot_fields: qd.template(),
    cot_weights: qd.template(),
    grad_fields: qd.template(),
    grad_weights: qd.template(),
):
    """Weight and field gradients of a particle deposited with the sample table.

    `E` holds the principal axes as columns, `ev` the semi-axis lengths. The
    samples fall into cells one by one, so the deposit is piecewise constant
    in the position and the smoothing: those gradients stay zero.
    """
    grad_w = 0.0
    for s in range(num_samples):
        cell = qd.Vector.zero(qd.i32, dim)
        valid = True
        for d in qd.static(range(dim)):
            # same order of operations as the forward pass
            x_sample = positions[p, d]
            for c in qd.static(range(dim)):
                x_sample = x_sample + E[d, c] * (ev[c] * sample_coords[s, c])
            i, ok = _brick_index(
                qd.floor(x_sample * inv[d], int), N[d], off[d], periodic
            )
            cell[d] = i
            valid = valid and ok
        if valid:
            share = sample_integrals[s]
            grad_w += share * _combined_cotangent(
                cot_fields, cot_weights, fields, p, cell
            )
            for f in range(fields.shape[1]):
                # plain store: only this iteration writes row p
                grad_fields[p, f] = (
                    grad_fields[p, f] + w_particle * share * cot_fields[cell, f]
                )
    grad_weights[p] = grad_w


@qd.func
def _quadrature_adjoint(
    evaluate_fn: qd.template(),
    gradient_fn: qd.template(),
    quad_lines: qd.template(),
    dim: qd.template(),
    support: qd.f32,
    periodic: qd.template(),
    lo,
    ext,
    x_cell,
    M,
    cell_size,
    N,
    off,
    p,
    w_particle: qd.f32,
    fields: qd.template(),
    cot_fields: qd.template(),
    cot_weights: qd.template(),
    grad_fields: qd.template(),
    grad_weights: qd.template(),
):
    """Quadrature gradients of particle `p`: fields and weights, sums for the others.

    Row by row, as :func:`.deposition._quadrature_deposit`. With the cell
    integrals I_c, ``T = sum_c I_c``, the combined cotangent g_c and its mean
    ``A = sum_c g_c I_c / T``, and xi = M (x - x_node), q = |xi|, returns

    - valid: whether T > 0; nothing is written otherwise
    - d_xi: ``weight / T * sum_c (g_c - A) sum_nodes W'(q) / q * xi``
    - d_xi2: the same sum with the matrix ``xi xi^T`` instead of xi

    On a line of nodes, xi = xi_min + b t: the sums over t of W'/q, t W'/q and
    t^2 W'/q are accumulated along the row, the vectors only enter once per row.
    """
    axis = qd.static(dim - 1)
    n_lines = qd.static(len(quad_lines))
    b2 = _last_axis_norm2(M, dim)
    k_max = lo[axis] + ext[axis] - 1
    n0, n1 = _row_extents(ext, dim)

    total = 0.0  # sum_c I_c
    total_g = 0.0  # sum_c g_c I_c
    # cotangents are taken relative to that of one cell: A drops out of
    # g_c - A, and a large common offset would cost float32 digits
    g_ref = 0.0
    sum_xi = qd.Vector.zero(qd.f32, dim)
    sum_xi_g = qd.Vector.zero(qd.f32, dim)
    sum_xi2 = qd.Matrix.zero(qd.f32, dim, dim)
    sum_xi2_g = qd.Matrix.zero(qd.f32, dim, dim)

    for i in range(n0):
        for j in range(n1):
            row = _row_index(lo, i, j, dim)
            xi_min, q2_min, shift, first, last = _row_chords(
                quad_lines,
                dim,
                M,
                support,
                x_cell,
                cell_size,
                row,
                lo[axis],
                k_max,
            )
            if first <= last:
                row[axis] = first
                cell = qd.Vector.zero(qd.i32, dim)
                for d in qd.static(range(dim)):
                    c, _ok = _brick_index(row[d], N[d], off[d], periodic)
                    cell[d] = c
                # sums over the row of t^n W'/q (rows n) per line of nodes
                moments = qd.Matrix.zero(qd.f32, 3, n_lines)
                moments_g = qd.Matrix.zero(qd.f32, 3, n_lines)
                for k in range(first, last + 1):
                    share = 0.0
                    slopes = qd.Matrix.zero(qd.f32, 3, n_lines)
                    for m in qd.static(range(n_lines)):
                        for node in qd.static(quad_lines[m][1]):  # (offset, weight)
                            t = (x_cell[axis] - (k + node[0])) * cell_size[axis]
                            t += shift[m]
                            q = qd.sqrt(q2_min[m] + b2 * t * t)
                            shape = evaluate_fn(q, dim)
                            if shape > 0.0:
                                share += node[1] * shape
                                if q > 0.0:
                                    slope = gradient_fn(q, qd.Vector([1.0]), dim)[0]
                                    slope *= node[1] / q
                                    slopes[0, m] += slope
                                    slopes[1, m] += slope * t
                                    slopes[2, m] += slope * t * t
                    if share > 0.0:
                        g = _combined_cotangent(
                            cot_fields, cot_weights, fields, p, cell
                        )
                        if total == 0.0:
                            g_ref = g
                        g -= g_ref
                        total += share
                        total_g += g * share
                        moments += slopes
                        moments_g += g * slopes
                        for f in range(fields.shape[1]):
                            # plain store: only this iteration writes row p
                            grad_fields[p, f] = (
                                grad_fields[p, f] + share * cot_fields[cell, f]
                            )
                    cell[axis] = _next_cell(cell[axis], N[axis], periodic)

                for m in qd.static(range(n_lines)):
                    for a in qd.static(range(dim)):
                        xi_a, b_a = xi_min[a, m], M[a, axis]
                        sum_xi[a] += xi_a * moments[0, m] + b_a * moments[1, m]
                        sum_xi_g[a] += xi_a * moments_g[0, m] + b_a * moments_g[1, m]
                        for c in qd.static(range(dim)):
                            xi_c, b_c = xi_min[c, m], M[c, axis]
                            cross = xi_a * b_c + b_a * xi_c
                            sum_xi2[a, c] += (
                                xi_a * xi_c * moments[0, m]
                                + cross * moments[1, m]
                                + b_a * b_c * moments[2, m]
                            )
                            sum_xi2_g[a, c] += (
                                xi_a * xi_c * moments_g[0, m]
                                + cross * moments_g[1, m]
                                + b_a * b_c * moments_g[2, m]
                            )

    valid = total > 0.0
    d_xi = qd.Vector.zero(qd.f32, dim)
    d_xi2 = qd.Matrix.zero(qd.f32, dim, dim)
    if valid:
        mean_g = total_g / total
        scale = w_particle / total
        grad_weights[p] = g_ref + mean_g
        for f in range(fields.shape[1]):
            grad_fields[p, f] = scale * grad_fields[p, f]
        d_xi = scale * (sum_xi_g - mean_g * sum_xi)
        d_xi2 = scale * (sum_xi2_g - mean_g * sum_xi2)
    return valid, d_xi, d_xi2


@qd.kernel
def _isotropic_adjoint(
    evaluate_fn: qd.template(),
    gradient_fn: qd.template(),
    kernel_support: qd.f32,
    dim: qd.template(),
    quad_lines: qd.template(),
    periodic: qd.template(),
    eta_crit: qd.f32,
    positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
    fields: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, F)
    smoothing_lengths: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,)
    particle_weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,)
    sample_coords: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (S, D)
    sample_integrals: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (S,)
    num_samples: qd.i32,
    cell_size: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (D,)
    cell_size_inv: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (D,)
    max_support: qd.f32,
    grid_spec: qd.types.ndarray(dtype=qd.i32, ndim=2),  # (2, D)
    cot_fields: qd.types.ndarray(dtype=qd.f32),  # (*grid, F)
    cot_weights: qd.types.ndarray(dtype=qd.f32),  # grid
    grad_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D), zeroed output
    grad_fields: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, F), zeroed output
    grad_weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,), zeroed output
    grad_h: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,), zeroed output
):
    """Adjoint of :func:`.deposition._isotropic`, with the same two branches.

    Quadrature (:func:`_quadrature_adjoint`): the particle's share of cell c is
    ``I_c / T`` with ``T = sum_c I_c``. With the combined cotangent g_c and its
    mean ``A = sum_c g_c I_c / T``, the gradients are

    - weights: ``A``
    - field f: ``weight / T * sum_c cot_fields_cf I_c``
    - positions, h: ``weight / T * sum_c (g_c - A) dI_c``

    The normalisation sigma / h^dim cancels in I_c / T and is left out.
    Sample table (eta < eta_crit): see :func:`_sample_table_adjoint`.
    """
    N, off = _load_grid_spec(grid_spec, dim)
    cs = qd.Vector.zero(qd.f32, dim)
    inv = qd.Vector.zero(qd.f32, dim)
    for d in qd.static(range(dim)):
        cs[d] = cell_size[d]
        inv[d] = cell_size_inv[d]

    for p in range(positions.shape[0]):
        h = smoothing_lengths[p]
        clamped = False
        if qd.static(periodic):
            if h > max_support:
                h = max_support
                clamped = True

        x_cell = qd.Vector.zero(qd.f32, dim)
        support_cell = qd.Vector.zero(qd.f32, dim)
        eta = 0.0
        for d in qd.static(range(dim)):
            x_cell[d] = positions[p, d] * inv[d]
            support_cell[d] = kernel_support * h * inv[d]
            if qd.static(d == 0):
                eta = support_cell[d]
            else:
                eta = qd.min(eta, support_cell[d])
        eta = 2.0 * eta
        w_particle = particle_weights[p]

        if eta < eta_crit:
            axes = qd.Matrix.identity(qd.f32, dim)
            radii = qd.Vector.zero(qd.f32, dim)
            for d in qd.static(range(dim)):
                radii[d] = h
            _sample_table_adjoint(
                p,
                axes,
                radii,
                w_particle,
                inv,
                N,
                off,
                dim,
                periodic,
                positions,
                fields,
                sample_coords,
                sample_integrals,
                num_samples,
                cot_fields,
                cot_weights,
                grad_fields,
                grad_weights,
            )

        else:
            lo = qd.Vector.zero(qd.i32, dim)
            ext = qd.Vector.zero(qd.i32, dim)
            for d in qd.static(range(dim)):
                i_min = qd.floor(x_cell[d] - support_cell[d], int)
                i_max = qd.ceil(x_cell[d] + support_cell[d], int) - 1
                if qd.static(not periodic):
                    i_min = qd.max(i_min, 0)
                    i_max = qd.min(i_max, N[d] - 1)
                lo[d] = i_min
                ext[d] = i_max - i_min + 1

            M = qd.Matrix.zero(qd.f32, dim, dim)
            for d in qd.static(range(dim)):
                M[d, d] = 1.0 / h
            valid, d_xi, d_xi2 = _quadrature_adjoint(
                evaluate_fn,
                gradient_fn,
                quad_lines,
                dim,
                kernel_support,
                periodic,
                lo,
                ext,
                x_cell,
                M,
                cs,
                N,
                off,
                p,
                w_particle,
                fields,
                cot_fields,
                cot_weights,
                grad_fields,
                grad_weights,
            )
            if valid:
                for d in qd.static(range(dim)):
                    grad_positions[p, d] = d_xi[d] / h  # dq/dx = xi / (q h)
                if not clamped:
                    grad_h[p] = -d_xi2.trace() / h  # dq/dh = -q / h


# =============================================================================
# Covariant kernel
# =============================================================================
@qd.kernel
def _covariant_adjoint(
    evaluate_fn: qd.template(),
    gradient_fn: qd.template(),
    kernel_support: qd.f32,
    dim: qd.template(),
    quad_lines: qd.template(),
    periodic: qd.template(),
    eta_crit: qd.f32,
    positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
    fields: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, F)
    hmat_eigvecs: qd.types.ndarray(dtype=qd.f32, ndim=3),  # (N, D, D), columns
    hmat_eigvals: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
    particle_weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,)
    sample_coords: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (S, D)
    sample_integrals: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (S,)
    num_samples: qd.i32,
    cell_size: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (D,)
    cell_size_inv: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (D,)
    max_support: qd.f32,
    grid_spec: qd.types.ndarray(dtype=qd.i32, ndim=2),  # (2, D)
    cot_fields: qd.types.ndarray(dtype=qd.f32),  # (*grid, F)
    cot_weights: qd.types.ndarray(dtype=qd.f32),  # grid
    grad_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D), zeroed output
    grad_fields: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, F), zeroed output
    grad_weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,), zeroed output
    grad_hmat: qd.types.ndarray(dtype=qd.f32, ndim=3),  # (N, D, D), zeroed output
):
    """Adjoint of :func:`.deposition._covariant`, with the same branches.

    As :func:`_isotropic_adjoint`, with ``q = |xi|`` and ``xi = diag(ev)^-1
    E^T r`` in the principal frame of H = E diag(ev) E^T:

    - ``dq/dx = E (xi / ev) / q``
    - ``dq/dH = -E S E^T / q``, ``S_ab = xi_a xi_b (1 / ev_a + 1 / ev_b) / 2``

    H enters as a matrix, not through its eigenvectors, so equal semi-axes
    are no special case.
    """
    N, off = _load_grid_spec(grid_spec, dim)
    cs = qd.Vector.zero(qd.f32, dim)
    inv = qd.Vector.zero(qd.f32, dim)
    for d in qd.static(range(dim)):
        cs[d] = cell_size[d]
        inv[d] = cell_size_inv[d]

    for p in range(positions.shape[0]):
        E = qd.Matrix.zero(qd.f32, dim, dim)  # column c: principal axis c
        ev = qd.Vector.zero(qd.f32, dim)
        for r in qd.static(range(dim)):
            ev[r] = hmat_eigvals[p, r]
            for c in qd.static(range(dim)):
                E[r, c] = hmat_eigvecs[p, r, c]

        ev_max = ev[0]
        c_max = 0
        for c in qd.static(range(1, dim)):
            if ev[c] > ev_max:
                ev_max = ev[c]
                c_max = c
        cap = 1.0  # H is scaled by it: support at most half the box
        if qd.static(periodic):
            if ev_max > max_support:
                cap = max_support / ev_max
                ev *= cap

        degenerate = False
        x_cell = qd.Vector.zero(qd.f32, dim)
        lo = qd.Vector.zero(qd.i32, dim)
        ext = qd.Vector.zero(qd.i32, dim)
        eta = 0.0
        for d in qd.static(range(dim)):
            degenerate = degenerate or ev[d] <= 0.0
            s2 = 0.0
            for c in qd.static(range(dim)):
                s2 += (E[d, c] * (ev[c] * inv[d])) ** 2
            support_cell = kernel_support * qd.sqrt(s2)
            if qd.static(d == 0):
                eta = support_cell
            else:
                eta = qd.min(eta, support_cell)
            x_cell[d] = positions[p, d] * inv[d]
            i_min = qd.floor(x_cell[d] - support_cell, int)
            i_max = qd.ceil(x_cell[d] + support_cell, int) - 1
            if qd.static(not periodic):
                i_min = qd.max(i_min, 0)
                i_max = qd.min(i_max, N[d] - 1)
            lo[d] = i_min
            ext[d] = i_max - i_min + 1
        eta = 2.0 * eta
        w_particle = particle_weights[p]
        use_samples = eta < eta_crit or degenerate

        if not use_samples:
            M = qd.Matrix.zero(qd.f32, dim, dim)  # diag(ev)^-1 E^T
            for c in qd.static(range(dim)):
                for d in qd.static(range(dim)):
                    M[c, d] = E[d, c] / ev[c]
            valid, d_xi, d_xi2 = _quadrature_adjoint(
                evaluate_fn,
                gradient_fn,
                quad_lines,
                dim,
                kernel_support,
                periodic,
                lo,
                ext,
                x_cell,
                M,
                cs,
                N,
                off,
                p,
                w_particle,
                fields,
                cot_fields,
                cot_weights,
                grad_fields,
                grad_weights,
            )
            if valid:
                g_x = M.transpose() @ d_xi
                G = qd.Matrix.zero(qd.f32, dim, dim)  # in the principal frame
                for a in qd.static(range(dim)):
                    for b in qd.static(range(dim)):
                        G[a, b] = -d_xi2[a, b] / ev[a]
                # H_capped = H max_support / ev_max: the largest semi-axis only
                # changes the shape, not the size
                along = 0.0
                if cap < 1.0:
                    for c in qd.static(range(dim)):
                        along += G[c, c] * ev[c] / ev_max
                # Every step gets a new matrix. Updating G in place gave wrong
                # results with the optimiser of Quadrants 1.5, which drops some
                # updates (G *= cap in 1D, G = E @ G @ E.transpose()).
                G_cap = qd.Matrix.zero(qd.f32, dim, dim)
                for a in qd.static(range(dim)):
                    for b in qd.static(range(dim)):
                        on_largest = 0.0
                        if qd.static(a == b):
                            on_largest = qd.select(a == c_max, along, 0.0)
                        G_cap[a, b] = cap * G[a, b] - on_largest
                G_grid = E @ G_cap @ E.transpose()
                G_sym = 0.5 * (G_grid + G_grid.transpose())
                for d in qd.static(range(dim)):
                    grad_positions[p, d] = g_x[d]
                    for c in qd.static(range(dim)):
                        grad_hmat[p, d, c] = G_sym[d, c]
            else:  # thinner than the quadrature points' spacing
                use_samples = True

        if use_samples:
            _sample_table_adjoint(
                p,
                E,
                ev,
                w_particle,
                inv,
                N,
                off,
                dim,
                periodic,
                positions,
                fields,
                sample_coords,
                sample_integrals,
                num_samples,
                cot_fields,
                cot_weights,
                grad_fields,
                grad_weights,
            )


# =============================================================================
# Python wrapper of the isotropic and covariant adjoints
# =============================================================================
def _radial_geometry(support, boxsizes, gridnums):
    """Cell sizes, their inverses and the periodic cap on h, as in the forward pass."""
    cell_sizes = [float(b) / int(n) for b, n in zip(boxsizes, gridnums)]
    max_support = min(0.5 * float(b) / support for b in boxsizes)
    return cell_sizes, [1.0 / c for c in cell_sizes], max_support


def sampled_fraction(smoothing, boxsizes, gridnums, *, kernel_name, eta_crit, periodic):
    """Fraction of particles deposited with the sample table (eta < eta_crit).

    `smoothing` as in :func:`deposit_radial_vjp`. These particles have zero
    position and smoothing gradients. Not counted: ellipsoids that are wide
    enough along the grid axes, but so thin across that no quadrature point
    lies inside.
    """
    support = create_spherical_kernel(kernel_name).support
    _, inv, max_support = _radial_geometry(support, boxsizes, gridnums)
    inv = np.array(inv)
    if len(smoothing) == 1:
        h = np.asarray(smoothing[0])
        extent = np.repeat(h[:, None], inv.size, axis=1)  # half-extent / support
        largest, smallest = h, h
    else:
        vecs, vals = smoothing
        extent = np.sqrt(np.einsum("ndc,nc->nd", vecs**2, vals**2))
        largest, smallest = vals.max(axis=1), vals.min(axis=1)
    if not len(extent):
        return 0.0
    eta = 2.0 * support * np.min(extent * inv, axis=1)
    if periodic:
        eta = eta * np.minimum(1.0, max_support / np.maximum(largest, 1e-30))
    return float(np.mean((eta < eta_crit) | (smallest <= 0.0)))


def deposit_radial_vjp(
    particle_positions,
    particle_fields,
    particle_weights,
    smoothing,
    boxsizes,
    cot_fields,
    cot_weights,
    *,
    kernel_name,
    periodic,
    integration_method="midpoint",
    eta_crit=4.0,
    projected=False,
):
    """Adjoint of isotropic and covariant :func:`.deposition.deposit`.

    Parameters as in :func:`deposit_fixed_vjp`, plus the cell quadrature rule,
    `eta_crit` and `projected` of the forward call, and `smoothing`: ``(hsml,)`` of shape
    (N,) for isotropic, ``(eigvecs, eigvals)`` of H, shapes (N, D, D) and
    (N, D), for covariant kernels.

    Returns
    -------
    grad_positions, grad_fields, grad_weights, grad_smoothing : np.ndarray
        float32 arrays of shape (N, D), (N, F) and (N,); `grad_smoothing` is
        (N,) with respect to h, or (N, D, D) with respect to H: the symmetric
        G with ``dL = sum_ab G_ab dH_ab``. Positions and smoothing are
        independent inputs here. Both gradients are zero for particles below
        `eta_crit` (see :func:`sampled_fraction`). That of h is also zero
        where the forward pass caps h at half the box; for H the cap leaves
        the gradient with respect to its shape.

    """
    positions = as_f32(particle_positions)
    fields = as_f32(particle_fields)
    smoothing = tuple(as_f32(a) for a in smoothing)
    cot_weights = as_f32(cot_weights)
    cot_fields = as_f32(np.moveaxis(np.asarray(cot_fields), 0, -1))
    check_index_limits(particle_fields=fields, cot_fields=cot_fields)

    n, dim = positions.shape
    gridnums = cot_weights.shape
    kspec = create_spherical_kernel(kernel_name, projected)
    cell_sizes, inv, max_support = _radial_geometry(kspec.support, boxsizes, gridnums)
    table = build_kernel_sample_grid(kernel_name, dim, eta_crit, projected=projected)
    spec, _, _ = _grid_spec(gridnums, periodic)

    grad_positions = np.zeros((n, dim), dtype=np.float32)
    grad_fields = np.zeros(fields.shape, dtype=np.float32)
    grad_weights = np.zeros(n, dtype=np.float32)
    grad_smoothing = np.zeros(smoothing[0].shape, dtype=np.float32)
    if n:
        kernel = _isotropic_adjoint if len(smoothing) == 1 else _covariant_adjoint
        kernel(
            kspec.evaluate,
            kspec.gradient,
            kspec.support,
            dim,
            _quadrature_lines(dim, integration_method),
            bool(periodic),
            float(eta_crit),
            as_input(positions),
            as_input(fields),
            *(as_input(a) for a in smoothing),
            as_input(particle_weights),
            table["coords"],
            table["integrals"],
            table["count"],
            np.array(cell_sizes, dtype=np.float32),
            np.array(inv, dtype=np.float32),
            max_support,
            spec,
            cot_fields,
            cot_weights,
            grad_positions,
            grad_fields,
            grad_weights,
            grad_smoothing,
        )
    return grad_positions, grad_fields, grad_weights, grad_smoothing


@qd.kernel
def _project_2d_adjoint(
    basis: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (2, 3), rows e_1 and e_2
    h_tensor: qd.types.ndarray(dtype=qd.f32, ndim=3),  # (N, 3, 3)
    cotangent: qd.types.ndarray(dtype=qd.f32, ndim=3),  # (N, 2, 2)
    eigvals: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, 2)
    eigvecs: qd.types.ndarray(dtype=qd.f32, ndim=3),  # (N, 2, 2)
    grad: qd.types.ndarray(dtype=qd.f32, ndim=3),  # (N, 3, 3), output
):
    P = qd.Matrix([[basis[a, b] for b in range(3)] for a in range(2)])
    for n in range(h_tensor.shape[0]):
        H = qd.Matrix([[h_tensor[n, a, b] for b in range(3)] for a in range(3)])
        V = qd.Matrix([[eigvecs[n, a, b] for b in range(2)] for a in range(2)])
        G = qd.Matrix([[cotangent[n, a, b] for b in range(2)] for a in range(2)])
        G = V.transpose() @ G @ V
        for a in qd.static(range(2)):
            for b in qd.static(range(2)):
                total = eigvals[n, a] + eigvals[n, b]
                G[a, b] = G[a, b] / total if total > 0.0 else 0.0
        B = V.transpose() @ P
        AH = B.transpose() @ G @ B @ H
        for a in qd.static(range(3)):
            for b in qd.static(range(3)):
                grad[n, a, b] = AH[a, b] + AH[b, a]


def project_2d_vjp(h_tensor, cot_h2d, eigvals, eigvecs, plane):
    """Adjoint of :func:`.tensor_utils.project_2d` with respect to H.

    With ``H_2 = S^(1/2)``, ``S = P H^2 P^T`` and H_2 = V diag(mu) V^T, the
    cotangent of S is ``V [(V^T G V)_ab / (mu_a + mu_b)] V^T`` (finite for
    equal eigenvalues) and that of H is ``A H + H A``, ``A = P^T (...) P``.

    Parameters
    ----------
    h_tensor : np.ndarray
        3D smoothing tensors, shape (N, 3, 3), symmetric.
    cot_h2d : np.ndarray
        Symmetric cotangent G of the projected tensors, shape (N, 2, 2).
    eigvals, eigvecs : np.ndarray
        Eigensystem of the projected tensors, as returned by `project_2d`.
    plane : tuple of int or array_like
        As in `project_2d`.

    Returns
    -------
    np.ndarray
        Symmetric gradient with respect to `h_tensor`, float32, (N, 3, 3).

    """
    h_tensor = as_f32(h_tensor)
    grad = np.zeros(h_tensor.shape, dtype=np.float32)
    if len(grad):
        _project_2d_adjoint(
            as_f32(plane_basis(plane)),
            as_input(h_tensor),
            as_f32(cot_h2d),
            as_input(eigvals),
            as_input(eigvecs),
            grad,
        )
    return grad
