"""Adjoints (vector-Jacobian products) of SPH density and interpolation.

Hand-written, like those of :mod:`.deposition_adjoint`. The neighbour indices
count as constants. What belongs to a query is gathered from its neighbours;
what belongs to the neighbours is scattered to them (atomics).
"""

import numpy as np
import quadrants as qd

from .._common import (
    EDGE_EPS,
    EPS,
    as_f32,
    check_interpolation_mode,
    support_scaled,
)
from .device import as_input
from .interpolation import (
    _cached_smoothing_inputs,
    _common_inputs,
    _kernel_inputs,
    _relative_position,
    _smoothing_inputs,
)
from .kernels import create_spherical_kernel


@qd.kernel
def _density_adjoint(
    evaluate_fn: qd.template(),
    gradient_fn: qd.template(),
    sigma_func: qd.template(),
    dim: qd.template(),
    covariant: qd.template(),
    periodic: qd.template(),
    scatter: qd.template(),  # False: only grad_h is wanted
    eps: qd.f32,
    query_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
    positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, D)
    weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (Nc,)
    nn_inds: qd.types.ndarray(dtype=qd.i32, ndim=2),  # (N, K)
    boxsize: qd.types.ndarray(dtype=qd.f32, ndim=1),
    h: qd.types.ndarray(dtype=qd.f32),  # (N,) or (N, D, D) H^-1
    inv_det: qd.types.ndarray(dtype=qd.f32, ndim=1),
    cotangent: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,)
    grad_queries: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D), output
    grad_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, D), zeroed output
    grad_weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (Nc,), zeroed output
    grad_h: qd.types.ndarray(dtype=qd.f32),  # (N,) or (N, D, D), output
):
    N, K = nn_inds.shape
    sigma_val = sigma_func(dim)
    for n in range(N):
        cot = cotangent[n]
        rho = 0.0
        acc_x = qd.Vector.zero(qd.f32, dim)
        # sum of m dW/dq (dq/dr outer r): dq/dh = -(dq/dr . r) / h for a length,
        # dq/dH = -(dq/dr outer H^-1 r) for a tensor
        acc_h = qd.Matrix.zero(qd.f32, dim, dim)
        for k in range(K):
            j = nn_inds[n, k]
            r_vec = _relative_position(
                query_positions, n, positions, j, boxsize, dim, periodic
            )
            q, grad_q, scale = _kernel_inputs(
                r_vec, h, inv_det, n, dim, covariant, sigma_val, eps
            )
            w = evaluate_fn(q, dim) * scale
            g = weights[j] * scale * gradient_fn(q, grad_q, dim)
            rho += weights[j] * w
            acc_x += g
            acc_h += g.outer_product(r_vec)
            if qd.static(scatter):
                grad_weights[j] += cot * w
                for a in qd.static(range(dim)):
                    grad_positions[j, a] -= cot * g[a]

        for a in qd.static(range(dim)):
            grad_queries[n, a] = cot * acc_x[a]
        if qd.static(covariant):
            H_inv = qd.Matrix(
                [
                    [h[n, a, b] for b in qd.static(range(dim))]
                    for a in qd.static(range(dim))
                ]
            )
            G = acc_h @ H_inv.transpose() + rho * H_inv
            for a in qd.static(range(dim)):
                for b in qd.static(range(dim)):
                    grad_h[n, a, b] = -0.5 * cot * (G[a, b] + G[b, a])
        else:
            grad_h[n] = -cot * (acc_h.trace() + dim * rho) / h[n]


def density_vjp(
    cotangent,
    *,
    kernel_name,
    dim,
    query_positions,
    positions,
    weights,
    nn_inds,
    h,
    boxsize,
    structure,
    smoothing_only=False,
):
    """Adjoint of :func:`.interpolation.density`.

    Parameters
    ----------
    cotangent : np.ndarray
        Derivatives of the loss with respect to the densities, shape (N,).
    kernel_name, dim, query_positions, positions, weights, nn_inds, h, boxsize, structure
        As in the forward call.
    smoothing_only : bool
        Skip the gradients of positions and weights, which are then zero.

    Returns
    -------
    grad_queries, grad_positions, grad_weights, grad_smoothing : np.ndarray
        float32 arrays of shape (N, D), (Nc, D), (Nc,) and that of `h`. For
        tensors, the symmetric G with ``dL = sum_ab G_ab dH_ab``. All four
        count as independent inputs.

    """
    kernel = create_spherical_kernel(kernel_name)
    h = as_f32(support_scaled(h, kernel.support))
    query_positions, positions, weights, nn_inds, box, periodic = _common_inputs(
        query_positions, positions, weights, nn_inds, boxsize, dim
    )
    covariant = structure == "covariant"
    h, inv_det = _smoothing_inputs(h, dim, covariant)

    grad_queries = np.zeros(query_positions.shape, dtype=np.float32)
    grad_positions = np.zeros(positions.shape, dtype=np.float32)
    grad_weights = np.zeros(weights.shape, dtype=np.float32)
    grad_h = np.zeros(h.shape, dtype=np.float32)
    if nn_inds.shape[0]:
        _density_adjoint(
            kernel.evaluate,
            kernel.gradient,
            kernel.sigma,
            dim,
            covariant,
            periodic,
            not smoothing_only,
            float(EPS),
            query_positions,
            positions,
            weights,
            nn_inds,
            box,
            h,
            inv_det,
            as_f32(cotangent),
            grad_queries,
            grad_positions,
            grad_weights,
            grad_h,
        )
    if smoothing_only:
        grad_queries[:] = 0.0
    # chain through h -> h / support
    return (
        grad_queries,
        grad_positions,
        grad_weights,
        support_scaled(grad_h, kernel.support),
    )


@qd.kernel
def _field_adjoint(
    evaluate_fn: qd.template(),
    gradient_fn: qd.template(),
    sigma_fn: qd.template(),
    dim: qd.template(),
    covariant: qd.template(),
    periodic: qd.template(),
    F: qd.template(),
    with_shares: qd.template(),  # False: `shares` stays zero
    with_positions: qd.template(),  # False: `grad_positions` stays zero
    with_h: qd.template(),  # False: `acc_h` stays zero
    eps: qd.f32,
    query_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
    positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, D)
    volumes: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (Nc,)
    nn_inds: qd.types.ndarray(dtype=qd.i32, ndim=2),  # (N, K)
    boxsize: qd.types.ndarray(dtype=qd.f32, ndim=1),
    h: qd.types.ndarray(dtype=qd.f32),  # (Nc,) or (Nc, D, D) H^-1
    inv_det: qd.types.ndarray(dtype=qd.f32, ndim=1),
    fields: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, F)
    cotangent: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, F)
    grad_queries: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D), output
    grad_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, D), zeroed output
    shares: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, F), zeroed output
    acc_h: qd.types.ndarray(dtype=qd.f32),  # (Nc,) or (Nc, D, D), zeroed output
):
    """Sum over the pairs (n, j), with ``s = sum_f cotangent_nf fields_jf``.

    - shares: ``sum_n cotangent_nf W_nj``
    - acc_h, with ``t = s volume_j dW/dq``: ``sum_n t q`` for a length; for a
      tensor ``sum_n t / q (xi outer xi)``, xi = H^-1 r, upper triangle only
    """
    N, K = nn_inds.shape
    sigma_val = sigma_fn(dim)
    for n in range(N):
        acc_x = qd.Vector.zero(qd.f32, dim)
        for k in range(K):
            j = nn_inds[n, k]
            r_vec = _relative_position(
                query_positions, n, positions, j, boxsize, dim, periodic
            )
            q, grad_q, scale = _kernel_inputs(
                r_vec, h, inv_det, j, dim, covariant, sigma_val, eps
            )
            if qd.static(with_shares):
                w = evaluate_fn(q, dim) * scale
                for f in qd.static(range(F)):
                    shares[j, f] += cotangent[n, f] * w
            s = 0.0
            for f in qd.static(range(F)):
                s += cotangent[n, f] * fields[j, f]
            g = s * volumes[j] * scale * gradient_fn(q, grad_q, dim)
            acc_x += g
            if qd.static(with_positions):
                for a in qd.static(range(dim)):
                    grad_positions[j, a] -= g[a]
            if qd.static(with_h):
                t_q = g.dot(r_vec)  # t q, since dq/dr . r = q
                if qd.static(covariant):
                    if q > 0.0:
                        H_inv = qd.Matrix(
                            [
                                [h[j, a, b] for b in qd.static(range(dim))]
                                for a in qd.static(range(dim))
                            ]
                        )
                        e = (H_inv @ r_vec) / q
                        for a in qd.static(range(dim)):
                            for b in qd.static(range(a, dim)):
                                acc_h[j, a, b] += t_q * e[a] * e[b]
                else:
                    acc_h[j] += t_q
        for a in qd.static(range(dim)):
            grad_queries[n, a] = acc_x[a]


# which quantity _derivative_adjoint belongs to
_DERIVATIVE_MODES = {"gradient": 0, "divergence": 1, "curl": 2}


@qd.func
def _pair_vector(
    mode: qd.template(),
    F: qd.template(),
    dim: qd.template(),
    fields: qd.template(),
    cotangent: qd.template(),
    n,
    j,
):
    """Return the vector b with which the pair (n, j) adds ``volume_j b . grad W`` to the loss."""
    b = qd.Vector.zero(qd.f32, dim)
    for f in qd.static(range(F)):
        if qd.static(mode == 0):
            for a in qd.static(range(dim)):
                b[a] += cotangent[n, f, a] * fields[j, f]
        elif qd.static(mode == 1):
            for a in qd.static(range(dim)):
                b[a] += cotangent[n, f] * fields[j, f, a]
        elif qd.static(dim == 2):  # curl_z = dW/dx v_y - dW/dy v_x
            b[0] += cotangent[n, f] * fields[j, f, 1]
            b[1] -= cotangent[n, f] * fields[j, f, 0]
        else:  # c . (grad W x v) = grad W . (v x c)
            for a in qd.static(range(3)):
                a1, a2 = qd.static((a + 1) % 3), qd.static((a + 2) % 3)
                b[a] += (
                    fields[j, f, a1] * cotangent[n, f, a2]
                    - fields[j, f, a2] * cotangent[n, f, a1]
                )
    return b


@qd.func
def _add_shares(
    mode: qd.template(),
    F: qd.template(),
    dim: qd.template(),
    grad_w,
    cotangent: qd.template(),
    shares: qd.template(),
    n,
    j,
):
    """Add ``d(b . grad W) / d fields_j``, with b of :func:`_pair_vector`, to `shares`."""
    for f in qd.static(range(F)):
        if qd.static(mode == 0):
            total = 0.0
            for a in qd.static(range(dim)):
                total += cotangent[n, f, a] * grad_w[a]
            shares[j, f] += total
        elif qd.static(mode == 1):
            for a in qd.static(range(dim)):
                shares[j, f, a] += cotangent[n, f] * grad_w[a]
        elif qd.static(dim == 2):
            shares[j, f, 0] -= cotangent[n, f] * grad_w[1]
            shares[j, f, 1] += cotangent[n, f] * grad_w[0]
        else:
            for a in qd.static(range(3)):
                a1, a2 = qd.static((a + 1) % 3), qd.static((a + 2) % 3)
                shares[j, f, a] += (
                    cotangent[n, f, a1] * grad_w[a2] - cotangent[n, f, a2] * grad_w[a1]
                )


@qd.kernel
def _derivative_adjoint(
    gradient_fn: qd.template(),
    curvature_fn: qd.template(),
    sigma_fn: qd.template(),
    dim: qd.template(),
    covariant: qd.template(),
    periodic: qd.template(),
    mode: qd.template(),  # value of _DERIVATIVE_MODES
    F: qd.template(),
    with_shares: qd.template(),  # False: `shares` stays zero
    with_queries: qd.template(),  # False: `grad_queries` stays zero
    with_positions: qd.template(),  # False: `grad_positions` stays zero
    with_h: qd.template(),  # False: `acc_h` stays zero
    eps: qd.f32,
    query_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
    positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, D)
    volumes: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (Nc,)
    nn_inds: qd.types.ndarray(dtype=qd.i32, ndim=2),  # (N, K)
    boxsize: qd.types.ndarray(dtype=qd.f32, ndim=1),
    h: qd.types.ndarray(dtype=qd.f32),  # (Nc,) or (Nc, D, D) H^-1
    inv_det: qd.types.ndarray(dtype=qd.f32, ndim=1),
    fields: qd.types.ndarray(dtype=qd.f32),  # (Nc, F) or (Nc, F, D)
    cotangent: qd.types.ndarray(dtype=qd.f32),  # (N, F) or (N, F, D)
    grad_queries: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D), zeroed output
    grad_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, D), zeroed output
    shares: qd.types.ndarray(dtype=qd.f32),  # like fields, zeroed output
    acc_h: qd.types.ndarray(dtype=qd.f32),  # (Nc,) or (Nc, D, D), zeroed output
):
    """Sum over the pairs (n, j), each adding ``volume_j b . grad W`` to the loss.

    In the coordinates xi = H^-1 r (H = h 1 for a length), with n = xi / q,
    beta = H^-1 b and W the kernel including its prefactor:

    - grad W = H^-T t, t = W'/q xi
    - Hessian of W times b = H^-T u, u = (W'' - W'/q) (n . beta) n + W'/q beta:
      the gradient with respect to r
    - acc_h: ``sum_n volume_j (t beta^T + u xi^T)``, for a length its trace;
      :func:`_finish_smoothing_gradient` turns it into the gradient
    """
    N, K = nn_inds.shape
    sigma_val = sigma_fn(dim)
    for n in range(N):
        acc_x = qd.Vector.zero(qd.f32, dim)
        for k in range(K):
            j = nn_inds[n, k]
            r_vec = _relative_position(
                query_positions, n, positions, j, boxsize, dim, periodic
            )
            q, grad_q, scale = _kernel_inputs(
                r_vec, h, inv_det, j, dim, covariant, sigma_val, eps
            )
            if qd.static(with_shares):
                grad_w = scale * gradient_fn(q, grad_q, dim)
                _add_shares(mode, F, dim, grad_w, cotangent, shares, n, j)
            if qd.static(with_queries or with_positions or with_h):
                H_inv = qd.Matrix.zero(qd.f32, dim, dim)
                for a in qd.static(range(dim)):
                    if qd.static(covariant):
                        for b in qd.static(range(dim)):
                            H_inv[a, b] = h[j, a, b]
                    else:
                        H_inv[a, a] = 1.0 / (h[j] * (1.0 + EDGE_EPS))
                beta = H_inv @ _pair_vector(mode, F, dim, fields, cotangent, n, j)
                xi = H_inv @ r_vec
                unit = qd.Vector.zero(qd.f32, dim)
                if q > 0.0:
                    unit = xi / q
                slopes = volumes[j] * scale * curvature_fn(q, dim)
                u = slopes[1] * unit.dot(beta) * unit + slopes[0] * beta
                g = H_inv.transpose() @ u
                acc_x += g
                if qd.static(with_positions):
                    for a in qd.static(range(dim)):
                        grad_positions[j, a] -= g[a]
                if qd.static(with_h):
                    t = slopes[0] * xi
                    if qd.static(covariant):
                        for a in qd.static(range(dim)):
                            for b in qd.static(range(dim)):
                                acc_h[j, a, b] += t[a] * beta[b] + u[a] * xi[b]
                    else:
                        acc_h[j] += t.dot(beta) + u.dot(xi)
        if qd.static(with_queries):
            for a in qd.static(range(dim)):
                grad_queries[n, a] = acc_x[a]


@qd.kernel
def _finish_smoothing_gradient(
    dim: qd.template(),
    covariant: qd.template(),
    upper: qd.template(),  # `acc_h` is symmetric, with only the upper triangle set
    h: qd.types.ndarray(dtype=qd.f32),  # (Nc,) or (Nc, D, D) H^-1
    trace: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (Nc,) the loss through particle j
    acc_h: qd.types.ndarray(dtype=qd.f32),  # from the kernels above; overwritten
):
    """Turn `acc_h` into the gradient, adding that of the prefactor 1 / det(H)."""
    for j in range(trace.shape[0]):
        if qd.static(covariant):
            H_inv = qd.Matrix.zero(qd.f32, dim, dim)
            T = qd.Matrix.zero(qd.f32, dim, dim)
            for a in qd.static(range(dim)):
                for b in qd.static(range(dim)):
                    H_inv[a, b] = h[j, a, b]
                    if qd.static(upper):
                        T[a, b] = acc_h[j, min(a, b), max(a, b)]
                    else:
                        T[a, b] = acc_h[j, a, b]
            G = H_inv @ T + trace[j] * H_inv
            for a in qd.static(range(dim)):
                for b in qd.static(range(dim)):
                    acc_h[j, a, b] = -0.5 * (G[a, b] + G[b, a])
        else:
            acc_h[j] = -(acc_h[j] + dim * trace[j]) / h[j]


def interpolate_vjp(
    cotangent,
    *,
    kernel_name,
    dim,
    query_positions,
    positions,
    weights,
    nn_inds,
    fields,
    h,
    boxsize,
    structure,
    mode="field",
    cache=None,
    with_queries=True,
    with_positions=True,
    with_smoothing=True,
    with_linear=True,
):
    """Adjoint of :func:`.interpolation.interpolate`.

    Parameters
    ----------
    cotangent : np.ndarray
        Derivatives of the loss with respect to the result, of its shape.
    kernel_name, dim, query_positions, positions, weights, nn_inds, fields, h, boxsize, structure, mode, cache
        As in the forward call: `weights` are the volumes m / rho.
    with_queries, with_positions, with_smoothing, with_linear : bool
        Compute the gradients of the query positions, of the particle
        positions, of `h`, and of volumes and fields. Those not wanted are zero
        or incomplete. Except for the last, they need second derivatives of the
        kernel if `mode` is not ``"field"``.

    Returns
    -------
    grad_queries, grad_positions, grad_volumes, grad_fields, grad_smoothing : np.ndarray
        float32 arrays of shape (N, D), (Nc, D), (Nc,) and those of `fields`
        and `h` (tensors: symmetric, as in :func:`density_vjp`).

    """
    check_interpolation_mode(mode, dim)
    kernel = create_spherical_kernel(kernel_name)
    covariant = structure == "covariant"
    h, inv_det = _cached_smoothing_inputs(h, kernel.support, dim, covariant, cache)

    grad_queries = np.zeros(query_positions.shape, dtype=np.float32)
    grad_positions = np.zeros(positions.shape, dtype=np.float32)
    shares = np.zeros(fields.shape, dtype=np.float32)
    grad_h = np.zeros(h.shape, dtype=np.float32)
    with_shares = bool(with_linear or with_smoothing)
    if nn_inds.shape[0]:
        query_inputs, position_inputs, volumes, nn_inds, box, periodic = _common_inputs(
            query_positions, positions, weights, nn_inds, boxsize, dim
        )
        # the arguments that both kernels have in common
        scatter = (bool(with_positions), bool(with_smoothing), float(EPS))
        arrays = (
            query_inputs,
            position_inputs,
            volumes,
            nn_inds,
            box,
            as_input(h),
            as_input(inv_det),
            as_input(fields),
            as_f32(cotangent),
            grad_queries,
            grad_positions,
            shares,
            grad_h,
        )
        geometry = (kernel.sigma, dim, covariant, periodic)
        F = fields.shape[1]
        if mode == "field":
            functions = (kernel.evaluate, kernel.gradient)
            _field_adjoint(*functions, *geometry, F, with_shares, *scatter, *arrays)
        else:
            _derivative_adjoint(
                kernel.gradient,
                kernel.curvature,
                *geometry,
                _DERIVATIVE_MODES[mode],
                F,
                with_shares,
                bool(with_queries),
                *scatter,
                *arrays,
            )
    subscripts = "jf,jf->j" if shares.ndim == 2 else "jfa,jfa->j"
    grad_volumes = np.einsum(subscripts, shares, as_f32(fields))
    volumes = as_f32(weights)
    grad_fields = shares * volumes.reshape(-1, *[1] * (shares.ndim - 1))
    if with_smoothing and nn_inds.shape[0]:
        through = grad_volumes * volumes
        _finish_smoothing_gradient(
            dim, covariant, mode == "field", as_input(h), through, grad_h
        )
    # chain through h -> h / support
    grad_h = support_scaled(grad_h, kernel.support)
    return grad_queries, grad_positions, grad_volumes, grad_fields, grad_h
