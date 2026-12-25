"""Adjoints (vector-Jacobian products) of SPH density and interpolation.

Hand-written, like those of :mod:`.deposition_adjoint`. The neighbour indices
count as constants. What belongs to a query is gathered from its neighbours;
what belongs to the neighbours is scattered to them (atomics).
"""

import numpy as np
import quadrants as qd

from .._common import EPS, as_f32, support_scaled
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


@qd.kernel
def _finish_smoothing_gradient(
    dim: qd.template(),
    covariant: qd.template(),
    h: qd.types.ndarray(dtype=qd.f32),  # (Nc,) or (Nc, D, D) H^-1
    trace: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (Nc,) sum_n s volume_j W_nj
    acc_h: qd.types.ndarray(dtype=qd.f32),  # from _field_adjoint; overwritten
):
    """Turn `acc_h` into the gradient, adding that of the prefactor 1 / det(H)."""
    for j in range(trace.shape[0]):
        if qd.static(covariant):
            H_inv = qd.Matrix.zero(qd.f32, dim, dim)
            T = qd.Matrix.zero(qd.f32, dim, dim)
            for a in qd.static(range(dim)):
                for b in qd.static(range(dim)):
                    H_inv[a, b] = h[j, a, b]
                    T[a, b] = acc_h[j, min(a, b), max(a, b)]
            G = H_inv @ T + trace[j] * H_inv
            for a in qd.static(range(dim)):
                for b in qd.static(range(dim)):
                    acc_h[j, a, b] = -0.5 * (G[a, b] + G[b, a])
        else:
            acc_h[j] = -(acc_h[j] + dim * trace[j]) / h[j]


def field_vjp(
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
    with_positions=True,
    with_smoothing=True,
    with_linear=True,
):
    """Adjoint of :func:`.interpolation.interpolate` with ``mode="field"``.

    Parameters
    ----------
    cotangent : np.ndarray
        Derivatives of the loss with respect to the result, shape (N, F).
    kernel_name, dim, query_positions, positions, weights, nn_inds, fields, h, boxsize, structure, mode, cache
        As in the forward call: `weights` are the volumes m / rho.
    with_positions, with_smoothing, with_linear : bool
        Compute the gradients of the particle positions, of `h`, and of
        volumes and fields. Those not wanted are zero or incomplete.

    Returns
    -------
    grad_queries, grad_positions, grad_volumes, grad_fields, grad_smoothing : np.ndarray
        float32 arrays of shape (N, D), (Nc, D), (Nc,), (Nc, F) and that of
        `h` (tensors: symmetric, as in :func:`density_vjp`).

    """
    if mode != "field":
        raise NotImplementedError(f"mode={mode!r} has no adjoint yet")
    kernel = create_spherical_kernel(kernel_name)
    query_positions, positions, volumes, nn_inds, box, periodic = _common_inputs(
        query_positions, positions, weights, nn_inds, boxsize, dim
    )
    fields, cotangent = as_f32(fields), as_f32(cotangent)
    covariant = structure == "covariant"
    h, inv_det = _cached_smoothing_inputs(h, kernel.support, dim, covariant, cache)

    grad_queries = np.zeros(query_positions.shape, dtype=np.float32)
    grad_positions = np.zeros(positions.shape, dtype=np.float32)
    shares = np.zeros(fields.shape, dtype=np.float32)
    grad_h = np.zeros(h.shape, dtype=np.float32)
    if nn_inds.shape[0]:
        _field_adjoint(
            kernel.evaluate,
            kernel.gradient,
            kernel.sigma,
            dim,
            covariant,
            periodic,
            fields.shape[1],
            bool(with_linear or with_smoothing),
            bool(with_positions),
            bool(with_smoothing),
            float(EPS),
            query_positions,
            positions,
            volumes,
            nn_inds,
            box,
            h,
            inv_det,
            fields,
            cotangent,
            grad_queries,
            grad_positions,
            shares,
            grad_h,
        )
    grad_volumes = np.einsum("jf,jf->j", shares, fields)
    grad_fields = shares * volumes[:, None]
    if with_smoothing and nn_inds.shape[0]:
        _finish_smoothing_gradient(dim, covariant, h, grad_volumes * volumes, grad_h)
    # chain through h -> h / support
    grad_h = support_scaled(grad_h, kernel.support)
    return grad_queries, grad_positions, grad_volumes, grad_fields, grad_h
