"""Adjoints (vector-Jacobian products) of the SPH density.

Hand-written, like those of :mod:`.deposition_adjoint`. The neighbour indices
count as constants. A query's smoothing gradient is gathered from its
neighbours; position and weight gradients are scattered to them (atomics).
"""

import numpy as np
import quadrants as qd

from .._common import EPS, as_f32, support_scaled
from .interpolation import (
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
