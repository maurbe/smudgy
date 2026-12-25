"""Adjoints (vector-Jacobian products) of the smoothing computation."""

import numpy as np
import quadrants as qd

from .._common import EPS, as_f32, as_i32, check_hmat_args, normalize_boxsize
from . import check_index_limits
from .linalg import sym_eig_descending
from .smoothing import _neighbor_offset


@qd.kernel
def _hsml_adjoint(
    query_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
    positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, D)
    nn_inds: qd.types.ndarray(dtype=qd.i32, ndim=2),  # (N, K)
    boxsize: qd.types.ndarray(dtype=qd.f32, ndim=1),
    periodic: qd.template(),
    dim: qd.template(),
    cotangent: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,)
    grad_queries: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D), zeroed output
    grad_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, D), zeroed output
):
    N, K = nn_inds.shape
    for q in range(N):
        j = nn_inds[q, K - 1]
        d = _neighbor_offset(query_positions, q, positions, j, boxsize, dim, periodic)
        distance = d.norm()
        if distance > 0.0:
            g = cotangent[q] / distance * d
            for a in qd.static(range(dim)):
                grad_queries[q, a] = -g[a]
                grad_positions[j, a] += g[a]


def hsml_vjp(cotangent, query_positions, positions, nn_inds, boxsize):
    """Adjoint of :func:`.smoothing.compute_hsml`, back to the positions.

    A smoothing length is the distance ``|x_n - x_k|`` to the last neighbour
    k, so its gradient acts on these two points, along the line joining them.

    Parameters
    ----------
    cotangent : np.ndarray
        Derivatives of the loss with respect to the smoothing lengths, (N,).
    query_positions, positions : np.ndarray
        The points (N, D) and the particles (Nc, D) indexed by `nn_inds`.
    nn_inds : np.ndarray
        Neighbour indices, shape (N, K), sorted by distance.
    boxsize : np.ndarray or None
        Box sizes for periodic boundary conditions.

    Returns
    -------
    grad_queries, grad_positions : np.ndarray
        float32 arrays of shape (N, D) and (Nc, D), zero where a point
        coincides with its last neighbour.

    """
    n, dim = query_positions.shape
    box, periodic = normalize_boxsize(boxsize, dim)
    nn_inds = as_i32(nn_inds)
    check_index_limits(nn_inds=nn_inds)
    grad_queries = np.zeros((n, dim), dtype=np.float32)
    grad_positions = np.zeros(positions.shape, dtype=np.float32)
    if n:
        _hsml_adjoint(
            as_f32(query_positions),
            as_f32(positions),
            nn_inds,
            box,
            periodic,
            dim,
            as_f32(cotangent),
            grad_queries,
            grad_positions,
        )
    return grad_queries, grad_positions


@qd.kernel
def _hmat_adjoint(
    query_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D)
    positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, D)
    weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (Nc,)
    nn_inds: qd.types.ndarray(dtype=qd.i32, ndim=2),  # (N, K)
    boxsize: qd.types.ndarray(dtype=qd.f32, ndim=1),
    hsml: qd.types.ndarray(dtype=qd.f32, ndim=1),  # only read if volume_preserving
    periodic: qd.template(),
    dim: qd.template(),
    volume_preserving: qd.template(),
    eps: qd.f32,
    ratio_max: qd.f32,
    min_axis: qd.f32,
    cotangent: qd.types.ndarray(dtype=qd.f32, ndim=3),  # (N, D, D)
    grad_queries: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (N, D), output
    grad_positions: qd.types.ndarray(dtype=qd.f32, ndim=2),  # (Nc, D), zeroed output
    grad_weights: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (Nc,), zeroed output
    grad_hsml: qd.types.ndarray(dtype=qd.f32, ndim=1),  # (N,), zeroed output
):
    """Adjoint of ``_compute_hmat_kernel``.

    H = V diag(axes) V^T with axes = max(zeta s, min_axis) and s the clamped
    roots of the eigenvalues of Sigma. Both H and the metric V diag(1/s^2) V^T
    behind zeta are functions of the matrix Sigma. The gradient of such a
    function f is, in the eigenframe, the cotangent times the divided
    differences (f_a - f_b) / (lambda_a - lambda_b): finite for equal
    eigenvalues, without derivatives of the eigenvectors.
    """
    N, K = nn_inds.shape
    for q in range(N):
        # --- forward pass, as in _compute_hmat_kernel ---------------------------
        Sigma = qd.Matrix.zero(qd.f32, dim, dim)
        wsum = 0.0
        for k in range(K):
            j = nn_inds[q, k]
            d = _neighbor_offset(
                query_positions, q, positions, j, boxsize, dim, periodic
            )
            Sigma += weights[j] * d.outer_product(d)
            wsum += weights[j]
        Sigma /= wsum
        trace = Sigma.trace()
        if trace > 1e-30:  # else all neighbours coincide with the query
            eigvals, V = sym_eig_descending(
                Sigma + eps * trace * qd.Matrix.identity(qd.f32, dim), dim
            )
            root = qd.Vector.zero(qd.f32, dim)
            for a in qd.static(range(dim)):
                root[a] = qd.sqrt(qd.max(eigvals[a], 0.0))
            s = qd.Vector.zero(qd.f32, dim)
            for a in qd.static(range(dim)):
                s[a] = qd.max(root[a], root[0] / ratio_max)

            zeta2 = 0.0
            y = qd.Vector.zero(qd.f32, dim)  # V^T d / s of the farthest neighbour
            j_far = 0
            for k in range(K):
                d = _neighbor_offset(
                    query_positions, q, positions, nn_inds[q, k], boxsize, dim, periodic
                )
                y_k = (V.transpose() @ d) / s
                if y_k.norm_sqr() > zeta2:
                    zeta2 = y_k.norm_sqr()
                    y = y_k
                    j_far = nn_inds[q, k]
            zeta = qd.sqrt(zeta2)
            if qd.static(volume_preserving):  # axes = hsml s / (prod s)^(1/dim)
                zeta = hsml[q]
                for a in qd.static(range(dim)):
                    zeta /= qd.pow(s[a], 1.0 / dim)

            # --- cotangents of zeta and s, in the eigenframe ------------------------
            G = qd.Matrix(
                [
                    [
                        0.5 * (cotangent[q, a, b] + cotangent[q, b, a])
                        for b in qd.static(range(dim))
                    ]
                    for a in qd.static(range(dim))
                ]
            )
            G = V.transpose() @ G @ V
            axes = qd.Vector.zero(qd.f32, dim)
            cot_s = qd.Vector.zero(qd.f32, dim)
            cot_zeta = 0.0
            for a in qd.static(range(dim)):
                axes[a] = qd.max(zeta * s[a], min_axis)
                if zeta * s[a] >= min_axis:
                    cot_s[a] = G[a, a] * zeta
                    cot_zeta += G[a, a] * s[a]
            c = 0.0  # zeta^2 = |y|^2 = d . V diag(1/s^2) V^T d
            if qd.static(volume_preserving):
                grad_hsml[q] = cot_zeta * zeta / hsml[q]
                for a in qd.static(range(dim)):
                    cot_s[a] -= cot_zeta * zeta / (dim * s[a])
            else:
                c = cot_zeta / zeta
                for a in qd.static(range(dim)):
                    cot_s[a] -= c * y[a] * y[a] / s[a]

            # --- cotangent of Sigma -----------------------------------------------
            T = qd.Matrix.zero(qd.f32, dim, dim)
            for a in qd.static(range(dim)):
                if root[a] >= root[0] / ratio_max:
                    T[a, a] += 0.5 * cot_s[a] / root[a]
                else:  # s_a = root_0 / ratio_max
                    T[0, 0] += 0.5 * cot_s[a] / (ratio_max * root[0])
            for a in qd.static(range(dim)):
                for b in qd.static(range(a + 1, dim)):
                    # divided differences with respect to the roots; root_a >= root_b
                    diff = root[a] - root[b]
                    dd_axes, dd_s = 0.0, 0.0
                    if root[b] >= root[0] / ratio_max:
                        dd_s = 1.0
                    elif diff > 0.0:
                        dd_s = (s[a] - s[b]) / diff
                    if zeta * s[b] >= min_axis:
                        dd_axes = zeta * dd_s
                    elif diff > 0.0:
                        dd_axes = (axes[a] - axes[b]) / diff
                    t = G[a, b] * dd_axes
                    t -= 0.5 * c * y[a] * y[b] * dd_s * (1.0 / s[a] + 1.0 / s[b])
                    t /= root[a] + root[b]
                    T[a, b] = t
                    T[b, a] = t
            T = V @ T @ V.transpose()
            T += eps * T.trace() * qd.Matrix.identity(qd.f32, dim)
            mean = (T @ Sigma).trace()

            # --- back to the neighbours ---------------------------------------------
            acc = qd.Vector.zero(qd.f32, dim)
            for k in range(K):
                j = nn_inds[q, k]
                d = _neighbor_offset(
                    query_positions, q, positions, j, boxsize, dim, periodic
                )
                Td = T @ d
                grad_weights[j] += (d.dot(Td) - mean) / wsum
                g = 2.0 * weights[j] / wsum * Td
                acc += g
                for a in qd.static(range(dim)):
                    grad_positions[j, a] += g[a]
            if qd.static(not volume_preserving):
                g = c * (V @ (y / s))
                acc += g
                for a in qd.static(range(dim)):
                    grad_positions[j_far, a] += g[a]
            for a in qd.static(range(dim)):
                grad_queries[q, a] = -acc[a]


def hmat_vjp(
    cotangent,
    query_positions,
    positions,
    weights,
    nn_inds,
    boxsize=None,
    ratio_max=100.0,
    min_axis=None,
    volume_preserving=False,
    hsml=None,
):
    """Adjoint of :func:`.smoothing.compute_hmat`, for the tensors H.

    Parameters
    ----------
    cotangent : np.ndarray
        Derivatives of the loss with respect to H, shape (N, D, D).
    query_positions, positions, weights, nn_inds, boxsize, ratio_max, min_axis, volume_preserving, hsml
        As in the forward call.

    Returns
    -------
    grad_queries, grad_positions, grad_weights : np.ndarray
        float32 arrays of shape (N, D), (Nc, D) and (Nc,). With
        `volume_preserving` they include the part through `hsml`, the
        distance to the last neighbour. Zero for queries that coincide with
        all their neighbours.

    """
    query_positions, positions = as_f32(query_positions), as_f32(positions)
    weights, nn_inds = as_f32(weights), as_i32(nn_inds)
    check_index_limits(nn_inds=nn_inds)
    n, dim = query_positions.shape
    min_axis = check_hmat_args(dim, ratio_max, min_axis, volume_preserving, hsml, n)
    box, periodic = normalize_boxsize(boxsize, dim)

    grad_queries = np.zeros((n, dim), dtype=np.float32)
    grad_positions = np.zeros(positions.shape, dtype=np.float32)
    grad_weights = np.zeros(weights.shape, dtype=np.float32)
    grad_hsml = np.zeros(n, dtype=np.float32)
    if n:
        _hmat_adjoint(
            query_positions,
            positions,
            weights,
            nn_inds,
            box,
            as_f32(hsml) if volume_preserving else np.zeros(n, dtype=np.float32),
            periodic,
            dim,
            bool(volume_preserving),
            float(EPS),
            float(ratio_max),
            min_axis,
            as_f32(cotangent),
            grad_queries,
            grad_positions,
            grad_weights,
            grad_hsml,
        )
    if volume_preserving:
        through_h = hsml_vjp(grad_hsml, query_positions, positions, nn_inds, boxsize)
        grad_queries += through_h[0]
        grad_positions += through_h[1]
    return grad_queries, grad_positions, grad_weights
