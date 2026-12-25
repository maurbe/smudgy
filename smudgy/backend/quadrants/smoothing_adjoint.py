"""Adjoints (vector-Jacobian products) of the smoothing computation."""

import numpy as np

from .._common import normalize_boxsize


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
    dim = positions.shape[1]
    box, periodic = normalize_boxsize(boxsize, dim)
    last = nn_inds[:, -1]
    r = np.asarray(query_positions, np.float64) - positions[last]
    if periodic:
        r -= box * np.round(r / box)
    distance = np.sqrt(np.einsum("na,na->n", r, r))
    scale = np.zeros_like(distance)
    np.divide(cotangent, distance, out=scale, where=distance > 0)
    grad_queries = scale[:, None] * r
    grad_positions = np.empty(positions.shape, np.float32)
    for a in range(dim):
        grad_positions[:, a] = -np.bincount(
            last, weights=grad_queries[:, a], minlength=len(positions)
        )
    return grad_queries.astype(np.float32), grad_positions
