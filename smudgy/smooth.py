"""SmoothingInfo dataclass to store smoothing-related information."""

from dataclasses import dataclass, field

import numpy as np

from .ghosts import GhostInfo


@dataclass(frozen=True)
class SmoothingOrigin:
    """Inputs of a smoothing computation, needed for its derivatives.

    Parameters
    ----------
    results : tuple of np.ndarray
        The computed arrays. If the current ones are others, they were
        replaced and this origin does not apply to them.
    ghosts : GhostInfo
        The neighbour lists that were used, and the ghosts they refer to.
    tensor_options : dict
        Options of the smoothing tensors.
    """

    results: tuple
    ghosts: GhostInfo
    tensor_options: dict


@dataclass
class SmoothingInfo:
    """Smoothing information of a point cloud (``PointCloud.smoothing``).

    All arrays are rank-local, i.e. indexed like ``PointCloud.positions``.

    Parameters
    ----------
    num_neighbors : int
        Number of nearest neighbours used for smoothing.
    nn_inds : np.ndarray
        Nearest-neighbour indices, into the local particles followed by the
        ghost particles.
    nn_dists : np.ndarray
        Distances to the nearest neighbours.
    smoothing_lengths : np.ndarray
        Smoothing lengths, shape (N,).
    smoothing_tensors : np.ndarray
        Smoothing tensors, shape (N, D, D).
    smoothing_tensors_eigvals : np.ndarray
        Principal smoothing lengths (eigenvalues), shape (N, D).
    smoothing_tensors_eigvecs : np.ndarray
        Principal axes (eigenvectors, as columns), shape (N, D, D).
    tensor_options : dict
        Options used for the smoothing tensors (``ratio_max``, ``min_axis``,
        ``volume_preserving``).
    at_particles : bool
        Whether the smoothing data belongs to the particles (True) or to
        query positions passed to ``compute_smoothing`` (False).
    kernel_name : str
        Kernel of the most recent density estimate.
    density_kernel : dict
        Kernel used for each computed density, keyed by structure.
    density_isotropic : np.ndarray
        Isotropic (and separable) density estimates, shape (N,).
    density_covariant : np.ndarray
        Covariant density estimates, shape (N,).
    ghost_positions : np.ndarray
        Positions of the ghost particles referenced by ``nn_inds``.
    ghost_weights : np.ndarray
        Weights of the ghost particles referenced by ``nn_inds``.
    ghosts : GhostInfo
        The ghost exchange that ``nn_inds`` and the ghosts above come from.
    origin : dict
        What ``"smoothing_lengths"`` and ``"smoothing_tensors"`` were computed
        from, as :class:`SmoothingOrigin`; no entry for assigned values.
    """

    num_neighbors: int = None
    nn_inds: np.ndarray = None
    nn_dists: np.ndarray = None

    smoothing_lengths: np.ndarray = None
    smoothing_tensors: np.ndarray = None
    smoothing_tensors_eigvals: np.ndarray = None
    smoothing_tensors_eigvecs: np.ndarray = None
    tensor_options: dict = None

    at_particles: bool = False
    kernel_name: str = None
    density_kernel: dict = field(default_factory=dict)
    density_isotropic: np.ndarray = None
    density_covariant: np.ndarray = None
    ghost_positions: np.ndarray = None
    ghost_weights: np.ndarray = None
    ghosts: GhostInfo = None
    origin: dict = field(default_factory=dict)
