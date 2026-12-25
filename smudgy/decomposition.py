"""Hilbert-curve domain decomposition of point clouds across MPI ranks.

Particles are sorted along a Hilbert curve and split into count-balanced,
spatially compact chunks, one per rank. Arbitrary query positions are routed
to ranks using the same partition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from mpi4py import MPI

from . import execution

FloatArray = npt.NDArray[np.floating]

# Bits per axis chosen so dim * bits_per_dim <= 64 (fits in a uint64 code),
# while using as much of that budget as possible for resolution.
_DEFAULT_BITS_PER_DIM = {1: 64, 2: 32, 3: 21}


@dataclass
class ExchangeRoute:
    """How the particles moved from their input rank to their owning rank.

    Recorded by :func:`hilbert_decompose`, so that per-particle fields given in
    the input layout can follow the particles later without any sorting.

    Parameters
    ----------
    input_counts : np.ndarray
        Number of particles each rank held before the exchange, shape (size,).
    send_order : np.ndarray
        This rank's input rows grouped by destination rank, shape (n_input,).
    send_counts, recv_counts : np.ndarray
        Rows sent to / received from each rank, shape (size,).
    recv_order : np.ndarray
        Order of the received rows along the Hilbert curve, shape (n_local,).
    """

    input_counts: np.ndarray
    send_order: np.ndarray
    send_counts: np.ndarray
    recv_counts: np.ndarray
    recv_order: np.ndarray

    def apply(self, comm: MPI.Comm, rows: np.ndarray) -> np.ndarray:
        """Move `rows` (this rank's input layout) to the particles' owners.

        Collective call. Returns the rows of this rank's local particles,
        shape (n_local, ...).
        """
        received = execution._alltoallv_rows(
            comm, rows[self.send_order], self.send_counts, self.recv_counts
        )
        return received[self.recv_order]


@dataclass
class DecompositionInfo:
    """Result of :func:`hilbert_decompose`.

    Parameters
    ----------
    local_positions : np.ndarray
        This rank's particle positions, shape (n_local, D), in Hilbert order.
    local_weights : np.ndarray
        This rank's particle weights, shape (n_local,).
    local_global_indices : np.ndarray
        Original index of each local particle, shape (n_local,).
    counts : np.ndarray
        Number of particles per rank, shape (size,).
    domain_min : np.ndarray
        Lower domain bound used for the Hilbert quantization, shape (D,).
    domain_max : np.ndarray
        Upper domain bound used for the Hilbert quantization, shape (D,).
    boundary_codes : np.ndarray
        Partition boundaries along the Hilbert curve, shape (size + 1,): rank
        ``i`` owns codes in ``[boundary_codes[i], boundary_codes[i+1])``.
    route : ExchangeRoute or None
        How the particles got here, used to distribute fields added later.
        None on a single rank, where the particles keep their input order.
    """

    local_positions: np.ndarray = None
    local_weights: np.ndarray = None
    local_global_indices: np.ndarray = None
    counts: np.ndarray = None
    domain_min: np.ndarray = None
    domain_max: np.ndarray = None
    boundary_codes: np.ndarray = None
    route: ExchangeRoute = None


@dataclass
class QueryRouting:
    """Result of :func:`route_query_positions`.

    Parameters
    ----------
    local_positions : np.ndarray
        Query positions routed to this rank, shape (n_local_queries, D).
    local_global_indices : np.ndarray
        Original index of each local query point, shape (n_local_queries,).
    counts : np.ndarray
        Number of query points per rank, shape (size,).
    """

    local_positions: np.ndarray = None
    local_global_indices: np.ndarray = None
    counts: np.ndarray = None


def _quantize(
    positions: FloatArray,
    domain_min: FloatArray,
    domain_max: FloatArray,
    bits_per_dim: int,
    periodic: bool,
) -> npt.NDArray[np.uint64]:
    """Map `positions` to per-axis integer coordinates in [0, 2**bits_per_dim - 1].

    Periodic axes are wrapped modulo the domain extent (so an out-of-range
    coordinate lands at its true periodic image); non-periodic axes are
    clipped (a defensive guard against float rounding only -- no real input
    point should ever be outside its own bounding box). A degenerate axis
    (domain_max == domain_min) is quantized to 0 uniformly rather than
    dividing by zero.
    """
    domain_min = np.asarray(domain_min, dtype=np.float64)
    domain_max = np.asarray(domain_max, dtype=np.float64)
    extent = domain_max - domain_min
    positions = np.asarray(positions, dtype=np.float64)

    degenerate = extent <= 0
    safe_extent = np.where(degenerate, 1.0, extent)

    if periodic:
        rel = np.mod(positions - domain_min, safe_extent)
    else:
        rel = np.clip(positions - domain_min, 0.0, safe_extent)

    frac = np.where(degenerate, 0.0, rel / safe_extent)
    num_bins = 1 << bits_per_dim
    # frac == 1 maps to num_bins, which the clip pulls back. The bound is the
    # largest float64 below num_bins: float(num_bins - 1) equals
    # float(num_bins) for 64 bits (1D), and casting 2**64 to uint64 is
    # undefined.
    safe_max = np.nextafter(float(num_bins), 0.0)
    coords = np.clip(np.floor(frac * float(num_bins)), 0.0, safe_max).astype(np.uint64)
    return coords


def _axes_to_hilbert_transpose(
    coords: list[npt.NDArray[np.uint64]], bits_per_dim: int
) -> list[npt.NDArray[np.uint64]]:
    """Skilling (2004) AxesToTranspose, vectorized over points.

    `coords`: list of D uint64 arrays of shape (N,) with integers in
    [0, 2**bits_per_dim). Returns the Hilbert "transpose" representation
    (same shapes), linearized by `_transpose_to_index`.
    """
    x = [c.copy() for c in coords]
    dim = len(x)
    m = np.uint64(1) << np.uint64(bits_per_dim - 1)

    q = m
    while q > 1:
        p = q - np.uint64(1)
        for i in range(dim):
            has_bit = (x[i] & q) != 0
            x[0] = np.where(has_bit, x[0] ^ p, x[0])
            t = (x[0] ^ x[i]) & p
            x[0] = np.where(~has_bit, x[0] ^ t, x[0])
            x[i] = np.where(~has_bit, x[i] ^ t, x[i])
        q >>= np.uint64(1)

    for i in range(1, dim):
        x[i] = x[i] ^ x[i - 1]

    t = np.zeros_like(x[0])
    q = m
    while q > 1:
        has_bit = (x[dim - 1] & q) != 0
        t = np.where(has_bit, t ^ (q - np.uint64(1)), t)
        q >>= np.uint64(1)

    for i in range(dim):
        x[i] = x[i] ^ t

    return x


def _transpose_to_index(
    transpose: list[npt.NDArray[np.uint64]], bits_per_dim: int
) -> npt.NDArray[np.uint64]:
    """Linearize the Hilbert transpose form into a single uint64 code per point.

    Bit `b` (MSB-first) of each axis's transpose word is appended to the
    output code, axis-by-axis, for b from `bits_per_dim - 1` down to 0.
    """
    dim = len(transpose)
    code = np.zeros_like(transpose[0])
    for b in range(bits_per_dim - 1, -1, -1):
        for i in range(dim):
            bit = (transpose[i] >> np.uint64(b)) & np.uint64(1)
            code = (code << np.uint64(1)) | bit
    return code


def _quadrants_running() -> bool:
    """Whether smudgy's Quadrants runtime is initialized in this process."""
    try:
        from .backend import quadrants as qd_backend
    except ImportError:
        return False
    return qd_backend._initialized


def _use_quadrants(backend: str | None) -> bool:
    """Resolve the `backend` argument of the Hilbert helpers.

    ``"numpy"``: the numpy reference. ``"quadrants"``: Quadrants kernels (the
    runtime must be initialized). None: Quadrants if its runtime is running
    (e.g. a :class:`~smudgy.PointCloud` with the default backend), else numpy.
    Both give identical results.
    """
    if backend == "numpy":
        return False
    if backend == "quadrants":
        return True
    if backend is None:
        return _quadrants_running()
    raise ValueError(f"backend must be 'numpy', 'quadrants' or None, got {backend!r}")


def stable_argsort(codes: npt.NDArray[np.uint64]) -> npt.NDArray[np.int64]:
    """``np.argsort(codes, kind="stable")``, computed 2-3x faster.

    numpy's stable sort of 64-bit integers is a merge sort; its default
    introsort is much faster but leaves equal keys in arbitrary order. Equal
    keys (particles in the same Hilbert cell) are rare, so sort unstably and
    then restore the input order within each run of equal keys only.
    """
    order = np.argsort(codes)
    if order.size < 2:
        return order
    sorted_codes = codes[order]
    dup = sorted_codes[1:] == sorted_codes[:-1]
    if dup.any():
        in_run = np.zeros(order.size, dtype=bool)
        in_run[1:] |= dup
        in_run[:-1] |= dup
        idx = np.flatnonzero(in_run)
        run_id = np.cumsum(np.concatenate(([True], ~dup)))[idx]
        sub = order[idx]
        order[idx] = sub[np.lexsort((sub, run_id))]
    return order


def hilbert_argsort(
    codes: npt.NDArray[np.uint64], backend: str | None = None
) -> npt.NDArray[np.int64]:
    """Stable argsort of Hilbert keys (Quadrants radix sort or numpy).

    Parameters
    ----------
    codes : np.ndarray
        Hilbert keys, shape (N,), dtype uint64.
    backend : {"numpy", "quadrants"} or None, default None
        See :func:`hilbert_encode`. On archs without Quadrants' radix sort
        (CPU) numpy sorts anyway.

    Returns
    -------
    np.ndarray
        Permutation sorting `codes` stably, shape (N,).
    """
    if _use_quadrants(backend):
        from .backend.quadrants.hilbert import argsort_keys

        return argsort_keys(codes)
    return stable_argsort(codes)


def hilbert_encode(
    positions: FloatArray,
    domain_min: FloatArray,
    domain_max: FloatArray,
    periodic: bool = False,
    bits_per_dim: int | None = None,
    backend: str | None = None,
) -> npt.NDArray[np.uint64]:
    """Compute Hilbert-curve keys of positions (Skilling 2004).

    Parameters
    ----------
    positions : np.ndarray
        Positions, shape (N, D).
    domain_min, domain_max : np.ndarray
        Domain bounds used for the quantization, shape (D,).
    periodic : bool, default False
        Wrap out-of-range coordinates (True) or clip them (False).
    bits_per_dim : int, optional
        Quantization depth per axis. Defaults to the largest value fitting into
        64 bits (64, 32 and 21 for D = 1, 2, 3).
    backend : {"numpy", "quadrants"} or None, default None
        Where the keys of 2D/3D points are computed: the vectorized numpy
        reference, or one Quadrants thread per point (its runtime must be
        initialized). None picks Quadrants if its runtime is running. The
        keys are identical either way; the quantization always runs in
        numpy (float64).

    Returns
    -------
    np.ndarray
        Hilbert keys, shape (N,), dtype uint64.
    """
    dim = positions.shape[1]
    if bits_per_dim is None:
        bits_per_dim = _DEFAULT_BITS_PER_DIM[dim]

    coords = [
        _quantize(positions[:, i], domain_min[i], domain_max[i], bits_per_dim, periodic)
        for i in range(dim)
    ]

    if dim == 1:
        return coords[0]

    if _use_quadrants(backend) and bits_per_dim <= 32:
        from .backend.quadrants.hilbert import hilbert_keys

        coords_u32 = np.empty((positions.shape[0], dim), dtype=np.uint32)
        for i, c in enumerate(coords):
            coords_u32[:, i] = c
        del coords
        return hilbert_keys(coords_u32, bits_per_dim)

    transpose = _axes_to_hilbert_transpose(coords, bits_per_dim)
    return _transpose_to_index(transpose, bits_per_dim)


def _find_splitters(
    comm: MPI.Comm,
    sorted_keys: npt.NDArray[np.uint64],
    counts: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.uint64]]:
    """Cut every rank's sorted keys such that rank r ends up with ``counts[r]`` of them.

    The cuts are those of a stable sort of all ranks' keys, concatenated in
    rank order: equal keys are ordered by source rank, then by their position
    in `sorted_keys`. Only counts are communicated.

    Returns
    -------
    cuts : np.ndarray
        ``sorted_keys[cuts[r]:cuts[r + 1]]`` belongs to rank r, shape (size + 1,).
    boundary_codes : np.ndarray
        See :class:`DecompositionInfo`; identical on every rank.
    """
    max_code = np.iinfo(np.uint64).max
    # global position of the first particle of ranks 1..size-1
    starts = np.cumsum(counts)[:-1]
    occupied = starts < counts.sum()  # False: this and all later ranks are empty

    # Bisect for the key at each start: the smallest key with more than `start`
    # keys <= it. At most 64 rounds, whatever the number of particles.
    low = np.where(occupied, np.uint64(0), max_code)
    high = np.full(starts.size, max_code, dtype=np.uint64)
    n_below = np.empty(starts.size, dtype=np.int64)
    while np.any(low < high):
        mid = low + (high - low) // np.uint64(2)
        local = np.searchsorted(sorted_keys, mid, side="right").astype(np.int64)
        comm.Allreduce(local, n_below, op=MPI.SUM)
        reached = (n_below > starts) | ~occupied
        high = np.where(reached, mid, high)
        low = np.where(reached, low, mid + np.uint64(1))

    # Particles with exactly the splitter key can lie on both sides of the
    # cut: the first `starts - n_smaller` of them (in rank order) go left.
    smaller = np.searchsorted(sorted_keys, low, side="left").astype(np.int64)
    equal = np.searchsorted(sorted_keys, low, side="right").astype(np.int64) - smaller
    n_smaller = np.empty_like(smaller)
    comm.Allreduce(smaller, n_smaller, op=MPI.SUM)
    equal_before = np.zeros_like(equal)
    comm.Exscan(equal, equal_before, op=MPI.SUM)
    if comm.Get_rank() == 0:
        equal_before[:] = 0  # Exscan leaves rank 0 undefined
    cuts = smaller + np.clip(starts - n_smaller - equal_before, 0, equal)
    cuts = np.where(occupied, cuts, sorted_keys.size)

    return (
        np.concatenate(([0], cuts, [sorted_keys.size])),
        np.concatenate((np.zeros(1, np.uint64), low, np.full(1, max_code))),
    )


def _wrap_into_domain(
    positions: FloatArray, domain_min: FloatArray, domain_max: FloatArray
) -> FloatArray:
    """Wrap float32 positions into the periodic domain ``[domain_min, domain_max)``.

    Values just below the upper edge can round up to it, which scipy's
    periodic cKDTree rejects, hence the clip to the largest float32 below it.
    """
    domain_min = np.asarray(domain_min, dtype=np.float32)
    domain_max = np.asarray(domain_max, dtype=np.float32)
    wrapped = domain_min + np.mod(positions - domain_min, domain_max - domain_min)
    return np.minimum(wrapped, np.nextafter(domain_max, np.float32(0)))


def hilbert_decompose(
    comm: MPI.Comm,
    positions: FloatArray,
    weights: FloatArray,
    domain_min: FloatArray,
    domain_max: FloatArray,
    periodic: bool = False,
    backend: str | None = None,
) -> DecompositionInfo:
    """Redistribute particles into count-balanced intervals of a Hilbert curve.

    Collective call. Every rank passes the particles it holds, in any order
    and number; no rank ever sees all of them. The original index of a
    particle is its position in the concatenation of all ranks' inputs (rank
    order), and particles with equal Hilbert keys keep that order. The result
    therefore does not depend on how the particles were spread over the ranks.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator.
    positions : np.ndarray
        Positions of the particles held by this rank, shape (n_input, D).
    weights : np.ndarray
        Weights of the particles held by this rank, shape (n_input,).
    domain_min, domain_max : np.ndarray
        Domain bounds, shape (D,), identical on every rank.
    periodic : bool, default False
        Whether the domain is periodic; positions are then wrapped into it.
    backend : {"numpy", "quadrants"} or None, default None
        Where the Hilbert keys are computed and sorted; see
        :func:`hilbert_encode` and :func:`hilbert_argsort`. Same partition
        either way.

    Returns
    -------
    DecompositionInfo
        This rank's share of the point cloud and its provenance.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()
    if periodic:
        positions = _wrap_into_domain(positions, domain_min, domain_max)

    if size == 1:
        # single rank: no encode/sort/exchange, particles keep input order
        n = positions.shape[0]
        counts = np.array([n], dtype=np.int64)
        return DecompositionInfo(
            local_positions=np.ascontiguousarray(positions),
            local_weights=np.ascontiguousarray(weights),
            local_global_indices=np.arange(n, dtype=np.int64),
            counts=counts,
            domain_min=np.asarray(domain_min),
            domain_max=np.asarray(domain_max),
            boundary_codes=_partition_boundary_codes(
                np.empty(0, dtype=np.uint64), counts
            ),
        )

    input_counts = np.array(comm.allgather(positions.shape[0]), dtype=np.int64)
    counts = execution._balanced_counts(int(input_counts.sum()), size)

    codes = hilbert_encode(
        positions, domain_min, domain_max, periodic=periodic, backend=backend
    )
    send_order = hilbert_argsort(codes, backend=backend)
    codes = codes[send_order]
    cuts, boundary_codes = _find_splitters(comm, codes, counts)

    # The rows arrive grouped by source rank, i.e. by ascending original index
    # for equal keys, so a stable sort gives the global order.
    send_counts = np.diff(cuts)
    recv_counts = execution._alltoall_counts(comm, send_counts)
    codes = execution._alltoallv_rows(comm, codes, send_counts, recv_counts)
    route = ExchangeRoute(
        input_counts=input_counts,
        send_order=send_order,
        send_counts=send_counts,
        recv_counts=recv_counts,
        recv_order=hilbert_argsort(codes, backend=backend),
    )
    del codes

    first_index = int(input_counts[:rank].sum())
    global_indices = np.arange(
        first_index, first_index + positions.shape[0], dtype=np.int64
    )
    return DecompositionInfo(
        local_positions=route.apply(comm, positions),
        local_weights=route.apply(comm, weights),
        local_global_indices=route.apply(comm, global_indices),
        counts=counts,
        domain_min=np.asarray(domain_min),
        domain_max=np.asarray(domain_max),
        boundary_codes=boundary_codes,
        route=route,
    )


def hilbert_partition_and_scatter(
    comm: MPI.Comm,
    positions: FloatArray | None,
    weights: FloatArray | None,
    domain_min: FloatArray,
    domain_max: FloatArray,
    periodic: bool = False,
    root: int = 0,
    backend: str | None = None,
) -> DecompositionInfo:
    """Distribute particles held by one rank; see :func:`hilbert_decompose`.

    `root` only sends every rank an equal, unsorted chunk of its arrays,
    converted to float32 one chunk at a time. The ranks then sort and exchange
    these among themselves. The input arrays are never modified or aliased.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator.
    positions : np.ndarray or None
        All particle positions, shape (N, D); only read on ``root``.
    weights : np.ndarray or None
        All particle weights, shape (N,); only read on ``root``. None there
        means unit weights.
    domain_min, domain_max : np.ndarray
        Domain bounds, shape (D,), identical on every rank.
    periodic : bool, default False
        Whether the domain is periodic; positions are then wrapped into it.
    root : int, default 0
        Rank holding the input arrays.
    backend : {"numpy", "quadrants"} or None, default None
        See :func:`hilbert_decompose`.

    Returns
    -------
    DecompositionInfo
        This rank's share of the point cloud and its provenance.
    """
    rank, size = comm.Get_rank(), comm.Get_size()
    dtype = np.float32
    if size == 1:
        positions = np.array(positions, dtype=dtype, order="C")
        unit_weights = weights is None
        if not unit_weights:
            weights = np.array(weights, dtype=dtype, order="C")
    else:
        n, unit_weights = comm.bcast(
            (positions.shape[0], weights is None) if rank == root else None, root=root
        )
        counts = execution._balanced_counts(n, size)
        positions = execution._scatterv_rows(
            comm, positions, counts, root=root, dtype=dtype
        )
        if not unit_weights:
            weights = execution._scatterv_rows(
                comm, weights, counts, root=root, dtype=dtype
            )
    if unit_weights:
        weights = np.ones(positions.shape[0], dtype=dtype)
    return hilbert_decompose(
        comm,
        positions,
        weights,
        domain_min,
        domain_max,
        periodic=periodic,
        backend=backend,
    )


def _partition_boundary_codes(
    codes_sorted: npt.NDArray[np.uint64], counts: npt.NDArray[np.int64]
) -> npt.NDArray[np.uint64]:
    """Hilbert-code cut points, shape (size + 1,), of a count-based partition.

    `codes_sorted` (ascending) is split into per-rank chunks of `counts`.

    `boundary_codes[i]` is the code of the first element of rank `i`'s chunk;
    `boundary_codes[0]` is always 0 and `boundary_codes[size]` is always the
    maximum uint64 value, so consecutive pairs
    `[boundary_codes[i], boundary_codes[i+1])` partition the *entire* code
    space (not just codes that actually occur), including empty (zero-width)
    intervals for any rank with 0 particles. See `DecompositionInfo`.
    """
    size = counts.shape[0]
    n = codes_sorted.shape[0]
    max_code = np.iinfo(np.uint64).max
    boundary_codes = np.full(size + 1, max_code, dtype=np.uint64)
    boundary_codes[0] = 0
    if n > 0:
        starts = np.cumsum(counts)[
            :-1
        ]  # rank i's chunk starts at starts[i-1], i=1..size-1
        valid = starts < n
        clipped_starts = np.clip(starts, 0, n - 1)
        boundary_codes[1:size] = np.where(valid, codes_sorted[clipped_starts], max_code)
    return boundary_codes


def route_query_positions(
    comm: MPI.Comm,
    decomposition: DecompositionInfo,
    query_positions: FloatArray | None,
    periodic: bool = False,
    root: int = 0,
    backend: str | None = None,
) -> QueryRouting:
    """Distribute query positions to ranks using the particle partition.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator.
    decomposition : DecompositionInfo
        Domain decomposition of the point cloud.
    query_positions : np.ndarray or None
        All query positions, shape (M, D); only read on ``root``.
    periodic : bool, default False
        Whether the domain is periodic.
    root : int, default 0
        Rank holding the query positions.
    backend : {"numpy", "quadrants"} or None, default None
        Where `root` computes the Hilbert keys; see :func:`hilbert_encode`.

    Returns
    -------
    QueryRouting
        This rank's share of the query positions and their provenance.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    if size == 1:
        # single rank: every query stays here, in input order
        m = query_positions.shape[0]
        local_global_indices = np.arange(m, dtype=np.int64)
        return QueryRouting(
            local_positions=np.ascontiguousarray(query_positions),
            local_global_indices=local_global_indices,
            counts=np.array([m], dtype=np.int64),
        )

    if rank == root:
        codes = hilbert_encode(
            query_positions,
            decomposition.domain_min,
            decomposition.domain_max,
            periodic=periodic,
            backend=backend,
        )
        owning_rank = np.clip(
            np.searchsorted(decomposition.boundary_codes, codes, side="right") - 1,
            0,
            size - 1,
        )
        order = np.argsort(owning_rank, kind="stable")
        counts = np.bincount(owning_rank, minlength=size).astype(np.int64)
        positions_sorted = np.ascontiguousarray(query_positions[order])
        global_indices_sorted = np.ascontiguousarray(order.astype(np.int64))
    else:
        counts = positions_sorted = global_indices_sorted = None

    counts = comm.bcast(counts if rank == root else None, root=root)

    local_positions = execution._scatterv_rows(
        comm, positions_sorted, counts, root=root
    )
    local_global_indices = execution._scatterv_rows(
        comm, global_indices_sorted, counts, root=root
    )

    return QueryRouting(
        local_positions=local_positions,
        local_global_indices=local_global_indices,
        counts=counts,
    )
