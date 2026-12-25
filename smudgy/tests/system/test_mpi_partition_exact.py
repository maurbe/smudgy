"""The distributed Hilbert partition against a serial sort of all particles.

`hilbert_decompose` never brings all particles together, but must give exactly
the partition of a stable argsort of all Hilbert keys, cut into equal-count
pieces: same particles, same order, same boundary codes, bit for bit, however
the particles were spread over the ranks. The reference does just that on
every rank. Also checks that fields follow the particles.

Run directly under MPI:
    mpiexec -n 3 python test_mpi_partition_exact.py numpy

Run via pytest (the test spawns mpiexec itself):
    pytest test_mpi_partition_exact.py
"""

import itertools
import subprocess
import sys

import numpy as np
import pytest

from _mpi_launch import MPIEXEC, mpi_env, ranks_reported


def _cloud(n, dim, mode):
    rng = np.random.default_rng(3)
    x = rng.random((n, dim), dtype=np.float32)
    if mode == "ties":  # few distinct positions, some on the domain edge
        x = np.floor(x * 3) / 2
    elif mode == "same":
        x[:] = 0.5
    elif mode == "corner":  # all keys equal, on the upper domain edge
        x[:] = 1.0
    elif mode == "clustered":
        x[: n // 2] = 0.5 + 1e-4 * x[: n // 2]
    return x.astype(np.float32), rng.random(n, dtype=np.float32)


def _reference(positions, weights, size, rank, domain, periodic):
    from smudgy.decomposition import _partition_boundary_codes, hilbert_encode
    from smudgy.execution import _balanced_counts

    if periodic:  # box [0, 1)
        positions = np.minimum(np.mod(positions, 1), np.nextafter(np.float32(1), 0))
        positions = positions.astype(np.float32)
    codes = hilbert_encode(positions, *domain, periodic=periodic, backend="numpy")
    order = np.argsort(codes, kind="stable")
    counts = _balanced_counts(positions.shape[0], size)
    first = int(counts[:rank].sum())
    mine = order[first : first + counts[rank]]
    boundary_codes = _partition_boundary_codes(codes[order], counts)
    return positions[mine], weights[mine], mine, counts, boundary_codes


def _uneven_split(n, size):
    """Row ranges giving most rows to the last rank and none to the first."""
    edges = np.array([0] + [n * r // (3 * size) for r in range(size - 1)] + [n])
    return edges


def _check_partitions(comm, backend):
    from smudgy.decomposition import hilbert_decompose, hilbert_partition_and_scatter

    rank, size = comm.Get_rank(), comm.Get_size()
    ns = (0, 1, size - 1, size, 37, 5000)
    modes = ("uniform", "ties", "same", "corner", "clustered")
    cases = itertools.product((1, 2, 3), modes, ns, (0, 1))
    # more ranks than cores on small machines: keep it short. MS-MPI is over 10x
    # slower than MPICH there, already with 5 ranks on the CI runners.
    if size > 5 or (size == 5 and sys.platform == "win32"):
        cases = itertools.product((3,), modes, (size - 1, 5000), (0,))
    for dim, mode, n, periodic in cases:
        x, w = _cloud(n, dim, mode)
        domain = np.zeros(dim, np.float32), np.ones(dim, np.float32)
        expect = _reference(x, w, size, rank, domain, periodic)

        first, last = _uneven_split(n, size)[rank : rank + 2]
        on_root = (x, w) if rank == 0 else (None, None)
        for info, field in (
            (
                hilbert_partition_and_scatter(
                    comm, *on_root, *domain, periodic=periodic, backend=backend
                ),
                None,
            ),
            (
                hilbert_decompose(
                    comm,
                    x[first:last],
                    w[first:last],
                    *domain,
                    periodic=periodic,
                    backend=backend,
                ),
                np.stack([w, 2 * w], axis=1)[first:last],
            ),
        ):
            got = (
                info.local_positions,
                info.local_weights,
                info.local_global_indices,
                info.counts,
                info.boundary_codes,
            )
            for name, a, b in zip(("x", "w", "index", "counts", "codes"), got, expect):
                where = f"{name} {backend} {dim=} {mode} {n=} {periodic=}"
                np.testing.assert_array_equal(a, b, err_msg=where, strict=True)
            if field is not None:
                np.testing.assert_array_equal(
                    info.route.apply(comm, field),
                    np.stack([expect[1], 2 * expect[1]], axis=1),
                )


def _check_splitters(comm):
    """Arbitrary 64-bit keys, extremes included, unevenly spread over the ranks."""
    from smudgy.decomposition import _find_splitters, _partition_boundary_codes
    from smudgy.execution import _balanced_counts

    rank, size = comm.Get_rank(), comm.Get_size()
    top = np.iinfo(np.uint64).max
    rng = np.random.default_rng(0)
    for keys in (
        rng.integers(0, top, size=501, dtype=np.uint64, endpoint=True),
        np.repeat(np.array([0, top, 7, top - np.uint64(1)], dtype=np.uint64), 11),
        np.zeros(20, dtype=np.uint64),
        np.full(20, top, dtype=np.uint64),
        np.array([top], dtype=np.uint64),
    ):
        edges = _uneven_split(keys.size, size)
        counts = _balanced_counts(keys.size, size)
        owner = np.empty(keys.size, dtype=np.int64)
        order = np.argsort(keys, kind="stable")
        owner[order] = np.repeat(np.arange(size), counts)

        mine = slice(edges[rank], edges[rank + 1])
        local_order = np.argsort(keys[mine], kind="stable")
        cuts, boundary_codes = _find_splitters(comm, keys[mine][local_order], counts)
        np.testing.assert_array_equal(
            np.repeat(np.arange(size), np.diff(cuts)), owner[mine][local_order]
        )
        np.testing.assert_array_equal(
            boundary_codes, _partition_boundary_codes(keys[order], counts), strict=True
        )


def _run_under_mpi():
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    backend = sys.argv[1]
    if backend == "quadrants":
        from smudgy.backend.quadrants import init

        init()
    else:
        _check_splitters(comm)
    _check_partitions(comm, backend)
    print(f"OK {comm.Get_rank()}")


@pytest.mark.parametrize(
    "n_ranks,backend",
    [(2, "numpy"), (3, "numpy"), (5, "numpy"), (8, "numpy")]
    + [(2, "quadrants"), (4, "quadrants")],
)
def test_partition_matches_serial_sort(n_ranks, backend):
    result = subprocess.run(
        [MPIEXEC, "-n", str(n_ranks), sys.executable, __file__, backend],
        capture_output=True,
        env=mpi_env(),
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert ranks_reported(result.stdout, "OK") == set(range(n_ranks))


if __name__ == "__main__":
    _run_under_mpi()
