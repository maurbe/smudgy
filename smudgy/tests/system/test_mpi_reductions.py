"""Buffer-based MPI reductions in `smudgy.execution` (no pickling).

Checks `_reduce_sum` (Allreduce), `_reduce_sum_to_root` (Reduce) and
the row exchanges (`_scatterv_rows`, `_gatherv_rows`, `_alltoallv_rows`) against numpy references, on C-contiguous arrays, on the
``moveaxis`` views the quadrants deposition returns (reduced in place on the
contiguous base), on read-only inputs, and with a tiny chunk size that forces
the chunked path used for > 2**30-element grids. Also checks the per-rank
thread split derived from the launcher's node-local rank variables.

Run directly under MPI:
    mpiexec -n 3 python test_mpi_reductions.py

Run via pytest (the test spawns mpiexec itself):
    pytest test_mpi_reductions.py
"""

import subprocess
import sys

import numpy as np

from _mpi_launch import MPIEXEC, mpi_env, ranks_reported


def _run_under_mpi():
    from mpi4py import MPI

    from smudgy import execution
    from smudgy.backend import _node

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    def local(r, shape):
        return np.random.default_rng(100 + r).random(shape, dtype=np.float32)

    ref_grid = sum(local(r, (5, 6, 3)) for r in range(size))  # (*g, F)
    ref_w = sum(local(r, (5, 6)) for r in range(size))

    for max_count in (2**30, 7):  # 7: chunked, with a ragged last chunk
        execution._MAX_COUNT = max_count
        # deposition-like tuple: (moveaxis view (F, *g), contiguous weights)
        f, w = execution._reduce_sum(
            comm, (np.moveaxis(local(rank, (5, 6, 3)), -1, 0), local(rank, (5, 6)))
        )
        np.testing.assert_allclose(f, np.moveaxis(ref_grid, -1, 0), rtol=1e-6)
        np.testing.assert_allclose(w, ref_w, rtol=1e-6)

        # read-only input is copied, not written
        ro = local(rank, (5, 6))
        ro.flags.writeable = False
        np.testing.assert_allclose(execution._reduce_sum(comm, ro), ref_w, rtol=1e-6)

        for root in (0, size - 1):
            f, w = execution._reduce_sum_to_root(
                comm,
                (np.moveaxis(local(rank, (5, 6, 3)), -1, 0), local(rank, (5, 6))),
                root=root,
            )
            if rank == root:
                np.testing.assert_allclose(f, np.moveaxis(ref_grid, -1, 0), rtol=1e-6)
                np.testing.assert_allclose(w, ref_w, rtol=1e-6)
            else:
                assert f is None and w is None

    # row exchanges with unequal (and zero) row counts, multi-dim rows; 7
    # elements per message splits rows (6 elements) across messages
    counts = np.arange(size) * 3  # rank 0 gets no rows
    first = np.concatenate(([0], np.cumsum(counts)))
    full = np.arange(first[-1] * 6, dtype=np.float64).reshape(-1, 2, 3)
    mine = full[first[rank] : first[rank + 1]]
    for max_count in (2**30, 7):
        execution._MAX_COUNT = max_count
        for root in (0, size - 1):
            is_root = rank == root
            out = execution._gatherv_rows(comm, mine, root=root)
            if is_root:
                np.testing.assert_array_equal(out, full)
            else:
                assert out is None
            for dtype in (None, np.float32):
                got = execution._scatterv_rows(
                    comm,
                    full if is_root else None,
                    counts,
                    root=root,
                    dtype=dtype,
                )
                np.testing.assert_array_equal(got, mine)
                assert got.dtype == (dtype or np.float64)
                assert not np.shares_memory(got, full)

    # rank s sends (s + d) % 3 rows of value 10 s + d to rank d
    for row_shape, dtype in (((), np.int64), ((2, 3), np.float32), ((2,), bool)):
        send_counts = np.array([(rank + d) % 3 for d in range(size)])
        rows = np.concatenate(
            [np.full((c, *row_shape), 10 * rank + d) for d, c in enumerate(send_counts)]
        ).astype(dtype)
        recv_counts = execution._alltoall_counts(comm, send_counts)
        np.testing.assert_array_equal(
            recv_counts, [(s + rank) % 3 for s in range(size)]
        )
        expect = np.concatenate(
            [np.full((c, *row_shape), 10 * s + rank) for s, c in enumerate(recv_counts)]
        ).astype(dtype)
        got = execution._alltoallv_rows(comm, rows, send_counts, recv_counts)
        np.testing.assert_array_equal(got, expect)
        assert got.dtype == expect.dtype

    # every rank sees its node-local rank from the launcher
    local_rank, local_size = _node.node_local()
    assert local_size == size and local_rank == rank, (local_rank, local_size)
    threads = _node.cpu_threads()
    assert threads is not None and 1 <= threads <= max(1, __import__("os").cpu_count())
    print(f"OK {rank}")


def test_buffer_reductions():
    result = subprocess.run(
        [MPIEXEC, "-n", "3", sys.executable, __file__],
        capture_output=True,
        env=mpi_env(),
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    ok = ranks_reported(result.stdout, "OK")
    assert ok == {0, 1, 2}, result.stdout


if __name__ == "__main__":
    _run_under_mpi()
