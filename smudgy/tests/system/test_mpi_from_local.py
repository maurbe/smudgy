"""`PointCloud.from_local`: every rank passes its own particles.

The same cloud, split unevenly over the ranks (some without any particles),
must give the same partition, fields, densities and deposited grid as the
constructor that reads everything on rank 0. Bad input on a single rank must
raise on every rank instead of hanging the others.

Run directly under MPI:
    mpiexec -n 3 python test_mpi_from_local.py

Run via pytest (the test spawns mpiexec itself):
    pytest test_mpi_from_local.py
"""

import subprocess
import sys

import numpy as np
import pytest

from _mpi_launch import MPIEXEC, mpi_env, ranks_reported


def _raises(match, call):
    with pytest.raises(ValueError, match=match):
        call()


def _check_same_as_constructor(rank, size, periodic):
    from smudgy import PointCloud

    rng = np.random.default_rng(1)
    n, dim = 1500, 3
    # not wrapped, so the periodic wrapping is covered too
    x = rng.uniform(-0.3 if periodic else 0.0, 1.0, (n, dim))
    w, f, v = rng.uniform(0.5, 1.5, n), rng.random(n), rng.random((n, 3))
    x_before = x.copy()
    kwargs = {"boxsize": 1.0 if periodic else None, "verbose": False, "arch": "cpu"}

    # rank 0 holds nothing, the last rank most particles
    edges = [0] + [n * r // (3 * size) for r in range(size - 1)] + [n]
    if size == 1:
        edges = [0, n]
    mine = slice(edges[rank], edges[rank + 1])

    a = PointCloud(x, weights=w, **kwargs)
    b = PointCloud.from_local(x[mine], weights=w[mine], **kwargs)
    a.add_fields(["f", "v"], [f, v] if rank == 0 else None)
    b.add_fields(["f", "v"], [f[mine], v[mine]])
    np.testing.assert_array_equal(x, x_before)

    same = np.testing.assert_array_equal
    for name in ("local_global_indices", "counts", "boundary_codes"):
        same(getattr(a.decomposition, name), getattr(b.decomposition, name))
    for name in ("domain_min", "domain_max"):
        same(getattr(a.decomposition, name), getattr(b.decomposition, name))
    index = b.decomposition.local_global_indices
    for name, full in (("weights", w), ("f", f), ("v", v)):
        same(getattr(a, name), getattr(b, name))
        same(getattr(b, name), full[index].astype(np.float32))
    same(a.positions, b.positions)

    full = b.get("v")  # original order: concatenated rank inputs
    if rank == 0:
        same(full, v.astype(np.float32))

    grids = []
    for pc in (a, b):
        pc.global_setup(
            structure="isotropic", num_neighbors=16, kernel_name="cubic_spline"
        )
        pc.compute_smoothing()
        pc.compute_density()
        grids.append(
            pc.deposit(
                "v",
                averaged=False,
                gridnums=12,
                extent=None if periodic else [[0.0, 1.0]] * 3,
            )
        )
    same(a.smoothing.smoothing_lengths, b.smoothing.smoothing_lengths)
    np.testing.assert_allclose(
        a.smoothing.density_isotropic, b.smoothing.density_isotropic, rtol=1e-6
    )
    if rank == 0:
        # threads sum float32 grids in varying order: not bit-identical
        np.testing.assert_allclose(grids[0], grids[1], rtol=1e-4)

    # unit weights by default
    unit = PointCloud.from_local(x[mine], **kwargs)
    same(unit.weights, np.ones(index.size))


def _check_errors(rank, size):
    from smudgy import PointCloud

    last = rank == size - 1
    x = np.random.default_rng(rank).random((10, 3))
    make = PointCloud.from_local
    kwargs = {"verbose": False, "backend": "numpy"}

    _raises("shape", lambda: make(x[:, 0] if last else x, **kwargs))
    _raises("weights", lambda: make(x, weights=np.ones(3 if last else 10), **kwargs))
    _raises("float", lambda: make([["a", "b"]] if last else x, **kwargs))
    _raises("positive", lambda: make(x, boxsize=-1.0 if last else 1.0, **kwargs))
    _raises("at least one", lambda: make(np.empty((0, 3)), **kwargs))
    if size > 1:
        _raises("same dim", lambda: make(x[:, :2] if last else x, **kwargs))
        _raises("same 'boxsize'", lambda: make(x, boxsize=2.0 + last, **kwargs))

    pc = make(x, **kwargs)
    _raises("Length of 'f'", lambda: pc.add_fields("f", np.ones(9 if last else 10)))
    _raises("Length of 'f'", lambda: pc.add_fields("f", 1.0 if last else np.ones(10)))
    _raises("one array per name", lambda: pc.add_fields(["f", "g"], [x[:, 0]]))
    if size > 1:
        _raises(
            "same number of components",
            lambda: pc.add_fields("f", x if last else x[:, 0]),
        )
    assert not hasattr(pc, "f")


def _run_under_mpi():
    from mpi4py import MPI

    rank, size = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
    _check_errors(rank, size)
    for periodic in (True, False):
        _check_same_as_constructor(rank, size, periodic)
    print(f"OK {rank}")


@pytest.mark.parametrize("n_ranks", [1, 2, 3, 5])
def test_from_local(n_ranks):
    result = subprocess.run(
        [MPIEXEC, "-n", str(n_ranks), sys.executable, __file__],
        capture_output=True,
        env=mpi_env(),
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert ranks_reported(result.stdout, "OK") == set(range(n_ranks))


if __name__ == "__main__":
    _run_under_mpi()
