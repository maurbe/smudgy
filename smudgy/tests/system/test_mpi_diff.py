"""Multi-rank tests of smudgy.diff: the gradients of several ranks equal those of one.

The single-rank gradients are checked against finite differences in the unit
tests. Every operation runs on identical input at 1 and at several ranks; the
gradients are gathered into the original particle order and compared.

Run directly under MPI:
    mpiexec -n 3 python test_mpi_diff.py <out.npz> isotropic 1

Run via pytest (the test spawns mpiexec itself):
    pytest test_mpi_diff.py
"""

import subprocess
import sys

import numpy as np
import pytest

from _mpi_launch import MPIEXEC, mpi_env, ranks_reported

BOX = np.array([1.0, 1.2, 0.9])
K = 16
N, M = 1500, 400


def _run_under_mpi(out_path, structure, periodic):
    import smudgy
    import smudgy.diff

    rng = np.random.default_rng(5)
    x = (rng.random((N, 3)) * BOX).astype(np.float32)
    x[: N // 3] = 0.3 * x[: N // 3] + 0.1  # a dense clump: uneven ranks
    m = rng.uniform(0.5, 1.5, N).astype(np.float32)
    f = rng.normal(1.0, 0.5, (N, 2)).astype(np.float32)
    queries = (rng.random((M, 3)) * BOX).astype(np.float32)

    pc = smudgy.PointCloud(
        x, m, boxsize=BOX if periodic else None, verbose=False, arch="cpu"
    )
    pc.add_fields("f", f)
    pc.add_fields("v", np.random.default_rng(6).normal(size=(N, 3)).astype(np.float32))
    rank, results = pc.rank, {}

    def cotangent(shape, seed=0):
        return np.random.default_rng(seed).normal(size=shape).astype(np.float32)

    def store(name, grads, gather=None):
        for key, grad in grads.items():
            collect = pc.gather_queries if key == "query_positions" else None
            collect = collect or gather or pc.gather_particles
            full = collect(np.asarray(grad))
            if rank == 0:
                assert full.dtype == np.float32
                results[f"{name}/{key}"] = full

    mine = pc.decomposition.local_global_indices
    diff = smudgy.diff
    options = dict(volume_preserving=True) if structure == "covariant" else {}
    smoothing, pullback = diff.compute_smoothing(pc, K, structure, **options)
    store("smoothing", pullback(cotangent((N, *smoothing.shape[1:]))[mine]))

    kernel = "tsc" if structure == "separable" else "wendland_c4"
    if structure != "separable":
        args = dict(kernel_name=kernel, structure=structure)
        for freeze in (False, True):
            _, pullback = diff.compute_density(pc, freeze_smoothing=freeze, **args)
            store(f"density {freeze}", pullback(cotangent(N)[mine]))

        for freeze in (False, True):
            args = dict(
                structure=structure, freeze_smoothing=freeze, freeze_density=freeze
            )
            _, pullback = diff.interpolate(pc, "f", **args)
            store(f"interpolate {freeze}", pullback(cotangent((N, 2))[mine]))
            # read on rank 0 only
            value, pullback = diff.interpolate(
                pc, "f", queries if rank == 0 else None, **args
            )
            theirs = pc.query_routing.local_global_indices
            grads = pullback(cotangent((M, 2))[theirs])
            store(f"queries {freeze}", grads)
            store(f"queries {freeze}", {"value": value}, pc.gather_queries)

        for mode in ("gradient", "divergence", "curl"):
            value, pullback = diff.interpolate(
                pc, "v", queries if rank == 0 else None, mode=mode, structure=structure
            )
            theirs = pc.query_routing.local_global_indices
            store(mode, pullback(cotangent((M, *value.shape[1:]))[theirs]))

    # the whole box; a corner without particles of most ranks; planes
    full = None if periodic else [[0, b] for b in BOX]
    tilted = [[1, 0, 0], [0, 0.8, 0.6]]
    geometries = {
        "box": dict(gridnums=(8, 9, 7), extent=full),
        "corner": dict(gridnums=6, extent=[[0.1, 0.35]] * 3),
        "plane": dict(gridnums=(8, 9), extent=full, plane_projection=[0, 1]),
        "fixed": dict(gridnums=9, extent=full, adaptive=False, kernel_name="tsc"),
    }
    if structure != "separable":
        geometries["tilted"] = dict(
            gridnums=7, extent=[[-0.4, 0.4]] * 2, plane_projection=tilted
        )
        geometries["tilted"]["plane_center"] = BOX / 2
    for name, geometry in geometries.items():
        args = dict(averaged=[True, False], return_weights=True, **geometry)
        if name != "fixed":
            args.update(kernel_name=kernel, structure=structure, eta_crit=1.0)
        receivers = {"first": (0, True), "last": (pc.size - 1, True), "all": (0, False)}
        for receiver, (root, to_root) in receivers.items():
            value, pullback = diff.deposit(
                pc, "f", root=root, gather_to_root=to_root, **args
            )
            holds = rank == root or not to_root
            assert (value[0] is not None) == holds
            grid = np.broadcast_to(geometry["gridnums"], 3 - ("plane" in str(geometry)))
            cot = cotangent((2, *grid)), cotangent(tuple(grid), 1)
            grads = pullback(cot if holds else None)
            store(f"deposit {name} {receiver}", grads)

    # smoothing lengths from another neighbour search than the density
    if structure == "isotropic":
        pc.find_neighbors(num_neighbors=24)
        pc.compute_smoothing(num_neighbors=24, structure="covariant")
        _, pullback = diff.compute_density(pc, kernel, structure)
        store("density mixed", pullback(cotangent(N)[mine]))
        pc.find_neighbors(num_neighbors=K)

    # a wrong cotangent on one rank must raise on all of them
    _, pullback = diff.compute_smoothing(pc, K, structure)
    n_wrong = pc.positions.shape[0] + (rank == pc.size - 1)
    with pytest.raises(ValueError, match="cotangent of the smoothing"):
        pullback(np.zeros((n_wrong, *smoothing.shape[1:])))
    _, pullback = diff.deposit(
        pc, None, False, 8, extent=full, adaptive=False, kernel_name="tsc"
    )
    with pytest.raises(ValueError, match="cotangent of the weights grid"):
        pullback(np.zeros((8, 8)))

    if rank == 0:
        np.savez(out_path, **results)
    print(f"RANK {rank} DONE", flush=True)


def _mpiexec(n_ranks, args, timeout=120):
    result = subprocess.run(
        [MPIEXEC, "-n", str(n_ranks), sys.executable, __file__, *args],
        capture_output=True,
        env=mpi_env(),
        text=True,
        timeout=timeout,
    )
    assert result.returncode == 0, result.stderr
    assert ranks_reported(result.stdout) == set(range(n_ranks)), result.stderr


@pytest.mark.parametrize("periodic", ["1", "0"])
@pytest.mark.parametrize("structure", ["isotropic", "covariant", "separable"])
def test_gradients_match_single_rank(tmp_path, structure, periodic):
    paths = {n: str(tmp_path / f"{n}.npz") for n in (1, 2, 4)}
    for n_ranks, path in paths.items():
        _mpiexec(n_ranks, [path, structure, periodic])
    expected = np.load(paths[1])
    for n_ranks in (2, 4):
        got = np.load(paths[n_ranks])
        assert set(got.files) == set(expected.files)
        for name in expected.files:
            scale = np.abs(expected[name]).max()
            assert scale > 0, name
            np.testing.assert_allclose(
                got[name], expected[name], rtol=0, atol=5e-6 * scale, err_msg=name
            )


if __name__ == "__main__":
    _run_under_mpi(sys.argv[1], sys.argv[2], sys.argv[3] == "1")
