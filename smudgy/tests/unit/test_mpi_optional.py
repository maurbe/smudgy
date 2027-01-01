"""smudgy without MPI: the single-process stand-in of `smudgy._mpi`."""

import os
import subprocess
import sys

import numpy as np
import pytest

from smudgy import _mpi, execution
from smudgy._mpi import _SIZE_ENV, HAVE_MPI, SerialComm, SerialMPI

COMMS = [SerialComm()] + ([_mpi.MPI.COMM_SELF] if HAVE_MPI else [])


def _run(code, block="ImportError", **env):
    """Run `code` in a new process in which importing mpi4py raises `block`."""
    head = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'mpi4py':\n"
        f"            raise {block}('no MPI here')\n"
        "sys.meta_path.insert(0, Block())\n"
    )
    clean = {k: v for k, v in os.environ.items() if k not in _SIZE_ENV}
    clean.pop("SLURM_STEP_NUM_TASKS", None)
    return subprocess.run(
        [sys.executable, "-c", head + code],
        capture_output=True,
        text=True,
        timeout=300,
        env={**clean, **env},
    )


PIPELINE = """
import numpy as np
from smudgy import PointCloud, _mpi
assert not _mpi.HAVE_MPI
rng = np.random.default_rng(3)
pc = PointCloud(rng.random((500, 3)), rng.random(500), boxsize=1.0, verbose=False, arch="cpu")
pc.compute_smoothing(num_neighbors=16, structure="covariant")
H = pc.gather_particles(pc.smoothing.smoothing_tensors)
assert H.shape == (500, 3, 3) and np.isfinite(H).all()
assert pc.size == 1 and "mpi4py" not in sys.modules
print("OK")
"""


@pytest.mark.parametrize("block", ["ImportError", "RuntimeError"])
def test_runs_without_mpi(block):
    """No mpi4py (ImportError), or mpi4py without an MPI library (RuntimeError)."""
    out = _run(PIPELINE, block)
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr


@pytest.mark.parametrize("name", _SIZE_ENV)
def test_several_ranks_without_mpi_raise(name):
    out = _run("import smudgy", **{name: "4"})
    assert out.returncode != 0
    assert "4 ranks" in out.stderr and "smudgy[mpi]" in out.stderr
    assert _run("import smudgy", **{name: "1"}).returncode == 0


def test_slurm_step_without_mpi_warns():
    out = _run("import smudgy", SLURM_STEP_NUM_TASKS="4")
    assert out.returncode == 0 and "4 tasks" in out.stderr


@pytest.mark.parametrize("comm", COMMS, ids=lambda c: type(c).__name__)
def test_exchanges_on_one_rank(comm, monkeypatch):
    """The stand-in and a real one-rank communicator give the same results."""
    if isinstance(comm, SerialComm):
        monkeypatch.setattr(execution, "MPI", SerialMPI)
    rows = np.arange(12, dtype=np.float32).reshape(4, 3)
    one = np.array([4])
    for got in (
        execution._scatterv_rows(comm, rows, one),
        execution._alltoallv_rows(comm, rows, one, one),
        execution._gatherv_rows(comm, rows),
        execution._reduce_sum(comm, rows.copy()),
        execution._reduce_sum_to_root(comm, rows.copy()),
        execution._sum_bricks(comm, (rows[None].copy(),), (0, 0), (4, 3), to_all=True)[
            0
        ][0],
    ):
        np.testing.assert_array_equal(got, rows)
        assert got.dtype == rows.dtype
    assert execution._alltoall_counts(comm, one).tolist() == [4]
    order = np.array([2, 0, 3, 1])
    full = execution._gather_to_root(comm, order, rows, 4)
    np.testing.assert_array_equal(full[order], rows)


def test_standin_covers_what_the_package_uses():
    """Every ``comm.x`` and ``MPI.x`` in the package exists on the stand-in."""
    import re
    from pathlib import Path

    for path in Path(_mpi.__file__).parent.rglob("*.py"):
        if "tests" in path.parts or path.name == "_mpi.py":
            continue
        text = path.read_text(encoding="utf-8")
        for name in re.findall(r"\bcomm\.(\w+)\(", text):
            if name not in ("Send", "Recv", "Bcast"):  # only between ranks
                assert hasattr(SerialComm, name), (path.name, name)
        if "_mpi import MPI" in text:
            for name in re.findall(r"(?<!`)\bMPI\.([A-Z]\w+)", text):
                if name not in ("Allreduce", "Reduce"):  # docstrings
                    assert hasattr(SerialMPI, name), (path.name, name)
