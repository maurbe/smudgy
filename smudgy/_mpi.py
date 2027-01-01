"""``MPI`` from mpi4py, or a single-process stand-in if MPI is not available.

mpi4py is optional (``pip install "smudgy[mpi]"``). Without it, or without an MPI
library on the system, `MPI` is a stand-in whose ``COMM_WORLD`` holds one rank and
implements the communicator methods smudgy uses, so the rest of the package
needs no special case. Import `MPI` from here, never from mpi4py directly.
"""

import os
import warnings

# number of ranks, as exported by the common MPI launchers
_SIZE_ENV = (
    "OMPI_COMM_WORLD_SIZE",  # Open MPI
    "PMI_SIZE",  # MPICH, Intel MPI, MS-MPI
    "MV2_COMM_WORLD_SIZE",  # MVAPICH2
    "MPI_LOCALNRANKS",  # MPICH / Intel MPI (Hydra)
    "PALS_LOCAL_SIZE",  # HPE Cray PALS
)

_HINT = (
    "smudgy needs mpi4py and an MPI library to run on several ranks: "
    'pip install "smudgy[mpi]", see '
    "https://smudgy.readthedocs.io/en/latest/start/install.html"
)


def _env_size(names):
    """Largest rank count found in the environment variables `names` (1 if none)."""
    sizes = [1]
    for name in names:
        try:
            sizes.append(int(os.environ[name]))
        except (KeyError, ValueError):
            continue
    return max(sizes)


def _check_single_process(cause=None):
    """Refuse to run as several unconnected processes.

    Without mpi4py every process of an ``mpiexec -n 4`` job would take itself
    for rank 0 and repeat the whole calculation. Slurm only gets a warning,
    because ``srun`` also starts independent serial tasks.
    """
    if (size := _env_size(_SIZE_ENV)) > 1:
        raise ImportError(
            f"started by an MPI launcher with {size} ranks, but MPI is not "
            f"available ({cause}). {_HINT}"
        ) from cause
    if (size := _env_size(("SLURM_STEP_NUM_TASKS",))) > 1:
        warnings.warn(
            f"this Slurm step has {size} tasks, but MPI is not available: every "
            f"task runs the whole calculation on its own. {_HINT}",
            stacklevel=2,
        )


def _buffer(spec):
    """Flat view of a buffer given as ``array`` or ``[array, (counts, displs)]``."""
    return (spec[0] if isinstance(spec, list) else spec).reshape(-1)


class SerialComm:
    """Communicator of a single process (the mpi4py methods smudgy uses)."""

    def Get_rank(self):
        """Rank of this process: 0."""
        return 0

    def Get_size(self):
        """Return the number of ranks: 1."""
        return 1

    def bcast(self, obj, root=0):
        """Return `obj`."""
        return obj

    def gather(self, obj, root=0):
        """Return ``[obj]``."""
        return [obj]

    allgather = gather

    def allreduce(self, obj, op=None):
        """Return `obj`, the reduction over one rank."""
        return obj

    def _copy(self, send, recv, root=0):
        """Copy the send buffer to the receive buffer, unless the call is in place."""
        if send is not SerialMPI.IN_PLACE:
            _buffer(recv)[...] = _buffer(send)

    Alltoall = Alltoallv = Scatterv = Gatherv = _copy

    def Allreduce(self, send, recv, op=None):
        """Copy `send` to `recv`, the reduction over one rank."""
        self._copy(send, recv)

    def Reduce(self, send, recv, op=None, root=0):
        """Copy `send` to `recv`, the reduction over one rank."""
        self._copy(send, recv)


class SerialMPI:
    """The part of ``mpi4py.MPI`` smudgy uses, for a single process."""

    Comm = SerialComm
    COMM_WORLD = COMM_SELF = SerialComm()
    IN_PLACE = "IN_PLACE"
    SUM = MAX = LAND = LOR = None


try:
    from mpi4py import MPI
# RuntimeError: mpi4py's binary wheels find no MPI library on this system
except (ImportError, RuntimeError) as err:
    _check_single_process(err)
    MPI = SerialMPI

HAVE_MPI = MPI is not SerialMPI
