# Quick Start

Welcome to the `smudgy` documentation!

`smudgy` is a high-performance Python package for smoothing, interpolation, and grid deposition of point-cloud data -- lightning fast, scalable and memory-efficient.

Whether you’re working on a laptop or an HPC cluster, `smudgy` is built to make efficient use of your hardware. It leverages the [Quadrants](https://github.com/Genesis-Embodied-AI/quadrants) programming language for automatic CPU and GPU parallelization, and can seamlessly scale to multiple nodes using MPI through [mpi4py](https://mpi4py.github.io/mpi4py/stable/html/index.html).

A typical workflow may look like this:

```python
import numpy as np
import smudgy as sm

N = 10_000
boxsize = 1.0

positions = np.random.uniform(0, boxsize, (N, 3))
masses = np.ones(N)
velocity = np.random.normal(size=(N, 3))

pc = sm.PointCloud(
    positions=positions,
    weights=masses,
    boxsize=boxsize,
    backend="quadrants", arch="gpu",
)
pc.add_fields("velocity", velocity)

pc.global_setup(
    num_neighbors=32,
    structure="covariant",
    kernel_name="cubic_spline",
)
pc.compute_smoothing()  # smoothing tensors from the 32 nearest neighbours

# mass-weighted mean velocity and mass map on a 128^3 grid
v, m = pc.deposit("velocity", averaged=True, gridnums=128, return_weights=True)

if pc.rank == 0:
    print(v.shape)  # (3, 128, 128, 128)
    print(m.shape)  # (128, 128, 128)
```

To launch the same script on 8 MPI ranks (e.g. on an HPC cluster), run:

```bash
srun -n 8 python3 my_script.py
# or, with a generic MPI installation
mpiexec -n 8 python3 my_script.py
```

The script itself needs no changes: the particles are split across the ranks automatically, and the deposited grids arrive on rank 0 (the other ranks receive `None`, hence the `pc.rank` check). See {doc}`backends <../wiki/backend>` for details.
