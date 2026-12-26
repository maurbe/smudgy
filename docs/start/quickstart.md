# Quick Start

`smudgy` is a high-performance Python package for differentiable smoothing, interpolation, and grid deposition of point-cloud data -- lightning fast, scalable and memory-efficient.

Whether you’re working on a laptop or an HPC cluster, `smudgy` is built to make efficient use of your hardware. It leverages the [Quadrants](https://github.com/Genesis-Embodied-AI/quadrants) programming language for automatic CPU and GPU parallelization, and can seamlessly scale to multiple nodes using MPI through [mpi4py](https://mpi4py.github.io/mpi4py/stable/html/index.html).

```bash
pip install smudgy
```

`smudgy` needs an MPI library on your system first, see {doc}`install`.

## Three things it does

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Smooth
:img-top: figures/quickstart_smooth.png
:img-alt: A covariant kernel stretched along a filament of particles, from the smoothing tutorial
:link: ../tutorials/tutorial_smoothing
:link-type: doc

Adaptive smoothing lengths or tensors from each particle's nearest neighbours.
{py:meth}`~smudgy.pointcloud.PointCloud.compute_smoothing`
:::

:::{grid-item-card} Interpolate
:img-top: figures/quickstart_interpolate.jpg
:img-alt: Interpolated pressure and streamlines of the Taylor-Green vortex
:link: ../tutorials/interpolation/interpolation_2d
:link-type: doc

Fields, gradients, divergence and curl at any query positions.
{py:meth}`~smudgy.pointcloud.PointCloud.interpolate`
:::

:::{grid-item-card} Deposit
:img-top: figures/quickstart_deposit.jpg
:img-alt: Projected dark matter, gas and stars of a TNG50 box, from the showcase
:link: ../tutorials/tutorial_showcase
:link-type: doc

Mass maps and weight-averaged fields on 1D, 2D and 3D grids.
{py:meth}`~smudgy.pointcloud.PointCloud.deposit`
:::
::::

Every operation is {doc}`differentiable <../wiki/differentiability>` and plugs directly into [PyTorch](https://pytorch.org) and [JAX](https://docs.jax.dev): use {py:mod}`smudgy.diff.torch` or {py:mod}`smudgy.diff.jax` like any other function in your model, and gradients flow through it with `loss.backward()` or `jax.grad`.

## Try it in your browser

Place particles, change the structure, kernel and number of neighbours, and watch the deposited mass map update. The code below the controls reproduces the picture with `smudgy`.

```{raw} html
<div class="smudgy-demo"></div>
<noscript><p>The live demo needs JavaScript.</p></noscript>
```

## Your first script

A typical workflow has four steps. The numbers in the code match the steps on the right; underlined parameters open a short description.

::::{grid} 1 1 2 2
:gutter: 3
:class-container: smudgy-steps

:::{grid-item}
:columns: 12 12 7 7

```python
import numpy as np
import smudgy as sm

# 1 particles, masses and a velocity field
N, boxsize = 10_000, 1.0
positions = np.random.uniform(0, boxsize, (N, 3))
masses = np.ones(N)
velocity = np.random.normal(size=(N, 3))

pc = sm.PointCloud(
    positions=positions,
    weights=masses,
    boxsize=boxsize,
    backend="quadrants",
    arch="gpu",
)
pc.add_fields("velocity", velocity)

# 2 shared parameters
pc.global_setup(
    num_neighbors=32,
    structure="covariant",
    kernel_name="cubic_spline",
)

# 3 smoothing tensors from 32 neighbours
pc.compute_smoothing()

# 4 mean velocity and mass on a 128^3 grid
v, m = pc.deposit(
    "velocity",
    averaged=True,
    gridnums=128,
    return_weights=True,
)

if pc.rank == 0:
    print(v.shape)  # (3, 128, 128, 128)
    print(m.shape)  # (128, 128, 128)
```

:::

:::{grid-item}
:columns: 12 12 5 5

1. **Build a {py:class}`~smudgy.pointcloud.PointCloud`**

   Positions of shape `(N, d)`, optional weights (e.g. masses) and a `boxsize` for periodic boundaries. Attach fields by name with {py:meth}`~smudgy.pointcloud.PointCloud.add_fields`.

2. **Set the shared parameters**

   {py:meth}`~smudgy.pointcloud.PointCloud.global_setup` sets `structure`, `kernel_name` and `num_neighbors` once; every later call uses them.

3. **Compute the smoothing**

   {py:meth}`~smudgy.pointcloud.PointCloud.compute_smoothing` finds the nearest neighbours automatically, then the smoothing lengths or tensors.

4. **Deposit or interpolate**

   Here {py:meth}`~smudgy.pointcloud.PointCloud.deposit` gives the mass-weighted mean velocity and the mass map on a $128^3$ grid.

:::
::::

## Run it on many ranks

The script itself needs no changes. Launch it on, say, 8 MPI ranks:

::::{tab-set}
:::{tab-item} Slurm
```bash
srun -n 8 python3 my_script.py
```
:::
:::{tab-item} Generic MPI
```bash
mpiexec -n 8 python3 my_script.py
```
:::
::::

:::{note}
The particles are split across the ranks automatically, and the deposited grids arrive on rank 0. The other ranks receive `None`, hence the `pc.rank` check. See {doc}`backends <../wiki/backend>` for details.
:::

## Where to go next

- {doc}`../wiki/overview`: the {py:class}`~smudgy.pointcloud.PointCloud` class, kernels, smoothing and the main parameters.
- {doc}`../wiki/kernel_structures`: which kernel and structure to pick, and why.
- Tutorials: {doc}`interpolation <../tutorials/tutorial_interpolation>`, {doc}`deposition <../tutorials/tutorial_deposition>` and {doc}`exploring kernels <../tutorials/tutorial_exploring_kernels>`.
- {doc}`../api/pointcloud`: the full API reference.
