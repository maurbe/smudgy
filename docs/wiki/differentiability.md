# Differentiability

`smudgy` can compute the derivatives of its results with respect to its inputs: how does a map change if a particle moves, gets heavier or is smoothed more? With these gradients, `smudgy` can be part of an optimisation, a sampler or a neural network. The tutorial {doc}`from a map back to the particles <../tutorials/tutorial_gradients>` shows a complete example.

There are three ways to use it:

```{list-table}
:header-rows: 1

* - Module
  - Use it with
  - Works on
* - {py:mod}`smudgy.diff`
  - `numpy` arrays and a {py:class}`~smudgy.pointcloud.PointCloud`
  - one or several MPI ranks
* - {py:mod}`smudgy.diff.torch`
  - PyTorch: `loss.backward()`, `torch.autograd.grad`
  - one rank
* - {py:mod}`smudgy.diff.jax`
  - JAX: `jax.grad`, `jax.vjp`, `jax.jit`
  - one rank
```

All of them need the `quadrants` backend, on the CPU or a GPU.

## Try it: fit a map

Given a map, which particles produce it? Each step of the fit deposits the particles, compares the result with the target and moves every particle a little in the direction that lowers the difference. The gradient gives this direction, shown by the arrows. The code below the plots does the same with `smudgy`.

```{raw} html
<div class="smudgy-fit-demo"></div>
<noscript><p>The live demo needs JavaScript.</p></noscript>
```

With `weights` alone, the particles stay where they are and can only become lighter or heavier, so the fit stops at a higher loss.

## Values and pullbacks

The functions of {py:mod}`smudgy.diff` do the same as the methods of the point cloud with the same name, but return the result together with a function, the *pullback*:

```python
import smudgy as sm
import smudgy.diff

pc = sm.PointCloud(positions, weights, boxsize=1.0)
pc.compute_smoothing(num_neighbors=32, structure='isotropic')

density, pullback = smudgy.diff.deposit(
    pc, fields=None, averaged=False, gridnums=64,
    kernel_name='wendland_c4', structure='isotropic',
)
loss = ((density - target)**2).sum()
gradients = pullback(2 * (density - target))
gradients['positions'], gradients['weights']
```

The pullback takes the derivatives of a scalar loss $L$ with respect to the result, here $\partial L / \partial \rho = 2\,(\rho - \rho_{\rm target})$, and returns those with respect to the inputs. The argument `wrt` selects the inputs, e.g. `wrt='positions'`.

```{list-table}
:header-rows: 1

* - Function
  - Gradients with respect to
* - {py:func}`~smudgy.diff.compute_smoothing`
  - positions; weights (`covariant`)
* - {py:func}`~smudgy.diff.compute_density`
  - positions, weights
* - {py:func}`~smudgy.diff.interpolate` (all modes)
  - positions, weights, fields, query positions
* - {py:func}`~smudgy.diff.deposit`
  - positions, weights, fields
```

## PyTorch and JAX

{py:mod}`smudgy.diff.torch` and {py:mod}`smudgy.diff.jax` offer the same operations as functions of the particle arrays. There is no point cloud to set up; its options are arguments:

::::{tab-set}
:::{tab-item} PyTorch
```python
import torch
import smudgy.diff.torch as st

positions = torch.tensor(x, requires_grad=True)
target = torch.as_tensor(target)
density = st.deposit(positions, gridnums=64, boxsize=1.0, num_neighbors=32,
                     structure='isotropic', kernel_name='wendland_c4')
((density - target)**2).sum().backward()
positions.grad
```
:::
:::{tab-item} JAX
```python
import jax
import smudgy.diff.jax as sj

def loss(positions):
    density = sj.deposit(positions, gridnums=64, boxsize=1.0, num_neighbors=32,
                         structure='isotropic', kernel_name='wendland_c4')
    return ((density - target)**2).sum()

gradient = jax.jit(jax.grad(loss))(positions)
```
:::
::::

Several operations on the same particles share one neighbour search. The calculation itself runs in the runtime of `smudgy`, so the arrays pass through the memory of the host. Second derivatives, forward-mode derivatives and `torch.func` are not supported. See {doc}`installation <../start/install>` for how to install the frameworks.

## What the gradients include

A particle that moves also changes the smoothing lengths and densities of its neighbourhood. By default this is included: the gradients are *total* derivatives. `freeze_smoothing=True` (and `freeze_density=True` for the interpolation) leaves these parts out. The smoothing lengths or tensors are then inputs with their own gradient, as they are if you assign them with {py:meth}`~smudgy.pointcloud.PointCloud.set_smoothing`.

## Limits

+ **Neighbours are constant.** The gradient does not see that another particle can become the outermost neighbour. An isotropic smoothing length then has a kink, a smoothing tensor a small jump. In an optimisation, compute the smoothing again after every step.
+ **Small kernels.** For `isotropic` and `covariant` structures, particles whose kernel is narrower than `eta_crit` cells are deposited with a {ref}`sample table <anti-aliasing>`, which is constant in steps. Their gradients with respect to positions and smoothing are zero, and `smudgy` warns with their fraction. A coarser grid or more neighbours avoid this.
+ **Kernels with steps.** `ngp` and the isotropic and covariant `tophat` have no useful gradient with respect to positions. Smooth kernels, such as the Wendland kernels or `tsc`, work best. The interpolation modes `gradient`, `divergence` and `curl` contain the derivative of the kernel, which jumps at the edge for `tsc`: use a smoother kernel there.
+ **Edges.** With `extent`, particles outside get zero gradients.

## Speed

The gradients of a density or an interpolation read and write the neighbours of every particle. They are several times faster on the CPU if particles that are close in space are also close in memory. For large point clouds in random order, sort the particles once before the first step:

```python
from smudgy.decomposition import hilbert_argsort, hilbert_encode

order = hilbert_argsort(hilbert_encode(positions, positions.min(axis=0), positions.max(axis=0)))
positions, weights = positions[order], weights[order]
```

For sorted particles, the backward pass takes about 1 to 3 times as long as the forward pass without the neighbour search, which often takes the largest part of a step.

On a GPU, the input arrays (particles, neighbours, smoothing) stay in GPU memory from the forward to the backward pass, until the pullback is deleted. Do not keep pullbacks that you no longer need.

## Several MPI ranks

The functions of {py:mod}`smudgy.diff` and their pullbacks are collective calls: every rank has to make them. Gradients are ordered like `pc.positions`, and {py:meth}`~smudgy.pointcloud.PointCloud.gather_particles` collects them in the original order:

```python
density, pullback = smudgy.diff.deposit(
    pc, fields=None, averaged=False, gridnums=64,
    kernel_name='wendland_c4', structure='isotropic',
)
cotangent = 2 * (density - target) if pc.rank == 0 else None  # the map is on rank 0
gradient = pc.gather_particles(pullback(cotangent)['positions'])
```
