"""smudgy's operations as PyTorch functions (needs ``torch``).

Functions of the particle tensors that work with ``loss.backward()`` and
``torch.autograd.grad``::

    import torch
    import smudgy.diff.torch as st

    positions = torch.tensor(x, requires_grad=True)
    rho = st.deposit(
        positions, gridnums=64, boxsize=1.0, num_neighbors=32,
        structure="isotropic", kernel_name="wendland_c4",
    )
    ((rho - target) ** 2).sum().backward()
    positions.grad

There is no :class:`~smudgy.PointCloud` to set up: its options are arguments
here. Several operations on the same particles in one step share one neighbour
search. For this, the last two point clouds are kept in memory;
:func:`clear_cache` frees them.

The gradients are those of :mod:`smudgy.diff`: total derivatives, including the
smoothing and the densities. The computation runs in smudgy's own runtime, on
the device chosen with ``smudgy.backend.quadrants.init(arch=...)``, and the
tensors pass through the host. Results are float32, on the device of
`positions`. Not supported: second derivatives, ``torch.func``, and several MPI
ranks.

If the import stops with "OMP: Error #15" (macOS), numpy from conda and torch
from pip bring their own OpenMP library each: install both from the same source.
"""

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from . import _functional
from ._functional import clear_cache

__all__ = [
    "clear_cache",
    "compute_density",
    "compute_smoothing",
    "deposit",
    "interpolate",
]


def _to_numpy(tensor):
    return tensor.detach().to("cpu", torch.float32).numpy()


class _Call(torch.autograd.Function):
    """One operation of :mod:`._functional`; `names` are those of the `tensors`."""

    @staticmethod
    def forward(ctx, operation, options, names, device, *tensors):
        given = dict(zip(names, tensors))
        arrays = {
            name: None if tensor is None else _to_numpy(tensor)
            for name, tensor in given.items()
        }
        needed = ctx.needs_input_grad[4:]
        wrt = tuple(name for name, need in zip(names, needed) if need)
        if wrt:
            value, ctx.pullback = _functional.differentiate(
                operation, options, wrt, arrays
            )
            ctx.like = {name: (given[name].dtype, given[name].device) for name in wrt}
            ctx.names = names
        else:
            value = _functional.evaluate(operation, options, arrays)
        if isinstance(value, tuple):
            return tuple(torch.from_numpy(part).to(device) for part in value)
        return torch.from_numpy(value).to(device)

    @staticmethod
    @once_differentiable
    def backward(ctx, *cotangents):
        cotangents = tuple(_to_numpy(c) for c in cotangents)
        grads = ctx.pullback(cotangents[0] if len(cotangents) == 1 else cotangents)
        grads = {
            name: torch.from_numpy(np.ascontiguousarray(grads[name])).to(
                dtype=dtype, device=device
            )
            for name, (dtype, device) in ctx.like.items()
        }
        return (None,) * 4 + tuple(grads.get(name) for name in ctx.names)


def _apply(operation, arrays, options, *_shapes):
    device = arrays["positions"].device
    return _Call.apply(operation, options, tuple(arrays), device, *arrays.values())


_operations = _functional.Operations(torch.as_tensor, _apply)
compute_smoothing = _operations.compute_smoothing
compute_density = _operations.compute_density
interpolate = _operations.interpolate
deposit = _operations.deposit
