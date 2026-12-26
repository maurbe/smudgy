"""Reverse-mode derivatives of smudgy's operations.

Every function runs the usual forward operation and returns
``value, pullback``: ``pullback(cotangent)`` takes the derivatives of a scalar
loss with respect to `value` and returns those with respect to the inputs.
:mod:`smudgy.diff.jax` and :mod:`smudgy.diff.torch` have the same operations as
JAX and PyTorch functions.

Speed: every particle reads and writes its neighbours, so particles that are
close in space should be close in memory. For large clouds in random order,
sort them once before the first call. This makes the density and interpolation
gradients several times faster, and the neighbour search faster too::

    from smudgy.decomposition import hilbert_argsort, hilbert_encode

    order = hilbert_argsort(hilbert_encode(x, x.min(axis=0), x.max(axis=0)))
    x, m, fields = x[order], m[order], fields[order]

On several MPI ranks (which sort the particles by themselves), all functions
and pullbacks are collective calls. Per-particle values, cotangents and
gradients hold this rank's particles, in the order of ``pc.positions``;
``pc.gather_particles(gradient)`` collects them in the original order. The
loss is a single number: with rank-local values, the sum over the ranks.
"""

from .density import compute_density
from .deposition import deposit
from .interpolation import interpolate
from .smoothing import compute_smoothing

__all__ = ["compute_density", "compute_smoothing", "deposit", "interpolate"]
