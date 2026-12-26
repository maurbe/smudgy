Differentiation
===============

.. automodule:: smudgy.diff

.. autofunction:: smudgy.diff.compute_smoothing

.. autofunction:: smudgy.diff.compute_density

.. autofunction:: smudgy.diff.interpolate

.. autofunction:: smudgy.diff.deposit

PyTorch
-------

.. automodule:: smudgy.diff.torch
   :members: compute_smoothing, compute_density, interpolate, deposit, clear_cache

JAX
---

.. automodule:: smudgy.diff.jax

The functions and their arguments are the same as in :mod:`smudgy.diff.torch`,
with JAX arrays instead of tensors.
