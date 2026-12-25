"""Reverse-mode derivatives of smudgy's operations.

Every function runs the usual forward operation and returns
``value, pullback``: ``pullback(cotangent)`` takes the derivatives of a scalar
loss with respect to `value` and returns those with respect to the inputs.
"""

from .density import compute_density
from .deposition import deposit
from .interpolation import interpolate

__all__ = ["compute_density", "deposit", "interpolate"]
