"""Finite-difference reference for checking gradients."""

import numpy as np


def directional_derivative(loss, x, direction, step):
    """Fourth-order central difference of `loss` at `x` along `direction`.

    Compare with ``np.sum(gradient * direction)``. smudgy computes in float32,
    so `step` cannot be tiny: rounding errors grow as 1 / step. A displacement
    of a few percent of a cell (positions) or of the typical value (weights,
    fields) works well.

    Parameters
    ----------
    loss : callable
        Function of an array like `x`, returning a float.
    x, direction : array_like
        Point and direction, same shape.
    step : float
        Displacement in units of `direction`.

    Returns
    -------
    float
        Estimate of ``d loss(x + s * direction) / ds`` at ``s = 0``.

    """
    x = np.asarray(x, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)

    def central(s):
        return (loss(x + s * direction) - loss(x - s * direction)) / (2.0 * s)

    return float((4.0 * central(step) - central(2.0 * step)) / 3.0)
