"""Kernel derivatives used by smudgy.diff against finite differences.

Checks ``gradient`` against ``evaluate`` for every radial kernel (also
projected), ``curvature`` against ``gradient``, and the separable antiderivative ``F_1d`` against ``evaluate_1d``
(the derivative of a separable cell integral is a difference of kernel values).
"""

import numpy as np
import pytest
import quadrants as qd

from smudgy.backend.kernel_table import SEPARABLE, SPHERICAL
from smudgy.backend.quadrants.kernels import (
    create_separable_kernel,
    create_spherical_kernel,
)

# kinks inside the support or at its edge (q / support), where the derivative
# is one-sided
KINKS = {"tsc": (0.0, 1.0), "gaussian": (1.0,), "tophat": (0.0, 1.0)}


def _tabulate(fn, q, dim):
    """fn(q, dim) for an array of q, evaluated in Quadrants."""

    @qd.kernel
    def run(
        q: qd.types.ndarray(dtype=qd.f32, ndim=1),
        out: qd.types.ndarray(dtype=qd.f32, ndim=1),
    ):
        for i in range(q.shape[0]):
            out[i] = fn(q[i], dim)

    out = np.zeros(q.size, np.float32)
    run(q.astype(np.float32), out)
    return out.astype(np.float64)


def _finite_difference(fn, q, dim, step):
    """Fourth-order central difference, with the displacements float32 realises."""
    result = np.zeros(q.size)
    for s, coefficient in ((step, 4.0 / 3.0), (2 * step, -1.0 / 3.0)):
        up, down = (q + s).astype(np.float32), (q - s).astype(np.float32)
        spacing = up.astype(np.float64) - down.astype(np.float64)
        slope = (_tabulate(fn, up, dim) - _tabulate(fn, down, dim)) / spacing
        result += coefficient * slope
    return result


def _points(name, support, step):
    q = np.linspace(3 * step, 1.05 * support, 301)
    for kink in KINKS.get(name, ()):
        q = q[np.abs(q - kink * support) > 2.5 * step]
    return q


@pytest.mark.parametrize("dim", [1, 2, 3, "projected"])
@pytest.mark.parametrize("name", list(SPHERICAL))
def test_radial_gradient(name, dim):
    projected = dim == "projected"
    if projected and name == "tophat":
        pytest.skip("infinite slope at the edge; tophat has no position gradient")
    dim = 2 if projected else dim
    spec = create_spherical_kernel(name, projected=projected)
    step = 4e-3 * spec.support
    q = _points(name, spec.support, step)
    if projected and name == "tsc":
        # F ~ q^2 ln(q) near 0: the slope of the interpolation table is off by
        # up to 1% of its maximum in the first interval and jumps at its end
        q = q[q > 0.045 * spec.support]

    @qd.func
    def derivative(q, dim: qd.template()):
        return spec.gradient(q, qd.Vector([1.0]), dim)[0]

    got = _tabulate(derivative, q, dim)
    ref = _finite_difference(spec.evaluate, q, dim, step)
    np.testing.assert_allclose(got, ref, atol=2e-3 * max(np.abs(ref).max(), 1e-6))
    if name != "tophat":
        assert np.abs(got).max() > 0


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("name", list(SPHERICAL))
def test_radial_curvature(name, dim):
    """``curvature`` returns [W'/q, W'' - W'/q]."""
    spec = create_spherical_kernel(name)
    step = 4e-3 * spec.support
    q = _points(name, spec.support, step)

    @qd.func
    def slope(q, dim: qd.template()):
        return spec.gradient(q, qd.Vector([1.0]), dim)[0]

    @qd.func
    def slope_from_curvature(q, dim: qd.template()):
        return q * spec.curvature(q, dim)[0]

    @qd.func
    def second(q, dim: qd.template()):
        return spec.curvature(q, dim).sum()

    expected = _tabulate(slope, q, dim)
    scale = max(np.abs(expected).max(), 1e-6)
    got = _tabulate(slope_from_curvature, q, dim)
    np.testing.assert_allclose(got, expected, atol=1e-5 * scale)
    ref = _finite_difference(slope, q, dim, step)
    # the second derivative of the splines has kinks at their nodes
    np.testing.assert_allclose(
        _tabulate(second, q, dim), ref, atol=6e-3 * max(np.abs(ref).max(), 1e-6)
    )
    assert np.all(np.isfinite(_tabulate(second, np.zeros(1), dim)))


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("name", list(SEPARABLE))
def test_separable_antiderivative(name, dim):
    spec = create_separable_kernel(name)
    step = 4e-3 * spec.support
    q = _points(name, spec.support, step)
    got = _tabulate(spec.evaluate_1d, q, dim)
    ref = _finite_difference(spec.F_1d, q, dim, step)
    np.testing.assert_allclose(got, ref, atol=1e-3)
