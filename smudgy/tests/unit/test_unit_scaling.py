"""Results must not depend on the units of length and mass (no absolute epsilons)."""

import numpy as np
import pytest

import smudgy
import smudgy.diff
from smudgy.backend._common import divide_or_zero
from smudgy.backend.numpy.kernels import get_kernel

# (length, mass) units; (1e5, 830) is a box in kpc/h with masses in 1e10 Msun/h
UNITS = [(1e-5, 1.0), (1e3, 1.0), (1e5, 830.0), (1.0, 1e-12), (1.0, 1e12)]
N, K, GRID = 400, 20, 8


def _cloud(length, mass, backend="quadrants"):
    rng = np.random.default_rng(2)
    x, m = rng.random((N, 3)), rng.uniform(0.5, 1.5, N) / N
    kwargs = {"arch": "cpu"} if backend == "quadrants" else {}
    return smudgy.PointCloud(
        (x * length).astype(np.float32),
        (m * mass).astype(np.float32),
        boxsize=length,
        backend=backend,
        verbose=False,
        **kwargs,
    )


def _close(got, expected, rtol=2e-5):
    expected = np.asarray(expected, dtype=np.float64)
    np.testing.assert_allclose(
        np.asarray(got, dtype=np.float64),
        expected,
        rtol=0,
        atol=rtol * np.abs(expected).max(),
    )


@pytest.mark.parametrize("backend", ["quadrants", "numpy"])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("length, mass", UNITS)
def test_density_and_interpolation(length, mass, structure, backend):
    field = np.random.default_rng(3).normal(1, 0.3, N).astype(np.float32)

    def run(length, mass):
        pc = _cloud(length, mass, backend)
        pc.compute_smoothing(num_neighbors=K, structure=structure)
        pc.compute_density("wendland_c4", structure)
        density = np.float64(getattr(pc.smoothing, f"density_{structure}"))
        value = pc.interpolate(field, structure=structure)
        gradient = pc.interpolate(field, mode="gradient", structure=structure)
        return density * length**3 / mass, value, np.float64(gradient) * length

    for got, expected in zip(run(length, mass), run(1.0, 1.0)):
        _close(got, expected)


@pytest.mark.parametrize("length, mass", UNITS)
def test_averaged_deposit(length, mass):
    field = np.random.default_rng(3).normal(1, 0.3, N).astype(np.float32)

    def run(length, mass):
        pc = _cloud(length, mass)
        value, pullback = smudgy.diff.deposit(
            pc, field, True, GRID, adaptive=False, kernel_name="tsc"
        )
        cotangent = np.random.default_rng(4).normal(size=value.shape)
        return value, pullback(cotangent)

    (value, grads), (expected, expected_grads) = run(length, mass), run(1.0, 1.0)
    _close(value, expected)
    _close(np.float64(grads["positions"]) * length, expected_grads["positions"])
    _close(np.float64(grads["weights"]) * mass, expected_grads["weights"])
    _close(grads["fields"], expected_grads["fields"])


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("length, mass", UNITS)
def test_gradients(length, mass, structure):
    field = np.random.default_rng(3).normal(1, 0.3, N).astype(np.float32)

    def run(length, mass):
        pc = _cloud(length, mass)
        pc.compute_smoothing(num_neighbors=K, structure=structure)
        pc.compute_density("wendland_c4", structure)
        value, pullback = smudgy.diff.interpolate(pc, field, structure=structure)
        return pullback(np.random.default_rng(4).normal(size=value.shape))

    grads, expected = run(length, mass), run(1.0, 1.0)
    _close(np.float64(grads["positions"]) * length, expected["positions"])
    _close(np.float64(grads["weights"]) * mass, expected["weights"])
    _close(grads["fields"], expected["fields"])


@pytest.mark.parametrize("length", [1.0, 1e5])
@pytest.mark.parametrize("dim", [2, 3])
def test_kth_neighbour_is_inside_the_kernel(dim, length):
    """It sits on the edge, where the truncated Gaussian jumps from W(1) to 0."""
    n = 50_000
    x = (np.random.default_rng(5).random((n, dim)) * length).astype(np.float32)
    pc = smudgy.PointCloud(x, boxsize=length, verbose=False, arch="cpu")
    pc.compute_smoothing(num_neighbors=8, structure="isotropic")
    pc.compute_density("gaussian", "isotropic")

    kernel = get_kernel("gaussian", dim=dim)
    h = np.float64(pc.smoothing.smoothing_lengths) / kernel.support
    r = (
        np.float64(pc.positions)[:, None]
        - np.float64(pc.positions)[pc.smoothing.nn_inds]
    )
    r -= length * np.round(r / length)
    q = np.linalg.norm(r, axis=-1) / h[:, None]
    q = np.minimum(q, kernel.support * (1 - 1e-12))  # all K inside
    expected = kernel._kernel_values(q).sum(axis=1) * kernel.sigma / h**dim
    np.testing.assert_allclose(pc.smoothing.density_isotropic, expected, rtol=1e-4)


def test_averages_of_nothing_are_zero():
    a = np.array([1.0, 2.0, 0.0, 3.0], dtype=np.float32)
    b = np.array([2.0, 0.0, 0.0, 1e-40], dtype=np.float32)
    result = divide_or_zero(a, b)
    np.testing.assert_array_equal(result, [0.5, 0, 0, 0])
    assert result.dtype == np.float32

    pc = smudgy.PointCloud(
        np.full((1, 3), 0.1, np.float32), boxsize=1.0, verbose=False, arch="cpu"
    )
    grid = pc.deposit(np.full(1, 7.0), True, 4, adaptive=False, kernel_name="ngp")
    assert grid[0, 0, 0, 0] == 7.0
    assert np.count_nonzero(grid) == 1


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_returned_arrays_are_copies(structure):
    """Editing a value of smudgy.diff in place must not change later results."""
    pc = _cloud(1.0, 1.0)
    field = np.random.default_rng(3).normal(1, 0.3, N).astype(np.float32)

    def run(edit):
        smoothing, _ = smudgy.diff.compute_smoothing(pc, K, structure)
        if edit:
            smoothing[:] = -1
        density, _ = smudgy.diff.compute_density(pc, "wendland_c4", structure)
        if edit:
            density -= density.mean()
        value, pullback = smudgy.diff.interpolate(pc, field, structure=structure)
        return value, pullback(np.ones_like(value))["positions"]

    for got, expected in zip(run(True), run(False)):
        _close(got, expected, rtol=1e-6)
