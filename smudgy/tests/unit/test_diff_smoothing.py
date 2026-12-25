"""Gradients of smoothing lengths (smudgy.diff.compute_smoothing)."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import smudgy
import smudgy.diff
from smudgy import get_kernel
from smudgy.backend.kernel_table import SPHERICAL
from smudgy.diff.testing import directional_derivative

BOX = np.array([1.0, 1.5, 0.8])


def _positions(dim, n, seed=8):
    rng = np.random.default_rng(seed)
    return rng, (rng.random((n, dim)) * BOX[:dim]).astype(np.float32)


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("structure", ["isotropic", "separable"])
def test_matches_float64_reference(structure, dim, periodic):
    """Every entry against float64 differences with a new neighbour search."""
    rng, x = _positions(dim, 60)
    pc = smudgy.PointCloud(x, boxsize=BOX[:dim] if periodic else None, verbose=False)
    h, pullback = smudgy.diff.compute_smoothing(pc, 8, structure)
    np.testing.assert_array_equal(h, pc.smoothing.smoothing_lengths)
    cot = rng.normal(size=60)
    got = pullback(cot)["positions"]

    def loss(x):
        box = BOX[:dim] if periodic else None
        tree = cKDTree(x if box is None else x % box, boxsize=box)
        return np.sum(cot * tree.query(tree.data, k=8)[0][:, -1])

    x, step, ref = x.astype(np.float64), 1e-7, np.zeros(x.shape)
    for i in np.ndindex(x.shape):
        d = np.zeros_like(x)
        d[i] = step
        ref[i] = (loss(x + d) - loss(x - d)) / (2 * step)
    assert got.shape == ref.shape and got.dtype == np.float32
    np.testing.assert_allclose(got, ref, rtol=0, atol=2e-5 * np.abs(ref).max())


GRID = (10, 15, 8)


def _run(x, m, f, queries, operation):
    """Forward pass from the positions on; returns the cloud and the value."""
    pc = smudgy.PointCloud(x, m, boxsize=BOX, verbose=False)
    if operation == "separable":
        pc.compute_smoothing(num_neighbors=32, structure="separable")
        return pc.deposit(f, False, GRID, kernel_name="tsc", structure="separable")
    if operation == "covariant":
        pc.compute_smoothing(num_neighbors=32, structure="covariant")
        return pc.deposit(
            f, False, GRID, kernel_name="wendland_c4", structure="covariant"
        )
    pc.compute_smoothing(num_neighbors=32, structure="isotropic")
    if operation == "deposit":
        return pc.deposit(
            f, False, GRID, kernel_name="wendland_c4", structure="isotropic"
        )
    pc.compute_density("wendland_c4", "isotropic")
    if operation == "density":
        return pc.smoothing.density_isotropic
    return pc.interpolate(f, queries, structure="isotropic")


def _total_gradient(x, m, f, queries, operation, cot):
    """Gradient of sum(cot * value), chained through smoothing and density."""
    frozen = dict(freeze_smoothing=True)
    pc = smudgy.PointCloud(x, m, boxsize=BOX, verbose=False)
    structure = operation if operation in ("separable", "covariant") else "isotropic"
    _, smoothing_pullback = smudgy.diff.compute_smoothing(pc, 32, structure)
    if operation in ("deposit", "separable", "covariant"):
        kernel = "tsc" if operation == "separable" else "wendland_c4"
        _, pullback = smudgy.diff.deposit(
            pc, f, False, GRID, kernel_name=kernel, structure=structure, **frozen
        )
        parts = [pullback(cot)]
    else:
        _, density_pullback = smudgy.diff.compute_density(
            pc, "wendland_c4", structure, **frozen
        )
        if operation == "density":
            parts = [density_pullback(cot)]
        else:
            _, pullback = smudgy.diff.interpolate(
                pc, f, queries, structure=structure, freeze_density=True, **frozen
            )
            grads = pullback(cot)
            parts = [grads, density_pullback(grads["density"])]
    fixed = sum(p["positions"] for p in parts)
    name = "smoothing_tensors" if structure == "covariant" else "smoothing_lengths"
    h_gradient = sum(p[name] for p in parts)
    return fixed, fixed + smoothing_pullback(h_gradient)["positions"]


def _last_neighbors(x, points):
    tree = cKDTree(np.float64(x) % BOX, boxsize=BOX)
    return tree.query(np.float64(points) % BOX, k=32)[1][:, -1]


def _swap_free_movers(x, queries, direction, step, n_tried=200):
    """Particles that can move by +-2 step without changing any last neighbour.

    h has a kink where the last neighbour changes, so finite differences
    across such a change do not measure the gradient.
    """

    def last(shift):
        moved = x + shift
        return np.concatenate([_last_neighbors(moved, p) for p in (moved, queries)])

    reference, movers = last(0.0), np.zeros(len(x), dtype=bool)
    for i in range(n_tried):
        movers[i] = True
        shift = step * direction * movers[:, None]
        if any(np.any(last(s * shift) != reference) for s in (-2, 2, -1, 1)):
            movers[i] = False
    return movers


@pytest.mark.parametrize(
    "operation", ["deposit", "separable", "covariant", "density", "interpolate"]
)
def test_total_derivative(operation):
    """Chained gradient against the full pipeline, neighbour search included."""
    rng, x = _positions(3, 1500)
    m = rng.uniform(0.5, 1.5, 1500).astype(np.float32)
    f = np.sin(2 * np.pi * x[:, :2] / BOX[:2]).astype(np.float32) + 2
    queries = (rng.random((1000, 3)) * BOX).astype(np.float32)
    value = _run(x, m, f, queries, operation)
    cot = np.float32(rng.normal(size=value.shape) / np.abs(value).mean())
    fixed, total = _total_gradient(x, m, f, queries, operation, cot)

    def loss(v):
        return np.sum(np.float64(cot) * _run(np.float32(v), m, f, queries, operation))

    step = 2e-3 * float(np.cbrt(np.prod(BOX) / 1500))
    direction = np.sign(total)
    movers = _swap_free_movers(x, queries, direction, step)
    assert movers.sum() > 40
    direction = direction * movers[:, None]
    expected = directional_derivative(loss, x, direction, step)
    assert np.sum(total * direction) == pytest.approx(expected, rel=5e-3)
    # the part at fixed smoothing alone is clearly wrong
    assert abs(np.sum(fixed * direction) - expected) > 0.05 * expected


@pytest.mark.parametrize("dim", [2, 3])
def test_total_density_derivative_float64(dim):
    """All particles at once, with a step too small for a neighbour change."""
    rng, x = _positions(dim, 1000)
    m = rng.uniform(0.5, 1.5, 1000).astype(np.float32)
    cot = rng.normal(size=1000).astype(np.float32)
    box = BOX[:dim]
    pc = smudgy.PointCloud(x, m, boxsize=box, verbose=False)
    _, smoothing_pullback = smudgy.diff.compute_smoothing(pc, 32, "isotropic")
    _, pullback = smudgy.diff.compute_density(
        pc, "wendland_c4", "isotropic", freeze_smoothing=True
    )
    grads = pullback(cot)
    total = grads["positions"] + smoothing_pullback(grads["smoothing_lengths"])["positions"]
    spec, kernel = SPHERICAL["wendland_c4"], get_kernel("wendland_c4", dim)

    def loss(x):
        tree = cKDTree(x % box, boxsize=box)
        d, nn = tree.query(tree.data, k=32)
        h = d[:, -1] / spec.support
        w = kernel._kernel_values(d / h[:, None]) * spec.sigma[dim - 1]
        return np.sum(cot * np.sum(m[nn] * w, axis=1) / h**dim)

    direction = np.sign(total).astype(np.float64)
    step = 1e-8
    x = x.astype(np.float64)
    expected = (loss(x + step * direction) - loss(x - step * direction)) / (2 * step)
    assert np.sum(total * direction) == pytest.approx(expected, rel=1e-4)


def test_coincident_particles_and_errors():
    rng, x = _positions(3, 100)
    x[:10] = x[0]  # more than num_neighbors on one point: h = 0
    pc = smudgy.PointCloud(x, boxsize=BOX, verbose=False)
    h, pullback = smudgy.diff.compute_smoothing(pc, 8, "isotropic")
    assert np.all(h[:10] == 0)
    grad = pullback(np.ones(100))["positions"]
    assert np.all(np.isfinite(grad))
    np.testing.assert_allclose(grad.sum(axis=0), 0, atol=1e-5)  # translations
    with pytest.raises(ValueError, match="must have shape"):
        pullback(np.ones(3))
    _, pullback = smudgy.diff.compute_smoothing(pc, 8, "covariant")
    assert all(np.all(np.isfinite(g)) for g in pullback(np.ones((100, 3, 3))).values())
