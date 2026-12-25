"""Gradients of smoothing tensors (smudgy.diff.compute_smoothing, covariant)."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import smudgy
import smudgy.diff
from smudgy import get_kernel
from smudgy.backend.kernel_table import SPHERICAL
from smudgy.backend.quadrants.smoothing import compute_hmat
from smudgy.backend.quadrants.smoothing_adjoint import hmat_vjp

BOX = np.array([1.0, 1.5, 0.8])
OPTIONS = {
    "default": {},
    "ratio": dict(ratio_max=1.4),
    "floor": dict(min_axis=0.2),
    "volume": dict(volume_preserving=True),
    "all": dict(ratio_max=1.4, min_axis=0.17, volume_preserving=True),
}


def _tensors64(x, m, nn, box, ratio_max=100.0, min_axis=0.0, volume_preserving=False):
    """Float64 smoothing tensors from the definition."""
    dim = x.shape[1]
    d = x[nn] - x[:, None]
    if box is not None:
        d = d - box * np.round(d / box)
    w = m[nn] / m[nn].sum(axis=1, keepdims=True)
    sigma = np.einsum("nk,nka,nkb->nab", w, d, d)
    sigma += 1e-7 * np.trace(sigma, axis1=1, axis2=2)[:, None, None] * np.eye(dim)
    vals, vecs = np.linalg.eigh(sigma)
    s = np.sqrt(vals)
    s = np.maximum(s, s[:, -1:] / ratio_max)
    if volume_preserving:
        h = np.linalg.norm(d[:, -1], axis=1)
        zeta = h / np.prod(s, axis=1) ** (1 / dim)
    else:
        zeta = np.linalg.norm(np.einsum("nka,nab->nkb", d, vecs) / s[:, None], axis=2)
        zeta = zeta.max(axis=1)
    axes = np.maximum(zeta[:, None] * s, min_axis)
    return np.einsum("nac,nc,nbc->nab", vecs, axes, vecs)


def _check(x, m, nn, box, options, seed=0, step=1e-7):
    """Every gradient entry against float64 finite differences."""
    n, dim = x.shape
    x, m = np.float32(x), np.float32(m)
    cot = np.random.default_rng(seed).normal(size=(n, dim, dim)).astype(np.float32)
    options = dict(options)
    if options.get("volume_preserving"):
        d = np.float64(x[nn[:, -1]]) - x
        if box is not None:
            d -= box * np.round(d / box)
        options["hsml"] = np.float32(np.linalg.norm(d, axis=1))
    grad_q, grad_x, grad_m = hmat_vjp(cot, x, x, m, nn, box, **options)
    H = compute_hmat(x, x, m, nn, box, **options)[0]
    options.pop("hsml", None)
    x, m = np.float64(x), np.float64(m)
    np.testing.assert_allclose(H, _tensors64(x, m, nn, box, **options), atol=2e-5)

    def loss(x, m):
        return np.sum(cot * _tensors64(x, m, nn, box, **options))

    ref_x, ref_m = np.zeros_like(x), np.zeros_like(m)
    for i in np.ndindex(x.shape):
        d = np.zeros_like(x)
        d[i] = step
        ref_x[i] = (loss(x + d, m) - loss(x - d, m)) / (2 * step)
    for i in range(n):
        d = np.zeros_like(m)
        d[i] = step
        ref_m[i] = (loss(x, m + d) - loss(x, m - d)) / (2 * step)
    for got, ref in ((grad_q + grad_x, ref_x), (grad_m, ref_m)):
        assert got.shape == ref.shape and got.dtype == np.float32
        np.testing.assert_allclose(got, ref, rtol=0, atol=5e-4 * np.abs(ref).max() + 1e-6)


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("options", OPTIONS)
def test_matches_float64_reference(options, dim, periodic):
    rng = np.random.default_rng(4)
    x = np.float32(rng.random((60, dim)) * BOX[:dim])
    box = BOX[:dim] if periodic else None
    nn = cKDTree(x, boxsize=box).query(x, k=12)[1]
    _check(x, rng.uniform(0.5, 1.5, 60), nn, box, OPTIONS[options])


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("options", ["ratio", "volume"])
def test_equal_eigenvalues(options, dim):
    """Neighbours in a cube or square: Sigma is a multiple of the identity."""
    corners = np.stack(np.meshgrid(*[[-1.0, 1.0]] * dim, indexing="ij"), axis=-1)
    x = np.vstack([np.zeros(dim), corners.reshape(-1, dim)])
    if options == "ratio":  # one clearly farthest neighbour, on the diagonal
        x = np.vstack([x, 1.5 * np.ones(dim), -1.5 * np.ones(dim) + 1e-3])
    n = len(x)
    nn = np.tile(np.arange(n), (n, 1))
    # only the first point sees the symmetric neighbourhood
    d = x - x[:, None]
    order = np.argsort(np.linalg.norm(d, axis=2), axis=1, kind="stable")
    nn = np.take_along_axis(nn, order, axis=1)
    m = np.ones(n)
    if options == "volume":
        sigma = np.einsum("ka,kb->ab", x, x)
        np.testing.assert_allclose(sigma, sigma[0, 0] * np.eye(dim))
    _check(0.1 * x, m, nn, None, OPTIONS[options], step=1e-8)


def test_too_few_neighbors_for_the_dimension():
    """Neighbours in a plane: the thinnest axis is set by ratio_max."""
    rng = np.random.default_rng(1)
    x = np.float32(rng.random((40, 3)) * BOX)
    nn = cKDTree(x).query(x, k=3)[1]
    # unequal weights: otherwise both neighbours lie exactly on the ellipsoid
    _check(x, rng.uniform(0.5, 1.5, 40), nn, None, dict(ratio_max=5.0))


@pytest.mark.parametrize("volume_preserving", [False, True])
@pytest.mark.parametrize("dim", [2, 3])
def test_total_density_derivative_float64(dim, volume_preserving):
    """Density from positions and weights, including the neighbour search."""
    rng = np.random.default_rng(8)
    box = BOX[:dim]
    x = np.float32(rng.random((800, dim)) * box)
    m = rng.uniform(0.5, 1.5, 800).astype(np.float32)
    cot = rng.normal(size=800).astype(np.float32)
    options = dict(volume_preserving=volume_preserving)
    pc = smudgy.PointCloud(x, m, boxsize=box, verbose=False)
    H, smoothing_pullback = smudgy.diff.compute_smoothing(pc, 32, "covariant", **options)
    np.testing.assert_array_equal(H, pc.smoothing.smoothing_tensors)
    _, pullback = smudgy.diff.compute_density(
        pc, "wendland_c4", "covariant", freeze_smoothing=True
    )
    grads = pullback(cot)
    through_h = smoothing_pullback(grads["smoothing_tensors"])
    spec, kernel = SPHERICAL["wendland_c4"], get_kernel("wendland_c4", dim)

    def loss(x, m):
        tree = cKDTree(x % box, boxsize=box)
        nn = tree.query(tree.data, k=32)[1]
        H = _tensors64(x, m, nn, box, **options) / spec.support
        r = x[:, None] - x[nn]
        r -= box * np.round(r / box)
        q = np.linalg.norm(np.einsum("nab,nkb->nka", np.linalg.inv(H), r), axis=2)
        w = kernel._kernel_values(q) * spec.sigma[dim - 1]
        return np.sum(cot * np.sum(m[nn] * w, axis=1) / np.linalg.det(H))

    step, x, m = 1e-8, np.float64(x), np.float64(m)
    total = grads["positions"] + through_h["positions"]
    d = np.sign(total).astype(np.float64)
    expected = (loss(x + step * d, m) - loss(x - step * d, m)) / (2 * step)
    assert np.sum(total * d) == pytest.approx(expected, rel=1e-3)
    assert abs(np.sum(grads["positions"] * d) - expected) > 0.05 * expected
    total = grads["weights"] + through_h["weights"]
    d = np.sign(total).astype(np.float64)
    expected = (loss(x, m + step * d) - loss(x, m - step * d)) / (2 * step)
    assert np.sum(total * d) == pytest.approx(expected, rel=1e-3)


def test_identities():
    """No effect of translations, of a common factor in the weights; symmetry."""
    rng = np.random.default_rng(2)
    x = np.float32(rng.random((500, 3)) * BOX)
    m = rng.uniform(0.5, 1.5, 500).astype(np.float32)
    pc = smudgy.PointCloud(x, m, boxsize=BOX, verbose=False)
    H, pullback = smudgy.diff.compute_smoothing(pc, 24, "covariant")
    cot = rng.normal(size=H.shape)
    grads = pullback(cot)
    size = np.sum(np.abs(grads["positions"]))
    assert np.all(np.abs(np.sum(np.float64(grads["positions"]), axis=0)) < 1e-5 * size)
    size = np.sum(np.abs(grads["weights"] * m))
    assert abs(np.sum(np.float64(grads["weights"]) * m)) < 1e-5 * size
    other = pullback(np.swapaxes(cot, 1, 2))["positions"]
    np.testing.assert_allclose(other, grads["positions"], rtol=0, atol=1e-4 * np.abs(other).max())
    with pytest.raises(ValueError, match="must have shape"):
        pullback(np.ones(500))
