"""Gradients of isotropic deposition (smudgy.diff.deposit)."""

import itertools
import warnings

import numpy as np
import pytest

import smudgy
import smudgy.diff
from smudgy import get_kernel
from smudgy.backend.kernel_table import SPHERICAL
from smudgy.backend.quadrants.deposition import _QUADRATURE_TABLES
from smudgy.backend.quadrants.deposition import deposit as backend_deposit
from smudgy.backend.quadrants.deposition_adjoint import (
    deposit_radial_vjp,
    sampled_fraction,
)
from smudgy.diff.testing import directional_derivative

GRIDS = {1: (16,), 2: (12, 15), 3: (12, 15, 10)}
BOX = np.array([1.0, 1.5, 0.8])
KERNELS = [name for name in SPHERICAL if name != "tophat"]


def _particles(dim, n=60, fields=2, seed=5, eta=(4.3, 7.0)):
    """Random particles with kernel diameters `eta` in units of the largest cell."""
    rng = np.random.default_rng(seed)
    x = (rng.random((n, dim)) * BOX[:dim]).astype(np.float32)
    m = rng.uniform(0.5, 1.5, n).astype(np.float32)
    f = rng.normal(1.0, 1.0, (n, fields)).astype(np.float32)
    radius = 0.5 * rng.uniform(*eta, n) * np.max(BOX[:dim] / GRIDS[dim])
    return rng, x, m, f, radius


def _cloud(x, m, h, dim):
    pc = smudgy.PointCloud(x, m, boxsize=BOX[:dim], verbose=False)
    pc.set_smoothing(structure="isotropic", smoothing_lengths=h)
    return pc


def _shares(x, h, dim, name, method, periodic):
    """Float64 share I_c / T of every particle (rows) in every cell (columns).

    Also returns each particle's smallest distance |r - support * h| between a
    quadrature point and the kernel's edge.
    """
    grid, box = GRIDS[dim], BOX[:dim]
    kernel = get_kernel(name, dim)
    cells = np.stack(np.meshgrid(*map(np.arange, grid), indexing="ij"), axis=-1)
    cells = cells.reshape(-1, dim)
    images = itertools.product((-1, 0, 1), repeat=dim) if periodic else [(0,) * dim]
    images = np.array(list(images)) * box
    size = box / grid
    shares = np.zeros((len(x), len(cells)))
    edge = np.full(len(x), np.inf)
    support = SPHERICAL[name].support
    for *offset, weight in _QUADRATURE_TABLES[dim][method]:
        points = (cells + np.array(offset)) * size
        for shift in images:
            r = np.linalg.norm(x[:, None, :] + shift - points, axis=2)
            shares += weight * kernel._kernel_values(r / h[:, None])
            edge = np.minimum(edge, np.abs(r - support * h[:, None]).min(axis=1))
    return shares / shares.sum(axis=1, keepdims=True), edge


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize(
    "name,method",
    [(k, "midpoint") for k in KERNELS]
    + [("wendland_c4", "simpson"), ("cubic_spline", "trapezoidal")],
)
def test_matches_float64_reference(name, method, dim, periodic):
    """Every particle's gradient against float64 finite differences."""
    rng, x, m, f, radius = _particles(dim, n=60 if dim < 3 else 25)
    h = (radius / SPHERICAL[name].support).astype(np.float32)
    cot_f = rng.normal(size=(2, *GRIDS[dim])).astype(np.float32)
    cot_w = rng.normal(size=GRIDS[dim]).astype(np.float32)
    options = dict(kernel_name=name, integration_method=method, periodic=periodic)
    got_x, got_f, got_m, got_h = deposit_radial_vjp(
        x, f, m, (h,), BOX[:dim], cot_f, cot_w, **options
    )

    x64, h64 = x.astype(np.float64), h.astype(np.float64)
    g = cot_w.reshape(1, -1) + f.astype(np.float64) @ cot_f.reshape(2, -1)

    def loss(x, h):  # per particle: they do not interact
        return m * np.sum(g * _shares(x, h, dim, name, method, periodic)[0], axis=1)

    shares, edge = _shares(x64, h64, dim, name, method, periodic)
    ref_m = np.sum(g * shares, axis=1)
    ref_f = m[:, None] * (shares @ cot_f.reshape(2, -1).T)
    step = 1e-5
    ref_h = (loss(x64, h64 + step) - loss(x64, h64 - step)) / (2 * step)
    ref_x = np.stack(
        [
            (loss(x64 + step * e, h64) - loss(x64 - step * e, h64)) / (2 * step)
            for e in np.eye(dim)
        ],
        axis=1,
    )
    # kernels with a kink (tsc) or a jump (gaussian) at the edge have no
    # derivative where a quadrature point lies on it
    keep = slice(None)
    if name in ("tsc", "gaussian"):
        keep = edge > 5 * step
        assert keep.mean() > 0.6
    for got, ref in ((got_x, ref_x), (got_h, ref_h), (got_m, ref_m), (got_f, ref_f)):
        assert got.shape == ref.shape
        atol = 1e-4 * np.abs(ref[keep]).max()
        np.testing.assert_allclose(got[keep], ref[keep], rtol=0, atol=atol)


@pytest.mark.parametrize("averaged", [False, True])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_finite_differences(dim, averaged):
    """All inputs through the public function and the package's forward pass."""
    rng, x, m, f, radius = _particles(dim, n=1500, eta=(4.5, 7.0))
    h = radius / 2
    kwargs = dict(
        averaged=averaged,
        gridnums=GRIDS[dim],
        kernel_name="wendland_c4",
        structure="isotropic",
        return_weights=True,
    )
    cot_f = rng.normal(size=(2, *GRIDS[dim]))
    cot_w = rng.normal(size=GRIDS[dim])

    def loss(**changed):
        args = dict(x=x, m=m, f=f, h=h) | changed
        pc = _cloud(args["x"], args["m"], args["h"], dim)
        grid_f, grid_w = pc.deposit(args["f"].astype(np.float32), **kwargs)
        return np.sum(cot_f * grid_f) + np.sum(cot_w * grid_w)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*narrower than eta_crit")  # no particle below eta_crit
        _, pullback = smudgy.diff.deposit(_cloud(x, m, h, dim), f, **kwargs)
    grads = pullback((cot_f, cot_w))
    cell = float(np.min(BOX[:dim] / GRIDS[dim]))
    for name, key, base, step in (
        ("positions", "x", x, 0.03 * cell),
        ("smoothing_lengths", "h", h, 0.01 * cell),
        ("weights", "m", m, 0.02),
        ("fields", "f", f, 0.05),
    ):
        grad = grads[name]
        direction = np.sign(grad) * rng.uniform(0.2, 1.0, grad.shape)
        expected = directional_derivative(
            lambda v: loss(**{key: v}), base, direction, step
        )
        assert np.sum(grad * direction) == pytest.approx(expected, rel=5e-3), name


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("eta", [(0.3, 3.5), (1.0, 7.0)])
def test_adjoint_of_linear_inputs(dim, periodic, eta):
    """<cotangent, deposit> == <gradient, input> in both branches."""
    rng, x, m, f, radius = _particles(dim, n=500, eta=eta)
    h = (radius / 2).astype(np.float32)
    common = dict(kernel_name="wendland_c4", periodic=periodic)
    grid_f, grid_w = backend_deposit(
        x, f, m, BOX[:dim], GRIDS[dim], adaptive=True, structure="isotropic",
        particle_hsml=h, **common,
    )  # fmt: skip
    cot_f = rng.normal(size=grid_f.shape).astype(np.float32)
    cot_w = rng.normal(size=grid_w.shape).astype(np.float32)
    _, grad_f, grad_m, _ = deposit_radial_vjp(
        x, f, m, (h,), BOX[:dim], cot_f, cot_w, **common
    )
    total_f = np.sum(cot_f.astype(np.float64) * grid_f)
    total = total_f + np.sum(cot_w.astype(np.float64) * grid_w)
    scale = np.sum(np.abs(cot_f * grid_f)) + np.sum(np.abs(cot_w * grid_w))
    assert abs(total_f - np.sum(grad_f.astype(np.float64) * f)) < 3e-6 * scale
    assert abs(total - np.sum(grad_m.astype(np.float64) * m)) < 3e-6 * scale


def test_sampled_particles_have_zero_gradient_and_warn():
    _, x, m, f, radius = _particles(3, n=400, eta=(2.0, 6.0))
    # diameter in units of the smallest support extent, as the forward pass
    h = radius / 2
    narrow = 4 * h * np.min(GRIDS[3] / BOX) < 4.0
    pc = _cloud(x, m, h, 3)
    kwargs = dict(
        averaged=False, gridnums=GRIDS[3], kernel_name="wendland_c4", structure="isotropic"
    )
    with pytest.warns(UserWarning, match="narrower than eta_crit=4 cells"):
        value, pullback = smudgy.diff.deposit(pc, f, **kwargs)
    grads = pullback(np.random.default_rng(0).normal(size=value.shape))
    assert 0 < narrow.sum() < 400
    fraction = sampled_fraction(
        (h,), BOX, GRIDS[3], kernel_name="wendland_c4", eta_crit=4.0, periodic=True
    )
    assert fraction == pytest.approx(narrow.mean())
    assert not np.any(grads["positions"][narrow])
    assert not np.any(grads["smoothing_lengths"][narrow])
    assert np.all(np.any(grads["positions"][~narrow], axis=1))
    assert np.all(grads["smoothing_lengths"][~narrow])
    assert np.all(grads["weights"])
    with warnings.catch_warnings():  # irrelevant for the linear inputs
        warnings.filterwarnings("error", message=".*narrower than eta_crit")
        smudgy.diff.deposit(pc, f, wrt=("weights", "fields"), **kwargs)


@pytest.mark.parametrize("offset", [1.0, 1e4])
def test_constant_cotangent(offset):
    """The total mass depends neither on the positions nor on h."""
    _, x, m, f, radius = _particles(3, n=300)
    value, pullback = smudgy.diff.deposit(
        _cloud(x, m, radius / 2, 3), None, False, GRIDS[3],
        kernel_name="wendland_c4", structure="isotropic",
    )  # fmt: skip
    grads = pullback(np.full_like(value, offset))
    np.testing.assert_allclose(grads["weights"], offset, rtol=1e-6)
    assert not np.any(grads["positions"])
    assert not np.any(grads["smoothing_lengths"])


def test_h_capped_at_half_the_box():
    """No gradient with respect to h where the forward pass caps it."""
    _, x, m, _, _ = _particles(2, n=20)
    h = np.full(20, 10.0, np.float32)
    h[:10] = 0.2
    value, pullback = smudgy.diff.deposit(
        _cloud(x, m, h, 2), None, False, GRIDS[2],
        kernel_name="wendland_c4", structure="isotropic",
    )  # fmt: skip
    grad = pullback(np.random.default_rng(1).normal(size=value.shape))
    assert np.all(grad["smoothing_lengths"][:10])
    assert not np.any(grad["smoothing_lengths"][10:])


def test_particle_on_a_quadrature_point():
    """r = 0: finite, and zero by symmetry for a symmetric cotangent."""
    x = np.array([[0.5]], np.float32)
    pc = smudgy.PointCloud(x, np.ones(1), boxsize=1.0, verbose=False)
    pc.set_smoothing(structure="isotropic", smoothing_lengths=np.array([0.15]))
    value, pullback = smudgy.diff.deposit(
        pc, None, False, 15, kernel_name="wendland_c4", structure="isotropic"
    )
    grad = pullback((np.arange(15) - 7.0) ** 2)
    assert abs(grad["positions"][0, 0]) < 1e-4 * abs(grad["smoothing_lengths"][0])


def test_tophat_only_has_linear_gradients():
    _, x, m, f, radius = _particles(2)
    pc = _cloud(x, m, radius / 0.5, 2)
    args = (pc, f, False, GRIDS[2])
    with pytest.raises(ValueError, match="tophat"):
        smudgy.diff.deposit(*args, kernel_name="tophat", structure="isotropic")
    _, pullback = smudgy.diff.deposit(
        *args, kernel_name="tophat", structure="isotropic", wrt=("weights", "fields")
    )
    assert set(pullback(np.ones((2, *GRIDS[2])))) == {"weights", "fields"}
