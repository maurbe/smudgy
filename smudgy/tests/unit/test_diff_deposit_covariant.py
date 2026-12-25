"""Gradients of covariant deposition (smudgy.diff.deposit)."""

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


def _particles(dim, support, n=60, eta=(4.5, 8.0), seed=6):
    """Random particles and tensors, semi-axis diameters `eta` in largest cells."""
    rng = np.random.default_rng(seed)
    x = (rng.random((n, dim)) * BOX[:dim]).astype(np.float32)
    m = rng.uniform(0.5, 1.5, n).astype(np.float32)
    f = rng.normal(1.0, 1.0, (n, 2)).astype(np.float32)
    cell = np.max(BOX[:dim] / GRIDS[dim])
    vals = 0.5 * rng.uniform(*eta, (n, dim)) * cell / support
    vecs = np.linalg.qr(rng.normal(size=(n, dim, dim)))[0]
    return rng, x, m, f, _tensor(vecs, vals)


def _tensor(vecs, vals):
    return np.einsum("nac,nc,nbc->nab", vecs, vals, vecs)


def _eigen(H):
    vals, vecs = np.linalg.eigh(H)
    return vecs.astype(np.float32), vals.astype(np.float32)


def _cloud(x, m, H, dim):
    pc = smudgy.PointCloud(x, m, boxsize=BOX[:dim], verbose=False)
    pc.set_smoothing(structure="covariant", smoothing_tensors=H)
    return pc


def _shares(x, H, dim, name, method, periodic):
    """Float64 share of every particle in every cell, and distance to the edge."""
    grid, box = GRIDS[dim], BOX[:dim]
    kernel, support = get_kernel(name, dim), SPHERICAL[name].support
    if periodic:  # the forward pass caps the largest semi-axis
        largest = np.linalg.eigvalsh(H)[:, -1]
        H = H * np.minimum(1.0, 0.5 * box.min() / support / largest)[:, None, None]
    H_inv = np.linalg.inv(H)
    cells = np.stack(np.meshgrid(*map(np.arange, grid), indexing="ij"), axis=-1)
    cells = cells.reshape(-1, dim)
    shares, edge = np.zeros((len(x), len(cells))), np.full(len(x), np.inf)
    for *offset, weight in _QUADRATURE_TABLES[dim][method]:
        points = (cells + np.array(offset)) * (box / grid)
        for shift in _images(dim, periodic):
            r = x[:, None, :] + shift - points
            q = np.linalg.norm(r @ H_inv, axis=2)
            shares += weight * kernel._kernel_values(q)
            edge = np.minimum(edge, np.abs(q - support).min(axis=1))
    return shares / shares.sum(axis=1, keepdims=True), edge


def _images(dim, periodic):
    if not periodic:
        return np.zeros((1, dim))
    return np.array(list(itertools.product((-1, 0, 1), repeat=dim))) * BOX[:dim]


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize(
    "name,method,capped",
    [(k, "midpoint", False) for k in KERNELS]
    + [("wendland_c4", "simpson", False), ("wendland_c4", "midpoint", True)],
)
def test_matches_float64_reference(name, method, dim, periodic, capped):
    """Every particle's gradient against float64 finite differences.

    `capped`: tensors larger than half the box, rescaled if periodic.
    """
    support = SPHERICAL[name].support
    rng, x, m, f, H = _particles(
        dim, support, n=40 if dim < 3 else 12, eta=(9, 20) if capped else (4.5, 8)
    )
    cot_f = rng.normal(size=(2, *GRIDS[dim])).astype(np.float32)
    cot_w = rng.normal(size=GRIDS[dim]).astype(np.float32)
    got_x, got_f, got_m, got_H = deposit_radial_vjp(
        x, f, m, _eigen(H), BOX[:dim], cot_f, cot_w,
        kernel_name=name, integration_method=method, periodic=periodic,
    )  # fmt: skip

    x64 = x.astype(np.float64)
    g = cot_w.reshape(1, -1) + f.astype(np.float64) @ cot_f.reshape(2, -1)

    def loss(x, H):  # per particle: they do not interact
        return m * np.sum(g * _shares(x, H, dim, name, method, periodic)[0], axis=1)

    shares, edge = _shares(x64, H, dim, name, method, periodic)
    ref_m = np.sum(g * shares, axis=1)
    ref_f = m[:, None] * (shares @ cot_f.reshape(2, -1).T)
    step, unit = 1e-5, np.eye(dim)
    ref_x = np.stack(
        [
            (loss(x64 + step * e, H) - loss(x64 - step * e, H)) / (2 * step)
            for e in unit
        ],
        axis=1,
    )
    ref_H = np.zeros_like(H)
    for a, b in itertools.combinations_with_replacement(range(dim), 2):
        dH = 0.5 * step * (np.outer(unit[a], unit[b]) + np.outer(unit[b], unit[a]))
        ref_H[:, a, b] = (loss(x64, H + dH) - loss(x64, H - dH)) / (2 * step)
        ref_H[:, b, a] = ref_H[:, a, b]

    # kernels with a kink (tsc) or a jump (gaussian) at the edge have no
    # derivative where a quadrature point lies on it
    keep = slice(None)
    if name in ("tsc", "gaussian"):
        keep = edge > 5 * step * support / np.linalg.eigvalsh(H)[:, 0]
        assert keep.mean() > 0.4
    np.testing.assert_array_equal(got_H, np.swapaxes(got_H, 1, 2))
    for got, ref in ((got_x, ref_x), (got_H, ref_H), (got_m, ref_m), (got_f, ref_f)):
        assert got.shape == ref.shape
        atol = 2e-4 * np.abs(ref[keep]).max() + 1e-6
        if capped and dim == 1 and periodic and got is got_H:
            atol = 1e-3  # zero: h does not matter beyond the cap
        np.testing.assert_allclose(got[keep], ref[keep], rtol=0, atol=atol)


@pytest.mark.parametrize("averaged", [False, True])
@pytest.mark.parametrize("dim", [2, 3])
def test_finite_differences(dim, averaged):
    """All inputs through the public function and the package's forward pass."""
    rng, x, m, f, H = _particles(dim, 2.0, n=1500)
    kwargs = dict(
        averaged=averaged,
        gridnums=GRIDS[dim],
        kernel_name="wendland_c4",
        structure="covariant",
        return_weights=True,
    )
    cot_f = rng.normal(size=(2, *GRIDS[dim]))
    cot_w = rng.normal(size=GRIDS[dim])

    def loss(**changed):
        args = dict(x=x, m=m, f=f, H=H) | changed
        pc = _cloud(args["x"], args["m"], args["H"], dim)
        grid_f, grid_w = pc.deposit(args["f"].astype(np.float32), **kwargs)
        return np.sum(cot_f * grid_f) + np.sum(cot_w * grid_w)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*narrower than eta_crit")  # no particle below eta_crit
        _, pullback = smudgy.diff.deposit(_cloud(x, m, H, dim), f, **kwargs)
    grads = pullback((cot_f, cot_w))
    cell = float(np.min(BOX[:dim] / GRIDS[dim]))
    for name, key, base, step in (
        ("positions", "x", x, 0.03 * cell),
        ("smoothing_tensors", "H", H, 0.01 * cell),
        ("weights", "m", m, 0.02),
        ("fields", "f", f, 0.05),
    ):
        grad = grads[name]
        size = rng.uniform(0.2, 1.0, grad.shape)
        if key == "H":
            size = size + np.swapaxes(size, 1, 2)
        direction = np.sign(grad) * size
        expected = directional_derivative(
            lambda v: loss(**{key: v}), base, direction, step
        )
        assert np.sum(grad * direction) == pytest.approx(expected, rel=5e-3), name


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_round_tensor_equals_isotropic(dim):
    """H = h 1 (equal eigenvalues): same gradients, and dL/dh = trace(dL/dH)."""
    rng, x, m, f, H = _particles(dim, 2.0, n=300)
    h = np.linalg.eigvalsh(H)[:, 0].astype(np.float32)
    vecs = np.linalg.qr(rng.normal(size=(300, dim, dim)))[0].astype(np.float32)
    cot_f = rng.normal(size=(2, *GRIDS[dim]))
    cot_w = rng.normal(size=GRIDS[dim])
    rest = (BOX[:dim], cot_f, cot_w)
    options = dict(kernel_name="wendland_c4", periodic=True)
    iso = deposit_radial_vjp(x, f, m, (h,), *rest, **options)
    vals = np.repeat(h[:, None], dim, axis=1)
    cov = deposit_radial_vjp(x, f, m, (vecs, vals), *rest, **options)
    cov = (*cov[:3], np.trace(cov[3], axis1=1, axis2=2))
    for a, b in zip(iso, cov):
        np.testing.assert_allclose(b, a, rtol=0, atol=2e-5 * np.abs(a).max())


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_adjoint_of_linear_inputs(dim, periodic):
    """<cotangent, deposit> == <gradient, input> in every branch of the kernel.

    Strongly elongated tensors: resolved, sampled, and wide but too thin for
    any quadrature point.
    """
    rng, x, m, f, H = _particles(dim, 2.0, n=800, eta=(3.0, 9.0))
    vecs, vals = _eigen(H)
    vals[:, 0] *= rng.choice([1.0, 0.3, 0.02], 800).astype(np.float32)
    if dim == 1:
        vecs = np.ones((800, 1, 1), np.float32)
    vals[0] = 0.0  # degenerate
    common = dict(kernel_name="wendland_c4", periodic=periodic)
    grid_f, grid_w = backend_deposit(
        x, f, m, BOX[:dim], GRIDS[dim], adaptive=True, structure="covariant",
        particle_hmat_eigvecs=vecs, particle_hmat_eigvals=vals, **common,
    )  # fmt: skip
    cot_f = rng.normal(size=grid_f.shape).astype(np.float32)
    cot_w = rng.normal(size=grid_w.shape).astype(np.float32)
    grad_x, grad_f, grad_m, grad_H = deposit_radial_vjp(
        x, f, m, (vecs, vals), BOX[:dim], cot_f, cot_w, **common
    )
    total_f = np.sum(cot_f.astype(np.float64) * grid_f)
    total = total_f + np.sum(cot_w.astype(np.float64) * grid_w)
    scale = np.sum(np.abs(cot_f * grid_f)) + np.sum(np.abs(cot_w * grid_w))
    assert abs(total_f - np.sum(grad_f.astype(np.float64) * f)) < 3e-6 * scale
    assert abs(total - np.sum(grad_m.astype(np.float64) * m)) < 3e-6 * scale
    assert np.all(np.isfinite(grad_x)) and np.all(np.isfinite(grad_H))
    zero = ~np.any(grad_x, axis=1)
    fraction = sampled_fraction(
        (vecs, vals), BOX[:dim], GRIDS[dim], eta_crit=4.0, **common
    )
    assert 0 < fraction < 1 and zero[0]
    assert fraction <= zero.mean()  # more: those without a quadrature point


def test_warns_below_eta_crit():
    _, x, m, f, H = _particles(3, 2.0, n=400, eta=(2.0, 6.0))
    kwargs = dict(
        averaged=False, gridnums=GRIDS[3], kernel_name="wendland_c4", structure="covariant"
    )
    with pytest.warns(UserWarning, match="narrower than eta_crit=4 cells"):
        _, pullback = smudgy.diff.deposit(_cloud(x, m, H, 3), f, **kwargs)
    assert set(pullback(np.ones((2, *GRIDS[3])))) == {
        "positions", "weights", "fields", "smoothing_tensors",
    }  # fmt: skip
    with pytest.raises(ValueError, match="needs adaptive=True and structure"):
        smudgy.diff.deposit(_cloud(x, m, H, 3), f, wrt="smoothing_lengths", **kwargs)


def test_constant_cotangent():
    """The total mass depends neither on the positions nor on H."""
    _, x, m, _, H = _particles(3, 2.0, n=300)
    value, pullback = smudgy.diff.deposit(
        _cloud(x, m, H, 3), None, False, GRIDS[3],
        kernel_name="wendland_c4", structure="covariant",
    )  # fmt: skip
    grads = pullback(np.full_like(value, 1e4))
    np.testing.assert_allclose(grads["weights"], 1e4, rtol=1e-6)
    assert not np.any(grads["positions"])
    assert not np.any(grads["smoothing_tensors"])
