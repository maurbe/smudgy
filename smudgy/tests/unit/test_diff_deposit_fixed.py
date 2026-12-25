"""Gradients of fixed-grid deposition (smudgy.diff.deposit)."""

import numpy as np
import pytest
from scipy.interpolate import BSpline

import smudgy
import smudgy.diff
from smudgy.backend.quadrants.deposition_adjoint import deposit_fixed_vjp
from smudgy.diff.testing import directional_derivative

ORDERS = {"ngp": 1, "cic": 2, "tsc": 3, "bspline4": 4, "bspline5": 5, "bspline6": 6}
SMOOTH = ["cic", "tsc", "bspline4", "bspline5", "bspline6"]
GRIDS = {1: (12,), 2: (9, 12), 3: (8, 9, 10)}
BOX = np.array([1.0, 1.5, 0.8])


def _particles(dim, n=300, fields=2, seed=3):
    rng = np.random.default_rng(seed)
    positions = (rng.random((n, dim)) * BOX[:dim]).astype(np.float32)
    weights = rng.uniform(0.5, 1.5, n).astype(np.float32)
    values = rng.normal(1.0, 1.0, (n, fields)).astype(np.float32)
    return rng, positions, weights, values


def _cloud(positions, weights, dim):
    return smudgy.PointCloud(positions, weights, boxsize=BOX[:dim], verbose=False)


def _reference_vjp(positions, fields, weights, box, cot_f, cot_w, order, periodic):
    """Float64 adjoint from dense matrices of scipy's cardinal B-splines."""
    dim = positions.shape[1]
    spline = BSpline.basis_element(np.arange(order + 1) - order / 2, extrapolate=False)
    shares, slopes = [], []
    for d, n in enumerate(cot_w.shape):
        # cell coordinate as the kernel computes it, in float32
        g = positions[:, d] * (np.float32(n) / np.float32(box[d]))
        offset = g.astype(np.float64)[:, None] - (np.arange(n) + 0.5)
        images = np.arange(-1, 2) * n if periodic else [0]
        share = sum(np.nan_to_num(spline(offset + i)) for i in images)
        slope = sum(np.nan_to_num(spline(offset + i, nu=1)) for i in images)
        shares.append(share)
        slopes.append(slope * n / box[d])

    def gather(grid, factors):
        """sum_c grid_c prod_d factors[d][p, c_d] per particle."""
        axes = "abc"[:dim]
        spec = ",".join(["p" + a for a in axes]) + f",{axes}->p"
        return np.einsum(spec, *factors, grid.astype(np.float64), optimize=True)

    m, f = weights.astype(np.float64), fields.astype(np.float64)
    grad_f = np.stack([m * gather(c, shares) for c in cot_f], axis=1)

    def combined(factors):
        return gather(cot_w, factors) + sum(
            f[:, k] * gather(c, factors) for k, c in enumerate(cot_f)
        )

    grad_x = [
        m * combined([slopes[e] if e == d else shares[e] for e in range(dim)])
        for d in range(dim)
    ]
    return np.stack(grad_x, axis=1), grad_f, combined(shares)


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("name", list(ORDERS))
def test_matches_float64_reference(name, dim, periodic):
    """Every particle's gradient, including those at the grid's edges."""
    rng, x, m, f = _particles(dim)
    grid, box = GRIDS[dim], BOX[:dim].astype(np.float32)
    cot_f = rng.normal(size=(2, *grid)).astype(np.float32)
    cot_w = rng.normal(size=grid).astype(np.float32)
    got = deposit_fixed_vjp(
        x, f, m, box, cot_f, cot_w, kernel_name=name, periodic=periodic
    )
    ref = _reference_vjp(x, f, m, box, cot_f, cot_w, ORDERS[name], periodic)
    for g, r in zip(got, ref):
        assert g.shape == r.shape
        np.testing.assert_allclose(g, r, atol=2e-5 * max(np.abs(r).max(), 1e-3))


@pytest.mark.parametrize("averaged", [False, True, [True, False]])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("name", ["tsc", "bspline5"])
def test_finite_differences(name, dim, averaged):
    """All inputs of the public function, through both outputs."""
    rng, x, m, f = _particles(dim, n=1500)
    kwargs = dict(
        averaged=averaged,
        gridnums=GRIDS[dim],
        adaptive=False,
        kernel_name=name,
        return_weights=True,
    )
    cot_f = rng.normal(size=(2, *GRIDS[dim]))
    cot_w = rng.normal(size=GRIDS[dim])

    def loss(x, m, f):
        grid_f, grid_w = _cloud(x, m, dim).deposit(np.asarray(f, np.float32), **kwargs)
        return np.sum(cot_f * grid_f) + np.sum(cot_w * grid_w)

    _, pullback = smudgy.diff.deposit(_cloud(x, m, dim), f, **kwargs)
    grads = pullback((cot_f, cot_w))
    cell = float(np.min(BOX[:dim] / GRIDS[dim]))

    for name_, step, fn in (
        ("positions", 0.02 * cell, lambda v: loss(v, m, f)),
        ("weights", 0.02, lambda v: loss(x, v, f)),
        ("fields", 0.05, lambda v: loss(x, m, v)),
    ):
        base = {"positions": x, "weights": m, "fields": f}[name_]
        # along the gradient's signs plus noise: far from cancelling out
        direction = np.sign(grads[name_]) * rng.uniform(0.2, 1.0, base.shape)
        expected = directional_derivative(fn, base, direction, step)
        assert np.sum(grads[name_] * direction) == pytest.approx(expected, rel=3e-3)


@pytest.mark.parametrize("name", list(ORDERS))
def test_adjoint_of_linear_inputs(name):
    """<cotangent, deposit(f)> == <pullback(cotangent), f>, same for the weights."""
    rng, x, m, f = _particles(3)
    pc = _cloud(x, m, 3)
    kwargs = dict(averaged=False, gridnums=GRIDS[3], adaptive=False, kernel_name=name)
    wrt = ("weights", "fields")
    grid, pullback = smudgy.diff.deposit(pc, f, wrt=wrt, **kwargs)
    cot = rng.normal(size=grid.shape).astype(np.float32)
    grads = pullback(cot)
    assert set(grads) == set(wrt)
    lhs = np.sum(cot.astype(np.float64) * grid)
    scale = np.sum(np.abs(cot.astype(np.float64) * grid))
    assert abs(lhs - np.sum(grads["fields"].astype(np.float64) * f)) < 1e-6 * scale
    assert abs(lhs - np.sum(grads["weights"].astype(np.float64) * m)) < 1e-6 * scale


@pytest.mark.parametrize("name", SMOOTH)
def test_mass_conservation(name):
    """The total mass does not depend on the positions."""
    _, x, m, _ = _particles(3)
    grid, pullback = smudgy.diff.deposit(
        _cloud(x, m, 3), None, False, GRIDS[3], adaptive=False, kernel_name=name
    )
    grads = pullback(np.ones_like(grid))
    np.testing.assert_allclose(grads["weights"], 1.0, rtol=1e-5)
    assert np.abs(grads["positions"]).max() < 1e-4  # in units of 1 / cell ~ 10


def test_value_is_that_of_deposit():
    _, x, m, f = _particles(2)
    pc = _cloud(x, m, 2)
    pc.add_fields("u", f)
    args = dict(averaged=[True, False, True], gridnums=16, kernel_name="tsc")
    fields = ["u", f[:, 0]]
    value, pullback = smudgy.diff.deposit(pc, fields, adaptive=False, **args)
    # atomic additions run in a varying order: equal up to rounding
    np.testing.assert_allclose(
        value, pc.deposit(fields, adaptive=False, **args), rtol=1e-5, atol=1e-5
    )
    grads = pullback(np.ones_like(value))
    assert [g.shape for g in grads["fields"]] == [(300, 2), (300, 1)]


def test_field_gradient_has_the_shape_of_the_field():
    _, x, m, f = _particles(2)
    pc = _cloud(x, m, 2)
    pc.add_fields("u", f)
    kwargs = dict(averaged=False, gridnums=8, adaptive=False, kernel_name="cic")
    for fields, shape in ((f, (300, 2)), (f[:, 0], (300,)), ("u", (300, 2))):
        value, pullback = smudgy.diff.deposit(pc, fields, **kwargs)
        assert pullback(value)["fields"].shape == shape


def test_pullback_is_reusable_and_ignores_changes_to_the_value():
    rng, x, m, f = _particles(2)
    kwargs = dict(averaged=True, gridnums=8, adaptive=False, kernel_name="tsc")
    value, pullback = smudgy.diff.deposit(_cloud(x, m, 2), f, **kwargs)
    cot = rng.normal(size=value.shape)
    before = pullback(cot)
    value[:] = 0.0
    after = pullback(cot)
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])


def test_average_with_empty_cells_is_finite():
    x = np.array([[0.5, 0.5], [0.52, 0.51]], np.float32)
    pc = smudgy.PointCloud(x, np.ones(2), boxsize=1.0, verbose=False)
    value, pullback = smudgy.diff.deposit(
        pc, np.array([1.0, 2.0]), True, 16, adaptive=False, kernel_name="cic"
    )
    for grad in pullback(np.ones_like(value)).values():
        assert np.all(np.isfinite(grad)) and np.abs(grad).max() < 1e3


def test_none_cotangent_is_zero():
    rng, x, m, f = _particles(2)
    _, pullback = smudgy.diff.deposit(
        _cloud(x, m, 2), f, False, 8, adaptive=False, kernel_name="tsc",
        return_weights=True,
    )  # fmt: skip
    cot_w = rng.normal(size=(8, 8))
    got, ref = pullback((None, cot_w)), pullback((np.zeros((2, 8, 8)), cot_w))
    np.testing.assert_array_equal(got["positions"], ref["positions"])
    assert not np.any(got["fields"])


def test_errors():
    _, x, m, f = _particles(2)
    pc = _cloud(x, m, 2)
    fixed = dict(averaged=False, gridnums=8, adaptive=False)
    with pytest.raises(NotImplementedError, match="covariant"):
        smudgy.diff.deposit(
            pc, None, False, 8, kernel_name="cubic_spline", structure="covariant"
        )
    with pytest.raises(ValueError, match="adaptive=True"):
        smudgy.diff.deposit(pc, f, kernel_name="cic", wrt="smoothing_lengths", **fixed)
    with pytest.raises(NotImplementedError, match="extent"):
        smudgy.diff.deposit(pc, f, extent=[[0, 1]] * 2, kernel_name="cic", **fixed)
    with pytest.raises(ValueError, match="ngp"):
        smudgy.diff.deposit(pc, f, kernel_name="ngp", **fixed)
    with pytest.raises(ValueError, match="unknown 'wrt'"):
        smudgy.diff.deposit(pc, f, kernel_name="cic", wrt="h", **fixed)
    with pytest.raises(ValueError, match="fields=None"):
        smudgy.diff.deposit(pc, None, kernel_name="cic", wrt="fields", **fixed)
    _, pullback = smudgy.diff.deposit(pc, f, kernel_name="cic", **fixed)
    with pytest.raises(ValueError, match="shape"):
        pullback(np.ones((8, 8)))
    numpy_pc = smudgy.PointCloud(x, m, boxsize=2.0, backend="numpy", verbose=False)
    with pytest.raises(NotImplementedError, match="backend"):
        smudgy.diff.deposit(numpy_pc, f, kernel_name="cic", **fixed)
