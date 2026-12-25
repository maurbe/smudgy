"""Gradients of separable, projected and windowed deposition (smudgy.diff.deposit)."""

import itertools
import warnings

import numpy as np
import pytest
from scipy.special import erf

import smudgy
import smudgy.diff
from smudgy.backend.quadrants.deposition_adjoint import (
    deposit_separable_vjp,
    project_2d_vjp,
)
from smudgy.backend.quadrants.tensor_utils import project_2d
from smudgy.diff.testing import directional_derivative

GRIDS = {1: (16,), 2: (12, 15), 3: (12, 15, 10)}
BOX = np.array([1.0, 1.5, 0.8])
TILTED = np.linalg.qr(np.array([[1.0, 0.3, -0.5], [0.2, 1.0, 0.4]]).T)[0].T


def _antiderivative(name, q):
    """Integral of the normalised 1D separable kernel from 0 to q (float64)."""
    s, a = np.sign(q), np.abs(q)
    if name == "tophat":
        return s * np.minimum(a, 0.5)
    if name == "tsc":
        a = np.minimum(a, 1.5)
        return s * (a - a * a / 3.0) / 1.5
    return s * 0.5 * erf(np.minimum(a, 3.0))


@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("name,support", [("tophat", 0.5), ("tsc", 1.5), ("gaussian", 3.0)])
def test_separable_matches_float64_reference(name, support, dim, periodic, capped):
    """Every particle's gradient, with a different h on every axis."""
    rng = np.random.default_rng(7)
    grid, box, n = GRIDS[dim], BOX[:dim], 80
    x = (rng.random((n, dim)) * box).astype(np.float32)
    m = rng.uniform(0.5, 1.5, n).astype(np.float32)
    f = rng.normal(1, 1, (n, 2)).astype(np.float32)
    # half-widths from below one cell to several, or beyond half the box
    radius = rng.uniform(0.45, 0.8, (n, dim)) if capped else rng.uniform(0.02, 0.3, (n, dim))
    h = (radius / support).astype(np.float32)
    cot_f = rng.normal(size=(2, *grid)).astype(np.float32)
    cot_w = rng.normal(size=grid).astype(np.float32)
    got_x, got_f, got_m, got_h = deposit_separable_vjp(
        x, f, m, h, box, cot_f, cot_w, kernel_name=name, periodic=periodic
    )

    def shares(x, h):
        if periodic:
            limit = 0.5 * box.min() / support
            h = h * np.minimum(1.0, limit / h.max(axis=1, keepdims=True))
        result = np.ones((n, 1))
        for d, cells in enumerate(grid):
            faces = np.arange(cells + 1) * box[d] / cells
            axis = np.zeros((n, cells))
            for image in (-1, 0, 1) if periodic else (0,):
                q = (faces + image * box[d] - x[:, d, None]) / h[:, d, None]
                axis += np.diff(_antiderivative(name, q), axis=1)
            result = (result[:, :, None] * axis[:, None, :]).reshape(n, -1)
        return result

    g = cot_w.reshape(1, -1) + f.astype(np.float64) @ cot_f.reshape(2, -1)

    def loss(x, h):
        return m * np.sum(g * shares(x, h), axis=1)

    x64, h64, step = x.astype(np.float64), h.astype(np.float64), 1e-6
    unit = np.eye(dim)
    ref_x = [(loss(x64 + step * e, h64) - loss(x64 - step * e, h64)) for e in unit]
    ref_h = [(loss(x64, h64 + step * e) - loss(x64, h64 - step * e)) for e in unit]
    ref_x, ref_h = (np.stack(r, axis=1) / (2 * step) for r in (ref_x, ref_h))
    ref_m = np.sum(g * shares(x64, h64), axis=1)
    ref_f = m[:, None] * (shares(x64, h64) @ cot_f.reshape(2, -1).T)
    # tophat and the truncated gaussian: slope jumps where the edge meets a face
    allowed = 0.0 if name == "tsc" else 0.03
    for got, ref in ((got_x, ref_x), (got_h, ref_h), (got_m, ref_m), (got_f, ref_f)):
        assert got.shape == ref.shape
        wrong = np.abs(got - ref) > 1e-4 * np.abs(ref).max() + 1e-5
        assert wrong.mean() <= allowed


@pytest.mark.parametrize("plane", [(0, 1), (2, 0), TILTED])
def test_project_2d_vjp(plane):
    """Against float64 finite differences, including a round shadow."""
    rng = np.random.default_rng(8)
    B = rng.normal(size=(30, 3, 3))
    H = B @ B.transpose(0, 2, 1) + 0.3 * np.eye(3)
    H[0] = 0.7 * np.eye(3)  # equal eigenvalues
    G = rng.normal(size=(30, 2, 2))
    G = G + G.transpose(0, 2, 1)
    P = np.eye(3)[list(plane)] if np.shape(plane) == (2,) else plane

    def loss(H):
        vals, vecs = np.linalg.eigh(P @ H @ H @ P.T)
        root = np.einsum("nac,nc,nbc->nab", vecs, np.sqrt(vals), vecs)
        return np.sum(G * root, axis=(1, 2))

    _, vals, vecs = project_2d(H, plane)
    got = project_2d_vjp(H, G, vals, vecs, plane)
    ref, step, unit = np.zeros_like(H), 1e-5, np.eye(3)
    for a, b in itertools.combinations_with_replacement(range(3), 2):
        dH = 0.5 * step * (np.outer(unit[a], unit[b]) + np.outer(unit[b], unit[a]))
        ref[:, a, b] = ref[:, b, a] = (loss(H + dH) - loss(H - dH)) / (2 * step)
    np.testing.assert_allclose(got, ref, atol=2e-5 * np.abs(ref).max())


def _cloud(x, m, structure, smoothing, periodic=True):
    pc = smudgy.PointCloud(x, m, boxsize=BOX if periodic else None, verbose=False)
    if structure == "covariant":
        pc.set_smoothing(structure=structure, smoothing_tensors=smoothing)
    elif structure is not None:
        pc.set_smoothing(structure=structure, smoothing_lengths=smoothing)
    return pc


GEOMETRIES = {
    "box": dict(gridnums=GRIDS[3]),
    "extent": dict(gridnums=(9, 11, 8), extent=[[0.1, 0.8], [0.2, 1.3], [0.1, 0.7]]),
    "plane": dict(gridnums=(15, 12), plane_projection=[1, 0]),
    "plane+extent": dict(
        gridnums=(8, 12),
        plane_projection=[2, 1],
        extent=[[0.1, 0.8], [0.2, 1.3], [0.1, 0.7]],
    ),
    "tilted": dict(
        gridnums=(10, 9), plane_projection=TILTED, extent=[[-0.45, 0.4], [-0.4, 0.45]]
    ),
    "tilted slab": dict(
        gridnums=(10, 9),
        plane_projection=TILTED,
        extent=[[-0.45, 0.4], [-0.4, 0.45], [-0.2, 0.3]],
        plane_center=[0.4, 0.7, 0.5],
    ),
}
CASES = [
    (None, "tsc"),
    ("separable", "gaussian"),
    ("isotropic", "wendland_c4"),
    ("covariant", "wendland_c4"),
]


def _case(structure, geometry, n=1500):
    rng = np.random.default_rng(9)
    x = (rng.random((n, 3)) * BOX).astype(np.float32)
    m = rng.uniform(0.5, 1.5, n).astype(np.float32)
    f = rng.normal(1.0, 1.0, (n, 2)).astype(np.float32)
    radius = rng.uniform(0.24, 0.38, n)
    smoothing = radius / (3 if structure == "separable" else 2)
    if structure == "covariant":
        vecs = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
        vals = rng.uniform(0.24, 0.38, (n, 3)) / 2
        smoothing = np.einsum("nac,nc,nbc->nab", vecs, vals, vecs)
    return rng, x, m, f, smoothing


def _distance_to_edges(x, geometry):
    """Distance of every particle's centre to the edges of the window."""
    extent = geometry.get("extent")
    if extent is None:
        return np.full(len(x), np.inf)
    extent = np.array(extent)
    basis = np.asarray(geometry.get("plane_projection", [0]))
    if basis.shape == (2, 3):
        rel = x - np.array(geometry.get("plane_center", BOX / 2))
        rel = (rel + BOX / 2) % BOX - BOX / 2
        # moving a particle across its periodic boundary also makes it jump
        wrap = np.min(BOX / 2 - np.abs(rel), axis=1)
        x = rel @ np.vstack([basis, np.cross(*basis)])[: len(extent)].T
    else:
        wrap = np.inf
    return np.minimum(np.min(np.abs(x[..., None] - extent), axis=(1, 2)), wrap)


@pytest.mark.parametrize("averaged", [False, True])
@pytest.mark.parametrize("geometry", list(GEOMETRIES))
@pytest.mark.parametrize("structure,kernel_name", CASES)
def test_finite_differences(structure, kernel_name, geometry, averaged):
    geometry = GEOMETRIES[geometry]
    if structure == "separable" and np.shape(geometry.get("plane_projection")) == (2, 3):
        pytest.skip("separable kernels only project onto coordinate planes")
    rng, x, m, f, smoothing = _case(structure, geometry)
    kwargs = dict(
        averaged=averaged,
        adaptive=structure is not None,
        structure=structure,
        kernel_name=kernel_name,
        return_weights=True,
        **geometry,
    )
    cot_f = rng.normal(size=(2, *geometry["gridnums"]))
    cot_w = rng.normal(size=geometry["gridnums"])

    def loss(**changed):
        args = dict(x=x, m=m, f=f, s=smoothing) | changed
        pc = _cloud(args["x"], args["m"], structure, args["s"])
        grid_f, grid_w = pc.deposit(args["f"].astype(np.float32), **kwargs)
        return np.sum(cot_f * grid_f) + np.sum(cot_w * grid_w)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*narrower than eta_crit")  # no particle below eta_crit
        value, pullback = smudgy.diff.deposit(
            _cloud(x, m, structure, smoothing), f, **kwargs
        )
    reference = _cloud(x, m, structure, smoothing).deposit(f, **kwargs)
    for got, ref in zip(value, reference):
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
    grads = pullback((cot_f, cot_w))

    step = 2e-3
    inputs = [("positions", "x", x, step), ("weights", "m", m, 0.02), ("fields", "f", f, 0.05)]
    if structure is not None:
        name = "smoothing_tensors" if structure == "covariant" else "smoothing_lengths"
        inputs.append((name, "s", smoothing, 1e-3))
    else:
        assert "smoothing_lengths" not in grads
    for name, key, base, h in inputs:
        grad = grads[name]
        assert grad.shape == base.shape and grad.dtype == np.float32
        size = rng.uniform(0.2, 1.0, grad.shape)
        if grad.ndim == 3:
            size = size + np.swapaxes(size, 1, 2)
        direction = np.sign(grad) * size
        if key == "x":  # stay on the same side of the window's edges
            direction[_distance_to_edges(x, geometry) < 4 * step] = 0.0
        expected = directional_derivative(lambda v: loss(**{key: v}), base, direction, h)
        assert np.sum(grad * direction) == pytest.approx(expected, rel=1e-2), name


@pytest.mark.parametrize("structure,kernel_name", CASES)
def test_particles_outside_the_window(structure, kernel_name):
    """Zero gradients outside the extent; the same with and without boxsize."""
    rng, x, m, f, smoothing = _case(structure, None)
    geometry = GEOMETRIES["extent"]
    lo, hi = np.array(geometry["extent"], np.float32).T
    inside = np.all((x >= lo) & (x <= hi), axis=1)
    kwargs = dict(
        averaged=False, adaptive=structure is not None, structure=structure,
        kernel_name=kernel_name, **geometry,
    )  # fmt: skip
    cot = rng.normal(size=(2, *geometry["gridnums"]))
    grads = [
        smudgy.diff.deposit(_cloud(x, m, structure, smoothing, p), f, **kwargs)[1](cot)
        for p in (True, False)
    ]
    for name, grad in grads[0].items():
        assert not np.any(grad[~inside]), name
        assert np.any(grad[inside]), name
        np.testing.assert_array_equal(grad, grads[1][name])


def test_position_gradient_lies_in_the_plane():
    rng, x, m, f, h = _case("isotropic", None)
    pc = _cloud(x, m, "isotropic", h)
    for name, normal in (("plane", [0, 0, 1]), ("tilted slab", np.cross(*TILTED))):
        geometry = GEOMETRIES[name]
        _, pullback = smudgy.diff.deposit(
            pc, None, False, structure="isotropic", kernel_name="wendland_c4", **geometry
        )
        grad = pullback(rng.normal(size=geometry["gridnums"]))["positions"]
        assert np.abs(grad @ normal).max() < 1e-5 * np.abs(grad).max()


def test_separable_tophat_has_position_gradients():
    """Integrated exactly over the cells, unlike the radial tophat."""
    _, x, m, _, h = _case("separable", None)
    kwargs = dict(averaged=False, gridnums=GRIDS[3], kernel_name="tophat")
    pc = _cloud(x, m, "separable", h)
    value, pullback = smudgy.diff.deposit(pc, None, structure="separable", **kwargs)
    cot = np.random.default_rng(0).normal(size=value.shape)
    assert np.any(pullback(cot)["positions"])
    with pytest.raises(ValueError, match="tophat"):
        smudgy.diff.deposit(pc, None, structure="isotropic", **kwargs)
