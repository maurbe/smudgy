"""Gradients of SPH interpolation (smudgy.diff.interpolate)."""

import itertools

import numpy as np
import pytest

import smudgy
import smudgy.diff
from smudgy import execution, get_kernel
from smudgy.backend.kernel_table import SPHERICAL
from smudgy.backend.quadrants.interpolation_adjoint import interpolate_vjp
from smudgy.diff.testing import directional_derivative

BOX = np.array([1.0, 1.5, 0.8])
KERNELS = [name for name in SPHERICAL if name != "tophat"]
FROZEN = dict(freeze_smoothing=True, freeze_density=True)
SMOOTHING = {"isotropic": "smoothing_lengths", "covariant": "smoothing_tensors"}


def _cloud(dim, structure, n, k, name="wendland_c4", periodic=True, seed=5):
    rng = np.random.default_rng(seed)
    x = (rng.random((n, dim)) * BOX[:dim]).astype(np.float32)
    m = rng.uniform(0.5, 1.5, n).astype(np.float32)
    pc = smudgy.PointCloud(x, m, boxsize=BOX[:dim] if periodic else None, verbose=False)
    pc.compute_smoothing(num_neighbors=k, structure=structure)
    pc.compute_density(name, structure)
    f = rng.normal(1.0, 1.0, (n, 2)).astype(np.float32)
    queries = (rng.random((n * 3 // 4, dim)) * BOX[:dim]).astype(np.float32)
    return rng, pc, f, queries


def _field64(xq, x, v, f, h, nn, name, box):
    """Float64 interpolation from the definition; the pair terms, (N, K, F)."""
    dim = x.shape[1]
    h = h / max(SPHERICAL[name].support, 1.0)
    r = xq[:, None] - x[nn]
    if box is not None:
        r = r - box * np.round(r / box)
    if h.ndim == 1:
        q, volume = np.linalg.norm(r, axis=2) / h[nn], h**dim
    else:
        q = np.linalg.norm(np.einsum("nkab,nkb->nka", np.linalg.inv(h)[nn], r), axis=2)
        volume = np.linalg.det(h)
    w = get_kernel(name, dim)._kernel_values(q) * SPHERICAL[name].sigma[dim - 1]
    return (v[nn] * w / volume[nn])[..., None] * f[nn]


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("name", KERNELS)
def test_matches_float64_reference(name, structure, dim, periodic):
    """Every gradient entry against float64 finite differences."""
    rng, pc, f, queries = _cloud(dim, structure, 40, 10, name, periodic)
    inputs, _ = pc._interpolation_inputs(f, queries, "field", structure)
    nn, box = inputs["nn_inds"], BOX[:dim] if periodic else None
    cot = rng.normal(size=(30, 2)).astype(np.float32)
    got_q, got_x, got_v, got_f, got_h = interpolate_vjp(cot, **inputs)
    forward = execution._dispatch("interpolate", backend="quadrants", **inputs)

    keys = ("query_positions", "positions", "weights", "fields", "h")
    xq, x, v, f, h = (np.float64(inputs[k]) for k in keys)
    if h.ndim == 3:
        h = 0.5 * (h + np.swapaxes(h, 1, 2))

    def loss(xq=xq, x=x, v=v, f=f, h=h):
        return np.sum(cot[:, None] * _field64(xq, x, v, f, h, nn, name, box))

    reference = _field64(xq, x, v, f, h, nn, name, box).sum(axis=1)
    np.testing.assert_allclose(forward, reference, atol=2e-4 * np.abs(reference).max())

    def numerical(key, value, step=1e-6):
        ref = np.zeros_like(value)
        for i in np.ndindex(value.shape):
            if key == "h" and value.ndim == 3 and i[1] > i[2]:
                ref[i] = ref[i[0], i[2], i[1]]
                continue
            d = np.zeros_like(value)
            d[i] += 0.5 * step
            j = (i[0], i[2], i[1]) if key == "h" and value.ndim == 3 else i
            d[j] += 0.5 * step
            ref[i] = (loss(**{key: value + d}) - loss(**{key: value - d})) / (2 * step)
        return ref

    if h.ndim == 3:
        np.testing.assert_array_equal(got_h, np.swapaxes(got_h, 1, 2))
    for key, got, value in (
        ("xq", got_q, xq), ("x", got_x, x), ("v", got_v, v), ("f", got_f, f), ("h", got_h, h),
    ):  # fmt: skip
        ref = numerical(key, value)
        assert got.shape == ref.shape and got.dtype == np.float32
        np.testing.assert_allclose(
            got, ref, rtol=0, atol=3e-4 * np.abs(ref).max(), err_msg=key
        )


@pytest.mark.parametrize("at_particles", [False, True])
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_finite_differences(structure, dim, at_particles):
    """The public function against the package's own forward pass."""
    rng, pc, f, queries = _cloud(dim, structure, 1000, 32)
    queries = None if at_particles else queries
    value, pullback = smudgy.diff.interpolate(pc, f, queries, structure=structure, **FROZEN)
    np.testing.assert_array_equal(value, pc.interpolate(f, queries, structure=structure))
    cot = rng.normal(size=value.shape)
    grads = pullback(cot)
    expected_names = {"positions", "weights", "fields", "density", SMOOTHING[structure]}
    assert {*grads} == expected_names | (set() if at_particles else {"query_positions"})

    inputs, _ = pc._interpolation_inputs(f, queries, "field", structure)
    rho = np.float64(pc.get(f"density_{structure}"))
    m = np.float64(pc.weights)

    def loss(name, v):
        changed = {
            "positions": lambda: {"positions": v}
            | ({"query_positions": v} if at_particles else {}),
            "query_positions": lambda: {"query_positions": v},
            "weights": lambda: {"weights": v / rho},
            "density": lambda: {"weights": m / v},
            "fields": lambda: {"fields": v},
            SMOOTHING[structure]: lambda: {"h": v, "cache": None},
        }[name]()
        changed = {k: None if a is None else np.float32(a) for k, a in changed.items()}
        out = execution._dispatch(
            "interpolate", backend="quadrants", **{**inputs, **changed}
        )
        return np.sum(cot * out)

    h = inputs["h"]
    size = float(np.median(h if h.ndim == 1 else np.linalg.eigvalsh(h)[:, 0]))
    for name, base, step in (
        ("positions", inputs["positions"], 0.01 * size),
        ("query_positions", inputs["query_positions"], 0.01 * size),
        ("weights", m, 0.02),
        ("density", rho, 0.02 * rho.min()),
        ("fields", f, 0.05),
        (SMOOTHING[structure], h, 0.01 * size),
    ):
        if name not in grads:
            continue
        assert grads[name].shape == base.shape
        direction = np.sign(grads[name])
        expected = directional_derivative(lambda v: loss(name, v), base, direction, step)
        assert np.sum(grads[name] * direction) == pytest.approx(expected, rel=5e-3), name


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_chain_with_density(structure):
    """Weights and positions through value and density, at fixed smoothing."""
    rng, pc, f, queries = _cloud(3, structure, 1000, 32)
    _, density_pullback = smudgy.diff.compute_density(
        pc, "wendland_c4", structure, freeze_smoothing=True
    )
    value, pullback = smudgy.diff.interpolate(pc, f, queries, structure=structure, **FROZEN)
    cot = rng.normal(size=value.shape)
    grads = pullback(cot)
    through_density = density_pullback(grads["density"])
    density_inputs = pc._density_inputs("wendland_c4", structure)
    inputs, _ = pc._interpolation_inputs(f, queries, "field", structure)

    def loss(x, m):
        x, m = np.float32(x), np.float32(m)
        changed = dict(query_positions=x, positions=x, weights=m)
        rho = execution._dispatch(
            "compute_density", backend="quadrants", **{**density_inputs, **changed}
        )
        changed = dict(positions=x, weights=m / rho)
        return np.sum(
            cot
            * execution._dispatch(
                "interpolate", backend="quadrants", **{**inputs, **changed}
            )
        )

    x, m = inputs["positions"], pc.weights
    size = float(np.cbrt(np.prod(BOX) / 1000))
    for name, function, base, step in (
        ("positions", lambda v: loss(v, m), x, 0.01 * size),
        ("weights", lambda v: loss(x, v), m, 0.02),
    ):
        grad = grads[name] + through_density[name]
        direction = np.sign(grad)
        expected = directional_derivative(function, base, direction, step)
        assert np.sum(grad * direction) == pytest.approx(expected, rel=5e-3), name


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_identities(structure):
    """Adjoint of a linear map, translation invariance, finite at r = 0."""
    rng, pc, f, queries = _cloud(3, structure, 600, 24)
    queries[:50] = pc.positions[:50]
    value, pullback = smudgy.diff.interpolate(pc, f, queries, structure=structure, **FROZEN)
    cot = rng.normal(size=value.shape)
    grads = pullback(cot)
    assert all(np.all(np.isfinite(g)) for g in grads.values())
    scale, total = np.sum(np.abs(cot * value)), np.sum(cot * value)
    assert abs(total - np.sum(np.float64(grads["fields"]) * f)) < 3e-6 * scale
    assert abs(total - np.sum(np.float64(grads["weights"]) * pc.weights)) < 3e-6 * scale
    moved = sum(np.float64(grads[k]).sum(axis=0) for k in ("positions", "query_positions"))
    assert np.all(np.abs(moved) < 1e-5 * np.sum(np.abs(grads["positions"])))


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_wrt_subsets(structure):
    """Skipping gradients does not change the others."""
    rng, pc, f, queries = _cloud(3, structure, 300, 16)
    value, pullback = smudgy.diff.interpolate(pc, f, queries, structure=structure, **FROZEN)
    cot = rng.normal(size=value.shape)
    full = pullback(cot)
    for wrt in [*full, *itertools.combinations(full, 2)]:
        only = smudgy.diff.interpolate(pc, f, queries, structure=structure, **FROZEN, wrt=wrt)[1](cot)
        assert tuple(only) == ((wrt,) if isinstance(wrt, str) else wrt)
        for name, grad in only.items():
            atol = 1e-5 * np.abs(full[name]).max()
            np.testing.assert_allclose(grad, full[name], rtol=0, atol=atol, err_msg=name)


def test_fields_structure_and_errors():
    rng, pc, f, queries = _cloud(3, "isotropic", 300, 16)
    pc.add_fields("temperature", f[:, 0])
    value, pullback = smudgy.diff.interpolate(pc, ["temperature", f], structure="isotropic", **FROZEN)
    parts = pullback(np.ones(value.shape))["fields"]
    assert [p.shape for p in parts] == [(300, 1), (300, 2)]
    value, pullback = smudgy.diff.interpolate(pc, f[:, 0], structure="isotropic", **FROZEN)
    assert pullback(np.ones(value.shape))["fields"].shape == (300,)
    with pytest.raises(ValueError, match="must have shape"):
        pullback(np.ones(300))
    with pytest.raises(ValueError, match="Unsupported interpolation mode"):
        smudgy.diff.interpolate(pc, f, mode="laplacian", structure="isotropic", **FROZEN)
    with pytest.raises(ValueError, match="query_positions=None"):
        smudgy.diff.interpolate(pc, f, structure="isotropic", **FROZEN, wrt="query_positions")
    with pytest.raises(ValueError, match="unknown 'wrt'"):
        smudgy.diff.compute_density(pc, "wendland_c4", "isotropic", wrt="density")
    pc.compute_density("tophat", "isotropic")
    with pytest.raises(ValueError, match="no useful gradient"):
        smudgy.diff.interpolate(pc, f, queries, structure="isotropic", **FROZEN)
    wrt = ("weights", "fields", "density")
    _, pullback = smudgy.diff.interpolate(pc, f, queries, structure="isotropic", **FROZEN, wrt=wrt)
    assert tuple(pullback(np.ones((225, 2)))) == wrt
