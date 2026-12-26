"""Gradients of interpolated gradients, divergences and curls (smudgy.diff.interpolate)."""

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
KERNELS = [name for name in SPHERICAL if name not in ("tophat", "tsc")]
FROZEN = dict(freeze_smoothing=True, freeze_density=True)
SMOOTHING = {"isotropic": "smoothing_lengths", "covariant": "smoothing_tensors"}
MODES = [
    (mode, dim)
    for mode in ("gradient", "divergence", "curl")
    for dim in (1, 2, 3)
    if (mode, dim) != ("curl", 1)
]


def _cloud(mode, dim, structure, n, k, name="wendland_c4", periodic=True):
    """Return a point cloud with two fields: scalars, or vectors as (N, 2 * D)."""
    rng = np.random.default_rng(7)
    x = (rng.random((n, dim)) * BOX[:dim]).astype(np.float32)
    m = rng.uniform(0.5, 1.5, n).astype(np.float32)
    pc = smudgy.PointCloud(x, m, boxsize=BOX[:dim] if periodic else None, verbose=False)
    pc.compute_smoothing(num_neighbors=k, structure=structure)
    pc.compute_density(name, structure)
    size = 1 if mode == "gradient" else dim
    f = [rng.normal(1.0, 1.0, (n, size)).astype(np.float32) for _ in range(2)]
    queries = (rng.random((n * 3 // 4, dim)) * BOX[:dim]).astype(np.float32)
    return rng, pc, f, queries


def _interpolate64(mode, xq, x, v, f, h, nn, name, box):
    """Float64 interpolation from the definition, summed over the neighbours."""
    dim = x.shape[1]
    h = h / max(SPHERICAL[name].support, 1.0)
    r = xq[:, None] - x[nn]
    if box is not None:
        r = r - box * np.round(r / box)
    if h.ndim == 1:
        h = h[:, None, None] * np.eye(dim)
    inverse = np.linalg.inv(h)[nn]
    xi = np.einsum("nkab,nkb->nka", inverse, r)
    q = np.linalg.norm(xi, axis=2)
    slope = get_kernel(name, dim)._kernel_gradient_values(q) / q
    slope *= SPHERICAL[name].sigma[dim - 1] * v[nn] / np.linalg.det(h)[nn]
    grad = slope[..., None] * np.einsum("nkba,nkb->nka", inverse, xi)
    if mode == "gradient":
        return np.einsum("nka,nkf->nfa", grad, f[nn])
    if mode == "divergence":
        return np.einsum("nka,nkfa->nf", grad, f[nn])
    curl = np.cross(
        np.pad(grad, [(0, 0), (0, 0), (0, 3 - dim)])[:, :, None],
        np.pad(f[nn], [(0, 0), (0, 0), (0, 0), (0, 3 - dim)]),
    ).sum(axis=1)
    return curl if dim == 3 else curl[..., 2]


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("mode, dim", MODES)
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("name", KERNELS)
def test_matches_float64_reference(name, structure, mode, dim, periodic):
    """Every gradient entry against float64 finite differences."""
    rng, pc, f, queries = _cloud(mode, dim, structure, 24, 10, name, periodic)
    inputs, _ = pc._interpolation_inputs(f, queries, mode, structure)
    nn, box = inputs["nn_inds"], BOX[:dim] if periodic else None
    forward = execution._dispatch("interpolate", backend="quadrants", **inputs)
    cot = rng.normal(size=forward.shape).astype(np.float32)
    grads = interpolate_vjp(cot, **inputs)

    keys = ("query_positions", "positions", "weights", "fields", "h")
    values = [np.float64(inputs[k]) for k in keys]
    if values[4].ndim == 3:
        values[4] = 0.5 * (values[4] + np.swapaxes(values[4], 1, 2))
        np.testing.assert_array_equal(grads[4], np.swapaxes(grads[4], 1, 2))

    def loss(values):
        return np.sum(cot * _interpolate64(mode, *values, nn, name, box))

    reference = _interpolate64(mode, *values, nn, name, box)
    np.testing.assert_allclose(forward, reference, atol=3e-4 * np.abs(reference).max())
    for k, key in enumerate(keys):
        ref, step = np.zeros_like(values[k]), 1e-6
        symmetric = values[k].ndim == 3 and key == "h"
        for i in np.ndindex(ref.shape):
            j = (i[0], i[2], i[1]) if symmetric else i
            d = np.zeros_like(ref)
            d[i] += 0.5 * step
            d[j] += 0.5 * step
            up, down = ([*values[:k], values[k] + s * d, *values[k + 1 :]] for s in (1, -1))
            ref[i] = (loss(up) - loss(down)) / (2 * step)
        assert grads[k].shape == ref.shape and grads[k].dtype == np.float32
        atol = 5e-4 * np.abs(ref).max()
        np.testing.assert_allclose(grads[k], ref, rtol=0, atol=atol, err_msg=key)


@pytest.mark.parametrize("at_particles", [False, True])
@pytest.mark.parametrize("mode, dim", [m for m in MODES if m[1] > 1])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_finite_differences(structure, mode, dim, at_particles):
    """The public function against the package's own forward pass."""
    rng, pc, f, queries = _cloud(mode, dim, structure, 1000, 32)
    queries = None if at_particles else queries
    args = dict(mode=mode, structure=structure)
    value, pullback = smudgy.diff.interpolate(pc, f, queries, **args, **FROZEN)
    np.testing.assert_array_equal(value, pc.interpolate(f, queries, **args))
    cot = rng.normal(size=value.shape)
    grads = pullback(cot)
    inputs, _ = pc._interpolation_inputs(f, queries, mode, structure)
    rho = np.float64(pc.get(f"density_{structure}"))
    m, h, x = np.float64(pc.weights), inputs["h"], inputs["positions"]
    fields = np.concatenate(f, axis=1)
    grads["fields"] = np.concatenate(grads["fields"], axis=1)

    def loss(changed):
        changed = {k: None if a is None else np.float32(a) for k, a in changed.items()}
        out = execution._dispatch(
            "interpolate", backend="quadrants", **{**inputs, **changed}
        )
        return np.sum(cot * out)

    size = float(np.median(h if h.ndim == 1 else np.linalg.eigvalsh(h)[:, 0]))
    xq = inputs["query_positions"]
    for name, base, step, change in (
        ("positions", x, 0.005 * size,
         lambda v: dict(positions=v, query_positions=v if at_particles else xq)),
        ("query_positions", xq, 0.005 * size, lambda v: dict(query_positions=v)),
        ("weights", m, 0.02, lambda v: dict(weights=v / rho)),
        ("density", rho, 0.02 * rho.min(), lambda v: dict(weights=m / v)),
        ("fields", fields, 0.05, lambda v: dict(fields=v.reshape(inputs["fields"].shape))),
        (SMOOTHING[structure], h, 0.005 * size, lambda v: dict(h=v, cache=None)),
    ):  # fmt: skip
        if name == "query_positions" and at_particles:
            assert name not in grads
            continue
        assert grads[name].shape == base.shape
        direction = np.sign(grads[name])
        expected = directional_derivative(
            lambda v: loss(change(v)), base, direction, step
        )
        assert np.sum(grads[name] * direction) == pytest.approx(expected, rel=1e-2), name


@pytest.mark.parametrize("mode", ["gradient", "divergence", "curl"])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_total_derivative(structure, mode):
    """Weights also change the densities and, if covariant, the smoothing."""
    rng, pc, f, queries = _cloud(mode, 3, structure, 1000, 32)
    args = dict(mode=mode, structure=structure)
    value, pullback = smudgy.diff.interpolate(pc, f, queries, **args)
    cot = rng.normal(size=value.shape)
    grad = pullback(cot)["weights"]

    def loss(m):
        cloud = smudgy.PointCloud(
            pc.positions, m.astype(np.float32), boxsize=BOX, verbose=False
        )
        cloud.compute_smoothing(num_neighbors=32, structure=structure)
        cloud.compute_density("wendland_c4", structure)
        return np.sum(cot * cloud.interpolate(f, queries, **args))

    direction = np.sign(grad)
    expected = directional_derivative(loss, pc.weights, direction, 0.01)
    assert np.sum(grad * direction) == pytest.approx(expected, rel=1e-2)


@pytest.mark.parametrize("mode", ["gradient", "divergence", "curl"])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_identities_and_subsets(structure, mode):
    """Adjoint of a linear map, translations, r = 0, and skipped gradients."""
    rng, pc, f, queries = _cloud(mode, 3, structure, 300, 16)
    queries[:50] = pc.positions[:50]
    args = dict(mode=mode, structure=structure, **FROZEN)
    value, pullback = smudgy.diff.interpolate(pc, f, queries, **args)
    cot = rng.normal(size=value.shape)
    full = pullback(cot)
    scale, total = np.sum(np.abs(cot * value)), np.sum(cot * value)
    linear = sum(np.sum(np.float64(g) * a) for g, a in zip(full["fields"], f))
    assert abs(total - linear) < 5e-6 * scale
    assert abs(total - np.sum(np.float64(full["weights"]) * pc.weights)) < 5e-6 * scale
    moved = sum(np.float64(full[k]).sum(axis=0) for k in ("positions", "query_positions"))
    assert np.all(np.abs(moved) < 1e-5 * np.sum(np.abs(full["positions"])))
    for wrt in [*full, *itertools.combinations(full, 2)]:
        only = smudgy.diff.interpolate(pc, f, queries, **args, wrt=wrt)[1](cot)
        assert tuple(only) == ((wrt,) if isinstance(wrt, str) else wrt)
        for name, grad in only.items():
            grad, expected = np.asarray(grad), np.asarray(full[name])
            atol = 1e-5 * np.abs(expected).max()
            np.testing.assert_allclose(grad, expected, rtol=0, atol=atol, err_msg=name)


def test_kernels_with_steps():
    """The gradient of tsc jumps at the edge: fields and weights only."""
    _, pc, f, queries = _cloud("gradient", 3, "isotropic", 300, 16, "tsc")
    args = dict(mode="gradient", structure="isotropic", **FROZEN)
    with pytest.raises(ValueError, match="no useful gradient"):
        smudgy.diff.interpolate(pc, f, queries, **args)
    wrt = ("weights", "fields")
    value, pullback = smudgy.diff.interpolate(pc, f, queries, **args, wrt=wrt)
    grads = pullback(np.ones(value.shape))
    total = np.sum(np.float64(grads["weights"]) * pc.weights)
    assert total == pytest.approx(np.sum(np.float64(value)), rel=1e-4)
    smudgy.diff.interpolate(pc, f, queries, structure="isotropic")
