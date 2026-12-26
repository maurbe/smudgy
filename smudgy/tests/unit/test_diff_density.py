"""Gradients of the SPH density (smudgy.diff.compute_density)."""

import itertools

import numpy as np
import pytest

import smudgy
import smudgy.diff
from smudgy import execution, get_kernel
from smudgy.backend.kernel_table import SPHERICAL
from smudgy.backend.quadrants.interpolation_adjoint import density_vjp
from smudgy.diff.testing import directional_derivative

BOX = np.array([1.0, 1.5, 0.8])
KERNELS = [name for name in SPHERICAL if name != "tophat"]
SMOOTHING = {"isotropic": "smoothing_lengths", "covariant": "smoothing_tensors"}


def _cloud(dim, structure, n, k, periodic=True, seed=3):
    rng = np.random.default_rng(seed)
    x = (rng.random((n, dim)) * BOX[:dim]).astype(np.float32)
    m = rng.uniform(0.5, 1.5, n).astype(np.float32)
    pc = smudgy.PointCloud(
        x, m, boxsize=BOX[:dim] if periodic else None, verbose=False
    )
    pc.compute_smoothing(num_neighbors=k, structure=structure)
    return rng, pc


def _density64(x, m, h, nn, name, box):
    """Float64 density from the definition."""
    dim, support = x.shape[1], max(SPHERICAL[name].support, 1.0)
    r = x[:, None] - x[nn]
    if box is not None:
        r = r - box * np.round(r / box)
    if h.ndim == 1:
        q, volume = np.linalg.norm(r, axis=2) / (h / support)[:, None], (h / support) ** dim
    else:
        q = np.linalg.norm(np.einsum("nab,nkb->nka", np.linalg.inv(h / support), r), axis=2)
        volume = np.linalg.det(h / support)
    w = get_kernel(name, dim)._kernel_values(q) * SPHERICAL[name].sigma[dim - 1]
    return np.sum(m[nn] * w, axis=1) / volume


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("name", KERNELS)
def test_matches_float64_reference(name, structure, dim, periodic):
    """Every gradient entry against float64 finite differences."""
    rng, pc = _cloud(dim, structure, n=40, k=10, periodic=periodic)
    inputs = pc._density_inputs(name, structure)
    # off the K-th neighbour's distance, where kernels may have kinks or jumps
    factor = rng.uniform(0.8, 1.2, 40).astype(np.float32)
    inputs["h"] = inputs["h"] * factor.reshape(-1, *[1] * (inputs["h"].ndim - 1))
    cot = rng.normal(size=40).astype(np.float32)
    got_q, got_p, got_m, got_h = density_vjp(cot, **inputs)

    nn, box = inputs["nn_inds"], BOX[:dim] if periodic else None
    x, m, h = (np.float64(inputs[k]) for k in ("positions", "weights", "h"))
    if h.ndim == 3:
        h = 0.5 * (h + np.swapaxes(h, 1, 2))

    def loss(x, m, h):
        return cot * _density64(x, m, h, nn, name, box)

    forward = execution._dispatch("compute_density", backend="quadrants", **inputs)
    np.testing.assert_allclose(cot * forward, loss(x, m, h), rtol=2e-4)

    step = 1e-6
    ref_x, ref_m, ref_h = np.zeros_like(x), np.zeros_like(m), np.zeros_like(h)
    for i, a in np.ndindex(x.shape):
        dx = np.zeros_like(x)
        dx[i, a] = step
        ref_x[i, a] = np.sum(loss(x + dx, m, h) - loss(x - dx, m, h)) / (2 * step)
    for i in range(len(m)):
        ref_m[i] = np.sum(loss(x, np.eye(len(m))[i], h))
    if h.ndim == 1:
        ref_h = (loss(x, m, h + step) - loss(x, m, h - step)) / (2 * step)
    else:
        unit = np.eye(dim)
        for a, b in itertools.combinations_with_replacement(range(dim), 2):
            dh = 0.5 * step * (np.outer(unit[a], unit[b]) + np.outer(unit[b], unit[a]))
            ref_h[:, a, b] = (loss(x, m, h + dh) - loss(x, m, h - dh)) / (2 * step)
            ref_h[:, b, a] = ref_h[:, a, b]
        np.testing.assert_array_equal(got_h, np.swapaxes(got_h, 1, 2))

    for got, ref in ((got_q + got_p, ref_x), (got_m, ref_m), (got_h, ref_h)):
        assert got.shape == ref.shape and got.dtype == np.float32
        np.testing.assert_allclose(got, ref, rtol=0, atol=2e-4 * np.abs(ref).max())


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_finite_differences(structure, dim):
    """The public function against the package's own forward pass."""
    rng, pc = _cloud(dim, structure, n=1000, k=32)
    inputs = pc._density_inputs("wendland_c4", structure)
    rho, pullback = smudgy.diff.compute_density(
        pc, "wendland_c4", structure, freeze_smoothing=True
    )
    np.testing.assert_array_equal(rho, pc.get(f"density_{structure}"))
    cot = rng.normal(size=1000) / rho
    grads = pullback(cot)
    assert list(grads) == ["positions", "weights", SMOOTHING[structure]]

    def loss(**changed):
        changed = {k: np.float32(v) for k, v in changed.items()}
        if "positions" in changed:
            changed["query_positions"] = changed["positions"]
        out = execution._dispatch(
            "compute_density", backend="quadrants", **{**inputs, **changed}
        )
        return np.sum(cot * out)

    size = float(np.median(pc.smoothing.smoothing_lengths)) if structure == "isotropic" else (
        float(np.median(np.linalg.eigvalsh(inputs["h"])[:, 0]))
    )
    for name, key, step in (
        ("positions", "positions", 0.01 * size),
        ("weights", "weights", 0.02),
        (SMOOTHING[structure], "h", 0.01 * size),
    ):
        direction = np.sign(grads[name])
        expected = directional_derivative(
            lambda v: loss(**{key: v}), inputs[key], direction, step
        )
        assert np.sum(grads[name] * direction) == pytest.approx(expected, rel=5e-3), name


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_identities(structure):
    """Linear in the weights, invariant under translations, finite at r = 0."""
    rng, pc = _cloud(3, structure, n=600, k=24)
    pc.positions[1] = pc.positions[0]  # coincident pair
    rho, pullback = smudgy.diff.compute_density(
        pc, "wendland_c4", structure, freeze_smoothing=True
    )
    cot = rng.normal(size=600)
    grads = pullback(cot)
    assert all(np.all(np.isfinite(g)) for g in grads.values())
    scale = np.sum(np.abs(cot * rho))
    assert abs(np.sum(cot * rho) - np.sum(np.float64(grads["weights"]) * pc.weights)) < 3e-6 * scale
    total = np.abs(np.sum(np.float64(grads["positions"]), axis=0))
    assert np.all(total < 1e-5 * np.sum(np.abs(grads["positions"])))
    np.testing.assert_allclose(pullback(2 * cot)["weights"], 2 * grads["weights"], rtol=1e-3, atol=1e-4 * np.abs(grads["weights"]).max())


def test_wrt_and_errors():
    _, pc = _cloud(3, "isotropic", n=200, k=16)
    full = smudgy.diff.compute_density(
        pc, "wendland_c4", "isotropic", freeze_smoothing=True
    )[1](np.ones(200))
    _, pullback = smudgy.diff.compute_density(
        pc, "wendland_c4", "isotropic", wrt="smoothing_lengths", freeze_smoothing=True
    )
    only = pullback(np.ones(200))
    assert list(only) == ["smoothing_lengths"]
    np.testing.assert_allclose(
        only["smoothing_lengths"], full["smoothing_lengths"], rtol=1e-5
    )
    with pytest.raises(ValueError, match="must have shape"):
        pullback(np.ones(3))
    with pytest.raises(ValueError, match="no useful gradient"):
        smudgy.diff.compute_density(pc, "tophat", "isotropic")
    _, pullback = smudgy.diff.compute_density(pc, "tophat", "isotropic", wrt="weights")
    assert list(pullback(np.ones(200))) == ["weights"]
    with pytest.raises(ValueError, match="needs structure in"):
        smudgy.diff.compute_density(pc, "wendland_c4", "isotropic", wrt="smoothing_tensors")
    with pytest.raises(ValueError, match="takes no fields"):
        smudgy.diff.compute_density(pc, "wendland_c4", "isotropic", wrt="fields")
