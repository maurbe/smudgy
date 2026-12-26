"""The JAX functions against smudgy.diff, which has its own tests."""

import threading

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import smudgy  # noqa: E402
import smudgy.diff  # noqa: E402
import smudgy.diff.jax as sj  # noqa: E402
from smudgy.diff import _functional  # noqa: E402

BOX = (1.0, 1.5, 0.8)
SMOOTHING = dict(num_neighbors=24, boxsize=BOX)
KERNEL = "wendland_c4"
STRUCTURES = ["isotropic", "covariant"]


@pytest.fixture(autouse=True)
def _empty_cache():
    sj.clear_cache()


def _data(n=800):
    rng = np.random.default_rng(3)
    x = (rng.random((n, 3)) * BOX).astype(np.float32)
    m = rng.uniform(0.5, 1.5, n).astype(np.float32)
    f = rng.normal(1.0, 0.5, (n, 2)).astype(np.float32)
    q = (rng.random((300, 3)) * BOX).astype(np.float32)
    return x, m, f, q


def _cloud(structure, density=False):
    x, m, *_ = _data()
    pc = smudgy.PointCloud(x, m, boxsize=BOX, verbose=False)
    pc.compute_smoothing(num_neighbors=24, structure=structure)
    if density:
        pc.compute_density(KERNEL, structure)
    return pc


def _close(got, expected):
    """Equal up to the order of the additions, which varies between threads."""
    scale = np.abs(expected).max()
    np.testing.assert_allclose(got, expected, rtol=0, atol=3e-6 * scale)


def _check(function, inputs, value, pullback, names):
    """Value and all gradients, with and without jit."""
    cot = jax.tree.map(
        lambda v: np.random.default_rng(1).normal(size=v.shape).astype(np.float32),
        value,
    )
    expected = pullback(cot)

    def value_and_grads(*inputs):
        got, vjp = jax.vjp(function, *inputs)
        return got, vjp(jax.tree.map(jnp.asarray, cot))

    for run in (value_and_grads, jax.jit(value_and_grads)):
        sj.clear_cache()
        got, grads = run(*inputs)
        jax.tree.map(_close, got, value)
        jax.tree.map(_close, function(*inputs), value)
        for grad, name in zip(grads, names, strict=True):
            _close(grad, expected[name])


@pytest.mark.parametrize("structure", STRUCTURES)
def test_smoothing_and_density(structure):
    x, m, *_ = _data()
    args = dict(structure=structure, **SMOOTHING)
    value, pullback = smudgy.diff.compute_smoothing(_cloud(structure), 24, structure)
    inputs = (x, m) if structure == "covariant" else (x,)
    names = ("positions", "weights")[: len(inputs)]
    _check(
        lambda *a: sj.compute_smoothing(*a, **args), inputs, value, pullback, names
    )
    for freeze in (False, True):
        value, pullback = smudgy.diff.compute_density(
            _cloud(structure), KERNEL, structure, freeze_smoothing=freeze
        )
        _check(
            lambda *a: sj.compute_density(
                *a, kernel_name=KERNEL, freeze_smoothing=freeze, **args
            ),
            (x, m),
            value,
            pullback,
            ("positions", "weights"),
        )


@pytest.mark.parametrize("freeze", [False, True])
@pytest.mark.parametrize("at_particles", [False, True])
@pytest.mark.parametrize("structure", STRUCTURES)
def test_interpolate(structure, at_particles, freeze):
    x, m, f, q = _data()
    frozen = dict(freeze_smoothing=freeze, freeze_density=freeze)
    value, pullback = smudgy.diff.interpolate(
        _cloud(structure, density=True),
        f,
        None if at_particles else q,
        structure=structure,
        **frozen,
    )
    inputs = (x, m, f) if at_particles else (x, m, f, q)
    names = ("positions", "weights", "fields", "query_positions")[: len(inputs)]
    _check(
        lambda *a: sj.interpolate(
            *a, kernel_name=KERNEL, structure=structure, **frozen, **SMOOTHING
        ),
        inputs,
        value,
        pullback,
        names,
    )


@pytest.mark.parametrize("mode", ["gradient", "divergence", "curl"])
def test_interpolate_modes(mode):
    x, m, _, q = _data()
    f = np.random.default_rng(4).normal(1.0, 0.5, x.shape).astype(np.float32)
    args = dict(structure="covariant", mode=mode)
    value, pullback = smudgy.diff.interpolate(
        _cloud("covariant", density=True), f, q, **args
    )
    _check(
        lambda *a: sj.interpolate(*a, kernel_name=KERNEL, **args, **SMOOTHING),
        (x, m, f, q),
        value,
        pullback,
        ("positions", "weights", "fields", "query_positions"),
    )
    if mode != "gradient":
        with pytest.raises(ValueError, match="needs one vector field"):
            sj.interpolate(x, m, f[:, :2], q, kernel_name=KERNEL, **args, **SMOOTHING)


GEOMETRIES = {
    "box": dict(gridnums=(8, 12, 6)),
    "plane": dict(gridnums=(8, 12), plane_projection=[0, 1]),
    "extent": dict(gridnums=6, extent=np.array([[0.1, 0.9], [0.2, 1.3], [0.1, 0.7]])),
}


@pytest.mark.parametrize("geometry", list(GEOMETRIES))
@pytest.mark.parametrize("structure", STRUCTURES)
def test_deposit(structure, geometry):
    x, m, f, _ = _data()
    args = dict(
        averaged=[True, False],
        return_weights=True,
        structure=structure,
        kernel_name=KERNEL,
        eta_crit=1.0,
        **GEOMETRIES[geometry],
    )
    value, pullback = smudgy.diff.deposit(_cloud(structure), f, **args)
    _check(
        lambda *a: sj.deposit(*a, **args, **SMOOTHING),
        (x, m, f),
        value,
        pullback,
        ("positions", "weights", "fields"),
    )


@pytest.mark.parametrize("structure", STRUCTURES)
def test_deposit_given_smoothing(structure):
    """Smoothing as an independent input, here chained by hand."""
    x, m, f, _ = _data()
    args = dict(gridnums=8, kernel_name=KERNEL, structure=structure, eta_crit=1.0)

    def by_hand(x, m, f):
        h = sj.compute_smoothing(x, m, structure=structure, **SMOOTHING)
        return (sj.deposit(x, m, f, h, boxsize=BOX, **args) ** 2).sum()

    def automatic(x, m, f):
        return (sj.deposit(x, m, f, **args, **SMOOTHING) ** 2).sum()

    got = jax.jit(jax.grad(by_hand, (0, 1, 2)))(x, m, f)
    expected = jax.grad(automatic, (0, 1, 2))(x, m, f)
    for a, b in zip(got, expected):
        np.testing.assert_allclose(a, b, atol=2e-5 * np.abs(b).max())


def test_only_wanted_gradients():
    """Fields of a kernel without position gradient; weights and one output only."""
    x, m, f, _ = _data()
    args = dict(gridnums=8, boxsize=BOX, adaptive=False)

    def total(x, f):
        return sj.deposit(x, None, f, kernel_name="ngp", **args).sum()

    np.testing.assert_allclose(jax.grad(total, 1)(x, f), 1.0, rtol=1e-6)
    with pytest.raises(Exception, match="no useful gradient"):
        jax.grad(total)(x, f)

    def mass(m):
        _, weights = sj.deposit(
            x, m, f, kernel_name="tsc", return_weights=True, **args
        )
        return weights.sum()

    np.testing.assert_allclose(jax.jit(jax.grad(mass))(m), 1.0, rtol=1e-6)
    one = sj.deposit(x, m, f[:, 0], kernel_name="tsc", **args)
    assert one.shape == (1, 8, 8, 8)


def test_one_neighbour_search_per_step(monkeypatch):
    """Operations and pullbacks on the same particles share the point cloud."""
    x, m, f, q = _data()
    searches, passes = [], []
    find = smudgy.PointCloud.find_neighbors
    run = _functional._run
    monkeypatch.setattr(
        smudgy.PointCloud,
        "find_neighbors",
        lambda self, **k: (searches.append(1), find(self, **k))[1],
    )
    monkeypatch.setattr(
        _functional, "_run", lambda *a: (passes.append(a[0]), run(*a))[1]
    )
    args = dict(structure="isotropic", kernel_name=KERNEL, **SMOOTHING)

    def loss(x):
        rho = sj.compute_density(x, m, **args)
        value = sj.interpolate(x, m, f, q, **args)
        grid = sj.deposit(x, m, gridnums=8, **args)
        return rho.sum() + (value**2).sum() + (grid**2).sum()

    step = jax.jit(jax.grad(loss))
    first = step(x)
    assert len(searches) == 1
    assert sorted(passes) == ["compute_density", "deposit", "interpolate"]
    step(x + 0.01)
    assert len(searches) == 2
    # the forward pass is repeated if its result is gone
    _, vjp = jax.vjp(loss, x)
    sj.clear_cache()
    np.testing.assert_allclose(vjp(1.0)[0], first, atol=1e-6 * np.abs(first).max())


def test_inputs_changed_in_place():
    """The kept arrays are copies."""
    x, m, *_ = _data()
    args = dict(gridnums=8, boxsize=BOX, adaptive=False, kernel_name="tsc")
    before = np.array(sj.deposit(x, m, **args))
    m *= 2
    np.testing.assert_allclose(sj.deposit(x, m, **args), 2 * before, rtol=1e-5)


def test_vmap_and_float64():
    x, m, *_ = _data()
    args = dict(gridnums=8, boxsize=BOX, adaptive=False, kernel_name="tsc")

    def loss(x, m):
        return (sj.deposit(x, m, **args) ** 2).sum()

    batch = jnp.stack([m, 2 * m])
    grads = jax.vmap(jax.grad(loss, 1), (None, 0))(x, batch)
    for grad, weights in zip(grads, batch):
        np.testing.assert_allclose(grad, jax.grad(loss, 1)(x, weights), rtol=1e-6)
    with jax.enable_x64(True):
        grad = jax.grad(loss)(jnp.asarray(x, jnp.float64), m)
        assert grad.dtype == jnp.float64


def test_from_another_thread():
    x, m, *_ = _data()
    args = dict(structure="covariant", kernel_name=KERNEL, **SMOOTHING)
    gradient = jax.grad(lambda x: (sj.compute_density(x, m, **args) ** 2).sum())
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(gradient(x))) for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 3
    for result in results:
        _close(result, results[0])


def test_wrong_arguments():
    x, m, f, q = _data()
    args = dict(gridnums=8, kernel_name=KERNEL, boxsize=BOX)
    with pytest.raises(ValueError, match="positions must have shape"):
        sj.deposit(x[:, 0], **args)
    with pytest.raises(ValueError, match="weights must have shape"):
        sj.deposit(x, m[:-1], **args)
    with pytest.raises(ValueError, match="either num_neighbors or smoothing"):
        sj.deposit(x, m, structure="isotropic", **args)
    with pytest.raises(ValueError, match="need adaptive=True"):
        sj.deposit(x, m, adaptive=False, num_neighbors=8, **args)
    with pytest.raises(ValueError, match="gridnums"):
        sj.deposit(x, m, adaptive=False, **{**args, "gridnums": (8, 8)})
    with pytest.raises(ValueError, match="needs fields"):
        sj.interpolate(x, m, structure="isotropic", kernel_name=KERNEL, **SMOOTHING)


def test_optimisation():
    """Recover displaced particles from their density field."""
    rng = np.random.default_rng(0)
    axis = (np.arange(8) + 0.5) / 8
    target_x = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    target_x = (target_x + rng.normal(0, 0.02, target_x.shape)).astype(np.float32)
    args = dict(gridnums=16, boxsize=1.0, adaptive=False, kernel_name="bspline4")
    target = sj.deposit(target_x, **args)

    @jax.jit
    def step(x):
        value, grad = jax.value_and_grad(
            lambda x: ((sj.deposit(x, **args) - target) ** 2).sum()
        )(x)
        return value, x - 2e-3 * grad

    x = jnp.asarray(target_x + rng.normal(0, 0.01, target_x.shape), jnp.float32)
    first = None
    for _ in range(100):
        loss, x = step(x)
        first = loss if first is None else first
    assert loss < 1e-2 * first
