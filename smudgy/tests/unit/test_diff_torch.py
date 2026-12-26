"""The PyTorch functions against smudgy.diff, which has its own tests."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import smudgy  # noqa: E402
import smudgy.diff  # noqa: E402
import smudgy.diff.torch as st  # noqa: E402

BOX = (1.0, 1.5, 0.8)
SMOOTHING = dict(num_neighbors=24, boxsize=BOX)
KERNEL = "wendland_c4"
STRUCTURES = ["isotropic", "covariant"]
NAMES = ("positions", "weights", "fields", "query_positions")


@pytest.fixture(autouse=True)
def _empty_cache():
    st.clear_cache()


def _data(n=800):
    rng = np.random.default_rng(3)
    x = (rng.random((n, 3)) * BOX).astype(np.float32)
    m = rng.uniform(0.5, 1.5, n).astype(np.float32)
    f = rng.normal(1.0, 0.5, (n, 2)).astype(np.float32)
    q = (rng.random((300, 3)) * BOX).astype(np.float32)
    return x, m, f, q


def _leaves(*arrays, dtype=torch.float32):
    return [torch.tensor(a, dtype=dtype, requires_grad=True) for a in arrays]


def _cloud(structure, density=False):
    x, m, *_ = _data()
    pc = smudgy.PointCloud(x, m, boxsize=BOX, verbose=False)
    pc.compute_smoothing(num_neighbors=24, structure=structure)
    if density:
        pc.compute_density(KERNEL, structure)
    return pc


def _close(got, expected):
    """Equal up to the order of the additions, which varies between threads."""
    got = got.detach().cpu().numpy() if isinstance(got, torch.Tensor) else got
    assert got.shape == expected.shape
    np.testing.assert_allclose(
        got, expected, rtol=0, atol=3e-6 * np.abs(expected).max()
    )


def _check(function, inputs, value, pullback):
    """Value and all gradients."""
    values = value if isinstance(value, tuple) else (value,)
    rng = np.random.default_rng(1)
    cots = tuple(rng.normal(size=v.shape).astype(np.float32) for v in values)
    expected = pullback(cots if isinstance(value, tuple) else cots[0])

    inputs = _leaves(*inputs)
    got = function(*inputs)
    got = got if isinstance(got, tuple) else (got,)
    with torch.no_grad():
        plain = function(*inputs)
    plain = plain if isinstance(plain, tuple) else (plain,)
    for a, b, v in zip(got, plain, values, strict=True):
        assert a.requires_grad and not b.requires_grad
        _close(a, v)
        _close(b, v)
    torch.autograd.backward(got, [torch.from_numpy(c) for c in cots])
    for tensor, name in zip(inputs, NAMES):
        _close(tensor.grad, expected[name])


@pytest.mark.parametrize("structure", STRUCTURES)
def test_smoothing_and_density(structure):
    x, m, *_ = _data()
    args = dict(structure=structure, **SMOOTHING)
    value, pullback = smudgy.diff.compute_smoothing(_cloud(structure), 24, structure)
    inputs = (x, m) if structure == "covariant" else (x,)
    _check(lambda *a: st.compute_smoothing(*a, **args), inputs, value, pullback)
    for freeze in (False, True):
        value, pullback = smudgy.diff.compute_density(
            _cloud(structure), KERNEL, structure, freeze_smoothing=freeze
        )
        _check(
            lambda *a: st.compute_density(
                *a, kernel_name=KERNEL, freeze_smoothing=freeze, **args
            ),
            (x, m),
            value,
            pullback,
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
    _check(
        lambda *a: st.interpolate(
            *a, kernel_name=KERNEL, structure=structure, **frozen, **SMOOTHING
        ),
        (x, m, f) if at_particles else (x, m, f, q),
        value,
        pullback,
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
        lambda *a: st.interpolate(*a, kernel_name=KERNEL, **args, **SMOOTHING),
        (x, m, f, q),
        value,
        pullback,
    )
    if mode != "gradient":
        with pytest.raises(ValueError, match="needs one vector field"):
            st.interpolate(x, m, f[:, :2], q, kernel_name=KERNEL, **args, **SMOOTHING)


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
    _check(lambda *a: st.deposit(*a, **args, **SMOOTHING), (x, m, f), value, pullback)


@pytest.mark.parametrize("structure", STRUCTURES)
def test_deposit_given_smoothing(structure):
    """Smoothing as an independent input, here chained by hand."""
    inputs = _leaves(*_data()[:3])
    x, m, f = inputs
    args = dict(gridnums=8, kernel_name=KERNEL, structure=structure, eta_crit=1.0)
    h = st.compute_smoothing(x, m, structure=structure, **SMOOTHING)
    by_hand = (st.deposit(x, m, f, h, boxsize=BOX, **args) ** 2).sum()
    automatic = (st.deposit(x, m, f, **args, **SMOOTHING) ** 2).sum()
    expected = torch.autograd.grad(automatic, inputs)
    for a, b in zip(torch.autograd.grad(by_hand, inputs), expected):
        np.testing.assert_allclose(a, b, atol=2e-5 * b.abs().max().item())


def test_only_wanted_gradients():
    x, m, f, _ = _data()
    args = dict(gridnums=8, boxsize=BOX, adaptive=False)
    (x_leaf, m_leaf, f_leaf) = _leaves(x, m, f)
    st.deposit(x, None, f_leaf, kernel_name="ngp", **args).sum().backward()
    np.testing.assert_allclose(f_leaf.grad, 1.0, rtol=1e-6)
    with pytest.raises(ValueError, match="no useful gradient"):
        st.deposit(x_leaf, None, f, kernel_name="ngp", **args)
    # one of two outputs
    _, weights = st.deposit(
        x, m_leaf, f, kernel_name="tsc", return_weights=True, **args
    )
    weights.sum().backward()
    np.testing.assert_allclose(m_leaf.grad, 1.0, rtol=1e-6)


def test_one_neighbour_search_per_step(monkeypatch):
    x, m, f, q = _data()
    searches = []
    find = smudgy.PointCloud.find_neighbors
    monkeypatch.setattr(
        smudgy.PointCloud,
        "find_neighbors",
        lambda self, **k: (searches.append(1), find(self, **k))[1],
    )
    args = dict(structure="isotropic", kernel_name=KERNEL, **SMOOTHING)
    (x,) = _leaves(x)
    rho = st.compute_density(x, m, **args)
    value = st.interpolate(x, m, f, q, **args)
    grid = st.deposit(x, m, gridnums=8, eta_crit=1.0, **args)
    (rho.sum() + (value**2).sum() + (grid**2).sum()).backward()
    assert len(searches) == 1
    st.compute_density(x + 0.01, m, **args)
    assert len(searches) == 2


@pytest.mark.parametrize("structure", STRUCTURES)
def test_pullback_after_changes(structure):
    """In-place changes and other calls do not affect a recorded operation."""
    args = dict(structure=structure, kernel_name=KERNEL, **SMOOTHING)
    x, m, f, q = _data()

    def record(leaves):
        x, m, f, q = leaves
        return (
            (st.interpolate(x, m, f, q, **args) ** 2).sum()
            + (st.deposit(x, m, f, gridnums=6, eta_crit=1.0, **args) ** 2).sum()
            + (st.compute_density(x, m, **args) ** 2).sum()
        )

    leaves = _leaves(x, m, f, q)
    expected = torch.autograd.grad(record(leaves), leaves)
    loss = record(leaves)
    with torch.no_grad():
        for leaf in leaves:
            leaf *= 0.9
    st.compute_density(x, m, **{**args, "kernel_name": "cubic_spline"})
    st.deposit(
        x, m, None, st.compute_smoothing(x, m, structure=structure, **SMOOTHING),
        gridnums=4, kernel_name=KERNEL, structure=structure, boxsize=BOX,
    )
    first = torch.autograd.grad(loss, leaves, retain_graph=True)
    second = torch.autograd.grad(loss, leaves)
    for a, b, c in zip(first, second, expected):
        _close(a, c.numpy())
        _close(b, c.numpy())


def test_dtypes_and_devices():
    x, m, *_ = _data()
    args = dict(gridnums=8, boxsize=BOX, adaptive=False, kernel_name="tsc")
    (single,) = _leaves(x)
    (st.deposit(single, m, **args) ** 2).sum().backward()
    (double,) = _leaves(x, dtype=torch.float64)
    (st.deposit(double, m, **args) ** 2).sum().backward()
    assert double.grad.dtype == torch.float64
    _close(double.grad, single.grad.numpy())
    if torch.backends.mps.is_available():
        gpu = torch.tensor(x, device="mps", requires_grad=True)
        grid = st.deposit(gpu, m, **args)
        assert grid.device.type == "mps"
        (grid**2).sum().backward()
        assert gpu.grad.device.type == "mps"
        _close(gpu.grad, single.grad.numpy())


def test_no_second_derivatives():
    x, m, *_ = _data()
    (x,) = _leaves(x)
    args = dict(gridnums=8, boxsize=BOX, adaptive=False, kernel_name="tsc")
    loss = (st.deposit(x, m, **args) ** 2).sum()
    (grad,) = torch.autograd.grad(loss, x, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        grad.sum().backward()


def test_wrong_arguments():
    x, m, *_ = _data()
    args = dict(gridnums=8, kernel_name=KERNEL, boxsize=BOX)
    with pytest.raises(ValueError, match="positions must have shape"):
        st.deposit(x[:, 0], **args)
    with pytest.raises(ValueError, match="weights must have shape"):
        st.deposit(x, m[:-1], **args)
    with pytest.raises(ValueError, match="either num_neighbors or smoothing"):
        st.deposit(x, m, structure="isotropic", **args)


def test_optimisation():
    """Recover displaced particles from their density field, with Adam."""
    rng = np.random.default_rng(0)
    axis = (np.arange(8) + 0.5) / 8
    target_x = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    target_x = target_x + rng.normal(0, 0.02, target_x.shape)
    args = dict(gridnums=16, boxsize=1.0, adaptive=False, kernel_name="bspline4")
    target = st.deposit(target_x, **args)
    (x,) = _leaves(target_x + rng.normal(0, 0.01, target_x.shape))
    optimizer = torch.optim.Adam([x], lr=1e-3)
    losses = []
    for _ in range(150):
        optimizer.zero_grad()
        loss = ((st.deposit(x, **args) - target) ** 2).sum()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 1e-2 * losses[0]
