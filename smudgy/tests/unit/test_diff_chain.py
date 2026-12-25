"""Total derivatives of smudgy.diff: smoothing and density follow the particles."""

import numpy as np
import pytest

import smudgy
import smudgy.diff
from smudgy.diff.testing import directional_derivative

BOX = np.array([1.0, 1.5, 0.8])
GRID = (10, 15, 8)
SMOOTHING = {
    "isotropic": "smoothing_lengths",
    "separable": "smoothing_lengths",
    "covariant": "smoothing_tensors",
}
KERNEL = {"isotropic": "wendland_c4", "separable": "tsc", "covariant": "wendland_c4"}


def _data(n=1000, seed=3):
    rng = np.random.default_rng(seed)
    x = (rng.random((n, 3)) * BOX).astype(np.float32)
    m = rng.uniform(0.5, 1.5, n).astype(np.float32)
    f = rng.normal(1.0, 0.5, (n, 2)).astype(np.float32)
    queries = (rng.random((700, 3)) * BOX).astype(np.float32)
    return rng, x, m, f, queries


def _cloud(x, m, structure, k=32, density=False, **options):
    pc = smudgy.PointCloud(x, m, boxsize=BOX, verbose=False)
    pc.compute_smoothing(num_neighbors=k, structure=structure, **options)
    if density:
        pc.compute_density(KERNEL[structure], structure)
    return pc


def _close(got, expected, tol=2e-5):
    np.testing.assert_allclose(got, expected, rtol=0, atol=tol * np.abs(expected).max())


def _add(grads, through):
    return {k: g + through.get(k, 0) for k, g in grads.items()}


@pytest.mark.parametrize("geometry", ["box", "plane", "extent"])
@pytest.mark.parametrize("structure", list(SMOOTHING))
def test_deposit(structure, geometry):
    """The automatic chain equals the one by hand."""
    rng, x, m, f, _ = _data()
    pc = _cloud(x, m, structure)
    args = dict(averaged=False, gridnums=GRID)
    if geometry == "plane":
        args.update(gridnums=(10, 15), plane_projection=[0, 1])
    elif geometry == "extent":
        args["extent"] = [[0.1, 0.9], [0.2, 1.3], [0.1, 0.7]]
    args |= dict(kernel_name=KERNEL[structure], structure=structure)
    value, pullback = smudgy.diff.deposit(pc, f, **args)
    cot = rng.normal(size=value.shape)
    total = pullback(cot)
    frozen = smudgy.diff.deposit(pc, f, freeze_smoothing=True, **args)[1](cot)
    assert list(total) == ["positions", "weights", "fields"]
    smoothing_pullback = smudgy.diff.compute_smoothing(pc, 32, structure)[1]
    through = smoothing_pullback(frozen.pop(SMOOTHING[structure]))
    for name, expected in _add(frozen, through).items():
        _close(total[name], expected)
    assert np.abs(total["positions"] - frozen["positions"]).max() > 0
    # subsets
    for name in total:
        only = smudgy.diff.deposit(pc, f, wrt=name, **args)[1](cot)
        assert list(only) == [name]
        _close(only[name], total[name])


@pytest.mark.parametrize("volume_preserving", [False, True])
@pytest.mark.parametrize("at_particles", [False, True])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_interpolate(structure, at_particles, volume_preserving):
    """All combinations of frozen parts against the chain by hand."""
    rng, x, m, f, queries = _data()
    queries = None if at_particles else queries
    options = dict(volume_preserving=volume_preserving)
    pc = _cloud(x, m, structure, density=True, **options)
    name = SMOOTHING[structure]

    def grads(**kwargs):
        value, pullback = smudgy.diff.interpolate(
            pc, f, queries, structure=structure, **kwargs
        )
        cot = np.random.default_rng(0).normal(size=value.shape)
        return pullback(cot)

    parts = grads(freeze_smoothing=True, freeze_density=True)
    density_pullback = smudgy.diff.compute_density(
        pc, "wendland_c4", structure, freeze_smoothing=True
    )[1]
    total, no_smoothing, no_density = (
        grads(),
        grads(freeze_smoothing=True),
        grads(freeze_density=True),
    )
    smoothing_pullback = smudgy.diff.compute_smoothing(pc, 32, structure, **options)[1]

    expected = _add(parts, density_pullback(parts["density"]))
    assert {*no_smoothing} == {*parts} - {"density"}
    for key, grad in no_smoothing.items():
        _close(grad, expected[key])
    expected = _add(expected, smoothing_pullback(expected[name]))
    assert {*total} == {*parts} - {"density", name}
    for key, grad in total.items():
        _close(grad, expected[key])
    expected = _add(parts, smoothing_pullback(parts[name]))
    assert {*no_density} == {*parts} - {name}
    for key, grad in no_density.items():
        _close(grad, expected[key])


@pytest.mark.parametrize("operation", ["deposit", "density", "interpolate"])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_weights_against_the_pipeline(structure, operation):
    """Weights change no neighbour lists: finite differences of everything."""
    rng, x, m, f, queries = _data()

    def run(pc, module):
        if operation == "deposit":
            args = (pc, f, False, GRID)
            kwargs = dict(kernel_name="wendland_c4", structure=structure)
        elif operation == "density":
            args, kwargs = (pc, "wendland_c4", structure), {}
        else:
            args, kwargs = (pc, f, queries), dict(structure=structure)
        if module is smudgy.diff:
            name = "compute_density" if operation == "density" else operation
            return getattr(smudgy.diff, name)(*args, **kwargs)
        if operation == "density":
            return getattr(pc.smoothing, f"density_{structure}")
        return getattr(pc, operation)(*args[1:], **kwargs)

    value, pullback = run(_cloud(x, m, structure, density=True), smudgy.diff)
    cot = rng.normal(size=value.shape) / np.abs(value).mean()
    grad = pullback(cot)["weights"]
    direction = np.sign(grad)

    def loss(m):
        pc = _cloud(x, np.float32(m), structure, density=True)
        return np.sum(cot * run(pc, None))

    expected = directional_derivative(loss, m, direction, 2e-3)
    assert np.sum(grad * direction) == pytest.approx(expected, rel=1e-2)


def test_assigned_smoothing_is_independent():
    """set_smoothing: no chain, and the smoothing gradient is returned."""
    rng, x, m, f, _ = _data(500)
    pc = _cloud(x, m, "isotropic")
    args = dict(averaged=False, gridnums=GRID, kernel_name="wendland_c4")
    h = pc.smoothing.smoothing_lengths
    for assign in (
        lambda: pc.set_smoothing(structure="isotropic", smoothing_lengths=h),
        lambda: setattr(pc.smoothing, "smoothing_lengths", h.copy()),
    ):
        pc.compute_smoothing(num_neighbors=32, structure="isotropic")
        assign()
        value, pullback = smudgy.diff.deposit(pc, f, structure="isotropic", **args)
        cot = np.ones_like(value) * rng.normal(size=value.shape)
        grads = pullback(cot)
        frozen = smudgy.diff.deposit(
            pc, f, structure="isotropic", freeze_smoothing=True, **args
        )[1](cot)
        assert list(grads) == ["positions", "weights", "fields", "smoothing_lengths"]
        for name, grad in grads.items():
            np.testing.assert_array_equal(grad, frozen[name])


def test_each_structure_keeps_its_own_neighbors():
    """A later computation with other neighbours does not mix up the chain."""
    rng, x, m, f, _ = _data(500)
    args = dict(averaged=False, gridnums=GRID, kernel_name="wendland_c4")

    def total(pc, structure):
        value, pullback = smudgy.diff.deposit(pc, f, structure=structure, **args)
        return pullback(np.random.default_rng(0).normal(size=value.shape))["positions"]

    pc = _cloud(x, m, "isotropic", k=32)
    pc.find_neighbors(num_neighbors=16)
    pc.compute_smoothing(num_neighbors=16, structure="covariant")
    _close(total(pc, "isotropic"), total(_cloud(x, m, "isotropic", k=32), "isotropic"))
    _close(total(pc, "covariant"), total(_cloud(x, m, "covariant", k=16), "covariant"))


def test_errors():
    _, x, m, f, queries = _data(300)
    pc = _cloud(x, m, "isotropic", k=16, density=True)
    with pytest.raises(ValueError, match="needs freeze_smoothing=True"):
        smudgy.diff.compute_density(
            pc, "wendland_c4", "isotropic", wrt="smoothing_lengths"
        )
    pc.compute_density("wendland_c4", "isotropic")
    with pytest.raises(ValueError, match="needs freeze_density=True"):
        smudgy.diff.interpolate(pc, f, queries, structure="isotropic", wrt="density")
    pc = _cloud(x, m, "covariant", k=16)
    with pytest.raises(ValueError, match="no useful gradient"):
        smudgy.diff.compute_density(pc, "tophat", "covariant", wrt="weights")
    smudgy.diff.compute_density(
        pc, "tophat", "covariant", wrt="weights", freeze_smoothing=True
    )
