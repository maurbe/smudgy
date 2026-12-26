"""Input arrays kept on the device between kernel calls.

On the CPU, kernels read numpy arrays directly; the tests switch the copies on.
"""

import gc

import numpy as np
import pytest

import smudgy
import smudgy.diff
from smudgy.backend.quadrants import device

KERNEL = "wendland_c4"


@pytest.fixture
def uploads(monkeypatch):
    """Copy as on a GPU; the list of the shapes copied."""
    shapes, original = [], device.qd.ndarray

    def ndarray(dtype, shape):
        shapes.append(tuple(shape))
        return original(dtype, shape)

    monkeypatch.setattr(device, "_on_gpu", lambda: True)
    monkeypatch.setattr(device.qd, "ndarray", ndarray)
    return shapes


def _operations(structure):
    """Value and pullback of every operation, on a new point cloud."""
    rng = np.random.default_rng(2)
    x = rng.random((500, 3)).astype(np.float32)
    m = rng.uniform(0.5, 1.5, 500).astype(np.float32)
    f, vector = (rng.normal(size=(500, c)).astype(np.float32) for c in (2, 3))
    queries = rng.random((200, 3)).astype(np.float32)
    pc = smudgy.PointCloud(x, m, boxsize=1.0, verbose=False)
    args, diff = dict(structure=structure), smudgy.diff
    yield diff.compute_smoothing(pc, 16, structure)
    yield diff.compute_density(pc, KERNEL, structure)
    yield diff.interpolate(pc, f, **args)
    yield diff.interpolate(pc, vector, queries, mode="curl", **args)
    grid = dict(gridnums=8, kernel_name=KERNEL, eta_crit=1.0, **args)
    yield diff.deposit(pc, f, False, **grid)
    yield diff.deposit(pc, None, False, plane_projection=[0, 1], **grid)
    yield diff.deposit(pc, f, True, 8, adaptive=False, kernel_name="tsc")


def _results(structure):
    results = []
    for value, pullback in _operations(structure):
        cot = np.random.default_rng(0).normal(size=value.shape)
        first, second = pullback(cot), pullback(cot)
        results += [value, *first.values(), *second.values()]
    return results


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_same_results(structure, uploads):
    got = _results(structure)
    assert uploads
    uploads.clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(device, "_on_gpu", lambda: False)
        expected = _results(structure)
    assert not uploads
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=5e-6 * np.abs(b).max())


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_large_arrays_are_copied_once(structure, uploads):
    """The neighbour indices, for the forward pass and all pullbacks."""
    for value, pullback in _operations(structure):
        for _ in range(3):
            pullback(np.ones(value.shape))
        n_inds = [s for s in uploads if s in ((500, 16), (200, 16))]
        assert len(n_inds) == len(set(n_inds)), uploads
        uploads.clear()


def test_copies_follow_their_array(uploads):
    copies = device.DeviceCopies()
    array = np.arange(6, dtype=np.float64).reshape(2, 3)
    with copies:
        copy = device.as_input(array)
        assert device.as_input(array) is copy
        assert device.current_copies() is copies
        np.testing.assert_array_equal(copy.to_numpy(), array)
        del array, copy
        gc.collect()
        device.as_input(np.ones(4, np.float32))
        assert len(copies._copies) == 1  # that of the deleted array is gone
        empty = np.zeros((3, 0), np.float32)
        assert device.as_input(empty) is empty
    assert len(uploads) == 2
    # not kept outside
    assert isinstance(device.as_input(np.ones(3)), np.ndarray)
    assert device.current_copies() is not copies
