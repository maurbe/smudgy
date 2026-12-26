"""Particles without a smoothing volume: density raises, deposition still works."""

import numpy as np
import pytest

import smudgy
import smudgy.diff

K = 8


def _cloud(n_coincident, structure, backend="quadrants", weights=None):
    x = np.random.default_rng(0).random((200, 3)).astype(np.float32)
    x[:n_coincident] = [0.25, 0.5, 0.75]
    kwargs = {"arch": "cpu"} if backend == "quadrants" else {}
    pc = smudgy.PointCloud(
        x, weights, boxsize=1.0, backend=backend, verbose=False, **kwargs
    )
    pc.compute_smoothing(num_neighbors=K, structure=structure)
    return pc


@pytest.mark.parametrize("backend", ["quadrants", "numpy"])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("n_coincident", [K, K + 5])
def test_density_raises(n_coincident, structure, backend):
    pc = _cloud(n_coincident, structure, backend)
    with pytest.raises(ValueError, match=f"{n_coincident} of 200 particles") as err:
        pc.compute_density("cubic_spline", structure)
    assert f"num_neighbors={K}" in str(err.value)
    assert "[0.25, 0.5 , 0.75]" in str(err.value)
    if backend == "quadrants":
        with pytest.raises(ValueError, match="same position"):
            smudgy.diff.compute_density(pc, "cubic_spline", structure)


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_fewer_coincident_particles_are_fine(structure):
    pc = _cloud(K - 1, structure)
    pc.compute_density("cubic_spline", structure)
    assert np.isfinite(getattr(pc.smoothing, f"density_{structure}")).all()


def test_zero_weights_raise():
    pc = _cloud(1, "covariant", weights=np.zeros(200, np.float32))
    with pytest.raises(ValueError, match="zero weight"):
        pc.compute_density("cubic_spline", "covariant")


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_deposit_still_works(structure):
    """A point-like particle falls into a single cell; no density needed."""
    pc = _cloud(K, structure)
    grid = pc.deposit(None, False, 8, kernel_name="cubic_spline", structure=structure)
    assert np.isfinite(grid).all()
    assert grid.sum() == pytest.approx(200, rel=1e-5)
