"""Tests backend consistency for interpolate() across Numpy CPU and Quadrants CPU.

Covers all documented interpolation modes ('field', 'gradient', 'divergence',
'curl') for 2D/3D and both 'isotropic'/'covariant' structures. This also
exercises compute_smoothing() and compute_density() indirectly, since
interpolate() depends on both.
"""

import numpy as np
import pytest

from smudgy import PointCloud

DIMS = [2, 3]
KERNEL_NAMES = [
    "tophat",
    "tsc",
    "gaussian",
    "lucy",
    "cubic_spline",
    "quintic_spline",
    "wendland_c2",
    "wendland_c4",
    "wendland_c6",
]
STRUCTURES = ["isotropic", "covariant"]
MODES = ["field", "gradient", "divergence", "curl"]


def _generate_dataset(dim: int, seed: int):
    """Generate a random dataset for testing."""
    rng = np.random.default_rng(seed)
    N = 300
    positions = rng.uniform(0, 1, size=(N, dim))
    weights = np.ones(N, dtype=np.float32)
    boxsize = np.ones(dim, dtype=np.float32)
    return {"positions": positions, "weights": weights, "boxsize": boxsize}


# Max |numpy - quadrants| relative to the field's scale, measured over seeds
# 42-47, all kernels and modes: isotropic <= 4e-6, covariant <= 2.1e-4
# (covariant H comes from two different float32 eigensolvers).
SCALE_TOL = {"isotropic": 5e-5, "covariant": 2e-3}


def _assert_backends_agree(f_numpy, f_qd, structure):
    """|f_numpy - f_qd| <= tol * max|f_numpy| everywhere.

    Relative to the field's scale rather than elementwise: divergences/curls
    of smooth fields are differences of large terms, near zero at many
    points, where an elementwise rtol only compares float32 noise.
    """
    scale = np.abs(f_numpy).max()
    np.testing.assert_allclose(f_qd, f_numpy, rtol=0, atol=SCALE_TOL[structure] * scale)


def _run_backend(backend, dim, structure, mode, kernel_name, data, query_positions):
    """Set up a PointCloud on the given backend and run interpolate() for one mode."""
    positions = data["positions"]
    weights = data["weights"]
    boxsize = data["boxsize"]

    pc = PointCloud(
        positions=positions,
        weights=weights,
        boxsize=boxsize,
        verbose=False,
        backend=backend,
        arch="cpu",
    ).global_setup(kernel_name=kernel_name, num_neighbors=8, structure=structure)
    pc.find_neighbors()
    pc.compute_smoothing()
    pc.compute_density()

    # scalar field always available; vector field needed for divergence/curl
    # and also usable for field/gradient checks.
    scalar_field = np.random.default_rng(0).uniform(size=positions.shape[0])
    vector_field = np.ones((positions.shape[0], dim))
    pc.add_fields(["sf", "vf"], [scalar_field, vector_field])

    field_name = "vf" if mode in ("divergence", "curl") else "sf"

    return pc.interpolate(
        fields=field_name,
        query_positions=query_positions,
        mode=mode,
        structure=structure,
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("structure", STRUCTURES)
@pytest.mark.parametrize("kernel_name", KERNEL_NAMES)
def test_backend_consistency(dim, structure, mode, kernel_name):
    """Test numpy/quadrants consistency for interpolate() across all modes."""
    data = _generate_dataset(dim, seed=42)
    query_positions = _generate_dataset(dim, seed=43)["positions"]

    results = {}
    for backend in ["numpy", "quadrants"]:
        results[backend] = _run_backend(
            backend, dim, structure, mode, kernel_name, data, query_positions
        )

    f_numpy, f_qd = results["numpy"], results["quadrants"]

    assert f_numpy.shape == f_qd.shape
    assert np.all(np.isfinite(f_numpy)), "numpy backend produced non-finite values"
    assert np.all(np.isfinite(f_qd)), "quadrants backend produced non-finite values"

    _assert_backends_agree(f_numpy, f_qd, structure)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("structure", STRUCTURES)
@pytest.mark.parametrize("kernel_name", KERNEL_NAMES)
def test_backend_consistency_at_particle_positions(dim, structure, kernel_name):
    """Same check but with query_positions=None (i.e. evaluate at particle positions)."""
    data = _generate_dataset(dim, seed=42)

    results = {}
    for backend in ["numpy", "quadrants"]:
        results[backend] = _run_backend(
            backend, dim, structure, "field", kernel_name, data, query_positions=None
        )

    f_numpy, f_qd = results["numpy"], results["quadrants"]
    assert f_numpy.shape == f_qd.shape
    _assert_backends_agree(f_numpy, f_qd, structure)


@pytest.mark.parametrize("backend", ["numpy", "quadrants"])
@pytest.mark.parametrize("dim", DIMS)
def test_curl_and_divergence_signs(backend, dim):
    """Rigid rotation has curl +2 (about z); uniform expansion has divergence +dim."""
    rng = np.random.default_rng(1)
    positions = rng.uniform(0, 1, size=(4000, dim))
    r = positions - 0.5
    rotation = np.zeros_like(r)
    rotation[:, 0], rotation[:, 1] = -r[:, 1], r[:, 0]

    pc = PointCloud(positions, verbose=False, backend=backend, arch="cpu")
    pc.global_setup(structure="isotropic", kernel_name="cubic_spline", num_neighbors=32)
    pc.find_neighbors()
    pc.compute_smoothing()
    pc.compute_density()
    pc.add_fields(["rotation", "expansion"], [rotation, r])

    queries = 0.5 + rng.uniform(-0.2, 0.2, size=(200, dim))
    curl = pc.interpolate("rotation", query_positions=queries, mode="curl")
    div = pc.interpolate("expansion", query_positions=queries, mode="divergence")

    curl = curl.reshape(len(queries), -1)  # (N, 1) in 2D, (N, 3) in 3D
    div = div.reshape(len(queries))
    curl_z = curl[:, -1]
    assert 1.5 < np.median(curl_z) < 2.5
    assert 0.75 * dim < np.median(div) < 1.25 * dim
    if dim == 3:
        assert np.all(np.abs(np.median(curl[:, :2], axis=0)) < 0.2)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
