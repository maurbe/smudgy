"""Plane projection must equal the 3D deposit summed along the projection axis.

Integrating the 3D kernel W(x) = sigma_3 w(|H^-1 x|) / det H along the line of
sight gives, in the plane,

    Sigma(y) = sigma_3 F(|H_2^-1 y|) / det H_2,
    H_2 = (P H H^T P^T)^(1/2)                       (shadow of the ellipsoid)
    F(rho) = 2 int_0^sqrt(R^2 - rho^2) w(sqrt(rho^2 + s^2)) ds   (projected profile)

`_reference` evaluates this in float64, independently of smudgy's deposition
code, and integrates it over each pixel. Tilted planes (orthonormal basis
vectors, rows of P) use the same reference in the plane coordinates
u = P (x - c), on a non-periodic window. Isotropic and covariant plane
projection deposit exactly this kernel (H_2 from `project_2d`, F from the
projected kernel table); separable and fixed-grid kernels project exactly as
they are.

Tolerances: max abs error / max of the reference image, set from measurement
(before the projected kernels: 2.5-5e-2 isotropic, 0.1-0.35 covariant).
"""

import numpy as np
import pytest
from scipy.linalg import sqrtm

from smudgy import PointCloud
from smudgy.backend.numpy.kernels import get_kernel
from smudgy.backend.quadrants.deposition import QUADRATURE_POINTS_2D

SPHERICAL_KERNELS = [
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
SEPARABLE_KERNELS = ["tophat", "tsc", "gaussian"]
FIXED_KERNELS = ["ngp", "cic", "tsc", "bspline4"]
# (2, 0) checks the output axis order follows `plane_projection`
PLANES = [(0, 1), (2, 0), (1, 2)]
GRID_3D = (40, 48, 56)  # non-cubic: catches axis mix-ups
# reference test: finer 2D grid, so the cell-quadrature error (3e-4, Gaussian)
# stays well below the profile error it must detect (>= 1.7e-2, Wendland C6)
GRID_2D_REFERENCE = tuple(2 * n for n in GRID_3D)
N = 10
R_MIN, R_MAX = 0.10, 0.20  # physical support radius (largest axis); box = 1

# simpson, resolved particles: measured <= 6.5e-4 (wendland_c6 covariant);
# tophat 5e-2: its projection has an infinite-slope edge, which the pixel
# quadrature samples poorly
TOL_REFERENCE = {"tophat": 1e-1}
TOL_REFERENCE_DEFAULT = 2e-3
# projection vs 3D deposit summed along the axis: measured <= 1.3e-3
# (wendland_c6 covariant, plane (1, 2): 3D cell quadrature of the compact
# kernel); isotropic <= 6e-5
TOL_COLUMN = 3e-3
# 3D deposit summed along the axis vs reference: measured <= 7e-3 (gaussian
# covariant), limited by the 3D cell quadrature
TOL_REFERENCE_GUARD = 1.5e-2
# same cell rule on both sides: measured <= 2e-6 (table + float32); TSC 8e-6
# (x log x at its centre), tophat 1e-4 (infinite-slope edge)
TOL_SAME_RULE = {"tophat": 5e-4}
TOL_SAME_RULE_DEFAULT = 2e-5


def _particles(kernel_name, seed=0, minor=(0.35, 0.5)):
    """Positions, weights, smoothing lengths and tensors (support radius in [R_MIN, R_MAX]).

    Tensor axes are h * (1, U(0.5, 0.8), U(*minor)), randomly rotated.
    """
    rng = np.random.default_rng(seed)
    support = get_kernel(
        kernel_name if kernel_name not in FIXED_KERNELS else "cubic_spline", 3
    ).support
    pos = rng.uniform(0, 1, (N, 3))
    weights = rng.uniform(0.5, 1.5, N)
    h = rng.uniform(R_MIN, R_MAX, N) / support
    Q, _ = np.linalg.qr(rng.normal(size=(N, 3, 3)))
    axes = h[:, None] * np.stack(
        [np.ones(N), rng.uniform(0.5, 0.8, N), rng.uniform(*minor, N)], axis=1
    )
    H = np.einsum("nij,nj,nkj->nik", Q, axes, Q)
    return pos, weights, h, H


def _cloud(kernel_name, structure, **kw):
    pos, weights, h, H = _particles(kernel_name, **kw)
    pc = PointCloud(pos, weights=weights, boxsize=1.0, verbose=False)
    if structure == "covariant":
        pc.set_smoothing("covariant", smoothing_tensors=H)
    elif structure in ("isotropic", "separable"):
        pc.set_smoothing(structure, smoothing_lengths=h)
    return pc


def _projected_profile(kernel_name, n_rho=4001, n_s=2000):
    """sigma_3 * F(rho) on a fine grid, Gauss-Legendre along the line of sight."""
    kernel = get_kernel(kernel_name, 3)
    R = kernel.support
    rho = np.linspace(0.0, R, n_rho)
    x, wq = np.polynomial.legendre.leggauss(n_s)
    s_max = np.sqrt(np.maximum(R * R - rho * rho, 0.0))[:, None]
    s = 0.5 * (x + 1.0) * s_max
    ws = 0.5 * wq * s_max
    F = 2.0 * (ws * kernel._kernel_values(np.sqrt(rho[:, None] ** 2 + s**2))).sum(
        axis=1
    )
    return rho, kernel.sigma * F


def _gauss_rule(n_sub=8):
    """Tensor Gauss-Legendre points ((offset_x, offset_y, weight), ...) on a cell."""
    x, wq = np.polynomial.legendre.leggauss(n_sub)
    x, wq = 0.5 * (x + 1.0), 0.5 * wq
    return [(x[a], x[b], wq[a] * wq[b]) for a in range(n_sub) for b in range(n_sub)]


def _reference(
    kernel_name,
    structure,
    plane,
    gridnums,
    rule=None,
    periodic=True,
    window=None,
    center=None,
    **kw,
):
    """Exact projected image, each particle's pixel integrals normalised to its weight.

    Pixel integrals use `rule` (cell offsets and weights, as the deposition's
    quadrature tables), by default 8x8 Gauss-Legendre (exact pixel
    integrals). deposit() renormalises every particle to its weight over the
    grid as well, so the comparison tests the shape, not the kernel's
    truncated normalisation. periodic=False: grid [0, 1]^2 without wrapping.
    `plane` is two axes or a (2, 3) basis; a basis needs `window` (the 2D
    extent in u = P (x - center)) and is never periodic.
    """
    pos, weights, h, H = _particles(kernel_name, **kw)
    rho, F = _projected_profile(kernel_name)
    rule = _gauss_rule() if rule is None else rule
    P = np.asarray(plane, dtype=np.float64)
    if P.ndim == 1:  # axis indices
        P = np.eye(3)[list(plane)]
        lower, lengths = np.zeros(2), np.ones(2)
        y = pos @ P.T
    else:
        lower = np.array([window[0][0], window[1][0]])
        lengths = np.array([window[0][1], window[1][1]]) - lower
        y = (pos - center) @ P.T - lower
        periodic = False
    image = np.zeros(gridnums)
    for i in range(N):
        y0 = y[i]
        if structure == "covariant":
            H2 = sqrtm(P @ H[i] @ H[i].T @ P.T).real
        else:
            H2 = h[i] * np.eye(2)
        Hi = np.linalg.inv(H2)
        cell = np.zeros(gridnums)
        for ox, oy, w in rule:
            dx = (np.arange(gridnums[0]) + ox) * lengths[0] / gridnums[0] - y0[0]
            dy = (np.arange(gridnums[1]) + oy) * lengths[1] / gridnums[1] - y0[1]
            if periodic:  # minimum image
                dx, dy = (dx + 0.5) % 1.0 - 0.5, (dy + 0.5) % 1.0 - 0.5
            DX, DY = dx[:, None], dy[None, :]
            u = Hi[0, 0] * DX + Hi[0, 1] * DY
            v = Hi[1, 0] * DX + Hi[1, 1] * DY
            cell += w * np.interp(np.sqrt(u * u + v * v), rho, F, right=0.0)
        image += weights[i] * cell / cell.sum()
    return image


def _column(grid3d, plane):
    """Sum a 3D grid along the axis not in `plane`, axes ordered as `plane`."""
    axis = ({0, 1, 2} - set(plane)).pop()
    col = grid3d.sum(axis=axis)
    return col.T if plane[0] > plane[1] else col


def _rel_err(a, ref):
    return np.abs(a - ref).max() / np.abs(ref).max()


@pytest.mark.parametrize("plane", PLANES)
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("kernel_name", SPHERICAL_KERNELS)
def test_projection_matches_reference(kernel_name, structure, plane):
    """2D projected deposit == exact column density integrated over each pixel."""
    gridnums = [GRID_2D_REFERENCE[a] for a in plane]
    image = _cloud(kernel_name, structure).deposit(
        None,
        averaged=False,
        gridnums=gridnums,
        plane_projection=list(plane),
        kernel_name=kernel_name,
        structure=structure,
        integration_method="simpson",
        eta_crit=0.0,
    )
    ref = _reference(kernel_name, structure, plane, gridnums)
    tol = TOL_REFERENCE.get(kernel_name, TOL_REFERENCE_DEFAULT)
    assert _rel_err(image, ref) < tol


@pytest.mark.parametrize("method", ["midpoint", "trapezoidal", "simpson"])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("kernel_name", SPHERICAL_KERNELS)
def test_projection_matches_reference_same_rule(kernel_name, structure, method):
    """Every cell rule: deposit == the exact profile sampled with that rule.

    Same points and weights on both sides, so the cell quadrature error
    cancels and only the projected kernel (table, shadow) is tested.
    """
    plane = (2, 0)
    gridnums = [GRID_3D[a] for a in plane]
    image = _cloud(kernel_name, structure).deposit(
        None,
        averaged=False,
        gridnums=gridnums,
        plane_projection=list(plane),
        kernel_name=kernel_name,
        structure=structure,
        integration_method=method,
        eta_crit=0.0,
    )
    ref = _reference(
        kernel_name, structure, plane, gridnums, rule=QUADRATURE_POINTS_2D[method]
    )
    assert _rel_err(image, ref) < TOL_SAME_RULE.get(kernel_name, TOL_SAME_RULE_DEFAULT)


@pytest.mark.parametrize("plane", PLANES)
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("kernel_name", ["cubic_spline", "gaussian", "wendland_c6"])
def test_projection_non_periodic(kernel_name, structure, plane):
    """`extent` grid (no wrapping): each particle renormalised over the grid."""
    gridnums = [GRID_2D_REFERENCE[a] for a in plane]
    image = _cloud(kernel_name, structure).deposit(
        None,
        averaged=False,
        gridnums=gridnums,
        extent=[[0.0, 1.0]] * 3,
        plane_projection=list(plane),
        kernel_name=kernel_name,
        structure=structure,
        integration_method="simpson",
        eta_crit=0.0,
    )
    ref = _reference(kernel_name, structure, plane, gridnums, periodic=False)
    assert _rel_err(image, ref) < TOL_REFERENCE_DEFAULT


@pytest.mark.parametrize("plane", PLANES)
@pytest.mark.parametrize("kernel_name", ["cubic_spline", "wendland_c2", "tsc"])
def test_projection_elongated(kernel_name, plane):
    """Covariant, axis ratios up to 5 (minor axis 0.2-0.25 of the major), same rule."""
    gridnums = [GRID_3D[a] for a in plane]
    image = _cloud(kernel_name, "covariant", minor=(0.2, 0.25)).deposit(
        None,
        averaged=False,
        gridnums=gridnums,
        plane_projection=list(plane),
        kernel_name=kernel_name,
        structure="covariant",
        integration_method="simpson",
        eta_crit=0.0,
    )
    ref = _reference(
        kernel_name,
        "covariant",
        plane,
        gridnums,
        rule=QUADRATURE_POINTS_2D["simpson"],
        minor=(0.2, 0.25),
    )
    assert _rel_err(image, ref) < TOL_SAME_RULE_DEFAULT


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("kernel_name", ["gaussian", "cubic_spline", "wendland_c2"])
def test_reference_matches_3d_column(kernel_name, structure):
    """Guards the reference itself: the 3D deposit summed along z agrees with it."""
    plane = (2, 0)
    grid3d = _cloud(kernel_name, structure).deposit(
        None,
        averaged=False,
        gridnums=GRID_3D,
        kernel_name=kernel_name,
        structure=structure,
        integration_method="simpson",
        eta_crit=0.0,
    )
    ref = _reference(kernel_name, structure, plane, [GRID_3D[a] for a in plane])
    assert _rel_err(_column(grid3d, plane), ref) < TOL_REFERENCE_GUARD


def _column_and_projection(kernel_name, structure, plane, **kw):
    pc = _cloud(kernel_name, structure)
    kw = dict(averaged=False, kernel_name=kernel_name, **kw)
    if structure is None:
        kw["adaptive"] = False
    else:
        kw["structure"] = structure
    grid3d = pc.deposit(None, gridnums=GRID_3D, **kw)
    image = pc.deposit(
        None, gridnums=[GRID_3D[a] for a in plane], plane_projection=list(plane), **kw
    )
    return _column(grid3d, plane), image


@pytest.mark.parametrize("plane", PLANES)
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("kernel_name", ["cubic_spline", "lucy", "wendland_c6"])
def test_projection_matches_3d_column(kernel_name, structure, plane):
    """2D projected deposit == 3D deposit summed along the projection axis."""
    col, image = _column_and_projection(
        kernel_name, structure, plane, integration_method="simpson", eta_crit=0.0
    )
    assert _rel_err(image, col) < TOL_COLUMN


@pytest.mark.parametrize("plane", PLANES)
@pytest.mark.parametrize("kernel_name", SEPARABLE_KERNELS)
def test_separable_projection_is_exact(kernel_name, plane):
    """Product kernels: the z factor integrates to one, so projection is exact."""
    col, image = _column_and_projection(kernel_name, "separable", plane)
    assert _rel_err(image, col) < 1e-4  # measured 2e-5 (gaussian)


@pytest.mark.parametrize("plane", PLANES)
@pytest.mark.parametrize("kernel_name", FIXED_KERNELS)
def test_fixed_grid_projection_is_exact(kernel_name, plane):
    """Point masses: projecting before or after assignment is the same."""
    col, image = _column_and_projection(kernel_name, None, plane)
    assert _rel_err(image, col) < 1e-5  # measured 1e-7 (cic)


@pytest.mark.parametrize(
    "eta_crit", [0.0, 30.0]
)  # quadrature only / sample table (all particles)
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("kernel_name", ["cubic_spline", "wendland_c2"])
def test_projection_conserves_mass(kernel_name, structure, eta_crit):
    """Projected mass equals the total weight, quadrature and sample-table paths.

    Mass only: the sample table is too coarse for a pixel-wise check (5e-2
    off the reference even for the isotropic Gaussian, which is exact).
    """
    _, weights, _, _ = _particles(kernel_name)
    image = _cloud(kernel_name, structure).deposit(
        None,
        averaged=False,
        gridnums=(40, 56),
        plane_projection=[2, 0],
        kernel_name=kernel_name,
        structure=structure,
        eta_crit=eta_crit,
    )
    np.testing.assert_allclose(image.sum(), weights.sum(), rtol=1e-5)


# ---------------------------------------------------------------------------
# Tilted planes (basis vectors)
# ---------------------------------------------------------------------------
_S2, _S6 = np.sqrt(2.0), np.sqrt(6.0)
TILTED = {
    "diag_xy": np.array([[1 / _S2, 1 / _S2, 0.0], [0.0, 0.0, 1.0]]),
    "body_diag": np.array([[1 / _S2, -1 / _S2, 0.0], [1 / _S6, 1 / _S6, -2 / _S6]]),
    "generic": np.array([[0.6, 0.0, 0.8], [-0.64, 0.6, 0.48]]),
}
CENTER = np.array([0.5, 0.5, 0.5])
# every particle (|x - c| <= sqrt(3)/2) and its kernel (R_MAX) inside
WINDOW = [[-1.1, 1.1], [-1.05, 1.05]]
# pixels ~1/130 (window 2.2): simpson error 1.8e-3 at (192, 184), falling
# with the 4th power of the pixel size (wendland_c6 covariant, body_diag)
GRID_TILTED = (288, 276)


def _tilted_deposit(pc, basis, **kw):
    return pc.deposit(
        None,
        averaged=False,
        plane_projection=basis,
        extent=WINDOW,
        plane_center=CENTER,
        **kw,
    )


@pytest.mark.parametrize("plane", list(TILTED))
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("kernel_name", ["cubic_spline", "gaussian", "wendland_c6"])
def test_tilted_projection_matches_reference(kernel_name, structure, plane):
    """Tilted plane: deposit == exact column density along e1 x e2."""
    image = _tilted_deposit(
        _cloud(kernel_name, structure),
        TILTED[plane],
        gridnums=GRID_TILTED,
        kernel_name=kernel_name,
        structure=structure,
        integration_method="simpson",
        eta_crit=0.0,
    )
    ref = _reference(
        kernel_name,
        structure,
        TILTED[plane],
        GRID_TILTED,
        window=WINDOW,
        center=CENTER,
    )
    assert _rel_err(image, ref) < TOL_REFERENCE_DEFAULT  # measured <= 3.7e-4


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
@pytest.mark.parametrize("kernel_name", ["cubic_spline", "wendland_c2"])
def test_tilted_projection_same_rule(kernel_name, structure):
    """Same cell rule on both sides: only the shadow tensor and the table remain."""
    image = _tilted_deposit(
        _cloud(kernel_name, structure),
        TILTED["generic"],
        gridnums=GRID_TILTED,
        kernel_name=kernel_name,
        structure=structure,
        integration_method="midpoint",
        eta_crit=0.0,
    )
    ref = _reference(
        kernel_name,
        structure,
        TILTED["generic"],
        GRID_TILTED,
        rule=QUADRATURE_POINTS_2D["midpoint"],
        window=WINDOW,
        center=CENTER,
    )
    assert _rel_err(image, ref) < TOL_SAME_RULE_DEFAULT  # measured <= 3e-6


def _rotation(basis):
    """Rotation R with rows e1, e2, e1 x e2."""
    return np.vstack([basis, np.cross(basis[0], basis[1])])


@pytest.mark.parametrize("plane", list(TILTED))
@pytest.mark.parametrize(
    "structure,kernel_name",
    [
        ("isotropic", "cubic_spline"),
        ("covariant", "wendland_c2"),
        (None, "cic"),
        (None, "tsc"),
    ],
)
def test_tilted_equals_rotated_cloud(structure, kernel_name, plane):
    """Tilted plane of a cloud == coordinate plane of the rotated cloud.

    Whole pipeline (neighbours, smoothing tensors, projection, deposit); no
    box on either side, so only float32 rounding of the rotated positions
    differs. Quadrature path only (eta_crit=0): the sample table bins point
    samples, so a rounding-level shift can move a sample across a pixel edge
    (3e-4 of the peak measured for diag_xy, see TODO F1).
    """
    rng = np.random.default_rng(5)
    n = 3000
    pos = np.concatenate(
        [
            rng.uniform(0, 1, (n // 2, 3)),
            CENTER + 0.08 * rng.standard_normal((n - n // 2, 3)) * [1.0, 0.3, 0.1],
        ]
    )
    R = _rotation(TILTED[plane])
    pos_rot = (pos - CENTER) @ R.T
    weights = rng.uniform(0.5, 1.5, n)

    kw = dict(averaged=False, gridnums=(64, 56), kernel_name=kernel_name)
    if structure is None:
        kw["adaptive"] = False
    else:
        kw.update(structure=structure, eta_crit=0.0)
    images = []
    for positions, plane_kw in (
        (pos, dict(plane_projection=TILTED[plane], extent=WINDOW, plane_center=CENTER)),
        (pos_rot, dict(plane_projection=[0, 1], extent=WINDOW + [[-2.0, 2.0]])),
    ):
        pc = PointCloud(positions, weights=weights, verbose=False)
        if structure is not None:
            pc.global_setup(
                structure=structure, kernel_name=kernel_name, num_neighbors=32
            )
            pc.find_neighbors()
            pc.compute_smoothing()
        images.append(pc.deposit(None, **plane_kw, **kw))
    assert _rel_err(images[0], images[1]) < 1e-5  # measured <= 3.1e-6


@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_axis_basis_equals_axis_indices(structure):
    """Coordinate unit vectors as the basis take the axis-index path (periodic too)."""
    pc = _cloud("cubic_spline", structure)
    kw = dict(
        averaged=False, gridnums=(48, 40), structure=structure, kernel_name="cubic_spline"
    )
    by_index = pc.deposit(None, plane_projection=[2, 0], **kw)
    by_basis = pc.deposit(
        None, plane_projection=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], **kw
    )
    np.testing.assert_array_equal(by_index, by_basis)


@pytest.mark.parametrize("eta_crit", [0.0, 30.0])
@pytest.mark.parametrize("structure", ["isotropic", "covariant"])
def test_tilted_projection_conserves_mass(structure, eta_crit):
    """Quadrature and sample-table paths keep every weight on a tilted plane."""
    _, weights, _, _ = _particles("cubic_spline")
    image = _tilted_deposit(
        _cloud("cubic_spline", structure),
        TILTED["body_diag"],
        gridnums=(64, 72),
        kernel_name="cubic_spline",
        structure=structure,
        eta_crit=eta_crit,
    )
    np.testing.assert_allclose(image.sum(), weights.sum(), rtol=1e-5)


def test_tilted_slab_and_periodic_images():
    """The slab row of `extent` selects by w; particles enter at their nearest image."""
    pc = PointCloud(
        np.array([[0.05, 0.5, 0.5], [0.95, 0.5, 0.5], [0.5, 0.5, 0.5]]),
        weights=np.array([1.0, 2.0, 4.0]),
        boxsize=1.0,
        verbose=False,
    )
    pc.set_smoothing("isotropic", smoothing_lengths=np.full(3, 0.01))
    # line of sight along z; plane spanned by (x+y)/sqrt2 and (x-y)/sqrt2
    basis = np.array([[1 / _S2, 1 / _S2, 0.0], [1 / _S2, -1 / _S2, 0.0]])
    kw = dict(
        averaged=False,
        gridnums=40,
        plane_projection=basis,
        structure="isotropic",
        kernel_name="cubic_spline",
    )
    # centred on the periodic face x = 0: the particles at x = 0.05 and 0.95
    # are 0.1 apart, both inside a +-0.2 window; the central one is not
    image = pc.deposit(
        None, extent=[[-0.2, 0.2], [-0.2, 0.2]], plane_center=[0.0, 0.5, 0.5], **kw
    )
    np.testing.assert_allclose(image.sum(), 3.0, rtol=1e-5)
    # slab |w| <= 0.1 about z = 0.5 keeps the central one; z = 0.8 drops it
    for cz, mass in ((0.5, 4.0), (0.8, 0.0)):
        image = pc.deposit(
            None,
            extent=[[-0.2, 0.2], [-0.2, 0.2], [-0.1, 0.1]],
            plane_center=[0.5, 0.5, cz],
            **kw,
        )
        np.testing.assert_allclose(image.sum(), mass, rtol=1e-5, atol=1e-6)
