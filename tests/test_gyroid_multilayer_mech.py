"""Unit tests for moving z-slab archiving, depowdering, and J2 elastoplastic compression testing."""
from __future__ import annotations

import numpy as np

from tpmsfem.backend import set_backend
from tpmsfem.fem.materials import Material, TI6AL4V_LPBF, ThermalProperties
from tpmsfem.geometry import TPMS
from tpmsfem.process.freesurface import FreeSurfaceMeltPool, GAS, WALL
from tpmsfem.process.thermomech import _build_order, depowder_mask, uniaxial_compression_test


def _ti64_thermal():
    T = np.array([25.0, 1605.0, 1655.0, 6000.0])
    k = np.array([7.0, 27.0, 33.4, 33.4])
    cp = np.array([550.0, 760.0, 831.0, 831.0])
    th = ThermalProperties.from_si(T, k, cp, 4430.0, 2.86e5, 1605.0, 1655.0)
    return Material(name="Ti-6Al-4V", E=110_000.0, nu=0.32, yield_stress=950.0, hardening=1000.0, thermal=th)


def test_shift_z_slab_archives_and_opens_headroom():
    set_backend("numpy")
    mat = _ti64_thermal()
    nx, ny, nz = 16, 16, 22
    metal = np.zeros((nx, ny, nz), dtype=bool)
    metal[1:-1, 1:-1, 1:14] = True
    md = FreeSurfaceMeltPool(mat, 15e-6, metal, dt=2e-7)
    # mark distinctive temperature signature per z-layer
    for k in range(1, 14):
        md.T[1:-1, 1:-1, k] = 100.0 * k
    Tp = md.T.copy()

    arch = md.shift_z_slab(4, T_peak=Tp)
    assert arch["fill"].shape == (nx, ny, 4)
    assert np.allclose(arch["T"][1:-1, 1:-1, 0], 100.0)
    assert np.allclose(arch["T"][1:-1, 1:-1, 3], 400.0)
    assert np.allclose(arch["T_peak"][1:-1, 1:-1, 2], 300.0)
    # old z=5 moved down to z=1, top 4 interior layers are now GAS
    assert np.allclose(md.T[1:-1, 1:-1, 1], 500.0)
    assert np.all(md.lbm.flag[1:-1, 1:-1, -5:-1] == GAS)
    assert np.all(md.lbm.flag[:, :, 0] == WALL)
    assert np.all(md.lbm.flag[:, :, -1] == WALL)
    assert np.isclose(md.z_offset, 4 * 15e-6)


def test_depowder_and_j2_compression_on_gyroid():
    set_backend("numpy")
    # Small 1x1x1 Gyroid sheet voxelized at coarse 16x16x16 for fast CPU test
    gyr = TPMS("gyroid", cell_size=1.0, kind="sheet", density=0.35)
    n = 16
    h_mm = 1.0 / n
    c = (np.arange(n) + 0.5) * h_mm
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    solid_cad = np.asarray(gyr(X, Y, Z)) < 0.0

    # Simulate printed volume with loose unmelted powder filling empty channels
    fill = np.ones((n, n, n), dtype=np.float64)
    T_peak = np.where(solid_cad, 2200.0, 200.0)
    # Add a detached melted spatter blob in a channel (must be dropped by depowder_mask)
    T_peak[0, 0, 0] = 2200.0 if not solid_cad[0, 0, 0] else T_peak[0, 0, 0]

    solid_dep = depowder_mask(fill, T_peak, T_solidus=1605.0)
    assert np.array_equal(solid_dep, solid_cad)

    # Run J2 elastoplastic compression on CAD Gyroid (no residual stress) vs with residual stress
    res_cad = uniaxial_compression_test(
        solid_dep, h_mm, TI6AL4V_LPBF,
        strain_steps=(0.002, 0.006, 0.012, 0.020),
        solver="auto", tol=1e-5,
    )
    assert 0.25 < res_cad.relative_density < 0.45
    # Effective modulus of 35% Ti-6Al-4V Gyroid sheet should be ~15-35 GPa (15,000 - 35,000 MPa)
    assert 10_000.0 < res_cad.E_eff_MPa < 45_000.0, f"unexpected E_eff={res_cad.E_eff_MPa}"
    assert res_cad.sigma_02_MPa is not None and 100.0 < res_cad.sigma_02_MPa < 500.0
    assert res_cad.eps_p_final is not None and float(np.nanmax(res_cad.eps_p_final)) > 0.0

    # With thermal residual stress pre-load
    res_rs = uniaxial_compression_test(
        solid_dep, h_mm, TI6AL4V_LPBF,
        strain_steps=(0.002, 0.006, 0.012, 0.020),
        T_peak_grid=T_peak,
        solver="auto", tol=1e-5,
    )
    assert res_rs.with_residual_stress and res_rs.residual_vm_median_MPa > 50.0
    # the printing stress brings yielding forward
    assert res_rs.stresses_MPa[2] < 0.995 * res_cad.stresses_MPa[2]
    assert res_rs.E_eff_MPa > 10_000.0
    assert res_rs.sigma_02_MPa is not None


def test_build_order_waits_for_support():
    """An overhang joins the build only with the layer that connects it to the plate."""
    m = np.zeros((6, 3, 8), bool)
    m[0, :, :] = True                 # post
    m[0:5, :, 6:] = True              # beam at the top
    m[4, :, 2:6] = True               # hangs from the beam
    o = _build_order(m, 2)
    assert o[0, 0, 0] == 0 and o[0, 0, 3] == 1
    assert (o[4, 0, 2:6] == 3).all() and (o[m] >= 0).all() and (o[~m] == -1).all()
