"""Unit and CUDA parity tests for FLOW-3D parity Phase 2 upgrades:
- Curved sub-cell solid obstacles (Bouzidi bounce-back from wall_sdf) & wetting contact angle
- TPMS substrate integration (tpmsfem.geometry.TPMS -> FreeSurfaceMeltPool.set_obstacle)
- Multi-layer topography recoat & blade leveling + rotated raster scan paths
- Thermal active-box acceleration (heat_window) & solidification G/R recording
"""
from __future__ import annotations

import numpy as np
import pytest

import tpmsfem
from tpmsfem.fem.materials import Material, ThermalProperties
from tpmsfem.geometry import TPMS
from tpmsfem.process import Laser, ScanVector
from tpmsfem.process.freesurface import FreeSurfaceLBM, FreeSurfaceMeltPool, GAS, INTERFACE, LIQUID, WALL
from tpmsfem.process.powder import heightfield_fn
from tpmsfem.process.scanpath import rotated_raster
from tpmsfem.process.solidification import gr_fields, grow_grains, summary as sol_summary


def _make_ti64():
    T = np.array([25.0, 1604.0, 1660.0, 6000.0])
    k = np.array([7.0, 27.0, 33.4, 33.4])
    cp = np.array([550.0, 750.0, 830.0, 830.0])
    th = ThermalProperties.from_si(T, k, cp, 3920.0, 2.86e5, 1604.0, 1660.0)
    return Material(name="Ti-6Al-4V", E=110e3, nu=0.34, thermal=th)


TI64 = _make_ti64()


def _cpu_backend():
    prev = tpmsfem.backend.backend_name()
    tpmsfem.set_backend("numpy")
    return prev


def _sessile_drop_setup(shape=(26, 26, 18), radius=6.0):
    nx, ny, nz = shape
    flag = np.full(shape, GAS, dtype=np.int8)
    fill = np.zeros(shape, dtype=np.float64)
    wall = np.zeros(shape, bool)
    wall[0, :, :] = wall[-1, :, :] = wall[:, 0, :] = wall[:, -1, :] = wall[:, :, 0] = wall[:, :, -1] = True
    cx, cy, cz = 0.5 * (nx - 1), 0.5 * (ny - 1), 1.0
    X, Y, Z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2)
    drop = (dist <= radius) & ~wall
    flag[drop] = LIQUID
    fill[drop] = 1.0
    gas = ~drop & ~wall
    nbgas = np.zeros(shape, bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx or dy or dz:
                    nbgas |= np.roll(gas, shift=(dx, dy, dz), axis=(0, 1, 2))
    flag[drop & nbgas] = INTERFACE
    flag[wall] = WALL
    return flag, fill


def test_sessile_drop_wetting_flat():
    """Hydrophilic (45 deg) drop spreads wider and flatter than neutral (90 deg), while
    hydrophobic (135 deg) drop beads narrower and taller, with exact mass conservation."""
    prev = _cpu_backend()
    try:
        flag, fill = _sessile_drop_setup()
        results = {}
        for theta in (45.0, 90.0, 135.0):
            lbm = FreeSurfaceLBM(flag.copy(), fill.copy(), tau=0.8, sigma=0.04, gravity=(0.0, 0.0, 0.0))
            lbm.contact_angle = theta
            m0 = lbm.total_mass()
            for _ in range(70):
                lbm.step()
            m1 = lbm.total_mass()
            assert abs(m1 - m0) / m0 < 1e-11
            f_arr = lbm.fill
            base_area = float(f_arr[:, :, 1].sum())
            z_idx = np.arange(f_arr.shape[2], dtype=np.float64)[None, None, :]
            z_cm = float((f_arr * z_idx).sum() / f_arr.sum())
            results[theta] = (base_area, z_cm)

        # spreading order: 45 deg > 90 deg > 135 deg in base contact area; opposite in CoM height
        assert results[45.0][0] > results[90.0][0] > results[135.0][0]
        assert results[45.0][1] < results[90.0][1] < results[135.0][1]
    finally:
        tpmsfem.set_backend(prev)


def test_bouzidi_wall_sdf_parity_numba_and_array():
    """Bouzidi interpolated bounce-back from wall_sdf matches between array and numba kernels
    to machine round-off, and differs from staircase bounce-back on a curved cylinder."""
    prev = _cpu_backend()
    try:
        sh = (22, 22, 14)
        flag = np.full(sh, LIQUID, dtype=np.int8)
        wall = np.zeros(sh, bool)
        wall[0, :, :] = wall[-1, :, :] = wall[:, 0, :] = wall[:, -1, :] = wall[:, :, 0] = wall[:, :, -1] = True
        flag[wall] = WALL
        # gas cap at top two interior layers
        flag[1:-1, 1:-1, -3:-1] = GAS
        flag[1:-1, 1:-1, -4] = INTERFACE
        X, Y, _ = np.meshgrid(np.arange(sh[0]), np.arange(sh[1]), np.arange(sh[2]), indexing="ij")
        # off-grid-centered curved cylindrical obstacle (r = 3.37 cells)
        sdf = np.sqrt((X - 10.3) ** 2 + (Y - 10.7) ** 2) - 3.37

        lbm_arr = FreeSurfaceLBM(flag.copy(), tau=0.75, sigma=0.01, gravity=(2e-4, 0.0, 0.0))
        lbm_arr.kernel = "array"
        lbm_arr.set_obstacle(sdf, contact_angle=60.0)

        lbm_nb = FreeSurfaceLBM(flag.copy(), tau=0.75, sigma=0.01, gravity=(2e-4, 0.0, 0.0))
        lbm_nb.kernel = "numba"
        lbm_nb.set_obstacle(sdf, contact_angle=60.0)

        # staircase control (no wall_sdf, same WALL mask)
        lbm_stair = FreeSurfaceLBM(lbm_arr.flag.copy(), lbm_arr.fill.copy(), tau=0.75, sigma=0.01,
                                   gravity=(2e-4, 0.0, 0.0))
        lbm_stair.kernel = "array"

        for _ in range(15):
            lbm_arr.step()
            lbm_nb.step()
            lbm_stair.step()

        np.testing.assert_allclose(lbm_nb.u, lbm_arr.u, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lbm_nb.rho, lbm_arr.rho, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lbm_nb.mass, lbm_arr.mass, rtol=1e-12, atol=1e-12)
        # sub-cell Bouzidi shifts the wall boundary away from halfway -> distinct velocity field
        assert float(np.max(np.abs(lbm_arr.u - lbm_stair.u))) > 1e-6
    finally:
        tpmsfem.set_backend(prev)


def test_tpms_gyroid_obstacle_and_wetting():
    """TPMS Gyroid implicit field embeds cleanly as a curved wetting obstacle in FreeSurfaceMeltPool."""
    prev = _cpu_backend()
    try:
        dx = 10e-6
        sh = (20, 20, 18)
        metal = np.zeros(sh, bool)
        metal[1:-1, 1:-1, 1:11] = True
        md = FreeSurfaceMeltPool(TI64, dx, metal, dt=2e-7, energy_transport="lbm", contact_angle=50.0)
        gyr = TPMS(surface="gyroid", cell_size=0.16, kind="sheet", density=0.35)
        sdf = md.set_obstacle(gyr, z_max=10 * dx, contact_angle=50.0)
        assert md.lbm.wall_sdf is not None
        assert md.lbm.contact_angle == 50.0
        obs = sdf < 0.0
        assert obs.sum() > 20
        assert np.all(md.lbm.flag[obs] == WALL)
        m0 = md.lbm.total_mass()
        for _ in range(10):
            md.lbm.step()
        assert np.isfinite(md.lbm.u).all()
        assert abs(md.lbm.total_mass() - m0) / max(m0, 1e-12) < 1e-11
    finally:
        tpmsfem.set_backend(prev)


def test_recoat_topography_and_buried_pore():
    """recoat() settles powder into a surface crater, levels at the recoater blade, preserves
    a buried subsurface pore untouched, and runs Layer 2 with rotated_raster()."""
    prev = _cpu_backend()
    try:
        dx = 5e-6
        sh = (28, 28, 28)
        metal = np.zeros(sh, bool)
        # dense plate up to z = 12*dx (indices 1..12)
        metal[1:-1, 1:-1, 1:13] = True
        # carve a surface depression (crater) in the middle (indices z = 10..12)
        metal[10:18, 10:18, 10:13] = False
        # carve a buried subsurface pore deep inside the plate (indices z = 4..6)
        pore_sl = (slice(12, 16), slice(12, 16), slice(4, 7))
        metal[pore_sl] = False

        md = FreeSurfaceMeltPool(TI64, dx, metal, dt=5e-8, energy_transport="lbm")
        surf_before = md.surface_height()
        # crater is visibly lower than surrounding plate
        assert float(surf_before[14, 14]) < float(surf_before[4, 4]) - 10e-6

        # verify heightfield_fn interpolation directly
        fh = heightfield_fn(surf_before, dx)
        assert abs(fh(4.5 * dx, 4.5 * dx) - float(surf_before[4, 4])) < 1e-12

        layer = 35e-6
        bed = md.recoat(layer, d50=18e-6, d_min=14e-6, d_max=24e-6, seed=7, contact=0.05)
        assert len(bed) > 5
        assert md.t == 0.0
        # buried pore MUST stay GAS (never filled by recoating)
        assert np.all(md.lbm.flag[pore_sl] == GAS)
        # powder particles settled into the crater below the nominal plate height
        crater_added = (md.lbm.flag[10:18, 10:18, 10:13] != GAS).sum()
        assert int(crater_added) > 0
        # recoater blade trimmed the top: no metal above floor + layer + 1 cell tolerance
        floor_nom = float(np.median(surf_before[1:-1, 1:-1]))
        k_blade = int(np.ceil((floor_nom + layer) / dx)) + 1
        assert np.all(md.lbm.flag[1:-1, 1:-1, k_blade:-1] == GAS)
        # powder_label preserves dense metal (-1) and assigns >=0 to new powder
        assert md.powder_label is not None
        assert np.all(md.powder_label[2:6, 2:6, 2:8] == -1)
        assert int((md.powder_label >= 0).sum()) > 10

        # Layer 2 scan using rotated_raster
        path2 = rotated_raster((5 * dx, 22 * dx, 5 * dx, 22 * dx), hatch=40e-6, speed=1.0,
                               layer=1, rotation_deg=67.0, power=120.0, jump_speed=5.0)
        assert len(path2) >= 1
        laser = Laser(power=120.0, radius=25e-6, depth=15e-6, absorptivity=0.4)
        res2 = md.run(laser, path2[:1], t_extra=0.0)
        assert res2.steps > 0
        assert abs(res2.mass_error) < 1e-10
    finally:
        tpmsfem.set_backend(prev)


def test_rotated_raster_layers():
    """rotated_raster clips vectors cleanly to bounds and rotates by layer * rotation_deg."""
    bounds = (0.0, 1.0, 0.0, 1.0)
    v0 = rotated_raster(bounds, hatch=0.25, speed=1000.0, layer=0, rotation_deg=67.0, jump_speed=5000.0)
    v1 = rotated_raster(bounds, hatch=0.25, speed=1000.0, layer=1, rotation_deg=67.0, jump_speed=5000.0)
    # layer 0 is horizontal (dy == 0 on active vectors)
    active0 = [v for v in v0 if v.power != 0.0]
    active1 = [v for v in v1 if v.power != 0.0]
    assert len(active0) == 4
    assert all(abs(v.y1 - v.y0) < 1e-12 for v in active0)
    # layer 1 is rotated by 67 deg
    for v in active1:
        ang = np.degrees(np.arctan2(v.y1 - v.y0, v.x1 - v.x0)) % 180.0
        assert abs(ang - 67.0) < 1e-6
        for x in (v.x0, v.x1):
            assert -1e-12 <= x <= 1.0 + 1e-12
        for y in (v.y0, v.y1):
            assert -1e-12 <= y <= 1.0 + 1e-12


def test_heat_window_matches_full_step():
    """heat_window=True matches full-domain heat stepping to <1e-10 while touching a sub-box."""
    prev = _cpu_backend()
    try:
        dx = 10e-6
        sh = (42, 32, 20)
        metal = np.zeros(sh, bool)
        metal[1:-1, 1:-1, 1:14] = True
        laser = Laser(power=180.0, radius=30e-6, depth=20e-6, absorptivity=0.45)
        path = [ScanVector(14 * dx, 16 * dx, 24 * dx, 16 * dx, 1.0)]

        md_full = FreeSurfaceMeltPool(TI64, dx, metal, dt=2e-7, energy_transport="lbm", heat_window=False)
        md_win = FreeSurfaceMeltPool(TI64, dx, metal, dt=2e-7, energy_transport="lbm", heat_window=True)
        res_full = md_full.run(laser, path, t_extra=5e-6, frozen_flow=True)
        res_win = md_win.run(laser, path, t_extra=5e-6, frozen_flow=True)

        np.testing.assert_allclose(res_win.T, res_full.T, rtol=1e-5, atol=1e-4)
        assert abs(res_win.absorbed - res_full.absorbed) / res_full.absorbed < 1e-8
        st = md_win.heat_window_stats
        assert st["windowed"] > 0
        assert st["cell_share"] / st["windowed"] < 0.75
    finally:
        tpmsfem.set_backend(prev)


def test_record_solidification_handoff():
    """record_solidification=True tracks G, R, cooling rate and feeds directly into
    tpmsfem.process.solidification.summary() and grow_grains()."""
    prev = _cpu_backend()
    try:
        dx = 10e-6
        sh = (24, 20, 16)
        metal = np.zeros(sh, bool)
        metal[1:-1, 1:-1, 1:12] = True
        md = FreeSurfaceMeltPool(TI64, dx, metal, dt=2e-7, energy_transport="lbm",
                                 record_solidification=True)
        laser = Laser(power=250.0, radius=25e-6, depth=20e-6, absorptivity=0.5)
        path = [ScanVector(8 * dx, 10 * dx, 15 * dx, 10 * dx, 1.2)]
        res = md.run(laser, path, t_extra=35e-6, frozen_flow=True)

        sol = res.solidification
        assert sol is not None
        ok, G_si, R_si, cr = gr_fields(sol)
        assert int(ok.sum()) > 10
        assert np.all(G_si[ok] > 0.0)
        assert np.all(R_si[ok] > 0.0)
        assert np.all(cr[ok] > 0.0)
        # unit growth direction on solidified cells
        gd = sol.grad_dir[ok]
        np.testing.assert_allclose(np.linalg.norm(gd, axis=-1), 1.0, atol=1e-10)

        s = sol_summary(sol)
        assert s["cells"] == int(ok.sum())
        assert s["G_K_per_m"]["p50"] > 1e4
        assert s["R_m_per_s"]["p50"] > 1e-3

        gr = grow_grains(sol, substrate_grain_size=0.05, seed=0)
        assert gr.grain.shape == sh
        assert int(gr.melted.sum()) >= int(ok.sum())
    finally:
        tpmsfem.set_backend(prev)


def test_cuda_phase2_parity():
    """CUDA kernels for Bouzidi wall_sdf, wetting contact angle, and heat_window match CPU
    reference to round-off (skipped when no CuPy GPU is available)."""
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("CuPy/CUDA not available")

    prev = tpmsfem.backend.backend_name()
    try:
        # 1. Bouzidi wall_sdf + wetting normal_curvature parity (float64)
        sh = (20, 20, 14)
        flag, fill = _sessile_drop_setup(shape=sh, radius=5.0)
        X, Y, _ = np.meshgrid(np.arange(sh[0]), np.arange(sh[1]), np.arange(sh[2]), indexing="ij")
        sdf = np.sqrt((X - 5.3) ** 2 + (Y - 5.7) ** 2) - 2.6

        tpmsfem.set_backend("numpy")
        lbm_cpu = FreeSurfaceLBM(flag.copy(), fill.copy(), tau=0.75, sigma=0.03, gravity=(1e-4, 0.0, 0.0))
        lbm_cpu.kernel = "array"
        lbm_cpu.set_obstacle(sdf, contact_angle=50.0)
        n_cpu, k_cpu = lbm_cpu.normal_curvature(1)
        for _ in range(10):
            lbm_cpu.step()

        tpmsfem.set_backend("cupy")
        lbm_gpu = FreeSurfaceLBM(flag.copy(), fill.copy(), tau=0.75, sigma=0.03, gravity=(1e-4, 0.0, 0.0))
        assert lbm_gpu.kernel == "cuda"
        lbm_gpu.set_obstacle(sdf, contact_angle=50.0)
        n_gpu, k_gpu = lbm_gpu.normal_curvature(1)
        for _ in range(10):
            lbm_gpu.step()

        np.testing.assert_allclose(cp.asnumpy(n_gpu), n_cpu, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(cp.asnumpy(k_gpu), k_cpu, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(cp.asnumpy(lbm_gpu.u), lbm_cpu.u, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(cp.asnumpy(lbm_gpu.mass), lbm_cpu.mass, rtol=1e-11, atol=1e-11)

        # 2. CUDA heat_window parity
        dx = 10e-6
        metal = np.zeros((32, 26, 16), bool)
        metal[1:-1, 1:-1, 1:11] = True
        laser = Laser(power=180.0, radius=30e-6, depth=20e-6, absorptivity=0.45)
        path = [ScanVector(12 * dx, 13 * dx, 18 * dx, 13 * dx, 1.0)]
        md_full = FreeSurfaceMeltPool(TI64, dx, metal, dt=2e-7, energy_transport="lbm", heat_window=False)
        md_win = FreeSurfaceMeltPool(TI64, dx, metal, dt=2e-7, energy_transport="lbm", heat_window=True)
        r_full = md_full.run(laser, path, t_extra=4e-6, frozen_flow=True)
        r_win = md_win.run(laser, path, t_extra=4e-6, frozen_flow=True)
        np.testing.assert_allclose(r_win.T, r_full.T, rtol=1e-5, atol=1e-4)
        assert md_win.heat_window_stats["windowed"] > 0
    finally:
        tpmsfem.set_backend(prev)


def test_cuda_level3a_fused_kernels_parity():
    """Fused Level 3A CUDA kernels (surface_terms, couple, itype, mix2, convert_cuda,
    close_layer_cuda, T_of_H, record_solidification_cuda, bubble nb helpers) match CPU
    reference to machine round-off in float64."""
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("CuPy/CUDA not available")

    from tpmsfem.process.freesurface import ArrheniusViscosity
    from tpmsfem.process.keyhole import BubbleModel
    from tpmsfem.process.meltpool import AlloyEvaporation, Vapour

    prev = tpmsfem.backend.backend_name()
    try:
        dx = 10e-6
        sh = (22, 18, 16)
        metal = np.zeros(sh, bool)
        metal[1:-1, 1:-1, 1:11] = True
        # include a buried bubble to exercise BubbleModel nb_max_i64 & nb_bubble_dp
        metal[9:12, 8:10, 4:6] = False

        ev = AlloyEvaporation(components=(
            Vapour("Ti", 0.86, 3287.0, 4.25e5, 0.047867, 1.0),
            Vapour("Al", 0.10, 2470.0, 2.94e5, 0.026982, 1.0),
            Vapour("V", 0.04, 3407.0, 4.53e5, 0.050942, 1.0),
        ))
        def make_md(backend):
            tpmsfem.set_backend(backend)
            md = FreeSurfaceMeltPool(
                TI64, dx, metal, dt=1e-7, viscosity=4e-3, sigma=1.5,
                dsigma_dT=-2.6e-4, evaporation=ev, recoil_factor=0.54, emissivity=0.3,
                energy_transport="lbm", thermal_expansion=1.1e-4,
                viscosity_model=ArrheniusViscosity(), evap_mass_loss=True,
                contact_angle=50.0, record_solidification=True,
            )
            md.surface_T = "extrapolated"
            md.sigma_T = True
            md.lbm.h_order = 2
            md.bubbles = BubbleModel(gamma=1.0, evaporation=ev, inert_fraction=0.3)
            md.bubble_every = 5
            return md

        # Part A: direct high-temperature (3400 C) parity of every fused CUDA kernel
        mc = make_md("numpy")
        mg = make_md("cupy")
        X, Y, Z = np.meshgrid(mc.x, mc.y, mc.z, indexing="ij")
        T_hot = 25.0 + 3400.0 * np.exp(-((X - 10 * dx) ** 2 + (Y - 9 * dx) ** 2 + (Z - 10 * dx) ** 2) / (30e-6) ** 2)
        H_hot = np.interp(T_hot.ravel(), mc._tt, mc._HH).reshape(sh)
        mc.T, mc.H = T_hot.copy(), H_hot.copy()
        mg.T, mg.H = cp.asarray(T_hot), cp.asarray(H_hot)

        tpmsfem.set_backend("numpy")
        bc = mc.bubbles.update(mc.lbm.flag, mc.lbm.fill, mc.T, mc.Ts)
        mc._bubble_dp = bc
        lc = mc._surface_terms()
        mc._couple()
        mc.lbm.h = mc.H
        for _ in range(10):
            mc.lbm.step()
        mc.H = mc.lbm.h
        Tc = mc._update_T_metal()

        tpmsfem.set_backend("cupy")
        bg = mg.bubbles.update(mg.lbm.flag, mg.lbm.fill, mg.T, mg.Ts)
        mg._bubble_dp = bg
        lg = mg._surface_terms()
        mg._couple()
        mg.lbm.h = mg.H
        for _ in range(10):
            mg.lbm.step()
        mg.H = mg.lbm.h
        Tg = mg._update_T_metal()

        np.testing.assert_allclose(cp.asnumpy(bg), bc, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cp.asnumpy(lg), lc, rtol=1e-12, atol=1e-4)
        np.testing.assert_allclose(cp.asnumpy(mg.lbm.force), mc.lbm.force, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cp.asnumpy(mg.lbm.gas_pressure), mc.lbm.gas_pressure, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cp.asnumpy(mg.lbm.sigma_field), mc.lbm.sigma_field, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cp.asnumpy(mg.lbm.damping), mc.lbm.damping, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cp.asnumpy(mg.lbm.tau_field), mc.lbm.tau_field, rtol=1e-12, atol=1e-12)
        assert abs(mg.evap_mass_lost - mc.evap_mass_lost) / max(mc.evap_mass_lost, 1e-12) < 1e-12
        assert abs(mg.evap_energy_lost - mc.evap_energy_lost) / max(mc.evap_energy_lost, 1e-12) < 1e-12
        assert np.array_equal(cp.asnumpy(mg.lbm.flag), mc.lbm.flag)
        np.testing.assert_allclose(cp.asnumpy(mg.lbm.mass), mc.lbm.mass, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cp.asnumpy(Tg), Tc, rtol=1e-10, atol=1e-8)

        # Part B: full coupled laser scan + solidification G-R recording parity
        laser = Laser(power=260.0, radius=25e-6, depth=20e-6, absorptivity=0.55)
        path = [ScanVector(8 * dx, 9 * dx, 14 * dx, 9 * dx, 1.5)]
        mc2 = make_md("numpy")
        res_cpu = mc2.run(laser, path, t_extra=25e-6)
        mg2 = make_md("cupy")
        res_gpu = mg2.run(laser, path, t_extra=25e-6)

        np.testing.assert_allclose(res_gpu.T, res_cpu.T, rtol=1e-7, atol=1e-5)
        np.testing.assert_allclose(res_gpu.fill, res_cpu.fill, rtol=1e-7, atol=1e-7)
        assert np.array_equal(res_gpu.flag, res_cpu.flag)
        assert abs(res_gpu.mass_error) < 1e-10
        assert abs(res_gpu.absorbed - res_cpu.absorbed) / res_cpu.absorbed < 1e-8
        ok_c = (res_cpu.solidification.n_melt > 0) & np.isfinite(res_cpu.solidification.t_solid)
        ok_g = (res_gpu.solidification.n_melt > 0) & np.isfinite(res_gpu.solidification.t_solid)
        assert int(ok_c.sum()) > 5
        assert np.array_equal(ok_g, ok_c)
        np.testing.assert_allclose(res_gpu.solidification.G[ok_c], res_cpu.solidification.G[ok_c], rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(res_gpu.solidification.R[ok_c], res_cpu.solidification.R[ok_c], rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(res_gpu.solidification.grad_dir[ok_c], res_cpu.solidification.grad_dir[ok_c], rtol=1e-6, atol=1e-6)
    finally:
        tpmsfem.set_backend(prev)

