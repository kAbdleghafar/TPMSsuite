"""Tests for FLOW-3D Level 3B (Phase 3) physics upgrades:
1. Volatile-element (Al) compositional depletion transport + local Raoult pressure feedback
2. 3-D DEM recoater blade powder spreading (spread_powder_dem & recoat(method="dem"))
3. Direct LBM -> FEM thermo-mechanical residual stress & buried-pore SCF handoff
4. CUDA parity for fused fs_solute_step and Raoult-coupled fs_surface_terms
"""
from __future__ import annotations

import numpy as np
import pytest

from tpmsfem.backend import set_backend
from tpmsfem.fem.materials import Material, ThermalProperties
from tpmsfem.process.freesurface import FreeSurfaceMeltPool, GAS, INTERFACE, LBMResult, LIQUID, WALL
from tpmsfem.process.meltpool import AlloyEvaporation, Laser, ScanVector, Vapour
from tpmsfem.process.powder import spread_powder_dem
from tpmsfem.process.thermomech import solve_residual_stress


def _ti64_material():
    T = np.array([25.0, 1605.0, 1655.0, 6000.0])
    k = np.array([7.0, 27.0, 33.4, 33.4])
    cp = np.array([550.0, 760.0, 831.0, 831.0])
    th = ThermalProperties.from_si(T, k, cp, 4430.0, 2.86e5, 1605.0, 1655.0)
    return Material(name="Ti-6Al-4V", E=110_000.0, nu=0.34, thermal=th)


def _ti64_alloy_evap():
    return AlloyEvaporation(components=(
        Vapour("Ti", x=0.864, T_boil=3287.0, H_vap=425000.0, M=0.04787),
        Vapour("Al", x=0.100, T_boil=2470.0, H_vap=294000.0, M=0.02698),
        Vapour("V",  x=0.036, T_boil=3407.0, H_vap=459000.0, M=0.05094),
    ))


def _small_plate(shape=(22, 16, 18), z_plate=10):
    metal = np.zeros(shape, dtype=bool)
    metal[1:-1, 1:-1, 1:z_plate] = True
    return metal


# ====================================================================== 1. Al compositional depletion
def test_solute_depletion_and_raoult_feedback():
    set_backend("numpy")
    mat = _ti64_material()
    ev = _ti64_alloy_evap()
    dx = 10e-6
    metal = _small_plate((20, 16, 18), z_plate=10)
    md = FreeSurfaceMeltPool(
        mat, dx, metal, dt=5e-8, evaporation=ev, dsigma_dT=-2.6e-4,
        emissivity=0.4, energy_transport="lbm", track_composition=True,
    )
    assert md.solute_name == "Al"
    assert md.solute_index == 1
    assert np.isclose(md.solute_x0, 0.10)

    # heat top surface center to 3100 C (well above Al boiling point 2470 C)
    md.T[8:12, 6:10, 8:10] = 3100.0
    md.H = np.interp(md.T, md._tt, md._HH)

    # check local Raoult pressure feedback: depleted Al must lower recoil pressure
    md._surface_terms()
    gp_nom = md.lbm.gas_pressure[9:11, 7:9, 9].mean()
    md.solute[8:12, 6:10, 8:10] = 0.02
    md._surface_terms()
    gp_dep = md.lbm.gas_pressure[9:11, 7:9, 9].mean()
    assert gp_dep < 0.65 * gp_nom, f"expected Raoult drop: gp_dep={gp_dep} vs gp_nom={gp_nom}"

    # reset to nominal and run 40 steps with laser on
    md.solute[:] = md.solute_x0
    laser = Laser(power=320.0, absorptivity=0.45, radius=30e-6, depth=10e-6)
    path = [ScanVector(50e-6, 80e-6, 140e-6, 80e-6, speed=1.0)]
    res = md.run(laser, path, t_extra=0.0)
    assert res.solute is not None
    assert md.solute_lost > 0.0
    hot_surf = (res.flag == INTERFACE) & (res.T_peak > 2400.0)
    assert np.any(hot_surf)
    assert float(res.solute[hot_surf].min()) < md.solute_x0 - 1e-4
    # discrete maximum principle: volatile Al can never pile up above nominal x0 at free surfaces
    assert float(res.solute.max()) <= md.solute_x0 + 1e-12
    # cold solid away from melt pool stays strictly at x0
    cold = (res.flag == LIQUID) & (res.T_peak < md.Ts)
    assert np.allclose(res.solute[cold], md.solute_x0, atol=1e-12)

    # recoat must reset newly added powder cells to nominal x0 while keeping Layer 1 depletion
    min_before = float(res.solute[hot_surf].min())
    md.T[:] = md.T0
    md.H[:] = md.H_ref
    md.recoat(35e-6, d50=25e-6, d_min=15e-6, d_max=35e-6, seed=3, method="rain")
    assert float(md.solute[hot_surf].min()) <= min_before + 1e-12
    top_powder = md.powder_label >= 0
    if np.any(top_powder):
        assert np.allclose(md.solute[top_powder], md.solute_x0, atol=1e-12)


def test_solute_checkpoint_roundtrip(tmp_path):
    set_backend("numpy")
    mat = _ti64_material()
    ev = _ti64_alloy_evap()
    metal = _small_plate((16, 14, 14), z_plate=8)
    md = FreeSurfaceMeltPool(mat, 10e-6, metal, dt=5e-8, evaporation=ev, track_composition=True)
    md.solute[5:9, 5:9, 7] = 0.062
    md.solute_lost = 1.23e-12
    ck = tmp_path / "state.npz"
    md.save_state(ck)
    md2 = FreeSurfaceMeltPool(mat, 10e-6, metal, dt=5e-8, evaporation=ev, track_composition=True)
    md2.load_state(ck)
    assert np.allclose(md2.solute, md.solute, atol=1e-15)
    assert np.isclose(md2.solute_lost, 1.23e-12)


# ====================================================================== 2. DEM recoater spreading
def test_spread_powder_dem_flat_crater_and_recoat():
    set_backend("numpy")
    # flat bed
    bed = spread_powder_dem(
        (0.0, 350e-6, 0.0, 180e-6), floor=50e-6, layer=45e-6,
        d50=24e-6, d_min=15e-6, d_max=36e-6, seed=7,
    )
    assert len(bed) > 30
    assert 0.12 <= bed.packing_density <= 0.65       # a layer of 1.3 largest grains spreads thin
    C, R = bed.centres, bed.radii
    # blade levels particles at floor + layer
    assert float((C[:, 2] + R).max()) <= 50e-6 + 45e-6 + 0.06 * 24e-6
    assert float((C[:, 2] - R).min()) >= 50e-6 - 0.15 * 24e-6
    # low static overlap after relaxation
    max_ov = 0.0
    for i in range(len(R)):
        d = np.linalg.norm(C[i + 1:] - C[i], axis=1)
        if d.size:
            ov = (R[i] + R[i + 1:] - d) / np.minimum(R[i], R[i + 1:])
            max_ov = max(max_ov, float(ov.max()))
    assert max_ov < 0.08, f"excessive static overlap: {max_ov:.3f}"

    # gravity is an input, not a numerical constant
    other = spread_powder_dem((0.0, 200e-6, 0.0, 120e-6), floor=0.0, layer=45e-6, d50=24e-6, d_max=36e-6,
                              seed=7, gravity=50.0, blade_speed=0.05)
    same = spread_powder_dem((0.0, 200e-6, 0.0, 120e-6), floor=0.0, layer=45e-6, d50=24e-6, d_max=36e-6,
                             seed=7, blade_speed=0.05)
    assert len(other) != len(same) or not np.allclose(other.centres, same.centres)

    # crater topography: particles roll into the depression
    def crater(x, y):
        r2 = (x - 175e-6) ** 2 + (y - 90e-6) ** 2
        return 50e-6 - 25e-6 * np.exp(-r2 / (55e-6) ** 2)

    bed_c = spread_powder_dem(
        (0.0, 350e-6, 0.0, 180e-6), floor=50e-6, layer=45e-6,
        d50=24e-6, d_min=15e-6, d_max=36e-6, seed=11, floor_height=crater,
    )
    assert int(((bed_c.centres[:, 2] - bed_c.radii) < 44e-6).sum()) >= 5

    # integration via FreeSurfaceMeltPool.recoat(..., method="dem")
    mat = _ti64_material()
    metal = _small_plate((32, 22, 22), z_plate=10)
    md = FreeSurfaceMeltPool(mat, 10e-6, metal, dt=5e-8)
    m_before = md.lbm.total_mass()
    bed_r = md.recoat(45e-6, d50=24e-6, d_min=15e-6, d_max=36e-6, seed=5, method="dem")
    assert len(bed_r) > 10
    assert md.lbm.total_mass() > m_before
    assert md.powder_label is not None and int((md.powder_label >= 0).sum()) > 0


# ====================================================================== 3. Direct LBM -> FEM handoff
def test_lbm_to_fem_residual_stress_and_pore_scf():
    set_backend("numpy")
    mat = _ti64_material()
    dx = 10e-6
    nx, ny, nz = 26, 18, 16
    flag = np.full((nx, ny, nz), GAS, dtype=np.int8)
    flag[0, :, :] = flag[-1, :, :] = flag[:, 0, :] = flag[:, -1, :] = flag[:, :, 0] = flag[:, :, -1] = WALL
    fill = np.zeros((nx, ny, nz), dtype=np.float64)
    # solid plate z = 1..11
    fill[1:-1, 1:-1, 1:11] = 1.0
    flag[1:-1, 1:-1, 1:10] = LIQUID
    flag[1:-1, 1:-1, 10] = INTERFACE
    # detached floating spatter droplet in gas above plate (must be filtered by keep_connected)
    fill[12:14, 8:10, 13:15] = 1.0
    flag[12:14, 8:10, 13:15] = INTERFACE
    # buried subsurface keyhole pore inside fusion zone (2x2x2 enclosed void)
    fill[12:14, 8:10, 6:8] = 0.0
    flag[12:14, 8:10, 6:8] = GAS

    # peak temperature: longitudinal melt track across x = 4..22, y = 7..11, z = 5..11
    T_peak = np.full((nx, ny, nz), 25.0, dtype=np.float64)
    T_peak[4:22, 7:11, 5:11] = 2400.0
    lbm_res = LBMResult(
        dx=dx, dt=5e-8, T=np.full((nx, ny, nz), 25.0), T_peak=T_peak, flag=flag, fill=fill,
        surface=np.full((nx, ny), 10 * dx), u_max=0.0, mass_error=0.0, energy_balance=0.0,
        absorbed=1.0, steps=1, seconds=0.01, mlups=1.0,
    )

    rs = solve_residual_stress(lbm_res, mat, alpha_cte=9.5e-6, T_relax=800.0, T0=25.0, solver="auto")
    assert rs.step_info.converged
    # tensile longitudinal stress in the resolidified melt track, compressive balance in substrate
    assert rs.fz_mean_sxx_MPa > 100.0, f"expected tensile FZ stress, got {rs.fz_mean_sxx_MPa:.1f} MPa"
    assert rs.sub_mean_sxx_MPa < 0.0, f"expected compressive substrate balance, got {rs.sub_mean_sxx_MPa:.1f} MPa"
    assert rs.max_vm_MPa > 200.0
    assert rs.max_disp_um > 0.0
    # buried pore detected with stress concentration SCF > 1
    assert rs.n_pores == 1
    assert rs.pore_voxels == 8
    assert rs.pore_max_vm_MPa is not None and rs.pore_scf is not None
    assert 1.05 < rs.pore_scf < 4.0
    # without a pore there is no concentration to report, although the stress still varies
    whole = LBMResult(**{**lbm_res.__dict__, "fill": np.where(flag == WALL, 0.0, 1.0) * (np.arange(nz) < 11),
                         "flag": np.where((flag == GAS) & (np.arange(nz) < 10), LIQUID, flag)})
    r0 = solve_residual_stress(whole, mat, solver="auto")
    assert r0.n_pores == 0 and r0.pore_scf is None and r0.max_vm_MPa > 1.2 * r0.fz_median_vm_MPa

    # coarsen=2 path works cleanly and preserves tensile/compressive physics
    rs2 = solve_residual_stress(lbm_res, mat, alpha_cte=9.5e-6, T_relax=800.0, T0=25.0, coarsen=2)
    assert rs2.step_info.converged
    assert rs2.fz_mean_sxx_MPa > 50.0
    assert rs2.sub_mean_sxx_MPa < 0.0


def test_unmelted_powder_carries_no_load():
    set_backend("numpy")
    mat = _ti64_material()
    md = FreeSurfaceMeltPool(mat, 10e-6, _small_plate((24, 20, 20), 8), dt=5e-8)
    md.recoat(50e-6, d50=28e-6, d_min=20e-6, d_max=36e-6, seed=1)
    laser = Laser(power=150.0, absorptivity=0.45, radius=30e-6, depth=10e-6)
    res = md.run(laser, [ScanVector(110e-6, 100e-6, 130e-6, 100e-6, speed=2.0)])
    assert res.powder.sum() > 200 and (md.powder_label >= 0).sum() == res.powder.sum()
    rs = solve_residual_stress(res, mat, solver="auto")
    assert not (rs.solid_mask & res.powder[1:-1, 1:-1, 1:-1]).any()


def test_solute_balance_closes():
    """Al in the metal plus the booked Al loss stays constant, with a depleted region stirred in."""
    set_backend("numpy")
    ev = _ti64_alloy_evap()
    for mass_loss in (True, False):
        md = FreeSurfaceMeltPool(_ti64_material(), 10e-6, _small_plate((18, 16, 18), 10), dt=5e-8, evaporation=ev,
                                 dsigma_dT=-2.6e-4, emissivity=0.4, energy_transport="lbm",
                                 track_composition=True, evap_mass_loss=mass_loss)
        md.solute[:9] = 0.05
        cell = md.rho0 * md.dx ** 3 / md._M_bar_over_M_vol
        al = lambda: float((md.lbm.mass * md.solute)[md.metal()].sum()) * cell
        a0 = al()
        md.run(Laser(power=320.0, absorptivity=0.45, radius=30e-6, depth=10e-6),
               [ScanVector(80e-6, 80e-6, 90e-6, 80e-6, speed=1.0)])
        booked = md.solute_lost - (0.0 if mass_loss else md._sol_net / md._M_bar_over_M_vol)
        assert booked > 1e-3 * a0 * 0.01
        assert abs(al() - a0 + booked) < 1e-3 * booked
        assert md.solute[md.metal()].min() >= 0.0 and md.solute.max() <= 0.1 + 1e-12


# ====================================================================== 4. CUDA parity for solute step
def test_cuda_solute_depletion_parity():
    try:
        import cupy as cp  # noqa: F401
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA GPU")
    except Exception:
        pytest.skip("CuPy/CUDA not available")

    mat = _ti64_material()
    ev = _ti64_alloy_evap()
    dx = 10e-6
    metal = _small_plate((20, 16, 16), z_plate=10)

    def _run_on(backend):
        set_backend(backend)
        md = FreeSurfaceMeltPool(
            mat, dx, metal, dt=5e-8, evaporation=ev, dsigma_dT=-2.6e-4,
            emissivity=0.4, energy_transport="lbm", evap_mass_loss=True,
            track_composition=True, dtype=np.float64,
        )
        # preheat hot surface patch with spatial gradient so diffusion + advection + depletion all fire
        T0 = np.full(metal.shape, 25.0)
        T0[6:14, 5:11, 7:10] = 2800.0
        T0[8:12, 6:10, 9] = 3300.0
        md.T = md.xp.asarray(T0, dtype=np.float64)
        md.H = md.xp.asarray(np.interp(T0, np.asarray(md._tt.get() if backend == "cupy" else md._tt),
                                       np.asarray(md._HH.get() if backend == "cupy" else md._HH)), dtype=np.float64)
        laser = Laser(power=260.0, absorptivity=0.45, radius=30e-6, depth=10e-6)
        path = [ScanVector(60e-6, 80e-6, 120e-6, 80e-6, speed=30.0)]  # 2 us = 40 steps
        res = md.run(laser, path, t_extra=0.0)
        return res, md.solute_lost

    try:
        r_cpu, lost_cpu = _run_on("numpy")
        r_gpu, lost_gpu = _run_on("cupy")
    finally:
        set_backend("numpy")

    assert lost_cpu > 0.0
    assert np.isclose(lost_gpu, lost_cpu, rtol=1e-7, atol=1e-20)
    err_x = float(np.max(np.abs(r_gpu.solute - r_cpu.solute)))
    err_T = float(np.max(np.abs(r_gpu.T - r_cpu.T)))
    assert err_x < 1e-8, f"CUDA vs CPU solute mismatch: {err_x:.3e}"
    assert err_T < 1e-5, f"CUDA vs CPU T mismatch: {err_T:.3e}"
