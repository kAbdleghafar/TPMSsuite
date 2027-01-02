"""Unit and integration tests for Phase 1 FLOW-3D parity upgrades:
  1. Laser optics (top-hat, ring/hybrid, defocus/Rayleigh divergence, galvo tilt, plume attenuation)
     and CUDA-native RayTracer parity.
  2. Evaporative mass loss (Evaporation/AlloyEvaporation.mass_flux + FreeSurfaceMeltPool booking).
  3. Condensable metal vapour + non-condensable inert gas in BubbleModel.
  4. Boussinesq thermal buoyancy and temperature-dependent Arrhenius viscosity (tau_field parity across
     array, numba, and CUDA backends).
"""
import math
import numpy as np
import pytest

from tpmsfem.backend import set_backend
from tpmsfem.fem.materials import Material, ThermalProperties
from tpmsfem.process import AlloyEvaporation, Evaporation, Laser, ScanVector, Vapour
from tpmsfem.process.freesurface import (
    ArrheniusViscosity, FreeSurfaceLBM, FreeSurfaceMeltPool, GAS, INTERFACE, LIQUID, WALL,
)
from tpmsfem.process.keyhole import BubbleModel, RayTracer, smooth_fill


def _ti64_material():
    T = np.array([25.0, 1604.0, 1660.0, 6000.0])
    k = np.array([7.0, 27.0, 33.4, 33.4])
    cp = np.array([550.0, 750.0, 830.0, 830.0])
    th = ThermalProperties.from_si(T, k, cp, 3920.0, 2.86e5, 1604.0, 1660.0)
    return Material("Ti-6Al-4V", 110_000.0, 0.34, thermal=th, density=3920.0 * 1e-12)


def _conical_cavity(nx=36, ny=36, nz=40, z_surf=28, depth=14, r_top=6.0):
    """Smooth fill field and metal mask with a conical keyhole cavity."""
    X, Y, Z = np.indices((nx, ny, nz), dtype=float) + 0.5
    cx, cy = 0.5 * nx, 0.5 * ny
    r = np.hypot(X - cx, Y - cy)
    # cavity radius shrinks linearly from r_top at z_surf to 0 at z_surf - depth
    rc = np.maximum(0.0, r_top * (Z - (z_surf - depth)) / max(depth, 1e-9))
    inside_metal = (Z <= z_surf) & (r >= rc)
    fill = inside_metal.astype(float)
    fill[0, :, :] = fill[-1, :, :] = fill[:, 0, :] = fill[:, -1, :] = fill[:, :, 0] = fill[:, :, -1] = 0.0
    metal = fill > 0.5
    return smooth_fill(fill, 1), metal, cx, cy, z_surf


# ------------------------------------------------------------------ 1. Laser optics & CUDA RayTracer
def test_raytracer_profiles_power_and_shape():
    for profile, rf in [("gaussian", 0.0), ("tophat", 0.0), ("ring", 0.0), ("gaussian", 0.5)]:
        rt = RayTracer(A0=0.32, spacing=0.5, profile=profile, ring_fraction=rf)
        xs, ys, ps = rt.rays(10.0, 10.0, 300.0, 4.0)
        assert np.isclose(ps.sum(), 300.0, rtol=1e-12)
        r = np.hypot(xs - 10.0, ys - 10.0)
        if profile == "tophat":
            assert np.allclose(ps, ps[0])
            assert r.max() <= 4.0 + 1e-9
        elif profile == "ring":
            # annular beam: inner core carries much less power per ray than peak ring around r = w/sqrt(2)
            inner = ps[r < 0.8].mean()
            peak = ps[(r > 2.2) & (r < 3.4)].mean()
            assert peak > 3.0 * inner


def test_raytracer_tilt_defocus_and_plume_conservation():
    fill, metal, cx, cy, z_surf = _conical_cavity()
    dx = 5e-6
    P = 300.0
    # Flat plate test for galvo tilt: 20 deg tilt should land centred on (cx, cy) and give first_cos ~ cos(20 deg)
    flat = np.zeros_like(fill)
    flat[1:-1, 1:-1, 1:20] = 1.0
    flat_s = smooth_fill(flat, 1)
    flat_m = flat > 0.5
    tilt_deg = 20.0
    rt_tilt = RayTracer(A0=0.32, spacing=0.5, tilt=(math.radians(tilt_deg), 0.0))
    dep, st = rt_tilt.trace(flat_s, flat_m, cx, cy, P, 3.0, dx=dx, z_surface=20 * dx)
    assert abs(st["first_cos"] - math.cos(math.radians(tilt_deg))) < 0.02
    # Centroid of deposited energy should stay close to cx
    xs = np.arange(flat.shape[0]) + 0.5
    x_cen = float((dep.sum(axis=(1, 2)) * xs).sum() / dep.sum())
    assert abs(x_cen - cx) < 1.0

    # Defocus + Rayleigh divergence: expanded spot vs collimated
    rt_foc = RayTracer(A0=0.32, spacing=0.5, defocus=0.0, rayleigh=50e-6)
    rt_def = RayTracer(A0=0.32, spacing=0.5, defocus=100e-6, rayleigh=50e-6)
    d_foc, _ = rt_foc.trace(flat_s, flat_m, cx, cy, P, 2.5, dx=dx, z_surface=20 * dx)
    d_def, _ = rt_def.trace(flat_s, flat_m, cx, cy, P, 2.5, dx=dx, z_surface=20 * dx)
    X = (np.arange(flat.shape[0]) + 0.5)[:, None, None]
    r2_foc = float(((X - cx) ** 2 * d_foc).sum() / d_foc.sum())
    r2_def = float(((X - cx) ** 2 * d_def).sum() / d_def.sum())
    assert r2_def > 1.5 * r2_foc

    # Plume attenuation in conical keyhole: positive plume_lost, lower absorbed, exact total energy balance == 1
    rt0 = RayTracer(A0=0.32, spacing=0.5, plume_k=0.0)
    rt_p = RayTracer(A0=0.32, spacing=0.5, plume_k=2000.0)
    _, st0 = rt0.trace(fill, metal, cx, cy, P, 4.0, dx=dx, z_surface=z_surf * dx)
    _, stp = rt_p.trace(fill, metal, cx, cy, P, 4.0, dx=dx, z_surface=z_surf * dx)
    assert st0["plume_lost"] == 0.0
    assert stp["plume_lost"] > 0.05
    assert stp["absorbed"] < st0["absorbed"]
    tot_p = stp["absorbed"] + stp["escaped_top"] + stp["escaped_side"] + stp["stopped"] + stp["not_deposited"] + stp["bottom"] + stp["plume_lost"]
    assert abs(tot_p - 1.0) < 1e-10


def test_raytracer_cuda_matches_cpu():
    cp = pytest.importorskip("cupy")
    fill, metal, cx, cy, z_surf = _conical_cavity()
    dx = 5e-6
    rt = RayTracer(A0=0.32, k_over_n=0.5, spacing=0.5, plume_k=1000.0, tilt=(0.1, -0.05))
    dep_cpu, st_cpu = rt.trace(fill, metal, cx, cy, 300.0, 4.0, dx=dx, z_surface=z_surf * dx)
    dep_gpu, st_gpu = rt.trace_gpu(cp.asarray(fill), cp.asarray(metal), cx, cy, 300.0, 4.0, dx=dx, z_surface=z_surf * dx)
    assert np.allclose(cp.asnumpy(dep_gpu), dep_cpu, rtol=1e-10, atol=1e-10)
    for k in ("absorbed", "escaped_top", "plume_lost", "mean_bounces", "first_cos"):
        assert np.isclose(st_gpu[k], st_cpu[k], rtol=1e-10, atol=1e-10)


# ------------------------------------------------------------------ 2. Evaporative mass loss
def test_evaporation_mass_flux_and_meltpool_booking():
    ev = Evaporation(T_boil=3287.0, L_v=9.255e6, M=0.048)
    T = np.array([2000.0, 3287.0, 3600.0])
    mdot = ev.mass_flux(T)
    assert np.all(np.diff(mdot) > 0)
    assert np.allclose(mdot * ev.L_v * 1e-3, ev.flux(T), rtol=1e-12)

    alloy = AlloyEvaporation((
        Vapour("Ti", 0.86, 3287.0, 425e3, 0.04787),
        Vapour("Al", 0.10, 2519.0, 294e3, 0.02698),
        Vapour("V", 0.04, 3407.0, 459e3, 0.05094),
    ))
    mdot_a = alloy.mass_flux(T)
    assert np.all(np.diff(mdot_a) > 0) and mdot_a[1] > mdot[1]

    # Run a short hot melt-pool step with evap_mass_loss=True and verify exact booked mass/energy conservation
    mat = _ti64_material()
    n = (14, 14, 14)
    metal = np.zeros(n, bool)
    metal[1:-1, 1:-1, 1:9] = True
    md = FreeSurfaceMeltPool(mat, 10e-6, metal, dt=5e-8, viscosity=3e-3, sigma=1.65,
                             evaporation=alloy, recoil_factor=0.54, energy_transport="lbm",
                             evap_mass_loss=True)
    # Pre-heat top metal cells near boiling so evaporation removes measurable mass immediately
    md.T[4:10, 4:10, 7:9] = 3200.0
    md.H = np.interp(md.T.ravel(), md._tt, md._HH).reshape(md.shape)
    m0 = md.lbm.total_mass()
    laser = Laser(200.0, 0.32, 25e-6)
    path = [ScanVector(60e-6, 70e-6, 80e-6, 70e-6, 1.0)]
    res = md.run(laser, path)
    assert md.evap_mass_lost > 0.0
    assert md.lbm.total_mass() < m0
    assert abs(res.mass_error) < 1e-8
    assert abs(res.energy_balance) < 0.02


# ------------------------------------------------------------------ 3. Condensable vapour in BubbleModel
def test_bubble_model_condensable_vapour():
    ev = Evaporation(T_boil=3287.0, L_v=9.255e6, M=0.048)
    sh = (16, 16, 16)
    flag = np.full(sh, LIQUID, np.int8)
    flag[0, :, :] = flag[-1, :, :] = flag[:, 0, :] = flag[:, -1, :] = flag[:, :, 0] = flag[:, :, -1] = WALL
    flag[1:-1, 1:-1, -3:-1] = GAS
    flag[1:-1, 1:-1, -4] = INTERFACE
    # Enclosed cavity in the middle: 2x2x2 GAS surrounded by INTERFACE
    flag[6:10, 6:10, 5:9] = INTERFACE
    flag[7:9, 7:9, 6:8] = GAS
    fill = np.where(flag == LIQUID, 1.0, np.where(flag == INTERFACE, 0.5, 0.0))

    # Case A: Hot molten keyhole bubble with 20% inert Ar + 80% condensable Ti vapour
    bm = BubbleModel(p_ambient=101325.0, gamma=1.0, min_cells=2, evaporation=ev, inert_fraction=0.2)
    T_hot = np.full(sh, 3300.0)
    dp_hot = bm.update(flag, fill, T=T_hot, T_solidus=1604.0)
    assert len(bm.bubbles) == 1
    b0 = bm.bubbles[0]
    assert np.isclose(b0["p_inert"], 0.2 * 101325.0, rtol=1e-6)
    assert b0["p_vap"] > 90_000.0
    assert b0["pressure"] > 101325.0

    # Cool the bubble wall toward solidification: vapour condenses -> total pressure drops below ambient (dp < 0)!
    T_cool = np.full(sh, 1700.0)
    dp_cool = bm.update(flag, fill, T=T_cool, T_solidus=1604.0)
    assert len(bm.bubbles) == 1
    b1 = bm.bubbles[0]
    assert b1["p_vap"] < 10.0
    assert np.isclose(b1["pressure"], 0.2 * 101325.0, rtol=1e-3)
    assert float(dp_cool.min()) < -70_000.0
    assert bm.formed == 1

    # Case B: Cold void below T_solidus stays at 100% ambient gas (no artificial collapse of cold powder voids)
    bm_cold = BubbleModel(p_ambient=101325.0, gamma=1.0, min_cells=2, evaporation=ev, inert_fraction=0.2)
    T_cold = np.full(sh, 300.0)
    dp_cold = bm_cold.update(flag, fill, T=T_cold, T_solidus=1604.0)
    assert len(bm_cold.bubbles) == 1
    bc = bm_cold.bubbles[0]
    assert np.isclose(bc["pressure"], 101325.0, rtol=1e-6)
    assert bc["p_vap"] == 0.0
    assert np.allclose(dp_cold, 0.0)


# ------------------------------------------------------------------ 4. Buoyancy & mu(T) parity
def test_arrhenius_viscosity_and_tau_field_kernel_parity():
    visc = ArrheniusViscosity()
    mu_liq = float(visc.mu(1660.0))
    mu_hot = float(visc.mu(3200.0))
    assert 2.0e-3 < mu_liq < 3.5e-3
    assert mu_hot < 0.6 * mu_liq

    # Verify numba and array backends agree to machine precision with spatially varying tau_field
    import tpmsfem as tf
    from tpmsfem.backend import backend_name
    prev_backend = backend_name()
    tf.set_backend("numpy")
    try:
        sh = (10, 10, 10)
        flag = np.full(sh, LIQUID, np.int8)
        flag[0, :, :] = flag[-1, :, :] = flag[:, 0, :] = flag[:, -1, :] = flag[:, :, 0] = flag[:, :, -1] = WALL
        flag[1:-1, 1:-1, -2] = GAS
        flag[1:-1, 1:-1, -3] = INTERFACE
        fill = np.where(flag == LIQUID, 1.0, np.where(flag == INTERFACE, 0.6, 0.0))

        rng = np.random.default_rng(42)
        tau_f = rng.uniform(0.55, 1.15, size=sh)
        force = rng.uniform(-1e-5, 1e-5, size=(3,) + sh)

        for smag in (0.0, 0.15):
            l_arr = FreeSurfaceLBM(flag.copy(), fill.copy(), tau=0.65, sigma=0.0, gravity=(0.0, 0.0, -1e-6))
            l_num = FreeSurfaceLBM(flag.copy(), fill.copy(), tau=0.65, sigma=0.0, gravity=(0.0, 0.0, -1e-6))
            l_arr.kernel, l_num.kernel = "array", "numba"
            l_arr.smagorinsky = l_num.smagorinsky = smag
            l_arr.tau_field, l_num.tau_field = tau_f.copy(), tau_f.copy()
            l_arr.force, l_num.force = force.copy(), force.copy()
            for _ in range(5):
                l_arr.step()
                l_num.step()
            assert np.allclose(l_num.u, l_arr.u, rtol=1e-12, atol=1e-12)
            assert np.allclose(l_num.rho, l_arr.rho, rtol=1e-12, atol=1e-12)
            assert np.allclose(l_num.mass, l_arr.mass, rtol=1e-12, atol=1e-12)
    finally:
        tf.set_backend(prev_backend)


def test_boussinesq_buoyancy_drives_upward_plume():
    mat = _ti64_material()
    n = (12, 12, 14)
    metal = np.zeros(n, bool)
    metal[1:-1, 1:-1, 1:11] = True
    md = FreeSurfaceMeltPool(mat, 10e-6, metal, dt=5e-8, viscosity=3e-3, sigma=0.0,
                             dsigma_dT=0.0, evaporation=None, energy_transport="lbm",
                             thermal_expansion=5e-4, viscosity_model=ArrheniusViscosity())
    # Molten pool with a hot centre column (T > T_ref = Tl) -> upward (+z) buoyancy force
    md.T[1:-1, 1:-1, 1:11] = md.Tl + 50.0
    md.T[5:7, 5:7, 3:8] = md.Tl + 800.0
    md.H = np.interp(md.T.ravel(), md._tt, md._HH).reshape(md.shape)
    md._surface_terms()
    assert md.lbm.force is not None
    # With g = (0, 0, -9.81), Fz = -g_z * beta * (T - Tl) > 0 in the hot core
    assert float(md.lbm.force[2, 5, 5, 5]) > 0.0
    assert float(md.lbm.force[2, 5, 5, 5]) > float(md.lbm.force[2, 2, 2, 5])
    md._couple()
    assert md.lbm.tau_field is not None
    assert float(md.lbm.tau_field[5, 5, 5]) < float(md.lbm.tau_field[2, 2, 5])


def test_cuda_tau_field_matches_array():
    cp = pytest.importorskip("cupy")
    import tpmsfem as tf
    from tpmsfem.backend import backend_name
    prev_backend = backend_name()
    sh = (10, 10, 10)
    flag = np.full(sh, LIQUID, np.int8)
    flag[0, :, :] = flag[-1, :, :] = flag[:, 0, :] = flag[:, -1, :] = flag[:, :, 0] = flag[:, :, -1] = WALL
    flag[1:-1, 1:-1, -2] = GAS
    flag[1:-1, 1:-1, -3] = INTERFACE
    fill = np.where(flag == LIQUID, 1.0, np.where(flag == INTERFACE, 0.6, 0.0))
    rng = np.random.default_rng(7)
    tau_f = rng.uniform(0.55, 1.15, size=sh)
    force = rng.uniform(-1e-5, 1e-5, size=(3,) + sh)

    try:
        tf.set_backend("numpy")
        l_ref = FreeSurfaceLBM(flag.copy(), fill.copy(), tau=0.65, sigma=0.0, gravity=(0.0, 0.0, -1e-6))
        l_ref.kernel = "array"
        l_ref.smagorinsky = 0.15
        l_ref.tau_field = tau_f.copy()
        l_ref.force = force.copy()
        for _ in range(4):
            l_ref.step()

        tf.set_backend("cupy")
        l_gpu = FreeSurfaceLBM(flag.copy(), fill.copy(), tau=0.65, sigma=0.0, gravity=(0.0, 0.0, -1e-6))
        l_gpu.kernel = "cuda"
        l_gpu.smagorinsky = 0.15
        l_gpu.tau_field = cp.asarray(tau_f)
        l_gpu.force = cp.asarray(force)
        for _ in range(4):
            l_gpu.step()
        assert np.allclose(cp.asnumpy(l_gpu.u), l_ref.u, rtol=1e-12, atol=1e-12)
        assert np.allclose(cp.asnumpy(l_gpu.rho), l_ref.rho, rtol=1e-12, atol=1e-12)
        assert np.allclose(cp.asnumpy(l_gpu.mass), l_ref.mass, rtol=1e-12, atol=1e-12)
    finally:
        tf.set_backend(prev_backend)


def test_phase1_integrated_window_and_checkpoint(tmp_path):
    mat = _ti64_material()
    ev = AlloyEvaporation((
        Vapour("Ti", 0.86, 3287.0, 425e3, 0.04787),
        Vapour("Al", 0.10, 2519.0, 294e3, 0.02698),
        Vapour("V", 0.04, 3407.0, 459e3, 0.05094),
    ))
    n = (16, 16, 16)
    metal = np.zeros(n, bool)
    metal[1:-1, 1:-1, 1:10] = True
    md = FreeSurfaceMeltPool(mat, 10e-6, metal, dt=5e-8, viscosity=3e-3, sigma=1.65,
                             dsigma_dT=-2.6e-4, evaporation=ev, recoil_factor=0.54,
                             emissivity=0.3, energy_transport="lbm",
                             thermal_expansion=1.1e-4, viscosity_model=ArrheniusViscosity(),
                             evap_mass_loss=True)
    md.z_surface = 100e-6
    md.rays = RayTracer(A0=0.32, k_over_n=0.5, spacing=0.5, ring_fraction=0.3, plume_k=500.0)
    md.bubbles = BubbleModel(gamma=1.0, evaporation=ev, inert_fraction=0.2)
    md.window = True
    laser = Laser(250.0, 0.32, 25e-6)
    path = [ScanVector(50e-6, 80e-6, 90e-6, 80e-6, 1.0)]
    res = md.run(laser, path)
    assert abs(res.mass_error) < 1e-8
    assert abs(res.energy_balance) < 0.02
    assert md.ray_stats["absorbed"] > 0.2

    ckpt = tmp_path / "state.npz"
    md.save_state(ckpt)
    md2 = FreeSurfaceMeltPool(mat, 10e-6, metal, dt=5e-8, viscosity=3e-3, sigma=1.65,
                              dsigma_dT=-2.6e-4, evaporation=ev, recoil_factor=0.54,
                              emissivity=0.3, energy_transport="lbm",
                              thermal_expansion=1.1e-4, viscosity_model=ArrheniusViscosity(),
                              evap_mass_loss=True)
    md2.bubbles = BubbleModel(gamma=1.0, evaporation=ev, inert_fraction=0.2)
    md2.load_state(ckpt)
    assert np.isclose(md2.evap_mass_lost, md.evap_mass_lost)
    assert np.isclose(md2.evap_energy_lost, md.evap_energy_lost)


def test_defocused_beam_keeps_its_waist():
    """The ray bundle follows the Gaussian radius w0 sqrt(1 + (z/z_R)^2) at every height, focus included."""
    w0, zR, dx = 30e-6, 200e-6, 5e-6
    for q in (0.5, 2.0):
        rt = RayTracer(n=3.5, k=4.0, rayleigh=zR, defocus=-q * zR, cutoff=2.5)
        zs = 300.0
        xs, ys, ux, uy, uz, ps = rt.ray_bundle(0.0, 0.0, 1.0, w0 / dx, zs + 2.0, z_ref=zs, dx=dx)
        assert abs((ps * (xs * uy - ys * ux)).sum()) < 1e-9          # no net rotation
        got = []
        for z in (zs, zs - q * zR / dx):
            s = (zs + 2.0 - z) / -uz
            got.append(2.0 * np.sqrt((ps * ((xs + s * ux) ** 2 + (ys + s * uy) ** 2)).sum() / ps.sum()) * dx)
        # 2 sqrt(<r^2>/1) = sqrt(2) w for a full Gaussian, less by the cut-off: compare the ratio
        assert np.isclose(got[0] / got[1], np.sqrt(1.0 + q * q), rtol=1e-3)


def test_solidification_record_survives_a_checkpoint(tmp_path):
    set_backend("numpy")
    mat = _ti64_material()
    metal = np.zeros((20, 14, 14), bool)
    metal[1:-1, 1:-1, 1:8] = True
    laser = Laser(power=150.0, absorptivity=0.45, radius=30e-6, depth=10e-6)
    path = [ScanVector(60e-6, 70e-6, 90e-6, 70e-6, speed=2.0)]

    def model():
        return FreeSurfaceMeltPool(mat, 10e-6, metal, dt=1e-7, record_solidification=True)

    class Stop(Exception):
        pass

    def save(m, t, x, y):
        m.save_state(tmp_path / "ck.npz")
        raise Stop

    full = model().run(laser, path, t_extra=2.5e-5)
    n = int(np.isfinite(full.solidification.t_solid).sum())
    assert n > 5
    try:
        model().run(laser, path, t_extra=2.5e-5, callback=save, callback_every=int(0.8 * full.steps))
    except Stop:
        pass
    m = model()
    m.load_state(tmp_path / "ck.npz")
    again = m.run(laser, path, t_extra=2.5e-5)
    assert np.array_equal(again.solidification.t_solid, full.solidification.t_solid, equal_nan=True)
