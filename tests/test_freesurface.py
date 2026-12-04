"""Free-surface lattice Boltzmann melt pool (tpmsfem.process.freesurface)."""
import numpy as np
import pytest

import tpmsfem as tf
from tpmsfem.backend import asnumpy, on_gpu, to_device
from tpmsfem.fem.materials import ThermalProperties
from tpmsfem.process import Laser, MeltPoolModel, ScanVector
from tpmsfem.process.freesurface import GAS, INTERFACE, LIQUID, WALL, FreeSurfaceLBM, FreeSurfaceMeltPool


def _walls(flag):
    flag[0, :, :] = flag[-1, :, :] = flag[:, 0, :] = flag[:, -1, :] = flag[:, :, 0] = flag[:, :, -1] = WALL
    return flag


def _droplet(n=24, r=6.0):
    g = np.arange(n) + 0.5
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    fill = np.clip(r + 0.5 - np.sqrt((X - n / 2) ** 2 + (Y - n / 2) ** 2 + (Z - n / 2) ** 2), 0.0, 1.0)
    flag = np.where(fill >= 1.0, LIQUID, np.where(fill > 0.0, INTERFACE, GAS)).astype(np.int8)
    return _walls(flag), fill


def test_laplace_pressure_and_mass():
    flag, fill = _droplet()
    sigma = 0.01
    s = FreeSurfaceLBM(flag, fill, tau=0.8, sigma=sigma)
    m0 = s.total_mass()
    for _ in range(300):
        s.step()
    R = (3.0 * s.total_mass() / (4.0 * np.pi)) ** (1.0 / 3.0)
    core = float(asnumpy(s.rho)[10:14, 10:14, 10:14].mean())
    assert core - 1.0 == pytest.approx(2.0 * sigma / R * 3.0, rel=0.08)       # Laplace: dp = 2 sigma / R
    assert abs(s.total_mass() - m0) / m0 < 1e-12
    assert float(np.sqrt((asnumpy(s.u) ** 2).sum(axis=0)).max()) < 1e-3   # spurious currents


def test_falling_column_conserves_mass_and_moves_the_interface():
    n = (12, 12, 24)
    flag = _walls(np.full(n, GAS, np.int8))
    flag[1:-1, 1:6, 1:16] = LIQUID                     # a liquid column against one wall collapses
    flag[1:-1, 6, 1:16] = INTERFACE
    flag[1:-1, 1:6, 16] = INTERFACE
    fill = np.where(flag != GAS, 1.0, 0.0)
    fill[flag == WALL] = 0.0
    s = FreeSurfaceLBM(flag, fill, tau=0.6, gravity=(0.0, 0.0, -2e-4))
    m0 = s.total_mass()
    for _ in range(400):
        s.step()
    assert abs(s.total_mass() - m0) / m0 < 1e-12
    f = asnumpy(s.fill)
    assert f[:, 8:11, 1:4].sum() > 1.0                 # liquid has spread along the floor


def _const_material():
    th = ThermalProperties.from_si([0.0, 20000.0], [25.0, 25.0], [650.0, 650.0], 8440.0, 2.72e5, 1290.0, 1350.0)
    return tf.Material("const", 200_000.0, 0.3, thermal=th)


def test_heat_matches_conduction_model():
    """Flow frozen: the free-surface model's heat solver against MeltPoolModel on a short track."""
    h, nx, ny, nz = 10e-6, 30, 16, 10
    metal = np.zeros((nx + 2, ny + 2, nz + 4), bool)
    metal[1:-1, 1:-1, 1:nz + 1] = True
    md = FreeSurfaceMeltPool(_const_material(), h, metal, dt=1e-6, T0=25.0, T_max=20000.0)
    y = h + 0.5 * ny * h
    laser = Laser(150.0, 0.35, 40e-6, depth=15e-6)
    res = md.run(laser, [ScanVector(h + 50e-6, y, h + 250e-6, y, 0.8)], frozen_flow=True)
    assert abs(res.energy_balance) < 1e-10
    mp = MeltPoolModel(_const_material(), h * 1e3, length=nx * h * 1e3, width=ny * h * 1e3, depth=nz * h * 1e3,
                       symmetric_y=False, T0=25.0, emissivity=0.0, h_conv=0.0, T_max=20000.0)
    r2 = mp.run(Laser(150.0, 0.35, 0.04, depth=0.015), [ScanVector(0.05, 0.0, 0.25, 0.0, 800.0)])
    T_lbm, T_fd = res.T[1:-1, 1:-1, 1:nz + 1], asnumpy(r2.T)
    hot = T_fd > 200.0
    # different time steps (1e-6 vs the conduction model's own): agree to a few percent
    assert np.sqrt(np.mean((T_lbm - T_fd)[hot] ** 2)) / np.mean(T_fd[hot] - 25.0) < 0.03


def test_surface_shear_gives_couette_profile():
    """A tangential stress on the interface cells of a periodic liquid layer on a no-slip
    floor: steady linear profile u = tau z / mu (free-surface stress boundary)."""
    n = (4, 4, 14)
    flag = np.full(n, GAS, np.int8)
    flag[:, :, 0] = flag[:, :, -1] = WALL
    flag[:, :, 1:9] = LIQUID
    flag[:, :, 9] = INTERFACE
    fill = np.where((flag == LIQUID) | (flag == INTERFACE), 1.0, 0.0)
    s = FreeSurfaceLBM(flag, fill, tau=0.8)
    F = np.zeros((3,) + n)
    F[0][:, :, 9] = 1e-6
    s.force = to_device(F)
    nu = 0.1
    for _ in range(int(6 * 9 * 9 / nu)):
        s.step()
    u = asnumpy(s.u[0])[0, 0, 1:10]
    z = np.arange(9) + 0.5
    np.testing.assert_allclose(u[:-1], 1e-6 * z[:-1] / nu, rtol=0.01)


def test_marangoni_force_and_quiescent_plate():
    """dsigma/dT * grad T on a flat surface: one cell of force per column, along -grad T for
    dsigma/dT < 0; and a plate at rest stays at rest (walls do not act as surfaces)."""
    h = 5e-6
    metal = np.zeros((20, 6, 12), bool)
    metal[1:-1, 1:-1, 1:7] = True
    md = FreeSurfaceMeltPool(_const_material(), h, metal, dt=1e-7, T0=25.0, T_max=4000.0, dsigma_dT=-1e-4)
    x = (np.arange(20) + 0.5) * h
    md.T = md.xp.asarray(np.broadcast_to((1400.0 + 1e6 * x)[:, None, None], md.shape).copy())
    md._surface_terms()
    Fx = asnumpy(md.lbm.force[0]) / (md.dt ** 2 / (md.rho0 * h))          # N/m^3
    col = Fx[10, 3, :]
    assert col[6] == pytest.approx(-1e-4 * 1e6 / h, rel=1e-6)             # surface cell: tau / dx
    assert np.all(col[:6] == 0.0)
    md2 = FreeSurfaceMeltPool(_const_material(), h, metal, dt=1e-7, T0=1400.0, T_max=4000.0, sigma=1.8,
                              gravity=(0.0, 0.0, 0.0))
    m0 = md2.lbm.total_mass()
    for _ in range(50):
        md2._surface_terms()
        md2._couple()
        md2.lbm.step()
    assert float(np.abs(asnumpy(md2.lbm.u)).max()) < 1e-12
    assert abs(md2.lbm.total_mass() - m0) / m0 < 1e-12


def test_sahoo_surface_tension():
    from tpmsfem.process.freesurface import SahooSurfaceTension

    clean = SahooSurfaceTension(a_s=0.0)
    assert clean.dsigma_dT(np.array([1500.0, 2500.0])) == pytest.approx([-4.3e-4, -4.3e-4])
    m = SahooSurfaceTension(a_s=0.01)
    T = np.linspace(1400.0, 3000.0, 9)
    num = (m.sigma(T + 0.01) - m.sigma(T - 0.01)) / 0.02
    np.testing.assert_allclose(m.dsigma_dT(T), num, rtol=1e-5, atol=1e-9)
    Tc = m.zero_crossing()
    assert 1500.0 < Tc < 2000.0
    assert m.dsigma_dT(np.array(Tc - 100.0)) > 0.0 > m.dsigma_dT(np.array(Tc + 100.0))


def test_sigma_field_sets_the_laplace_pressure():
    """A per-cell surface tension replaces the scalar in the Laplace term: equal to the scalar
    it gives the same run to the bit; at half the scalar, half the pressure jump."""
    flag, fill = _droplet()
    sigma = 0.01
    runs = {}
    for name, field in (("scalar", None), ("same", sigma), ("half", 0.5 * sigma)):
        s = FreeSurfaceLBM(flag, fill, tau=0.8, sigma=sigma)
        if field is not None:
            s.sigma_field = s.xp.full(s.shape, field, dtype=s.dtype)
        for _ in range(300):
            s.step()
        runs[name] = s
    a, b, c = runs["scalar"], runs["same"], runs["half"]
    np.testing.assert_array_equal(asnumpy(b.f), asnumpy(a.f))
    R = (3.0 * c.total_mass() / (4.0 * np.pi)) ** (1.0 / 3.0)
    core = float(asnumpy(c.rho)[10:14, 10:14, 10:14].mean())
    assert core - 1.0 == pytest.approx(2.0 * 0.5 * sigma / R * 3.0, rel=0.08)  # the scalar would be 2x


def test_capillary_surface_tension_follows_the_surface_temperature():
    """sigma_T: on interface cells the Laplace term takes sigma + dsigma/dT (T - T_liquidus) at
    the temperature the recoil reads (no lower than the solidus; floored at sigma_min sigma),
    or a model's sigma(T); off, or at the liquidus, it is the constant sigma."""
    from tpmsfem.process.freesurface import SahooSurfaceTension

    h = 5e-6
    metal = np.zeros((20, 6, 12), bool)
    metal[1:-1, 1:-1, 1:7] = True
    md = FreeSurfaceMeltPool(_const_material(), h, metal, dt=1e-7, T0=25.0, T_max=4000.0, sigma=1.8,
                             dsigma_dT=-1e-4)
    xp = md.xp
    itf = asnumpy(md.lbm.flag) == INTERFACE

    def field():                                                          # N/m
        md._surface_terms()
        return asnumpy(md.lbm.sigma_field) / md.lbm.sigma * 1.8

    md._surface_terms()
    assert md.lbm.sigma_field is None                                     # off by default
    md.sigma_T = True
    md.T = xp.full(md.shape, md.Tl, dtype=md.dtype)
    md._surface_terms()
    assert (asnumpy(md.lbm.sigma_field) == md.lbm.sigma).all()             # exact at the liquidus
    x = (np.arange(20) + 0.5) * h
    T = np.broadcast_to((2e8 * x - 500.0)[:, None, None], md.shape).copy()  # 1000 C (solid) to 18000 C
    md.T = xp.asarray(T)
    f = field()
    expect = np.maximum(1.8 - 1e-4 * (np.maximum(T, md.Ts) - md.Tl), 0.1 * 1.8)
    np.testing.assert_allclose(f[itf], expect[itf], rtol=1e-12)
    assert (f[~itf] == 1.8).all()
    assert f[itf].min() == pytest.approx(0.18) and f[itf].max() == pytest.approx(1.8 + 1e-4 * (md.Tl - md.Ts))
    # the extrapolated surface temperature, as for the recoil: hotter than the cell under a
    # temperature rising towards the surface
    md.surface_T = "extrapolated"
    z = (np.arange(12) + 0.5) * h
    T = np.broadcast_to((1500.0 + 2e7 * z)[None, None, :], md.shape).copy()
    md.T = xp.asarray(T)
    f = field()
    n_arr, _ = md.lbm.normal_curvature(1)
    Tsurf = asnumpy(md._surface_temperature([n_arr[a] for a in range(3)]))
    assert (Tsurf[itf] > T[itf] + 40.0).all()
    np.testing.assert_allclose(f[itf], (1.8 - 1e-4 * (Tsurf - md.Tl))[itf], rtol=1e-12)
    # a surface-tension model
    model = SahooSurfaceTension(a_s=0.005, sigma_m=1.8, T_m=1350.0)
    md.dsigma_dT, md.surface_T = model, "cell"
    T = np.broadcast_to((1400.0 + 1e7 * x)[:, None, None], md.shape).copy()
    md.T = xp.asarray(T)
    np.testing.assert_allclose(field()[itf], model.sigma(T)[itf], rtol=1e-12)
    md.sigma_T = False
    md._surface_terms()
    assert md.lbm.sigma_field is None


def test_hotter_droplet_has_lower_laplace_pressure():
    """With sigma_T a droplet 3000 K above the liquidus, at dsigma/dT = -3e-4 N/(m K), carries
    the Laplace pressure of half the surface tension; at the liquidus it matches the
    constant-sigma run exactly."""
    _, fill = _droplet()
    for name, T0, on in (("const", 1350.0, False), ("liquidus", 1350.0, True), ("hot", 4350.0, True)):
        md = FreeSurfaceMeltPool(_const_material(), 5e-6, fill, dt=1e-7, T0=T0, T_max=5000.0, viscosity=0.2,
                                 sigma=1.8, dsigma_dT=-3e-4, gravity=(0.0, 0.0, 0.0))
        md.sigma_T = on
        for _ in range(300):
            md._surface_terms()
            md._couple()
            md.lbm.step()
        R = (3.0 * md.lbm.total_mass() / (4.0 * np.pi)) ** (1.0 / 3.0)
        core = float(asnumpy(md.lbm.rho)[10:14, 10:14, 10:14].mean())
        sig = md.sigma_lat * (0.5 if name == "hot" else 1.0)
        assert core - 1.0 == pytest.approx(2.0 * sig / R * 3.0, rel=0.08), name
        if name == "const":
            f0 = asnumpy(md.lbm.f)
        elif name == "liquidus":
            np.testing.assert_array_equal(asnumpy(md.lbm.f), f0)


@pytest.mark.parametrize("h_order", [1, 2])
def test_energy_conserved_with_flow_and_mass_carried_heat(h_order):
    """Marangoni flow with the enthalpy carried by the lattice mass flux (upwind and second
    order): the energy error is exactly the residual booked by the bounded transport, and that
    residual is small."""
    h = 10e-6
    metal = np.zeros((24, 14, 12), bool)
    metal[1:-1, 1:-1, 1:7] = True
    md = FreeSurfaceMeltPool(_const_material(), h, metal, dt=2e-7, T0=25.0, T_max=8000.0, dsigma_dT=-1.1e-4,
                             energy_transport="lbm")
    md.lbm.h_order = h_order
    y = h + 6 * h
    res = md.run(Laser(100.0, 0.35, 60e-6, depth=5e-6), [ScanVector(h + 40e-6, y, h + 180e-6, y, 0.8)])
    assert abs(res.mass_error) < 1e-12
    assert abs(res.energy_balance + res.energy_residual) < 1e-10
    assert abs(res.energy_residual) < 1e-2


def _pulse_in_uniform_flow(h_order, kernel=None, u0=0.05, n=64, steps=200):
    """A Gaussian pulse of h (sigma 3 cells) carried by a uniform flow along x, periodic, all
    liquid: (shift, variance growth, peak, min, change of sum(rho h))."""
    flag = np.full((n, 4, 4), LIQUID, np.int8)
    s = FreeSurfaceLBM(flag, np.ones(flag.shape), tau=0.8, sigma=0.0, gravity=(0.0, 0.0, 0.0))
    if kernel is not None:
        s.kernel = kernel
    s.h_order = h_order
    u = np.zeros((3,) + flag.shape)
    u[0] = u0
    s.u = to_device(u)
    s.f = s._feq(s.rho, s.u)
    x = np.arange(n) + 0.5
    s.h = to_device(np.broadcast_to((1.0 + np.exp(-(x - 20.0) ** 2 / 18.0))[:, None, None], flag.shape).copy())

    def moments():
        w = asnumpy(s.h)[:, 0, 0] - 1.0
        c = (w * x).sum() / w.sum()
        return c, (w * (x - c) ** 2).sum() / w.sum()
    c0, v0 = moments()
    E0 = float((s.rho * s.h).sum())
    for _ in range(steps):
        s.step()
    c1, v1 = moments()
    h = asnumpy(s.h)
    return c1 - c0, v1 - v0, float(h.max()), float(h.min()), float((s.rho * s.h).sum()) - E0, s.h_residual


def test_second_order_carry_cuts_the_numerical_diffusion():
    """h_order 2 moves a pulse with the flow at a hundredth of the upwind scheme's numerical
    diffusion (u dx / 2 (1 - u dt / dx)), conserves sum(mass h) exactly and makes no new
    extrema."""
    u0, steps = 0.05, 200
    upwind = 2.0 * 0.5 * u0 * (1.0 - u0) * steps          # variance growth of the upwind scheme
    sh1, dv1, *_ = _pulse_in_uniform_flow(1, u0=u0, steps=steps)
    sh2, dv2, top, bottom, dE, res = _pulse_in_uniform_flow(2, u0=u0, steps=steps)
    assert sh1 == pytest.approx(u0 * steps, abs=0.02) and sh2 == pytest.approx(u0 * steps, abs=0.05)
    assert dv1 == pytest.approx(upwind, rel=0.02)
    assert dv2 < 0.02 * upwind
    assert top <= 2.0 and bottom >= 1.0 - 1e-12 and top > 1.9
    assert abs(dE) < 1e-10 * 64 * 16 and abs(res) < 1e-10


@pytest.mark.parametrize("h_order", [1, 2])
@pytest.mark.parametrize("cs", [0.0, 0.15])
def test_numba_kernel_matches_array_version(cs, h_order):
    """The fused numba step gives the array version's result (to round-off), with and without
    the Smagorinsky sub-grid viscosity, for the upwind and the second-order carried value."""
    from tpmsfem.process import freesurface_kernels as K

    if not K.available():
        pytest.skip("numba not installed")
    if on_gpu():
        pytest.skip("the numba kernel runs on the NumPy backend only")
    flag, fill = _droplet(n=20, r=5.0)
    out = {}
    for kern in ("array", "numba"):
        s = FreeSurfaceLBM(flag, fill, tau=0.7 if cs == 0 else 0.502, sigma=0.01, gravity=(0.0, 0.0, -1e-4))
        s.smagorinsky = cs
        s.kernel = kern
        s.h_order = h_order
        s.h = np.where(fill > 0, 1.0 + np.arange(fill.size).reshape(fill.shape) % 7, 0.0)
        for _ in range(60):
            s.step()
        out[kern] = s
    a, b = out["array"], out["numba"]
    assert (asnumpy(a.flag) == asnumpy(b.flag)).all()
    np.testing.assert_allclose(b.mass, a.mass, atol=1e-10)
    np.testing.assert_allclose(b.u, a.u, atol=1e-12)
    np.testing.assert_allclose(b.h, a.h, atol=1e-9)


@pytest.mark.parametrize("h_order", [1, 2])
@pytest.mark.parametrize("cs", [0.0, 0.15])
def test_cuda_kernel_matches_array_version(cs, h_order):
    """The fused CUDA step (CuPy) gives the array version's result to round-off, with and
    without the sub-grid viscosity, the carried enthalpy (upwind and second order), Darcy
    damping, a solid mask and a body force."""
    if not on_gpu():
        pytest.skip("the CUDA kernel runs on the CuPy backend only")
    flag, fill = _droplet(n=20, r=5.0)
    out = {}
    for kern in ("array", "cuda"):
        s = FreeSurfaceLBM(flag, fill, tau=0.7 if cs == 0 else 0.502, sigma=0.01, gravity=(0.0, 0.0, -1e-4))
        s.smagorinsky = cs
        s.kernel = kern
        s.h_order = h_order
        s.h = to_device(np.where(fill > 0, 1.0 + np.arange(fill.size).reshape(fill.shape) % 7, 0.0))
        x = np.arange(20)[:, None, None] + 0.0 * np.arange(20)[None, :, None] + 0.0 * np.arange(20)[None, None, :]
        s.damping = to_device(np.where(x < 4, 0.3, 0.0))
        s.solid = to_device(x < 3)
        s.force = to_device(np.stack([1e-5 * np.sin(x / 3.0), 0.0 * x, 0.0 * x]))
        for _ in range(60):
            s.step()
        out[kern] = s
    a, b = out["array"], out["cuda"]
    assert (asnumpy(a.flag) == asnumpy(b.flag)).all()
    np.testing.assert_allclose(asnumpy(b.mass), asnumpy(a.mass), atol=1e-10)
    np.testing.assert_allclose(asnumpy(b.u), asnumpy(a.u), atol=1e-12)
    np.testing.assert_allclose(asnumpy(b.h), asnumpy(a.h), atol=1e-9)
    assert a.limited == b.limited


def test_cuda_normal_curvature_matches_array_version():
    """The fused normal / curvature kernels give the array version's fields, walls included."""
    if not on_gpu():
        pytest.skip("the CUDA kernels run on the CuPy backend only")
    flag, fill = _droplet(n=20, r=5.0)
    flag = flag.copy()
    flag[:, :, 0] = WALL
    out = {}
    for kern in ("array", "cuda"):
        s = FreeSurfaceLBM(flag, fill, tau=0.7, sigma=0.01)
        s.kernel = kern
        out[kern] = [asnumpy(a) for a in s.normal_curvature(2)] + [asnumpy(s.smoothed_fill(1))]
    for a, b in zip(out["array"], out["cuda"]):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-12)


@pytest.mark.parametrize("transport", ["lbm", "lbm2", "fv"])
def test_cuda_melt_pool_matches_array_version(transport):
    """A short laser track with Marangoni flow, recoil, evaporation and radiation: the fused
    CUDA path (stream-collide, normals, heat step) follows the array version to round-off.
    With the flow frozen the heat step is bit-identical."""
    if not on_gpu():
        pytest.skip("the CUDA kernels run on the CuPy backend only")
    from tpmsfem.process.meltpool import Evaporation
    h = 10e-6
    metal = np.zeros((24, 14, 12), bool)
    metal[1:-1, 1:-1, 1:7] = True
    res = {}
    for kern in ("array", "cuda"):
        md = FreeSurfaceMeltPool(_const_material(), h, metal, dt=2e-7, T0=25.0, T_max=8000.0, dsigma_dT=-1.1e-4,
                                 energy_transport=transport[:3], evaporation=Evaporation(T_boil=3000.0),
                                 emissivity=0.3)
        md.lbm.kernel = kern
        md.lbm.h_order = 2 if transport == "lbm2" else 1
        md.lbm.smagorinsky = 0.1
        y = h + 6 * h
        r = md.run(Laser(150.0, 0.35, 60e-6, depth=5e-6), [ScanVector(h + 40e-6, y, h + 100e-6, y, 0.8)])
        res[kern] = (r, md)
    (ra, a), (rb, b) = res["array"], res["cuda"]
    assert (asnumpy(a.lbm.flag) == asnumpy(b.lbm.flag)).all()
    # round-off grows in the flow: the numba kernel differs from the array version by the same
    # ~1e-10 (relative) after these 375 steps
    np.testing.assert_allclose(asnumpy(b.T), asnumpy(a.T), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(asnumpy(b.lbm.mass), asnumpy(a.lbm.mass), atol=1e-10)
    assert rb.absorbed == pytest.approx(ra.absorbed, rel=1e-10)
    assert rb.energy_balance == pytest.approx(ra.energy_balance, abs=1e-9)
    assert abs(rb.mass_error) < 1e-12


def test_smagorinsky_damps_an_underresolved_shear_layer():
    """A shear wave four cells long at tau = 0.5005: the sub-grid viscosity damps this
    unresolved scale strongly; a smooth, resolved wave hardly feels it; a resting fluid stays
    at rest."""
    def wave(cs, length, steps):
        n = 16
        s = FreeSurfaceLBM(np.full((n, 4, 4), LIQUID, np.int8), None, tau=0.5005)
        s.smagorinsky = cs
        x = np.arange(n) + 0.5
        u = np.zeros((3, n, 4, 4))
        u[1] = 0.05 * np.sin(2 * np.pi * x / length)[:, None, None]
        s.u = to_device(u)
        s.f = s._feq(s.rho, s.u)
        for _ in range(steps):
            s.step()
        return float(np.abs(asnumpy(s.u)[1]).max())

    assert wave(0.17, 4, 300) < 0.5 * wave(0.0, 4, 300)                 # unresolved: damped
    assert wave(0.17, 16, 100) > 0.97 * wave(0.0, 16, 100)              # resolved: nearly untouched
    rest = FreeSurfaceLBM(np.full((8, 4, 4), LIQUID, np.int8), None, tau=0.5005)
    rest.smagorinsky = 0.17
    for _ in range(20):
        rest.step()
    assert float(np.abs(asnumpy(rest.u)).max()) < 1e-14


def _pool(dtype, shift, n=(16, 10, 18)):
    """A sloshing pool with gravity, Darcy damping and the sub-grid model."""
    flag = np.full(n, GAS, np.int8)
    flag[0] = flag[-1] = WALL
    flag[:, 0] = flag[:, -1] = WALL
    flag[:, :, 0] = flag[:, :, -1] = WALL
    x = np.arange(n[0])[:, None, None]
    z = np.arange(n[2])[None, None, :]
    fill = np.clip(8 + 3 * np.cos(np.pi * x / (n[0] - 1)) + 0.5 - z, 0, 1) * np.ones(n)
    inner = flag != WALL
    flag = np.where(inner & (fill >= 1), LIQUID, np.where(inner & (fill > 0), INTERFACE, flag)).astype(np.int8)
    s = FreeSurfaceLBM(flag, fill, tau=0.55, gravity=(0, 0, -3e-4), rho_gas=1.0002, dtype=dtype, shift=shift)
    s.smagorinsky = 0.15
    s.damping = 0.05
    return s


def test_shifted_populations_float32_conserve_mass():
    """float32 with the populations stored whole loses ~1e-8 of the mass per step to rounding
    (f ~ w_i, the physics in the 7th digit); stored as f - w_i (the float32 default) the drift
    is orders of magnitude smaller. Defaults: shifted in float32, not in float64."""
    assert _pool(np.float32, None).shifted and not _pool(np.float64, None).shifted
    drift = {}
    for shift in (False, True):
        s = _pool(np.float32, shift)
        m0 = s.total_mass()
        for _ in range(300):
            s.step()
        drift[shift] = abs(s.total_mass() - m0) / m0
    assert drift[True] < 1e-7                  # measured 2.2e-8 (unshifted: 8.1e-6)
    assert drift[False] > 100 * drift[True]


def test_shifted_populations_same_flow_in_float64():
    """The shifted algebra is the same method: in float64 both storages give the same flow, and
    switching the storage converts the populations (compared in the metal: gas and wall cells
    hold scratch values the solver does not read)."""
    a, b = _pool(np.float64, False), _pool(np.float64, True)
    for _ in range(150):
        a.step()
        b.step()
    assert np.abs(asnumpy(a.u) - asnumpy(b.u)).max() < 1e-12
    assert np.array_equal(asnumpy(a.flag), asnumpy(b.flag))
    assert abs(a.total_mass() - b.total_mass()) < 1e-10
    fl = np.isin(asnumpy(a.flag), (LIQUID, INTERFACE))
    assert np.abs(asnumpy(b.populations()) - asnumpy(a.f))[:, fl].max() < 1e-12
    b.set_shift(False)
    assert np.abs(asnumpy(b.f) - asnumpy(a.f))[:, fl].max() < 1e-12


def _two_particles():
    """A plate (z 1-3) with two block 'particles' side by side on it: A (x 3-8, label 0) and
    B (x 9-14, label 1), touching along a whole face, as voxelised particles do."""
    metal = np.zeros((20, 10, 12), bool)
    metal[1:-1, 1:-1, 1:4] = True
    lab = np.full(metal.shape, -1, np.int32)
    for p, (x0, x1) in enumerate(((3, 9), (9, 15))):
        metal[x0:x1, 3:7, 4:9] = True
        lab[x0:x1, 3:7, 4:9] = p
    return metal, lab


def test_powder_contacts_slow_conduction_between_particles(tmp_path):
    """set_powder: heat put into particle A reaches particle B and the plate only through the
    contact factor; energy stays exact; cells that reach the solidus stop being powder; the
    labels survive a checkpoint."""
    h = 10e-6
    metal, lab = _two_particles()
    laser = Laser(4.0, 1.0, 20e-6, depth=5e-6)
    path = [ScanVector(h * 5.5, h * 5.0, h * 6.5, h * 5.0, 0.2)]              # 50 us on top of A
    rise = {}
    for c in (1.0, 0.01):
        md = FreeSurfaceMeltPool(_const_material(), h, metal, dt=1e-6, T0=25.0, T_max=20000.0)
        if c < 1.0:
            md.set_powder(lab, contact=c)
        res = md.run(laser, path, frozen_flow=True)
        assert abs(res.energy_balance) < 1e-10
        T = asnumpy(md.T)
        rise[c] = (T[3:9, 3:7, 4:9].mean() - 25.0, T[9:15, 3:7, 4:9].mean() - 25.0, T[1:-1, 1:-1, 1:4].mean() - 25.0)
    (a1, b1, p1), (a2, b2, p2) = rise[1.0], rise[0.01]
    assert a2 > a1 and p2 < p1                   # the heat stays in A (the plate also takes the beam's edge directly)
    assert b2 < 0.1 * b1                         # and hardly reaches B (12 K -> 0.6 K)
    # melting: a hot laser melts the top of A; those cells leave the powder, B's stay
    md = FreeSurfaceMeltPool(_const_material(), h, metal, dt=1e-6, T0=25.0, T_max=20000.0)
    md.set_powder(lab, contact=0.01)
    md.run(Laser(40.0, 1.0, 20e-6, depth=5e-6), path, frozen_flow=True)
    L, T = asnumpy(md.powder_label), asnumpy(md.T)
    hot = (T >= md.Ts) & (lab >= 0)
    assert hot.any() and (L[hot] == -1).all()
    assert (L[9:15, 3:7, 4:9][T[9:15, 3:7, 4:9] < md.Ts] == 1).all()
    md.save_state(tmp_path / "ck.npz")
    md2 = FreeSurfaceMeltPool(_const_material(), h, metal, dt=1e-6, T0=25.0, T_max=20000.0)
    md2.set_powder(lab, contact=0.01)
    md2.load_state(tmp_path / "ck.npz")
    assert (asnumpy(md2.powder_label) == L).all()


def test_powder_contact_factor_hits_the_target():
    """A voxelised powder layer conducts about a third of the solid; contact_factor brings it
    to the target with the heat step's own face rule."""
    from tpmsfem.process.powder import contact_factor, effective_conductivity, rain_powder, voxelise
    dx = 2.5e-6
    bed = rain_powder((0.0, 150e-6, 0.0, 150e-6), 0.0, 40e-6, seed=3)
    fill, lab = voxelise(bed, dx, (60, 60, 20), labels=True)
    assert (lab[fill == 0] == -1).all() and (lab[fill > 0.5] >= 0).all()
    c, k, k1 = contact_factor(fill, lab, target=0.02, size=40)
    assert k1 > 0.2
    assert k == pytest.approx(0.02, rel=0.05)
    assert 1e-4 < c < 0.1
    # a solid block conducts 1 whatever the factor (no particles)
    assert effective_conductivity(np.ones((8, 6, 6)), np.full((8, 6, 6), -1), 0.01) == pytest.approx(1.0, rel=1e-9)


def test_cuda_heat_step_with_powder_contacts_matches_array_version():
    """The CUDA heat step applies the same contact factor as the array version."""
    if not on_gpu():
        pytest.skip("the CUDA kernels run on the CuPy backend only")
    h = 10e-6
    metal, lab = _two_particles()
    out = {}
    for kern in ("array", "cuda"):
        md = FreeSurfaceMeltPool(_const_material(), h, metal, dt=1e-6, T0=25.0, T_max=20000.0)
        md.lbm.kernel = kern
        md.set_powder(lab, contact=0.01)
        r = md.run(Laser(40.0, 1.0, 20e-6, depth=5e-6), [ScanVector(h * 5.5, h * 5.0, h * 6.5, h * 5.0, 0.2)],
                   frozen_flow=True)
        out[kern] = (asnumpy(md.T), asnumpy(md.powder_label), r.absorbed)
    np.testing.assert_allclose(out["cuda"][0], out["array"][0], rtol=1e-12, atol=1e-9)
    assert (out["cuda"][1] == out["array"][1]).all()
    assert out["cuda"][2] == pytest.approx(out["array"][2], rel=1e-12)
