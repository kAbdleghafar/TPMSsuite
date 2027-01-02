"""Keyhole physics: Fresnel absorption, ray tracing, bubbles (tpmsfem.process.keyhole)."""
import numpy as np
import pytest

from tpmsfem.backend import asnumpy

from tpmsfem.process.freesurface import GAS, INTERFACE, LIQUID, WALL
from tpmsfem.process.keyhole import BubbleModel, RayTracer, fresnel_absorptivity, index_from_absorptivity, smooth_fill

pytest.importorskip("numba")


def test_fresnel():
    n, k = index_from_absorptivity(0.26, 1.3)
    assert k == pytest.approx(1.3 * n)
    assert fresnel_absorptivity(1.0, n, k) == pytest.approx(0.26, abs=1e-12)
    n, k = index_from_absorptivity(0.26)                         # k = n (Bramson's limit)
    assert fresnel_absorptivity(1.0, n, k) == pytest.approx(0.26, abs=1e-12)
    assert fresnel_absorptivity(1.0, n, k) == pytest.approx(4 * n / ((n + 1) ** 2 + k ** 2))
    c = np.cos(np.radians(np.linspace(0, 90, 901)))
    A = fresnel_absorptivity(c, n, k)
    assert A[-1] == pytest.approx(0.0, abs=1e-9)                 # grazing incidence reflects all
    i = int(np.argmax(A))
    assert 70 < np.degrees(np.arccos(c[i])) < 89                # the metal's pseudo-Brewster maximum
    assert A.max() == pytest.approx(0.432, abs=2e-3)                # 0.43 at 83 deg for k = n


def _plate(shape, height):
    """Fill levels of a flat plate whose top is at z = height [cells] (walls around)."""
    nz = shape[2]
    z = np.arange(nz)
    col = np.clip(height - z, 0.0, 1.0)
    fill = np.broadcast_to(col, shape).copy()
    fill[[0, -1], :, :] = 0.0
    fill[:, [0, -1], :] = 0.0
    fill[:, :, [0, -1]] = 0.0
    return fill


def test_flat_plate_absorbs_A0():
    shape = (60, 60, 30)
    fill = _plate(shape, 12.4)
    rt = RayTracer(A0=0.3, spacing=0.5)
    dep, st = rt.trace(fill, fill > 0, 30.0, 30.0, 100.0, 8.0)
    assert st["absorbed"] == pytest.approx(0.3, abs=2e-3)
    assert st["escaped_top"] == pytest.approx(0.7, abs=2e-3)
    assert st["mean_bounces"] == pytest.approx(1.0)
    assert dep.sum() == pytest.approx(30.0, rel=1e-2)
    # all of it at the surface (half a cell into the metal: the full cell under the 0.4 one),
    # centred, with the Gaussian width (sigma = r0 / 2)
    assert dep[:, :, 11:13].sum() / dep.sum() > 0.99
    i = np.arange(shape[0]) + 0.5
    px = dep.sum(axis=(1, 2)) / dep.sum()
    mx = (px * i).sum()
    assert mx == pytest.approx(30.0, abs=0.05)
    assert np.sqrt((px * (i - mx) ** 2).sum()) == pytest.approx(4.0, rel=0.05)


def _inclined(shape, z0, slope, sub=8):
    """Fill levels (sub-sampled) of the half-space z < z0 + slope * (x - nx/2)."""
    nx, ny, nz = shape
    s = (np.arange(sub) + 0.5) / sub
    fx = np.zeros((nx, nz))
    for a in s:
        for b in s:
            X = np.arange(nx)[:, None] + a
            Z = np.arange(nz)[None, :] + b
            fx += Z < z0 + slope * (X - nx / 2)
    fx /= sub * sub
    fill = np.repeat(fx[:, None, :], ny, axis=1)
    fill[[0, -1]] = 0.0
    fill[:, [0, -1]] = 0.0
    fill[:, :, [0, -1]] = 0.0
    return fill


@pytest.mark.parametrize("deg", [20.0, 35.0])
def test_inclined_plane_absorbs_fresnel(deg):
    shape = (80, 40, 60)
    fill = _inclined(shape, 25.0, np.tan(np.radians(deg)))
    rt = RayTracer(A0=0.3, spacing=0.5)
    dep, st = rt.trace(smooth_fill(fill), fill > 0, 40.0, 20.0, 1.0, 5.0)
    expected = fresnel_absorptivity(np.cos(np.radians(deg)), rt.n, rt.k)
    assert st["first_cos"] == pytest.approx(np.cos(np.radians(deg)), abs=0.006)     # normal within ~1 deg
    assert st["absorbed"] == pytest.approx(expected, rel=0.02)          # one bounce, then out


def _paraboloid(shape, top, depth, R, sub=4):
    """Plate with a paraboloid cavity (depth, rim radius R [cells]) on the axis: a keyhole."""
    nx, ny, nz = shape
    fill = np.zeros(shape)
    s_ = (np.arange(sub) + 0.5) / sub
    for a in s_:
        for b in s_:
            for c in s_:
                X, Y, Z = np.meshgrid(np.arange(nx) + a, np.arange(ny) + b, np.arange(nz) + c, indexing="ij")
                r2 = (X - nx / 2) ** 2 + (Y - ny / 2) ** 2
                fill += Z < top - depth * np.clip(1.0 - r2 / R ** 2, 0.0, None)
    fill /= sub ** 3
    fill[[0, -1]] = 0.0
    fill[:, [0, -1]] = 0.0
    fill[:, :, [0, -1]] = 0.0
    return fill


def test_keyhole_cavity_traps_light():
    shape = (50, 50, 80)
    rt = RayTracer(A0=0.3)
    out = []
    for depth in (0, 20, 45):                     # aspect ratio depth / rim radius 0, 2, 4.5
        fill = _paraboloid(shape, 60.0, depth, 10.0)
        dep, st = rt.trace(smooth_fill(fill), fill > 0, 25.0, 25.0, 1.0, 4.0)
        tot = st["absorbed"] + st["escaped_top"] + st["escaped_side"] + st["stopped"] + st["not_deposited"]
        assert tot == pytest.approx(1.0, abs=1e-9)                     # every watt accounted for
        assert dep.sum() == pytest.approx(st["absorbed"])
        out.append((st["absorbed"], st["mean_bounces"]))
    assert out[0][0] == pytest.approx(0.3, abs=1e-3)
    assert out[1][0] == pytest.approx(0.52, abs=0.02)                  # multiple reflections
    assert out[2][0] == pytest.approx(0.62, abs=0.02)
    assert out[2][1] > 2.0


def _block_with_bubble(n=24, r=4.0, centre=(12, 12, 9), top=16):
    flag = np.full((n, n, n), GAS, np.int8)
    fill = np.zeros((n, n, n))
    flag[:, :, :top] = LIQUID
    fill[:, :, :top] = 1.0
    g = np.arange(n) + 0.5
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    inside = (X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2 < r * r
    flag[inside] = GAS
    fill[inside] = 0.0
    return flag, fill


def _close(flag):
    """Interface layer around every gas region, and walls."""
    gas = flag == GAS
    nb = np.zeros_like(gas)
    for ax in range(3):
        for d in (-1, 1):
            nb |= np.roll(gas, d, ax)
    flag = flag.copy()
    flag[(flag == LIQUID) & nb] = INTERFACE
    flag[[0, -1]] = WALL
    flag[:, [0, -1]] = WALL
    flag[:, :, [0, -1]] = WALL
    return flag


def test_bubble_pressure_follows_volume():
    flag, fill = _block_with_bubble()
    flag = _close(flag)
    bm = BubbleModel(p_ambient=1e5)
    dp = asnumpy(bm.update(flag, fill))
    assert len(bm.bubbles) == 1 and bm.formed == 1
    b = bm.bubbles[0]
    assert b["pressure"] == pytest.approx(1e5)
    assert np.allclose(dp, 0.0)
    assert b["centroid"] == pytest.approx([12.0, 12.0, 9.0], abs=0.1)
    # frozen in when all the metal around it is below the solidus
    bm_t = BubbleModel(p_ambient=1e5)
    bm_t.update(flag, fill, T=np.full(flag.shape, 1200.0), T_solidus=1600.0)
    assert bm_t.bubbles[0]["frozen"] and bm_t.bubbles[0]["T_wall_max"] == pytest.approx(1200.0)
    T = np.full(flag.shape, 1200.0)
    T[12, 12, 13] = 1700.0                                        # one hot cell on the bubble wall
    bm_t.update(flag, fill, T=T, T_solidus=1600.0)
    assert not bm_t.bubbles[0]["frozen"] and bm_t.bubbles[0]["T_wall_max"] == pytest.approx(1700.0)
    # a void that was never molten is not a pore; one frozen after its walls were molten is
    cold = BubbleModel(p_ambient=1e5)
    cold.update(flag, fill, T=np.full(flag.shape, 1200.0), T_solidus=1600.0)
    assert cold.bubbles[0]["frozen"] and not cold.bubbles[0]["pore"]
    bm_t.update(flag, fill, T=np.full(flag.shape, 1200.0), T_solidus=1600.0)   # the same bubble, now cold
    assert bm_t.bubbles[0]["frozen"] and bm_t.bubbles[0]["pore"]
    assert bm_t.bubbles[0]["T_wall_hist"] == pytest.approx(1700.0)
    # compress it: fill the gas cells of one half (as the melt would), pressure goes up as V0/V
    V0 = b["volume"]
    f2, fl2 = fill.copy(), flag.copy()
    half = (flag == GAS) & (np.arange(24)[:, None, None] < 12) & (np.arange(24)[None, None, :] < 15)
    fl2[half] = LIQUID
    f2[half] = 1.0
    fl2 = _close(np.where(fl2 == INTERFACE, LIQUID, fl2).astype(np.int8))
    dp = asnumpy(bm.update(fl2, f2))
    b = bm.bubbles[0]
    assert b["V0"] == pytest.approx(V0)
    assert b["pressure"] == pytest.approx(1e5 * V0 / b["volume"], rel=1e-9)
    assert b["pressure"] > 1.5e5
    itf_next = (fl2 == INTERFACE) & (dp != 0)
    assert itf_next.sum() > 10 and np.allclose(dp[itf_next], b["pressure"] - 1e5)
    # open it to the atmosphere: the gas is released, no bubble left
    fl3 = fl2.copy()
    fl3[12, 12, 9:17] = GAS
    fl3 = _close(np.where(fl3 == INTERFACE, LIQUID, fl3).astype(np.int8))
    dp = asnumpy(bm.update(fl3, f2))
    assert bm.bubbles == [] and bm.released == 1 and np.allclose(dp, 0.0)


def test_extrapolated_surface_temperature_closes_the_half_cell_lag():
    """Flat plate under a uniform flux, flow frozen, constant properties: the interface cell's
    mean lags the exact surface temperature by about q dx / (2 k); the temperature extrapolated
    to the interface (what evaporation and recoil read with surface_T = "extrapolated") does
    not. The surface physics changes the run only through that temperature, and the energy
    balance still closes."""
    import math

    import tpmsfem as tf
    from tpmsfem.fem.materials import ThermalProperties
    from tpmsfem.process import Evaporation, Laser, ScanVector
    from tpmsfem.process.freesurface import FreeSurfaceMeltPool

    k, rho, cp = 33.4, 3920.0, 830.0
    th = ThermalProperties.from_si([0.0, 20000.0], [k, k], [cp, cp], rho, 0.0)
    mat = tf.Material("const", 110_000.0, 0.34, thermal=th, density=rho * 1e-12)
    dx, t_end = 2.5e-6, 10e-6
    metal = np.zeros((8, 8, 40), bool)
    metal[1:-1, 1:-1, 1:31] = True
    xc = 4 * dx
    lag = {}
    for mode in ("cell", "extrapolated"):
        md = FreeSurfaceMeltPool(mat, dx, metal, dt=1e-8, T0=25.0, T_max=9000.0)
        md.surface_T = mode
        laser = Laser(1.0, 1.0, 1.0)                     # 1 m radius: uniform over the plate
        q = asnumpy(md._laser_source(xc, xc, 1.0, 1.0, 1.0, 0.0))
        q_abs = q[3, 3].sum() * dx                       # W/m^2 per watt
        P = 1e9 / q_abs                                  # 1 GW/m^2 absorbed
        res = md.run(laser, [ScanVector(xc, xc, xc + 1e-12, xc, 1e-12 / t_end, power=P)], frozen_flow=True)
        s = math.sqrt(k / (rho * cp) * t_end)
        dTs = 2e9 / k * s / math.sqrt(math.pi)          # exact surface rise
        top = (res.flag == INTERFACE)[1:-1, 1:-1]
        Tc = res.T[1:-1, 1:-1][top].mean()
        Ts = asnumpy(md._surface_temperature(md.lbm.normal_curvature(1)[0]))[1:-1, 1:-1][top].mean()
        lag[mode] = ((25.0 + dTs - Tc) / dTs, (25.0 + dTs - Ts) / dTs)
        assert abs(res.energy_balance) < 1e-10
    assert lag["cell"][0] > 0.08                         # the cell mean: about half a cell's drop
    assert abs(lag["cell"][1]) < 0.04                    # extrapolated: within a few percent
    assert lag["cell"][0] == pytest.approx(lag["extrapolated"][0], abs=1e-12)   # no losses: same run
    # with evaporation the extrapolated surface reads hotter and so loses more, conservatively
    lost = {}
    for mode in ("cell", "extrapolated"):
        md = FreeSurfaceMeltPool(mat, dx, metal, dt=1e-8, T0=3000.0, T_max=9000.0,
                                 evaporation=Evaporation(T_boil=3290.0, L_v=9.3e6, M=0.048))
        md.surface_T = mode
        res = md.run(Laser(1.0, 1.0, 1.0), [ScanVector(xc, xc, xc + 1e-12, xc, 1e-12 / 2e-6, power=10 * P)],
                     frozen_flow=True)
        assert abs(res.energy_balance) < 1e-10
        lost[mode] = md.lost
    assert lost["extrapolated"] > 1.1 * lost["cell"]


@pytest.mark.slow
@pytest.mark.parametrize("surface_T,h_order", [("cell", 1), ("extrapolated", 1), ("cell", 2)])
def test_melt_pool_with_rays_and_bubbles(surface_T, h_order):
    """The free-surface melt pool with the ray tracer and the bubble model: mass conserved,
    the energy balance closes on the booked residual, a flat plate absorbs A0 at first, and
    the diagnostics run; with the cell temperature or the extrapolated surface temperature for
    evaporation and recoil, and with the enthalpy carried at first or second order."""
    import tpmsfem as tf
    from tpmsfem.fem.materials import ThermalProperties
    from tpmsfem.process import Evaporation, Laser, ScanVector
    from tpmsfem.process.freesurface import FreeSurfaceMeltPool
    from tpmsfem.process.keyhole import keyhole_metrics

    th = ThermalProperties.from_si([0.0, 20000.0], [30.0, 30.0], [800.0, 800.0], 4000.0, 2.9e5, 1600.0, 1660.0)
    mat = tf.Material("const", 110_000.0, 0.3, thermal=th)
    h = 5e-6
    metal = np.zeros((30, 20, 24), bool)
    metal[1:-1, 1:-1, 1:15] = True
    md = FreeSurfaceMeltPool(mat, h, metal, dt=5e-8, viscosity=3e-3, sigma=1.6, T0=25.0, T_max=8000.0,
                             dsigma_dT=-2.6e-4, evaporation=Evaporation(T_boil=3290.0, L_v=9.3e6, M=0.048),
                             energy_transport="lbm")
    md.rays = RayTracer(A0=0.26)
    md.ray_every = 5
    md.bubbles = BubbleModel()
    md.surface_T = surface_T
    md.lbm.h_order = h_order
    q = md._ray_source(15 * h, 10 * h, 300.0, 25e-6)
    assert md.ray_stats["absorbed"] == pytest.approx(0.26, abs=1e-3)       # the flat plate
    assert float(q.sum()) * h ** 3 == pytest.approx(0.26 * 300.0, rel=1e-3)
    seen = []
    r1 = md.run(Laser(300.0, 0.0, 25e-6), [ScanVector(h + 50e-6, 10 * h, h + 90e-6, 10 * h, 2.0)],
           callback=lambda m, t, x, y: seen.append((m.ray_stats["absorbed"], keyhole_metrics(m, x, y, 25e-6, 15 * h))),
           callback_every=100)
    assert len(seen) == 4
    assert abs(r1.mass_error) < 1e-12 and abs(r1.energy_balance + r1.energy_residual) < 1e-9
    assert r1.absorbed > 0.2 * 300.0 * 20e-6
    assert all(0.2 < a < 0.75 for a, _ in seen)
    assert all(np.isfinite(k["depth"]) and k["n_bubbles"] >= 0 for _, k in seen)
    res = md.run(Laser(300.0, 0.0, 25e-6), [], t_extra=5e-7)
    assert abs(res.mass_error) < 1e-12
    assert abs(res.energy_balance + res.energy_residual) < 1e-9


def test_power_landing_shares_and_temperatures():
    """power_landing books each cell's power to the rim or to its depth quarter ahead of or
    behind the deepest point, adds up to the total, swaps front and rear with the scan direction,
    weights the temperature by the power, and gives NaN shares for a keyhole under two cells."""
    import tpmsfem as tf
    from tpmsfem.fem.materials import ThermalProperties
    from tpmsfem.process.freesurface import FreeSurfaceMeltPool
    from tpmsfem.process.keyhole import power_landing

    th = ThermalProperties.from_si([0.0, 20000.0], [30.0, 30.0], [800.0, 800.0], 4000.0, 2.9e5, 1600.0, 1660.0)
    mat = tf.Material("const", 110_000.0, 0.3, thermal=th)
    h = 5e-6
    metal = np.zeros((30, 20, 24), bool)
    metal[1:-1, 1:-1, 1:15] = True
    md = FreeSurfaceMeltPool(mat, h, metal, dt=5e-8, viscosity=3e-3, sigma=1.6, T0=25.0, T_max=8000.0)
    zs, depth, x_l, x_b = 15 * h, 8 * h, 15 * h, 0.5 * h        # deepest point at x = 15.5 h
    cells = {(20, 10, 13): (1.0, 2000.0),     # depth 1.5 h = 0.19 of the keyhole: front q1
             (16, 10, 8): (2.0, 3000.0),      # 6.5 h = 0.81: front q4
             (12, 10, 8): (3.0, 2500.0),      # rear q4
             (10, 10, 16): (4.0, 1800.0),     # above the surface: rim
             (5, 5, 3): (5.0, 1700.0)}        # below the deepest point: rear q4
    q = np.zeros(md.shape)
    for c, (p, T) in cells.items():
        q[c] = p / h ** 3
        md.T[c] = T
    out = power_landing(md, q, x_l, zs, depth, x_b)
    assert out["P_abs_W"] == pytest.approx(15.0)
    shares = [out["power_rim"]] + [out[f"power_{s}_q{i}"] for s in ("front", "rear") for i in range(1, 5)]
    assert sum(shares) == pytest.approx(1.0)
    assert out["power_rim"] == pytest.approx(4 / 15)
    assert out["power_front_q1"] == pytest.approx(1 / 15) and out["power_front_q4"] == pytest.approx(2 / 15)
    assert out["power_rear_q4"] == pytest.approx(8 / 15)
    assert out["power_front_q2"] == out["power_rear_q1"] == 0.0
    zeta = {c: zs - (c[2] + 0.5) * h for c in cells}
    assert out["power_depth_mean"] == pytest.approx(sum(cells[c][0] * zeta[c] for c in cells) / 15.0)
    assert out["T_abs_front_upper"] == pytest.approx(2000.0)
    assert out["T_abs_front_lower"] == pytest.approx(3000.0)
    assert out["T_abs_rear"] == pytest.approx((3.0 * 2500.0 + 5.0 * 1700.0) / 8.0)
    back = power_landing(md, q, x_l, zs, depth, x_b, direction=-1.0)   # scanning towards -x
    assert back["power_front_q4"] == pytest.approx(8 / 15) and back["power_rear_q1"] == pytest.approx(1 / 15)
    flat = power_landing(md, q, x_l, zs, 1.5 * h, x_b, temperature=False)
    assert flat["power_rim"] == pytest.approx(4 / 15) and np.isnan(flat["power_front_q1"])
    assert "T_abs_rear" not in flat
    # the ray tracer on the flat plate: all of it lands in the top metal layer, below the surface
    md.rays = RayTracer(A0=0.26)
    qr = md._ray_source(15 * h, 10 * h, 300.0, 25e-6)
    flat = power_landing(md, qr, 15 * h, zs, 0.0, 0.0)
    assert flat["P_abs_W"] == pytest.approx(0.26 * 300.0, rel=1e-3)
    assert flat["power_rim"] == 0.0 and 0.0 < flat["power_depth_mean"] < h


def test_vapour_jets_between_two_walls():
    """Two parallel walls 11 cells apart: the jets of the left wall cross the gap at normal
    incidence and push the right wall with their whole force, as a pressure of force / area
    away from the wall's ends; the left wall gets nothing; a jet sent upwards escapes."""
    from tpmsfem.process.keyhole import VapourJets, jet_pressure_field, smooth_fill

    f = np.zeros((30, 12, 12))
    f[:9] = 1.0
    f[9] = 0.5
    f[20] = 0.5
    f[21:] = 1.0
    iface = np.zeros(f.shape, bool)
    iface[9, 1:-1, 1:-1] = iface[20, 1:-1, 1:-1] = True
    J, Y, Z = np.meshgrid([9], np.arange(2, 10), np.arange(2, 10), indexing="ij")
    pos = np.stack([J.ravel() + 0.5, Y.ravel() + 0.5, Z.ravel() + 0.5])
    dirs = np.zeros_like(pos)
    dirs[0] = 1.0                                   # out of the left metal, across the gap
    F = np.full(pos.shape[1], 1e-6)
    hit, Fn, st = VapourJets().trace(smooth_fill(f), iface, pos, dirs, F)
    assert (hit >= 0).all() and st["landed"] == pytest.approx(1.0, abs=1e-3)
    assert st["travel_cells"] == pytest.approx(11.0, abs=0.6)
    cells = np.array(np.unravel_index(hit, f.shape))
    assert (cells[0] == 20).all() and (cells[1] == Y.ravel()).all() and (cells[2] == Z.ravel()).all()
    dx = 2e-6
    p = jet_pressure_field(hit, Fn, np.full(f.shape, dx * dx), iface)
    assert (p * np.where(iface, dx * dx, 0.0)).sum() == pytest.approx(F.sum())
    assert p[9].max() == 0.0
    inner = p[20, 4:8, 4:8]                         # inside: force / area, less the share spread past the ends
    assert inner.std() < 1e-9 * inner.mean() and inner.mean() == pytest.approx(1e-6 / dx ** 2, rel=0.05)
    plate = np.zeros((12, 12, 12))                  # a flat plate: its jet leaves through the top
    plate[:, :, :5] = 1.0
    plate[:, :, 5] = 0.5
    up = VapourJets().trace(smooth_fill(plate), plate == 0.5, np.array([[6.5], [6.5], [5.5]]),
                            np.array([[0.0], [0.0], [1.0]]), np.array([1e-6]))
    assert up[0][0] == -1 and up[2]["escaped"] == 1.0


@pytest.mark.slow
def test_vapour_jets_in_the_solver():
    """In a slot whose left wall is hot, the jets push the right wall with about the left
    wall's recoil, and the left wall not at all; a run with jets, rays and the active window
    keeps mass and energy exact."""
    import tpmsfem as tf
    from tpmsfem.fem.materials import ThermalProperties
    from tpmsfem.process import AlloyEvaporation, Evaporation, Laser, ScanVector, Vapour
    from tpmsfem.process.freesurface import FreeSurfaceMeltPool
    from tpmsfem.process.keyhole import VapourJets

    th = ThermalProperties.from_si([0.0, 20000.0], [30.0, 30.0], [800.0, 800.0], 4000.0, 2.9e5, 1600.0, 1660.0)
    mat = tf.Material("const", 110_000.0, 0.3, thermal=th)
    h = 5e-6
    ev = Evaporation(T_boil=3290.0, L_v=9.3e6, M=0.048)

    def make(slot):
        metal = np.zeros((30, 20, 24), bool)
        metal[1:-1, 1:-1, 1:15] = True
        if slot:
            metal[12:18, 3:-3, 4:15] = False
        return FreeSurfaceMeltPool(mat, h, metal, dt=h / 250, viscosity=3e-3, sigma=1.6, T0=25.0, T_max=8000.0,
                                   dsigma_dT=-2.6e-4, evaporation=ev, energy_transport="lbm")

    md = make(True)
    md.jets = VapourJets()
    md.T[11, 5:-5, 6:13] = 3700.0                     # the left wall of the slot
    p = asnumpy(md._jet_pressure(15 * h, 10 * h, 25e-6))
    flag = asnumpy(md.lbm.flag)
    p_r = 0.54 * ev.p0 * np.exp(ev.L_v * ev.M / 8.314462618 * (1 / (ev.T_boil + 273.15) - 1 / (3700 + 273.15)))
    right = p[18, 7:-7, 8:11]
    assert (flag[18, 7:-7, 8:11] == INTERFACE).all()
    assert right.mean() == pytest.approx(p_r, rel=0.25)
    assert p[:12].max() == 0.0 and md.jet_stats["landed"] > 0.8
    # an alloy's vapour pushes harder in proportion (the recoil reads evaporation.p_sat)
    md.evaporation = AlloyEvaporation((Vapour("A", 0.9, 3290.0, 9.3e6 * 0.048, 0.048),
                                       Vapour("B", 0.1, 2470.0, 2.8e5, 0.027)))
    p2 = asnumpy(md._jet_pressure(15 * h, 10 * h, 25e-6))
    ratio = md.evaporation.p_sat(3973.15) / ev.p_sat(3973.15)
    assert ratio > 1.5 and p2[18, 7:-7, 8:11].mean() / right.mean() == pytest.approx(ratio, rel=0.1)
    # a run with jets, rays and the window: exact balances, and the jets acted
    md = make(False)
    md.rays = RayTracer(A0=0.26)
    md.jets = VapourJets()
    md.jet_every = 5
    md.window = True
    r = md.run(Laser(300.0, 0.0, 25e-6), [ScanVector(h + 50e-6, 10 * h, h + 90e-6, 10 * h, 2.0)], t_extra=5e-7)
    assert abs(r.mass_error) < 1e-12 and abs(r.energy_balance + r.energy_residual) < 1e-9
    assert md.jet_stats["jets"] > 0


def test_open_sides_and_breakthrough():
    from tpmsfem.process.keyhole import open_gas_reaches
    n = 16
    flag = np.full((n, n, 24), LIQUID, np.int8)
    fill = np.ones(flag.shape)
    flag[:, :, 18:] = GAS                                      # atmosphere
    flag[:, :, 3:7] = GAS                                      # a gas layer under a slab (the powder's gas)
    fill[flag == GAS] = 0.0
    flag = _close(flag)
    closed = BubbleModel()
    closed.update(flag, fill)
    assert len(closed.bubbles) == 1                            # sealed: one big bubble
    opened = BubbleModel(open_sides=True)
    opened.update(flag, fill)
    assert opened.bubbles == []                                # open through the sides: ambient
    assert open_gas_reaches(flag, 10) == (False, 0)            # keyhole closed
    kh = flag.copy()
    kh[8, 8, 7:18] = GAS                                       # the keyhole breaks through the slab
    kh = _close(np.where(kh == INTERFACE, LIQUID, kh).astype(np.int8))
    reach, cells = open_gas_reaches(kh, 10)
    assert reach and cells > 50


def test_melt_diagnostics_counts_metal_only_and_separates_droplets():
    """T_max ignores stale temperatures of emptied cells; u_max is the pool's, a hot detached
    droplet is reported apart and a cold detached particle (powder) is not a droplet."""
    from types import SimpleNamespace

    from tpmsfem.backend import to_device
    from tpmsfem.process.keyhole import melt_diagnostics

    n = 20
    flag = np.full((n, n, n), GAS, np.int8)
    flag[:, :, :6] = LIQUID                                   # plate with its pool
    flag[:, :, 6] = INTERFACE
    flag[4:6, 4:6, 12:14] = INTERFACE                         # hot droplet, detached
    flag[14:16, 14:16, 12:14] = INTERFACE                     # cold particle, detached
    fill = np.where(flag == LIQUID, 1.0, np.where(flag == INTERFACE, 0.8, 0.0))
    T = np.full(flag.shape, 1000.0)
    T[10, 10, 3] = 2500.0                                     # hottest metal
    T[10, 10, 15] = 9000.0                                    # stale value in a gas cell
    T[4:6, 4:6, 12:14] = 2000.0
    u = np.zeros((3,) + flag.shape)
    u[0, 8, 8, 4] = 0.1                                       # pool: 0.1 lattice -> 10 m/s
    u[2, 4, 4, 12] = 0.3                                      # droplet: 30 m/s
    u[1, 10, 10, 15] = 0.5                                    # gas cell (never counted)
    md = SimpleNamespace(lbm=SimpleNamespace(flag=to_device(flag), fill=to_device(fill), u=to_device(u)),
                         T=to_device(T), dx=1e-6, dt=1e-8, Ts=1600.0)
    d = melt_diagnostics(md)
    assert d["T_max"] == pytest.approx(2500.0)
    assert d["u_max"] == pytest.approx(10.0)
    assert d["drops"] == 1
    assert d["u_max_drops"] == pytest.approx(30.0)
    assert d["drop_volume_um3"] == pytest.approx(8 * 0.8)
    assert d["u_max_all"] == pytest.approx(30.0)
    assert d["u_max_all_at_um"] == pytest.approx([4.5, 4.5, 12.5])


@pytest.mark.slow
def test_float32_keyhole_conserves():
    """The keyhole melt pool in float32 (the fast mode on GeForce GPUs, populations stored as
    f - w): mass to 1e-7 (measured 5e-9; stored whole it was 1.3e-5), the energy balance closes
    on the booked residual, and the keyhole deepens as in float64."""
    import tpmsfem as tf
    from tpmsfem.fem.materials import ThermalProperties
    from tpmsfem.process import Evaporation, Laser, ScanVector
    from tpmsfem.process.freesurface import FreeSurfaceMeltPool
    from tpmsfem.process.keyhole import keyhole_metrics

    th = ThermalProperties.from_si([0.0, 20000.0], [30.0, 30.0], [800.0, 800.0], 4000.0, 2.9e5, 1600.0, 1660.0)
    mat = tf.Material("const", 110_000.0, 0.3, thermal=th)
    h = 5e-6
    depth = {}
    for dt_ in (np.float64, np.float32):
        metal = np.zeros((22, 18, 22), bool)
        metal[1:-1, 1:-1, 1:13] = True
        md = FreeSurfaceMeltPool(mat, h, metal, dt=h / 250, viscosity=3e-3, sigma=1.6, T0=25.0, T_max=8000.0,
                                 dsigma_dT=-2.6e-4, evaporation=Evaporation(T_boil=3290.0, L_v=9.3e6, M=0.048),
                                 energy_transport="lbm", dtype=dt_)
        md.rays = RayTracer(A0=0.26)
        md.ray_every = 5
        md.lbm.smagorinsky = 0.15
        res = md.run(Laser(300.0, 0.0, 25e-6), [ScanVector(h + 40e-6, 9 * h, h + 60e-6, 9 * h, 2.0)])
        depth[dt_] = keyhole_metrics(md, h + 60e-6, 9 * h, 25e-6, 13 * h)["depth"]
        assert abs(res.mass_error) < (1e-12 if dt_ is np.float64 else 1e-7)
        assert abs(res.energy_balance + res.energy_residual) < (1e-9 if dt_ is np.float64 else 1e-6)
    assert depth[np.float64] > 15e-6
    assert depth[np.float32] == pytest.approx(depth[np.float64], abs=2e-6)


def test_float32_checkpoint_restart(tmp_path):
    """A float32 run (shifted populations) resumed from a checkpoint continues exactly; a
    checkpoint written with the populations stored whole (older runs) is converted on loading."""
    import tpmsfem as tf
    from tpmsfem.fem.materials import ThermalProperties
    from tpmsfem.process import Laser, ScanVector
    from tpmsfem.process.freesurface import FreeSurfaceMeltPool

    th = ThermalProperties.from_si([0.0, 20000.0], [30.0, 30.0], [800.0, 800.0], 4000.0, 2.9e5, 1600.0, 1660.0)
    mat = tf.Material("const", 110_000.0, 0.3, thermal=th)
    h = 5e-6

    def make():
        metal = np.zeros((18, 12, 18), bool)
        metal[1:-1, 1:-1, 1:10] = True
        return FreeSurfaceMeltPool(mat, h, metal, dt=h / 250, viscosity=3e-3, sigma=1.6, T0=25.0, dtype=np.float32)

    path = [ScanVector(h + 20e-6, 6 * h, h + 50e-6, 6 * h, 2.0)]
    laser = Laser(150.0, 0.3, 15e-6)
    a = make()
    assert a.lbm.shifted
    a.run(laser, [ScanVector(path[0].x0, path[0].y0, path[0].x0 + 15e-6, path[0].y0, 2.0)])
    a.save_state(tmp_path / "ck.npz")
    b = make()
    b.load_state(tmp_path / "ck.npz")
    assert b.lbm.shifted and np.array_equal(asnumpy(a.lbm.f), asnumpy(b.lbm.f))
    # the same checkpoint written the old way (populations stored whole) converts back
    a.lbm.set_shift(False)
    a.save_state(tmp_path / "old.npz")
    c = make()
    c.load_state(tmp_path / "old.npz")
    a.lbm.set_shift(True)
    assert c.lbm.shifted
    assert np.abs(asnumpy(c.lbm.populations()) - asnumpy(b.lbm.populations())).max() < 1e-7
    assert abs(c.lbm.total_mass() - b.lbm.total_mass()) < 1e-5 * b.lbm.total_mass()


def test_depth_spectrum_finds_the_oscillation():
    """A 7 kHz depth oscillation on a slow deepening: found with and without the running mean,
    the band shares add up, and the PSD integrates to the variance (Parseval)."""
    from tpmsfem.process.keyhole import depth_spectrum

    t = np.arange(0.0, 1.5e-3, 1e-6)
    rng = np.random.default_rng(0)
    d = 100e-6 + 5e-6 * np.sin(2 * np.pi * 7e3 * t) + 0.5e-6 * rng.normal(size=t.size)
    s = depth_spectrum(t, d)
    assert s["f_peak"] == pytest.approx(7e3, abs=s["df"])
    assert s["band_fraction"]["1-10kHz"] > 0.85
    assert sum(s["band_fraction"].values()) == pytest.approx(1.0, abs=1e-9)
    assert np.sum(s["psd"][1:]) * (s["f"][1] - s["f"][0]) == pytest.approx(s["rms"] ** 2, rel=0.05)
    assert s["mean"] == pytest.approx(100e-6, rel=1e-2)        # 10.5 periods: not a whole number
    # a keyhole deepening and recovering over the window (as through a turn)
    bell = 50e-6 * np.exp(-0.5 * ((t - 0.75e-3) / 0.4e-3) ** 2)
    raw = depth_spectrum(t, d + bell)
    assert raw["band_fraction"]["<1kHz"] > 0.5                 # the trend dominates the raw spectrum
    s2 = depth_spectrum(t, d + bell, smooth=100e-6, f_min=2e3)
    assert s2["f_peak"] == pytest.approx(7e3, abs=s2["df"])
    assert s2["band_fraction"]["<1kHz"] < 0.15                 # measured 0.06 (raw: 0.75)


@pytest.mark.slow
def test_active_window_matches_full_domain():
    """The flow run only in a box around the hot metal and the beam: mass and energy conserved
    exactly, as in the full run; the same absorbed energy and, within the spread of this
    sensitive flow, the same melted volume; a box well below the domain size; and no flow
    step at all while nothing is hot and the laser is off.

    (This small melt pool is very sensitive: perturbing the full run's populations by 1e-6
    changes its melted volume by a quarter, so cell-by-cell agreement is not expected.)"""
    import tpmsfem as tf
    from tpmsfem.fem.materials import ThermalProperties
    from tpmsfem.process import Laser, ScanVector
    from tpmsfem.process.freesurface import FreeSurfaceMeltPool

    th = ThermalProperties.from_si([0.0, 20000.0], [30.0, 30.0], [800.0, 800.0], 4000.0, 2.9e5, 1600.0, 1660.0)
    mat = tf.Material("const", 110_000.0, 0.3, thermal=th)
    h = 5e-6

    def make(window):
        metal = np.zeros((60, 14, 18), bool)
        metal[1:-1, 1:-1, 1:11] = True
        m = FreeSurfaceMeltPool(mat, h, metal, dt=h / 250, viscosity=3e-3, sigma=1.6, T0=25.0, dsigma_dT=-2.6e-4,
                                energy_transport="lbm")
        m.window = window
        return m

    res, md = {}, {}
    for window in (False, True):
        md[window] = make(window)
        res[window] = md[window].run(Laser(60.0, 0.4, 10e-6), [ScanVector(h + 30e-6, 7 * h, h + 70e-6, 7 * h, 2.0)],
                                     t_extra=40e-6)
    for w in (False, True):
        assert abs(res[w].mass_error) < 1e-12
        assert abs(res[w].energy_balance + res[w].energy_residual) < 1e-9
    assert res[True].absorbed == pytest.approx(res[False].absorbed, rel=1e-2)
    melted = {w: int((res[w].T_peak >= 1600.0).sum()) for w in res}
    assert melted[True] == pytest.approx(melted[False], rel=0.35)
    st = md[True].window_stats
    assert st["windowed"] > 0 and st["cell_share"] / st["windowed"] < 0.6
    # cold, laser off: the flow is frozen, every step skipped
    cold = make(True)
    r = cold.run(Laser(0.0, 0.4, 10e-6), [], t_extra=2e-6)
    assert cold.window_stats["skipped"] == r.steps and abs(r.mass_error) < 1e-14


def test_checkpoint_is_atomic_and_a_broken_one_is_set_aside(tmp_path):
    """save_state writes a temporary file and renames it (a preempted save keeps the old
    checkpoint); runfiles.resume sets an unreadable checkpoint aside instead of crashing."""
    import os
    import sys
    import tpmsfem as tf
    from tpmsfem.fem.materials import ThermalProperties
    from tpmsfem.process.freesurface import FreeSurfaceMeltPool
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "lbm"))
    from runfiles import read_json, resume, write_json

    th = ThermalProperties.from_si([0.0, 20000.0], [30.0, 30.0], [800.0, 800.0], 4000.0, 2.9e5, 1600.0, 1660.0)
    metal = np.zeros((10, 8, 10), bool)
    metal[1:-1, 1:-1, 1:5] = True
    md = FreeSurfaceMeltPool(tf.Material("c", 1e5, 0.3, thermal=th), 5e-6, metal, dt=2e-8, T0=25.0)
    ck = str(tmp_path / "run_checkpoint.npz")
    md.save_state(ck)
    assert os.path.exists(ck) and not os.path.exists(ck + ".part")
    assert resume(md, ck)
    with open(ck, "r+b") as fh:                  # a save cut off half-way (the old, in-place writes)
        fh.truncate(os.path.getsize(ck) // 2)
    assert not resume(md, ck)
    assert not os.path.exists(ck) and len(list(tmp_path.glob("run_checkpoint_broken_*.npz"))) == 1
    write_json({"a": 1}, tmp_path / "x.json")
    assert read_json(tmp_path / "x.json") == {"a": 1}
    (tmp_path / "cut.json").write_text('{"log": [1, 2')
    assert read_json(tmp_path / "cut.json") == {} and read_json(tmp_path / "missing.json") == {}


def test_validation_pass_rule():
    """The pass rule fixed before the 2.5 um batch: every case within +-20 % and no drift with Ke."""
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        "keyhole_figure", os.path.join(os.path.dirname(__file__), "..", "tools", "lbm", "keyhole_figure.py"))
    kf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kf)
    ke = dict(T1=4.0, T2=6.0, T3=10.0, T4=12.0, T5=15.0, T6=21.0)

    def runs(errs, finished=True):
        return [dict(case=c, Ke=ke[c], measured_depth_um=100.0, depth_um=100.0 * (1 + e / 100), finished=finished)
                for c, e in errs.items()]
    flat = dict(T1=-8, T2=5, T3=-12, T4=-3, T5=-10, T6=-6)
    assert kf.verdict(runs(flat))["verdict"] == "PASS"
    assert kf.verdict(runs(dict(flat, T6=-25)))["verdict"] == "FAIL"              # one case out
    drift = dict(T1=12, T2=8, T3=0, T4=-5, T5=-12, T6=-19)                       # each in, but a trend of ~-33 points
    v = kf.verdict(runs(drift))
    assert v["verdict"] == "FAIL" and not v["no_drift"] and all(v["within_tolerance"].values())
    part = {c: e for c, e in flat.items() if c in ("T3", "T6", "T5")}
    assert kf.verdict(runs(part))["verdict"] == "INCOMPLETE"
    assert kf.verdict(runs(flat, finished=False))["verdict"] == "INCOMPLETE"


def test_resumed_run_keeps_its_energy_balance(tmp_path):
    """A run stopped after a checkpoint and resumed reports the balances of the whole run:
    the same absorbed energy, energy balance, mass error and peak temperature as a run
    that was never stopped (before: they restarted from zero, and a resume during cooling
    divided by zero absorbed energy)."""
    import tpmsfem as tf
    from tpmsfem.fem.materials import ThermalProperties
    from tpmsfem.process import Laser, ScanVector
    from tpmsfem.process.freesurface import FreeSurfaceMeltPool

    th = ThermalProperties.from_si([0.0, 20000.0], [30.0, 30.0], [800.0, 800.0], 4000.0, 2.9e5, 1600.0, 1660.0)
    mat = tf.Material("const", 110_000.0, 0.3, thermal=th)
    h = 5e-6

    def make():
        metal = np.zeros((18, 12, 18), bool)
        metal[1:-1, 1:-1, 1:10] = True
        return FreeSurfaceMeltPool(mat, h, metal, dt=h / 250, viscosity=3e-3, sigma=1.6, T0=25.0)

    path = [ScanVector(h + 20e-6, 6 * h, h + 50e-6, 6 * h, 2.0)]
    laser = Laser(150.0, 0.3, 15e-6)
    full = make().run(laser, path, t_extra=10e-6)

    class Stop(Exception):
        pass

    ck = tmp_path / "ck.npz"

    def stop_in_cooling(md, t, xl, yl):
        if xl is None:                      # laser off: the worst case, nothing absorbed after
            md.save_state(ck)
            raise Stop

    try:
        make().run(laser, path, t_extra=10e-6, callback=stop_in_cooling, callback_every=5)
    except Stop:
        pass
    b = make()
    b.load_state(ck)
    rest = b.run(laser, path, t_extra=10e-6)
    assert rest.absorbed == pytest.approx(full.absorbed, rel=1e-9) and full.absorbed > 0
    assert rest.steps == full.steps
    assert rest.energy_balance == pytest.approx(full.energy_balance, abs=1e-9)
    assert rest.mass_error == pytest.approx(full.mass_error, abs=1e-9)
    assert np.array_equal(rest.T_peak, full.T_peak)
