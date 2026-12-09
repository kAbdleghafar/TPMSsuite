"""Keyhole v1.1 diagnosis, step 1: how the flow solver heats a keyhole wall, checked with the flow
frozen (and, for the heat carried by the melt, with a uniform flow) against exact or fine-grid
solutions. CPU, about two minutes.

The 2.5 um validation runs failed (docs/keyhole.md): the keyholes are 19-58 % too shallow and
their walls sit near or below the boiling point, where the recoil pressure is only ~0.5 atm.
These checks ask where the wall heat goes.

A uniform vertical beam (rays on a regular grid, not a Gaussian) heats a half-space whose
surface is flat or inclined at theta in the x-z plane, so away from the side walls (adiabatic
mirrors) the problem is 1-D in the distance below the surface.

area      surface area per interface cell (the weight of evaporation and radiation) against the
          true area of the plane, 0-75 deg.
deposit   where the ray tracer puts the absorbed power: absorbed fraction against Fresnel, share
          in cells below the heat-capacity floor eps_min, share the heat step applies.
exact     constant properties, no phase change or losses, 1 GW/m^2: cell temperatures against
          the exact constant-flux solution at each cell's metal centroid; the surface cell
          (what evaporation and recoil read by default) and the extrapolated surface
          temperature (surface_T = "extrapolated") against the true surface temperature.
ti64      Gan et al.'s Ti-6Al-4V with evaporation and radiation, 10 GW/m^2 absorbed (a keyhole
          front wall), 1.25-3.33 um cells, flat and 45/60 deg walls, with surface_T "cell" and
          "extrapolated": the temperature the surface physics reads against the surface
          temperature of a 1-D enthalpy solution on a 0.1 um grid.
transport a Gaussian temperature pulse in a uniform flow of liquid Ti-6Al-4V (all cells liquid):
          its variance grows as 2 D t; D - alpha is the numerical diffusion of the enthalpy
          transport ("lbm" with h_order 1 and 2, and "fv"), against the first-order upwind value
          u dx / 2 (1 - u dt / dx).

    python tools/lbm/keyhole_wall_checks.py              # all, writes keyhole_wall_checks.json
    python tools/lbm/keyhole_wall_checks.py ti64 transport
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.special import erfc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "benchmarks", "literature"))
import ti64_material as TM  # noqa: E402

import tpmsfem as tf  # noqa: E402
from tpmsfem.backend import asnumpy  # noqa: E402
from tpmsfem.fem.materials import ThermalProperties  # noqa: E402
from tpmsfem.process import Laser, ScanVector  # noqa: E402
from tpmsfem.process.freesurface import INTERFACE, FreeSurfaceMeltPool  # noqa: E402
from tpmsfem.process.keyhole import RayTracer, fresnel_absorptivity  # noqa: E402

A0 = TM.GAN2021["eta_min"]
K_LIQ, RC_LIQ = 33.4, 3920.0 * 830.0          # Gan's liquid Ti-6Al-4V: W/(m K), J/(m^3 K)


class UniformRays(RayTracer):
    """Vertical rays on a regular grid over the whole domain, each carrying I (s dx)^2."""

    def __init__(self, I, dx, shape, **kw):
        super().__init__(A0=A0, k_over_n=1.0, **kw)
        self.I, self.dx, self.shape = float(I), float(dx), shape

    def rays(self, xc, yc, power, radius):
        s = self.spacing
        gx = np.arange(1.0 + 0.5 * s, self.shape[0] - 1.0, s)
        gy = np.arange(1.0 + 0.5 * s, self.shape[1] - 1.0, s)
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        return X.ravel(), Y.ravel(), np.full(X.size, self.I * (s * self.dx) ** 2)


def _walls(fill):
    for a in range(3):
        idx = [slice(None)] * 3
        idx[a] = [0, -1]
        fill[tuple(idx)] = 0.0
    return fill


def flat_fill(shape, k, top_fill):
    """Plate up to cell k - 1, cell k filled to top_fill; metal-centroid depth [cells]."""
    fill = np.zeros(shape)
    fill[:, :, :k] = 1.0
    fill[:, :, k] = top_fill
    z = np.arange(shape[2]) + 0.5
    depth = np.where(z < k, k + top_fill - z, 0.5 * top_fill)
    return _walls(fill), np.broadcast_to(depth[None, None, :], shape).copy()


def plane_fill(shape, deg, sub=8):
    """Half-space below the plane through the domain centre inclined at deg in x-z: fill
    levels (sub-sampled) and the depth [cells] of each cell's metal centroid below the plane."""
    nx, ny, nz = shape
    th = math.radians(deg)
    s = (np.arange(sub) + 0.5) / sub
    X = np.arange(nx)[:, None, None, None] + s[None, None, :, None]
    Z = np.arange(nz)[None, :, None, None] + s[None, None, None, :]
    d = (X - nx / 2) * math.sin(th) - (Z - nz / 2) * math.cos(th)       # > 0: in the metal
    inside = d > 0
    f2 = inside.mean(axis=(2, 3))
    dc = np.where(f2 > 0, (d * inside).sum(axis=(2, 3)) / np.maximum(inside.sum(axis=(2, 3)), 1), np.nan)
    fill = np.repeat(f2[:, None, :], ny, axis=1)
    return _walls(fill), np.repeat(dc[:, None, :], ny, axis=1)


def interior(shape, margin):
    """Cells at least ``margin`` cells from the x and z walls, off the y walls."""
    nx, ny, nz = shape
    X, Y, Z = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, np.arange(nz) + 0.5, indexing="ij")
    return (X > margin) & (X < nx - margin) & (Z > margin) & (Z < nz - margin) & (Y > 1) & (Y < ny - 1)


def model(material, dx, fill, dt, **kw):
    return FreeSurfaceMeltPool(material, dx, fill, dt=dt, T0=25.0, T_max=9000.0, recoil_factor=0.0,
                               energy_transport="lbm", **kw)


def beam_intensity(q_abs, deg):
    """Beam intensity [W/m^2 of horizontal area] that gives q_abs per true area at deg."""
    rt = RayTracer(A0=A0)
    c = math.cos(math.radians(deg))
    return q_abs / (c * float(fresnel_absorptivity(c, rt.n, rt.k)))


def heat(md, I, t_end, every=0, record=None):
    """Frozen-flow heating under the uniform beam for t_end; record(md) every ``every`` steps."""
    nx, ny, _ = md.shape
    dx = md.dx
    md.rays = UniformRays(I, dx, md.shape, spacing=0.25)
    md.ray_every = 10 ** 9                       # static surface: one trace
    xc, yc = 0.5 * nx * dx, 0.5 * ny * dx
    hist = []
    cb = (lambda m, t, xl, yl: hist.append((t, record(m)))) if every else None
    res = md.run(Laser(1.0, A0, 4.0 * nx * dx), [ScanVector(xc, yc, xc + 1e-12, yc, 1e-12 / t_end)],
                 frozen_flow=True, callback=cb, callback_every=every)
    return res, hist


# ------------------------------------------------------------------------------- area
def check_area(dx=2.5e-6):
    rows = []
    for deg in (0.0, 15.0, 30.0, 45.0, 60.0, 75.0):
        shape = (64, 6, 64)
        fill, _ = plane_fill(shape, deg)
        md = model(TM.material(), dx, fill, 1e-8)
        delta = asnumpy(md._surface_delta())
        flag = asnumpy(md.lbm.flag)
        nx, ny, nz = shape
        th = math.radians(deg)
        X, Y, Z = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, np.arange(nz) + 0.5, indexing="ij")
        along = (X - nx / 2) * math.cos(th) + (Z - nz / 2) * math.sin(th)
        L = 20.0                                     # cells along the plane
        sel = (np.abs(along) < L / 2) & (Y > 1) & (Y < ny - 1) & (flag == INTERFACE)
        rows.append(dict(deg=deg, area_over_true=round(float(delta[sel].sum()) / (L * (ny - 2)), 4),
                         interface_cells=int(sel.sum())))
    return rows


# ------------------------------------------------------------------------------- deposit
def check_deposit(dx=2.5e-6):
    rows = []
    cases = [(0.0, f) for f in (1.0, 0.5, 0.2, 0.05)] + [(d, None) for d in (30.0, 45.0, 60.0)]
    for deg, top in cases:
        shape = (64, 6, 64)
        fill = flat_fill(shape, 32, top)[0] if deg == 0.0 else plane_fill(shape, deg)[0]
        md = model(TM.material(), dx, fill, 1e-8)
        md.rays = UniformRays(1e9, dx, shape, spacing=0.25)
        nx, ny, _ = shape
        q = asnumpy(md._ray_source(0.5 * nx * dx, 0.5 * ny * dx, 1.0, 4.0 * nx * dx))
        win = interior(shape, 12)
        mass = asnumpy(md._weight())
        e_in, _ = md._heat_step(md.xp.asarray(q), None)
        c = math.cos(math.radians(deg))
        # absorbed per beam power over the interior columns (the side walls add their own edges)
        cols = q[16:nx - 16, 1:-1, :].sum() * dx ** 3 / (md.rays.I * (nx - 32) * (ny - 2) * dx * dx)
        rows.append(dict(deg=deg, top_fill=top, absorbed_interior=round(float(cols), 4),
                         fresnel=round(float(fresnel_absorptivity(c, md.rays.n, md.rays.k)), 4),
                         share_below_eps_min=float(q[win & (mass < md.eps_min)].sum() / q[win].sum()),
                         applied_by_heat_step=round(e_in / (md.dt * dx ** 3 * q.sum()), 6)))
    return rows


# ------------------------------------------------------------------------------- exact
def const_material():
    th = ThermalProperties.from_si([0.0, 20000.0], [K_LIQ, K_LIQ], [830.0, 830.0], 3920.0, 0.0)
    return tf.Material("const", 110_000.0, 0.34, thermal=th, density=3920e-12)


def exact_rise(d, t, q, k=K_LIQ, rc=RC_LIQ):
    """Temperature rise at depth d [m] after t under a constant flux q (semi-infinite solid)."""
    s = math.sqrt(k / rc * t)
    return 2 * q / k * (s / math.sqrt(math.pi) * np.exp(-d * d / (4 * s * s)) - d / 2 * erfc(d / (2 * s)))


def check_exact(dx=2.5e-6, t_end=10e-6, q_abs=1e9):
    rows = []
    cases = [(0.0, f) for f in (1.0, 0.5, 0.2, 0.05)] + [(d, None) for d in (30.0, 45.0, 60.0)]
    for deg, top in cases:
        shape = (72, 6, 72)
        fill, depth = flat_fill(shape, 36, top) if deg == 0.0 else plane_fill(shape, deg)
        md = model(const_material(), dx, fill, 1e-8)
        res, _ = heat(md, beam_intensity(q_abs, deg), t_end)
        # the absorbed flux per true area, from the deposit in the middle of the domain
        nx, ny, _ = shape
        q = asnumpy(md._ray_source(0.5 * nx * dx, 0.5 * ny * dx, 1.0, 4.0 * nx * dx))
        mid = slice(nx // 2 - 12, nx // 2 + 12)
        q_true = q[mid, 1:-1, :].sum() * dx / (24 * (ny - 2) / math.cos(math.radians(deg)))
        win = interior(shape, 14) & np.isfinite(depth) & (fill > 0)
        dTs = exact_rise(0.0, t_end, q_true)
        err = res.T[win] - 25.0 - exact_rise(depth[win] * dx, t_end, q_true)
        surf = win & (res.flag == INTERFACE)
        Ts = asnumpy(md._surface_temperature(md.lbm.normal_curvature(1)[0]))
        rows.append(dict(deg=deg, top_fill=top, q_abs_GW=round(q_true / 1e9, 4), surface_rise_K=round(dTs, 1),
                         rms_cell_error=round(float(np.sqrt(np.mean(err ** 2)) / dTs), 4),
                         surface_cell_below_surface=round(float(np.mean(25.0 + dTs - res.T[surf])) / dTs, 4),
                         extrapolated_below_surface=round(float(np.mean(25.0 + dTs - Ts[surf])) / dTs, 4),
                         half_cell_drop=round(q_true * dx / (2 * K_LIQ) / dTs, 4),
                         energy_balance=float(res.energy_balance)))
    return rows


# ------------------------------------------------------------------------------- ti64
def reference_1d(q_abs, t_list, dz=0.1e-6, depth=150e-6, emissivity=0.3):
    """1-D enthalpy solution with the solver's own property tables and evaporation; surface
    temperature (half a cell above the first node) at the times in t_list."""
    md = model(TM.material(), 2.5e-6, np.ones((4, 4, 4)), 1e-8)
    tt, HH, kT = (asnumpy(a) for a in (md._tt, md._HH, md._kT))
    ev = TM.evaporation()
    N = int(round(depth / dz))
    H = np.full(N, np.interp(25.0, tt, HH))
    dt = 0.4 * dz * dz / float((kT / np.gradient(HH, tt)).max())
    t, out, targets = 0.0, [], sorted(t_list)

    def surface(T):
        Ts = T[0] + q_abs * dz / (2 * np.interp(T[0], tt, kT))
        return Ts, float(ev.flux(np.array(Ts)) * 1e3) + emissivity * 5.670374419e-8 * ((Ts + 273.15) ** 4 - 298.15 ** 4)
    while targets:
        T = np.interp(H, HH, tt)
        k = np.interp(T, tt, kT)
        flux = 2 * k[1:] * k[:-1] / (k[1:] + k[:-1]) * (T[:-1] - T[1:]) / dz
        _, loss = surface(T)
        dH = np.zeros(N)
        dH[0] += (q_abs - loss) / dz
        dH[:-1] -= flux / dz
        dH[1:] += flux / dz
        step = min(dt, targets[0] - t)
        H, t = H + step * dH, t + step
        if t >= targets[0] - 1e-15:
            Ts, _ = surface(np.interp(H, HH, tt))
            out.append(dict(t_us=round(t * 1e6, 3), T_surface=float(Ts),
                            q_evap_GW=float(ev.flux(np.array(Ts)) * 1e-6)))
            targets.pop(0)
    return out


def check_ti64(q_abs=1e10, t_list=(2e-6, 8e-6, 16e-6, 32e-6)):
    ref = reference_1d(q_abs, t_list)
    rows = []
    cases = [(1.25e-6, 0.0, 1.0), (2.5e-6, 0.0, 1.0), (10e-6 / 3, 0.0, 1.0), (2.5e-6, 0.0, 0.2),
             (2.5e-6, 45.0, None), (2.5e-6, 60.0, None), (10e-6 / 3, 45.0, None)]
    for (dx, deg, top), mode in [(c, m) for c in cases for m in ("cell", "extrapolated")]:
        if deg == 0.0:
            shape = (6, 6, int(round(160e-6 / dx)))
            fill, _ = flat_fill(shape, int(round(130e-6 / dx)), top)
            win = np.zeros(shape, bool)
            win[1:-1, 1:-1, 1:-1] = True
        else:
            n = int(round(240e-6 / dx))
            shape = (n, 6, n)
            fill, _ = plane_fill(shape, deg)
            win = interior(shape, int(round(70e-6 / dx)))
        md = model(TM.material(), dx, fill, dx / 250.0, evaporation=TM.evaporation(), emissivity=0.3)
        md.surface_T = mode
        surf = win & (asnumpy(md.lbm.flag) == INTERFACE)
        mtl = win & (fill > 0)
        normal = md.lbm.normal_curvature(1)[0]          # static surface

        def rec(m, surf=surf, mtl=mtl, normal=normal):
            T = asnumpy(m.T)
            Ts = asnumpy(m._surface_temperature(normal)) if m.surface_T == "extrapolated" else T
            return float(Ts[surf].mean()), float(T[mtl].max())
        res, hist = heat(md, beam_intensity(q_abs, deg), max(t_list), every=25, record=rec)
        pts = []
        for r in ref:
            _, (Ti, Tmax) = min(hist, key=lambda h: abs(h[0] * 1e6 - r["t_us"]))
            pts.append(dict(t_us=r["t_us"], T_surface_ref=round(r["T_surface"]), T_surface_read=round(Ti),
                            T_hottest_cell=round(Tmax), deficit_K=round(r["T_surface"] - Ti)))
        rows.append(dict(dx_um=round(dx * 1e6, 2), deg=deg, top_fill=top, surface_T=mode, eps_min=round(md.eps_min, 3),
                         energy_balance=float(res.energy_balance), points=pts))
    return dict(q_abs_GW=q_abs / 1e9, reference=ref, model=rows)


# ------------------------------------------------------------------------------- transport
def check_transport(dx=2.5e-6, steps=200):
    dt = dx / 250.0
    shape = (400, 24, 24)
    metal = np.zeros(shape, bool)
    metal[1:-1, 1:-1, 1:-1] = True
    d = TM.GAN2021
    alpha = K_LIQ / RC_LIQ
    x = np.arange(shape[0]) + 0.5
    T0 = 2000.0 + 300.0 * np.exp(-(x - 200.0) ** 2 / (2 * 4.0 ** 2))   # all liquid
    win = slice(165, 255)        # clear of the pressure waves from the end walls in 200 steps

    def moments(w):
        c = (w * x[win]).sum() / w.sum()
        return c, (w * (x[win] - c) ** 2).sum() / w.sum()
    c0, v0 = moments(T0[win] - 2000.0)
    rows = []
    for transport, order in (("lbm", 1), ("lbm", 2), ("fv", 1)):
        for u_ms in (0.0, 5.0, 10.0, 20.0):
            md = FreeSurfaceMeltPool(TM.material(), dx, metal, dt=dt, viscosity=d["viscosity_Pa_s"],
                                     sigma=d["sigma_N_m"], T0=25.0, T_max=9000.0, gravity=(0.0, 0.0, 0.0),
                                     energy_transport=transport)
            md.lbm.h_order = order
            xp = md.xp
            md.T = xp.asarray(np.where(metal, np.broadcast_to(T0[:, None, None], shape), 25.0))
            md.H = xp.interp(md.T, md._tt, md._HH)
            u = np.zeros((3,) + shape)
            u[0][metal] = u_ms * dt / dx
            md.lbm.u = xp.asarray(u)
            md.lbm.f = md.lbm._feq(md.lbm.rho, md.lbm.u)
            t_end = steps * dt
            res = md.run(Laser(0.0, 0.3, 10e-6), [ScanVector(0.0, 0.0, 1e-9, 0.0, 1e-9 / t_end, power=0.0)])
            c1, v1 = moments(res.T[win, 8:16, 8:16].mean(axis=(1, 2)) - 2000.0)
            D = (v1 - v0) * dx ** 2 / (2 * t_end)
            rows.append(dict(transport=transport, h_order=order, u_ms=u_ms, shift_cells=round(c1 - c0, 2),
                             expected_shift=round(u_ms * t_end / dx, 2),
                             numerical_over_alpha=round((D - alpha) / alpha, 3),
                             upwind_over_alpha=round(u_ms * dx / 2 * (1 - u_ms * dt / dx) / alpha, 3)))
    return rows


CHECKS = dict(area=check_area, deposit=check_deposit, exact=check_exact, ti64=check_ti64, transport=check_transport)

if __name__ == "__main__":
    which = sys.argv[1:] or list(CHECKS)
    path = os.path.join(HERE, "keyhole_wall_checks.json")
    out = {}
    if os.path.exists(path) and sys.argv[1:]:          # rerun some checks, keep the others
        with open(path) as fh:
            out = json.load(fh)
    for w in which:
        t0 = time.time()
        out[w] = CHECKS[w]()
        print(f"== {w} ({time.time() - t0:.0f} s)\n{json.dumps(out[w], indent=1)}", flush=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
