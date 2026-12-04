"""Keyhole v1.1 diagnosis, step 2d: the front-wall drilling check.

The validation keyholes (docs/keyhole.md) absorb at least the measured power yet drill 19-58 %
too shallow, their front walls are flatter than the X-ray fits, and the deficit grows with the
scan speed. That is what a wall that drills too slowly for the intensity it absorbs would do.
This check asks how fast the solver's melt surface drills under a known absorbed intensity, and
whether the melt leaves at the speed its own recoil pressure sets.

A stationary top-hat beam of radius a, absorbed entirely in the top metal of each column (the
solver's column deposit, no rays, no reflections), drills a Ti-6Al-4V plate. The physics is that
of keyhole_ti64.py: flow, Marangoni, recoil, evaporation, radiation, the sub-grid viscosity, and
the surface temperature (default "extrapolated", the v1.1 candidate). Logged every half
microsecond:
  depth   deepest point within a of the axis, below the original surface (keyhole_metrics)
  T_s     extrapolated surface temperature of the interface cells within a / 2 of the axis
          (median); T_cell their cell temperature
  p_r     recoil pressure at T_s (0.54 p_sat, as the solver applies it)
  u_B     Bernoulli speed of that pressure, sqrt(2 p_r / rho)
  u_melt  molten cells within 2 a of the axis, from a below the bottom to a above the original
          surface: fastest, and 95th percentile of the speed
  evap    energy carried off by evaporation and radiation, as a fraction of the absorbed energy

Summary over the drilling window (depth from 0.5 a to 2 a, or what is reached):
  v_d     drilling speed, a straight-line fit of depth(t)
  v_d_first   the same over the first descent from 0.25 a to a, before the hole first stalls or
          collapses (the phase the model below describes)
  v_ref_Ts    a Semak-Matsunawa type estimate at the solver's own T_s (median over the window):
              the melt at the bottom is pushed out through the rim of the cylinder of radius a
              at u_B, in a layer as thick as the steady thermal layer above the melting point,
              h = (alpha / v) ln((T_s - T0) / (T_m - T0)). Mass: v pi a^2 = 2 pi a h u_B, so
              v_ej = sqrt(2 alpha u_B ln(...) / a), plus the evaporative recession j_v / rho.
              v_d / v_ref_Ts < 1: the solver moves less melt than its own recoil would push out.
  v_ref, T_ref    the same model closed by the energy balance at the bottom,
              I = (v_ej + v_ev) (e(T_s) - e(T0)) + q_evap(T_s): an independent estimate of the
              drilling speed and the surface temperature for intensity I.
  ..._capillary   the same with the melt driven by the recoil less the capillary pressure
              2 sigma / a of a hemispherical bottom of radius a: u = sqrt(2 (p_r - 2 sigma / a) / rho);
              with --sigma-T, sigma at T_s (the solver's law, FreeSurfaceMeltPool.capillary_sigma).
The model ignores viscous losses, the melt's inertia and lateral conduction, and surface tension
except in the _capillary variant: a yardstick, not an exact solution. The grid series (the same run at several cell sizes) is the other test.

Where the power lands (step 2f; logged in every run since): the absorbed power is split by height
above the deepest point h: the bottom (h < a / 6), the tip walls (a / 6 to a / 2), the walls above
(h >= a / 2) and the rim (above the original surface). T_bottom is the median surface temperature
of the interface cells within a / 2 of the axis and a / 6 of the deepest point (T_s above takes the
whole a / 2 column), r_tip the radius of the open hole a / 6 above the deepest point.

--beam (step 2f) chooses how the beam is absorbed:
  column      the default above: all of I into the top metal of each column, no reflections
  rays        the solver's ray tracer with the validation runs' optics (Fresnel absorption from a
              flat-melt absorptivity of 0.26, multiple reflections), the same top-hat as rays of equal
              power; incident power I pi a^2 / 0.26, so a flat plate absorbs I. Reflections trapped
              in the hole raise the absorbed power as it deepens (logged: P_abs_W).
  rays-fixed  the same rays, every trace rescaled to the absorbed power of the column runs: only
              where the power lands differs from the column deposit.

    python tools/lbm/keyhole_drill_check.py reference                          # the model alone
    python tools/lbm/keyhole_drill_check.py run --dx 2.5e-6 --I 20e9          # one run (CPU: ~30 min)
    python tools/lbm/keyhole_drill_check.py run --dx 2.5e-6 --I 20e9 --surface-T cell
    python tools/lbm/keyhole_drill_check.py run --dx 2.5e-6 --I 20e9 --sigma-T  # capillary sigma(T) (step 2e)
    python tools/lbm/keyhole_drill_check.py run --dx 3.33e-6 --I 20e9 --beam rays-fixed   # ray-traced (step 2f)
    python tools/lbm/keyhole_drill_check.py table                              # all runs in --out
    python tools/lbm/keyhole_drill_check.py figure                             # docs/img/keyhole_drill.png
    python tools/lbm/keyhole_drill_check.py figure-sigma                       # docs/img/keyhole_drill_sigmaT.png
    python tools/lbm/keyhole_drill_check.py figure-rays                        # docs/img/keyhole_drill_rays.png
Results: tools/lbm/keyhole_runs/drill/drill_I<GW>_dx<um>um[_cell][_h2][_sigma<x>][_sigT][_rays|_raysfix][_f32].json
and drill_summary.json.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "benchmarks", "literature"))
import ti64_material as TM  # noqa: E402

from tpmsfem.backend import asnumpy  # noqa: E402
from tpmsfem.process import Laser, ScanVector  # noqa: E402
from tpmsfem.process.freesurface import INTERFACE, LIQUID, FreeSurfaceMeltPool  # noqa: E402
from tpmsfem.process.keyhole import RayTracer, keyhole_metrics  # noqa: E402

D = TM.GAN2021
RHO = D["rho_liquid"]
ALPHA = 33.4 / (RHO * 830.0)                       # liquid Ti-6Al-4V [m^2/s]
K0 = 273.15
T_MELT = D["T_liquidus_K"] - K0                    # degC
OUT = os.path.join(HERE, "keyhole_runs", "drill")


class Done(Exception):
    pass


class TopHatRays(RayTracer):
    """The solver's ray tracer (Fresnel absorption, multiple reflections) with a top-hat beam:
    rays of equal power on a square grid of ``spacing`` cells inside the radius."""

    def rays(self, xc, yc, power, radius):
        s = self.spacing
        m = int(np.ceil(radius / s))
        g = (np.arange(-m, m) + 0.5) * s
        X, Y = np.meshgrid(xc + g, yc + g, indexing="ij")
        keep = (X - xc) ** 2 + (Y - yc) ** 2 < radius ** 2
        n = int(keep.sum())
        return X[keep].ravel(), Y[keep].ravel(), np.full(n, power / n)


class TopHatPool(FreeSurfaceMeltPool):
    """The production melt pool with a top-hat beam: intensity power / (pi a^2) inside radius
    a (columns cut by the rim take their area share, from 8 x 8 sub-samples), deposited by the
    solver's own column rule (Beer-Lambert over the metal of each column). With ``rays`` set
    (TopHatRays) the solver's ray tracer instead; ``fixed_absorbed`` [W], if set, rescales every
    trace to that absorbed power. ``q_last``: the source of the last step [W/m^3]."""

    fixed_absorbed = None
    q_last = None

    def _ray_source(self, x_l, y_l, power, radius):
        q = super()._ray_source(x_l, y_l, power, radius)
        if self.fixed_absorbed is not None:
            tot = float(q.sum()) * self.dx ** 3
            if tot > 0.0:
                q = q * (self.fixed_absorbed / tot)
        self.q_last = q
        return q

    def _laser_source(self, x_l, y_l, power, absorptivity, radius, depth):
        xp, dx = self.xp, self.dx
        key = (x_l, y_l, radius)
        if getattr(self, "_tophat_key", None) != key:
            s = (np.arange(8) + 0.5) / 8 - 0.5
            X = asnumpy(self.x)[:, None, None, None] + dx * s[None, None, :, None]
            Y = asnumpy(self.y)[None, :, None, None] + dx * s[None, None, None, :]
            frac = (((X - x_l) ** 2 + (Y - y_l) ** 2) < radius ** 2).mean(axis=(2, 3))
            self._tophat = xp.asarray(frac / (frac.sum() * dx * dx), dtype=self.dtype)
            self._tophat_key = key
        qs = absorptivity * power * self._tophat
        eps = xp.where(self.metal(), self.lbm.fill, 0.0)
        d = depth if depth > 0 else 0.25 * dx
        below_top = xp.cumsum(eps[:, :, ::-1], axis=2)[:, :, ::-1] * dx
        above = below_top - eps * dx
        wz = (xp.exp(-above / d) - xp.exp(-below_top / d)) / dx
        norm = wz.sum(axis=2, keepdims=True) * dx
        wz = xp.where(norm > 0, wz / xp.maximum(norm, 1e-30), 0.0)
        self.q_last = qs[:, :, None] * wz
        return self.q_last


def tophat_area(shape, dx, xc, yc, a):
    """Discrete area [m^2] the top-hat covers (the beam power is I times this)."""
    s = (np.arange(8) + 0.5) / 8 - 0.5
    x = (np.arange(shape[0]) + 0.5) * dx
    y = (np.arange(shape[1]) + 0.5) * dx
    X = x[:, None, None, None] + dx * s[None, None, :, None]
    Y = y[None, :, None, None] + dx * s[None, None, None, :]
    return float((((X - xc) ** 2 + (Y - yc) ** 2) < a ** 2).mean(axis=(2, 3)).sum()) * dx * dx


def recoil(Ts, factor=0.54):
    ev = TM.evaporation()
    Tk = max(Ts + K0, 300.0)
    return factor * ev.p0 * math.exp(min(ev.L_v * ev.M / 8.314462618 * (1.0 / (ev.T_boil + K0) - 1.0 / Tk), 50.0))


def q_evap(Ts):
    """Evaporative heat flux [W/m^2] of the solver's model at T_s [degC]."""
    return float(TM.evaporation().flux(np.asarray(Ts, float))) * 1e3


def reference(Ts, a, e_of_T, T0=25.0, p_cap=0.0):
    """Semak-Matsunawa type drilling speed at surface temperature Ts [degC] (see the module
    docstring): (v_ej + v_ev, v_ej, v_ev, u_B, absorbed intensity this balance needs). With
    ``p_cap`` [Pa], or a function of T_s giving it, the melt is driven by the recoil less that
    capillary pressure."""
    if Ts <= T_MELT + 1.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    pc = p_cap(Ts) if callable(p_cap) else p_cap
    uB = math.sqrt(2.0 * max(recoil(Ts) - pc, 0.0) / RHO)
    v_ej = math.sqrt(2.0 * ALPHA * uB * math.log((Ts - T0) / (T_MELT - T0)) / a)
    qv = q_evap(Ts)
    v_ev = qv / (TM.evaporation().L_v * RHO)
    v = v_ej + v_ev
    return v, v_ej, v_ev, uB, v * (e_of_T(Ts) - e_of_T(T0)) + qv


def solve_reference(I, a, e_of_T, p_cap=0.0):
    """T_s [degC] where the model's energy balance takes intensity I, and its drilling speed."""
    lo, hi = T_MELT + 1.0, 8000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if reference(mid, a, e_of_T, p_cap=p_cap)[4] < I:
            lo = mid
        else:
            hi = mid
    T = 0.5 * (lo + hi)
    return T, reference(T, a, e_of_T, p_cap=p_cap)


def sigma_at(T, info):
    """Surface tension [N/m] of the capillary pressure at T [degC] in the run ``info``: the
    constant one, or with --sigma-T the solver's law (FreeSurfaceMeltPool.capillary_sigma)."""
    s = D["sigma_N_m"] * info.get("sigma_scale", 1.0)
    if not info.get("sigma_T"):
        return s
    return max(s + D["dsigma_dT"] * (max(T, info["T_solidus"]) - info["sigma_T_ref"]), info["sigma_min"] * s)


def sigma_T_defaults():
    """The solver's defaults for --sigma-T with this material (for the model alone)."""
    md = FreeSurfaceMeltPool(TM.material(), 1e-5, np.ones((3, 3, 3), bool), dt=1e-8, T0=25.0, T_max=9000.0)
    return dict(sigma_T=True, T_solidus=md.Ts, sigma_T_ref=md.sigma_T_ref, sigma_min=md.sigma_min)


def build(args):
    dx = args.dx
    a = args.radius
    half = args.margin + a
    nxy = 2 * int(round(half / dx)) + 2
    nmet = int(round(args.metal / dx))
    ngas = int(round(args.gas / dx))
    shape = (nxy, nxy, nmet + ngas + 2)
    metal = np.zeros(shape, bool)
    metal[1:-1, 1:-1, 1:1 + nmet] = True
    dt = args.dt or dx / 250.0
    md = TopHatPool(TM.material(), dx, metal, dt=dt, viscosity=D["viscosity_Pa_s"],
                    sigma=D["sigma_N_m"] * args.sigma_scale, mushy_C=1e9, T0=25.0, T_max=9000.0,
                    dsigma_dT=D["dsigma_dT"], evaporation=TM.evaporation(),
                    recoil_factor=0.54, emissivity=D["emissivity"], energy_transport="lbm",
                    dtype=np.dtype(args.dtype).type)
    md.lbm.smagorinsky = args.smagorinsky
    md.surface_T = args.surface_T
    md.sigma_T = args.sigma_T
    md.lbm.h_order = args.h_order
    z_surf = (1 + nmet) * dx
    xc = yc = 0.5 * nxy * dx
    if args.beam != "column":                 # step 2f: the validation runs' optics
        md.rays = TopHatRays(A0=D["eta_min"], k_over_n=1.0)
        md.ray_every = args.ray_every
        if args.beam == "rays-fixed":
            md.fixed_absorbed = args.I * tophat_area(shape, dx, xc, yc, args.radius)
    return md, shape, z_surf, xc, yc


def tag_of(args):
    t = f"drill_I{args.I / 1e9:g}_dx{args.dx * 1e6:g}um"
    if args.radius != 30e-6:
        t += f"_a{args.radius * 1e6:g}"
    if args.surface_T == "cell":
        t += "_cell"
    if args.h_order == 2:
        t += "_h2"
    if args.sigma_scale != 1.0:
        t += f"_sigma{args.sigma_scale:g}"
    if args.sigma_T:
        t += "_sigT"
    if args.beam != "column":
        t += {"rays": "_rays", "rays-fixed": "_raysfix"}[args.beam]
    if args.dtype == "float32":
        t += "_f32"
    return t


def run(args):
    tag = tag_of(args)
    out_path = os.path.join(args.out, tag + ".json")
    if os.path.exists(out_path) and not args.redo:
        with open(out_path) as fh:
            if json.load(fh).get("ended") in ("t_end", "stop_depth"):
                print(f"{tag}: already finished ({out_path}); --redo to run it again")
                return
    md, shape, z_surf, xc, yc = build(args)
    xp, dx, dt, a = md.xp, md.dx, md.dt, args.radius
    area = tophat_area(shape, dx, xc, yc, a)
    P = args.I * area                              # W absorbed: intensity exactly I inside a
    # rays: incident power for which a flat plate absorbs P (the first hit absorbs A0, the rest
    # leaves); rays-fixed rescales every trace to P anyway
    P_inc = P if args.beam == "column" else P / md.rays.A0
    every = max(1, int(round(args.log_every / dt)))
    X, Y, Z = np.meshgrid(*[(np.arange(n) + 0.5) * dx for n in shape], indexing="ij")
    R = np.sqrt((X - xc) ** 2 + (Y - yc) ** 2)
    axis = xp.asarray(R < 0.5 * a)
    near = R < 2.0 * a
    near_xy = xp.asarray(near[:, :, 0])
    Zd = xp.asarray(Z)
    log = []
    m0 = md.lbm.total_mass()
    t_wall = time.time()
    print(f"{tag}: {shape} cells ({np.prod(shape) / 1e6:.2f} M), dt {dt * 1e9:.3g} ns, a {a * 1e6:g} um, "
          f"P_abs {P:.2f} W, surface_T {args.surface_T}, h_order {args.h_order}, sigma_T {args.sigma_T}, "
          f"beam {args.beam}" + (f" (incident {P_inc:.1f} W, A0 {md.rays.A0:.3f})" if args.beam != "column" else ""),
          flush=True)

    sigma_phys = D["sigma_N_m"] * args.sigma_scale

    def record(m, t, x_l, y_l):
        km = keyhole_metrics(m, xc, yc, a, z_surf, window=1.0)
        depth = km["depth"]
        n, _ = m.lbm.normal_curvature(1)
        Ts_f = m._surface_temperature(n)
        itf = (m.lbm.flag == INTERFACE) & axis
        Ts = asnumpy(Ts_f[itf])
        Tc = asnumpy(m.T[itf])
        Ts_med = float(np.median(Ts)) if Ts.size else float("nan")
        Tc_med = float(np.median(Tc)) if Tc.size else float("nan")
        fl = m.lbm.flag
        molten = ((fl == LIQUID) | (fl == INTERFACE)) & (m.T > T_MELT)
        zlo, zhi = z_surf - depth - a, z_surf + a
        box = molten & xp.asarray(near) & (Zd > zlo) & (Zd < zhi)
        sp = asnumpy(xp.sqrt((m.lbm.u ** 2).sum(axis=0))[box]) * dx / dt
        absorbed = m._acc.get("absorbed", 0.0)
        p_r = recoil(Ts_med) if np.isfinite(Ts_med) else float("nan")
        # capillary pressure at the bottom: sigma times the curvature the solver uses (positive for a
        # hollow, i.e. pushing the melt back into the hole); with sigma_T at the temperature it reads
        kap = getattr(m.lbm, "kappa", None)
        k_itf = asnumpy(kap[itf]) if (kap is not None and Ts.size) else np.zeros(0)
        s_itf = sigma_phys
        if m.sigma_T and k_itf.size:
            s_itf = asnumpy(m.capillary_sigma((Ts_f if m.surface_T == "extrapolated" else m.T)[itf]))
        p_cap = float(-np.median(k_itf * s_itf) / dx) if k_itf.size else float("nan")
        # where the power lands, by height above the deepest point (step 2f), and the bottom itself
        hh = Zd - (z_surf - depth)
        below = Zd <= z_surf
        regions = (("bottom", (hh < a / 6) & below), ("tip_walls", (hh >= a / 6) & (hh < a / 2) & below),
                   ("walls", (hh >= a / 2) & below), ("rim", ~below))
        P_now, split = float("nan"), {k: float("nan") for k, _ in regions}
        if m.q_last is not None:
            Pc = m.q_last * dx ** 3
            P_now = float(Pc.sum())
            if P_now > 0.0:
                split = {k: float(Pc[sel].sum()) / P_now for k, sel in regions}
        Tb = asnumpy(Ts_f[itf & (hh < a / 6) & below])
        r_tip, k_tip = float("nan"), int((z_surf - depth + a / 6) / dx)
        if depth > a / 6 and 0 <= k_tip < shape[2]:
            r_tip = math.sqrt(float(((m.lbm.fill[:, :, k_tip] < 0.5) & near_xy).sum()) * dx * dx / math.pi)
        st = getattr(m, "ray_stats", None) if m.rays is not None else None
        rec = dict(t=t, depth=depth, Ts=Ts_med, T_cell=Tc_med, T_s_max=float(Ts.max()) if Ts.size else float("nan"),
                   p_r=p_r, u_B=math.sqrt(2.0 * p_r / RHO) if np.isfinite(p_r) else float("nan"), p_cap=p_cap,
                   u_melt_max=float(sp.max()) if sp.size else 0.0,
                   u_melt_p95=float(np.quantile(sp, 0.95)) if sp.size else 0.0,
                   absorbed_J=absorbed, lost_J=m.lost, evap_fraction=m.lost / absorbed if absorbed > 0 else 0.0,
                   limited=int(m.lbm.limited), recoil_clipped=int(m.recoil_clipped),
                   P_abs_W=P_now, T_bottom=float(np.median(Tb)) if Tb.size else float("nan"), r_tip=r_tip,
                   **{"power_" + k: v for k, v in split.items()})
        if st:
            rec.update(ray_absorbed=st["absorbed"], ray_bounces=st["mean_bounces"], ray_escaped_top=st["escaped_top"],
                       ray_escaped_side=st["escaped_side"])
        log.append(rec)
        if len(log) % 10 == 0:
            print(f"t {t * 1e6:6.1f} us  depth {depth * 1e6:6.1f} um  T_s {Ts_med:6.0f} C (cell {Tc_med:6.0f}, "
                  f"bottom {rec['T_bottom']:6.0f})  "
                  f"p_r {p_r / 1e5:5.2f} bar (capillary {p_cap / 1e5:5.2f})  u_B {rec['u_B']:5.1f}  "
                  f"u_melt {rec['u_melt_p95']:5.1f} / "
                  f"{rec['u_melt_max']:5.1f} m/s  evap {rec['evap_fraction']:.2f}  "
                  f"P_abs {P_now:5.1f} W (bottom {split['bottom']:.2f})  ({time.time() - t_wall:.0f} s)",
                  flush=True)
        if len(log) % 20 == 0:                 # a run that is killed keeps its log ("ended": "running")
            save("running")
        if depth >= args.stop_depth:
            raise Done

    def save(ended):
        info = dict(tag=tag, I=args.I, dx=dx, dt=dt, radius=a, P_abs=P, shape=list(shape), z_surface=z_surf,
                    surface_T=args.surface_T, h_order=args.h_order, sigma_scale=args.sigma_scale, dtype=args.dtype, smagorinsky=args.smagorinsky,
                    sigma_T=args.sigma_T, T_solidus=md.Ts, sigma_T_ref=md.sigma_T_ref, sigma_min=md.sigma_min,
                    beam=args.beam, P_incident=P_inc, ray_every=args.ray_every if args.beam != "column" else None,
                    A0=md.rays.A0 if args.beam != "column" else None,
                    stop_depth=args.stop_depth, t_end=args.t_end, ended=ended, seconds=time.time() - t_wall,
                    mass_error=(md.lbm.total_mass() - m0) / m0,
                    energy_residual=md.lbm.h_residual * dx ** 3 / max(md._acc.get("absorbed", 0.0), 1e-30),
                    log=log)
        if ended != "running":
            info["summary"] = summarise(info)
        os.makedirs(args.out, exist_ok=True)
        tmp = out_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(info, fh, indent=1)
        os.replace(tmp, out_path)
        return info

    laser = Laser(P_inc, 1.0, a, profile="tophat", depth=0.0)
    path = [ScanVector(xc, yc, xc + 1e-12, yc, 1e-12 / args.t_end)]
    finished = "t_end"
    try:
        md.run(laser, path, callback=record, callback_every=every)
    except Done:
        finished = "stop_depth"
    info = save(finished)
    print(json.dumps(info["summary"], indent=1))
    print(f"wrote {out_path}")


def e_table():
    th = TM.thermal_properties()
    md = FreeSurfaceMeltPool(TM.material(), 1e-5, np.ones((3, 3, 3), bool), dt=1e-8, T0=25.0, T_max=9000.0)
    tt, HH = asnumpy(md._tt), asnumpy(md._HH)
    del th
    return lambda T: float(np.interp(T, tt, HH))


def summarise(info, e_of_T=None):
    e_of_T = e_of_T or e_table()
    a = info["radius"]
    log = info["log"]
    t = np.array([r["t"] for r in log])
    d = np.array([r["depth"] for r in log])
    lo, hi = 0.5 * a, 2.0 * a
    w = (d >= lo) & (d <= hi)
    if w.sum() < 5:                       # not deep enough: the last half of the run
        w = t >= 0.5 * t.max()
    v_d = float(np.polyfit(t[w], d[w], 1)[0]) if w.sum() >= 3 else float("nan")
    # the first descent, from 0.25 a to 1 a deep (before the hole first stalls or collapses)
    i0 = int(np.argmax(d >= 0.25 * a)) if (d >= 0.25 * a).any() else None
    i1 = int(np.argmax(d >= a)) if (d >= a).any() else None
    v_0 = float(np.polyfit(t[i0:i1 + 1], d[i0:i1 + 1], 1)[0]) if (i0 is not None and i1 is not None
                                                                 and i1 - i0 >= 3) else float("nan")
    # the speed in depth bands: how the drilling slows as the hole deepens
    bands = {}
    for b0, b1 in ((0.25, 0.5), (0.5, 1.0), (1.0, 2.0)):
        j0 = int(np.argmax(d >= b0 * a)) if (d >= b0 * a).any() else None
        j1 = int(np.argmax(d >= b1 * a)) if (d >= b1 * a).any() else len(d) - 1
        ok = j0 is not None and j1 - j0 >= 3
        bands[f"{b0:g}-{b1:g}a"] = float(np.polyfit(t[j0:j1 + 1], d[j0:j1 + 1], 1)[0]) if ok else float("nan")
    g = lambda k: np.array([r[k] for r in log], float)[w]          # noqa: E731
    Ts = float(np.nanmedian(g("Ts")))
    v_ts, v_ej, v_ev, uB, I_need = reference(Ts, a, e_of_T)
    T_ref, (v_ref, *_rest) = solve_reference(info["I"], a, e_of_T)
    p_cap = lambda T: 2.0 * sigma_at(T, info) / a                 # noqa: E731
    v_ts_c, _, _, uB_c, _ = reference(Ts, a, e_of_T, p_cap=p_cap)
    T_ref_c, (v_ref_c, *_rest) = solve_reference(info["I"], a, e_of_T, p_cap=p_cap)
    u_m = float(np.median(g("u_melt_p95")))
    # the solver's own capillary pressure at the bottom (runs logged since it was added)
    pc_log = {}
    if all("p_cap" in r for r in log):
        pc = np.array([r["p_cap"] for r in log], float)
        pr = np.array([r["p_r"] for r in log], float)
        for b0, b1 in ((0.25, 0.5), (0.5, 1.0), (1.0, 2.0)):
            sel = (d >= b0 * a) & (d < b1 * a)
            if sel.sum() >= 3:
                pc_log[f"{b0:g}-{b1:g}a"] = dict(p_r_bar=float(np.nanmedian(pr[sel]) / 1e5),
                                                 p_cap_bar=float(np.nanmedian(pc[sel]) / 1e5))
    # where the power lands, per depth band (runs logged since step 2f): mean shares, the
    # absorbed intensity over the top-hat, the bottom's own temperature and the tip radius
    landing = {}
    if log and all("power_bottom" in r for r in log):
        col = lambda k: np.array([r.get(k, np.nan) for r in log], float)     # noqa: E731

        def fmean(x):
            x = x[np.isfinite(x)]
            return float(x.mean()) if x.size else float("nan")

        def fmedian(x):
            x = x[np.isfinite(x)]
            return float(np.median(x)) if x.size else float("nan")
        for b0, b1 in ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0)):
            sel = (d >= b0 * a) & (d < b1 * a)
            if sel.sum() >= 3:
                landing[f"{b0:g}-{b1:g}a"] = dict(
                    **{k: fmean(col("power_" + k)[sel]) for k in ("bottom", "tip_walls", "walls", "rim")},
                    I_abs_GW=fmean(col("P_abs_W")[sel]) / info["P_abs"] * info["I"] / 1e9,
                    T_bottom=fmedian(col("T_bottom")[sel]), T_s=fmedian(col("Ts")[sel]),
                    r_tip_um=fmedian(col("r_tip")[sel]) * 1e6,
                    ray_absorbed=fmean(col("ray_absorbed")[sel]), ray_bounces=fmean(col("ray_bounces")[sel]))
    return dict(I_GW=info["I"] / 1e9, dx_um=info["dx"] * 1e6, radius_um=a * 1e6, surface_T=info["surface_T"],
                h_order=info["h_order"], window_um=[float(d[w].min() * 1e6), float(d[w].max() * 1e6)],
                window_us=[float(t[w].min() * 1e6), float(t[w].max() * 1e6)], v_d=v_d, v_d_first=v_0, v_bands=bands,
                v_d_first_over_v_ref_capillary=v_0 / v_ref_c if v_ref_c else float("nan"), T_s=Ts,
                T_cell=float(np.nanmedian(g("T_cell"))), p_r_bar=recoil(Ts) / 1e5, u_B=uB,
                # what the solver applies: the cell temperature in a "cell" run (T_s is then a diagnostic)
                p_r_applied_bar=recoil(float(np.nanmedian(g("T_cell"))) if info["surface_T"] == "cell" else Ts) / 1e5,
                u_melt_p95=u_m, u_melt_max=float(np.median(g("u_melt_max"))),
                u_melt_over_u_B=u_m / uB if uB > 0 else float("nan"),
                u_B_capillary=uB_c, u_melt_over_u_B_capillary=u_m / uB_c if uB_c > 0 else float("nan"),
                v_ref_Ts_capillary=v_ts_c, v_d_over_v_ref_Ts_capillary=v_d / v_ts_c if v_ts_c else float("nan"),
                v_ref_capillary=v_ref_c, T_ref_capillary=T_ref_c,
                v_ref_Ts=v_ts, v_ref_Ts_ejection=v_ej, v_ref_Ts_evaporation=v_ev, v_d_over_v_ref_Ts=v_d / v_ts if v_ts else float("nan"),
                I_needed_by_model_at_T_s_GW=I_need / 1e9, v_ref=v_ref, T_ref=T_ref,
                capillary_bar=p_cap(Ts) / 1e5, sigma_scale=info.get("sigma_scale", 1.0),
                sigma_T=bool(info.get("sigma_T", False)), bottom_pressures=pc_log,
                beam=info.get("beam", "column"), landing=landing,
                evap_fraction=float(log[-1]["evap_fraction"]), limited=int(log[-1]["limited"]),
                recoil_clipped=int(log[-1]["recoil_clipped"]), mass_error=info["mass_error"],
                energy_residual=info["energy_residual"], ended=info["ended"], seconds=info["seconds"])


def table(out):
    rows = []
    e_of_T = e_table()
    for p in sorted(glob.glob(os.path.join(out, "drill_*.json"))):
        if p.endswith("drill_summary.json"):
            continue
        info = json.load(open(p))
        s = summarise(info, e_of_T)
        s["file"] = os.path.basename(p)
        s["unfinished"] = info.get("ended") == "running"
        rows.append(s)
    rows.sort(key=lambda r: (r["I_GW"], r["surface_T"], r["h_order"], -r["sigma_scale"], r["sigma_T"],
                             ["column", "rays-fixed", "rays"].index(r["beam"]), -r["dx_um"]))
    print("speeds in m/s, temperatures in C, pressure in bar; v_0: first descent 0.25 a -> a; v_d: 0.5 a -> 2 a; "
          "bands: 0.25-0.5 a, 0.5-1 a, 1-2 a; _c: the recoil less 2 sigma / a (_sigT: sigma at T_s); "
          "p_r: as applied (cell runs: at T_cell); "
          "*: unfinished (log so far)")
    print(f"{'run':30s} {'v_0':>5s} {'v_d':>5s} {'bands':>16s} {'v_ref(Ts)':>9s} {'_c':>5s} {'v_ref':>5s} {'_c':>5s} {'T_s':>5s} "
          f"{'T_ref':>5s} {'_c':>5s} {'p_r':>5s} {'u_B':>5s} {'_c':>5s} {'u_melt':>6s} {'evap':>5s}")
    for r in rows:
        bands = " ".join(f"{v:5.2f}" for v in r["v_bands"].values())
        print(f"{r['file'][:-5] + ('*' if r['unfinished'] else ''):30s} {r['v_d_first']:5.2f} {r['v_d']:5.2f} {bands:>16s} "
              f"{r['v_ref_Ts']:9.2f} {r['v_ref_Ts_capillary']:5.2f} "
              f"{r['v_ref']:5.2f} {r['v_ref_capillary']:5.2f} {r['T_s']:5.0f} {r['T_ref']:5.0f} {r['T_ref_capillary']:5.0f} "
              f"{r['p_r_applied_bar']:5.2f} {r['u_B']:5.1f} {r['u_B_capillary']:5.1f} {r['u_melt_p95']:6.1f} {r['evap_fraction']:5.2f}")
    with open(os.path.join(out, "drill_summary.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    return rows


def figure(out_dir, png=None):
    """(a) depth against time at 20 GW/m^2, with the model's speeds; (b) drilling speed and (c)
    surface temperature against the intensity, the solver's runs on the model's curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MUTED, GRID, ORANGE = "#52514e", "#e4e3df", "#eb6834"
    BLUES = {5.0: "#9ec5f0", 3.33: "#5a9be3", 2.5: "#1f5fae", 1.67: "#0d3570", 1.25: "#061c3d", 0.83: "#000000"}
    e_of_T = e_table()
    runs, logged = [], []                     # logged: runs with the bottom pressures, any sigma
    for p in sorted(glob.glob(os.path.join(out_dir, "drill_*.json"))):
        if p.endswith("drill_summary.json"):
            continue
        info = json.load(open(p))
        if info.get("beam", "column") != "column":
            continue                           # ray-traced runs (step 2f): figure_rays
        if (abs(info["radius"] - 30e-6) < 1e-9 and info["h_order"] == 1 and info["surface_T"] != "cell"
                and not info.get("sigma_T") and info["log"] and all("p_cap" in r for r in info["log"])):
            logged.append(info)                # sigma(T) runs: figure_sigma (step 2e)
        if (abs(info["radius"] - 30e-6) > 1e-9 or info["h_order"] != 1 or info.get("sigma_scale", 1.0) != 1.0
                or info.get("sigma_T")):
            continue
        runs.append((info, summarise(info, e_of_T)))
    a = 30e-6
    p_cap = 2.0 * D["sigma_N_m"] / a

    def style(ax):
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=7.5)

    def colour(info):
        if info["surface_T"] == "cell":
            return ORANGE
        return min(BLUES.items(), key=lambda kv: abs(kv[0] - info["dx"] * 1e6))[1]

    def label(info, s):
        return (f"{s['dx_um']:g} µm" + (", cell T" if info["surface_T"] == "cell" else "")
                + (" (unfinished)" if info.get("ended") == "running" else ""))

    fig, axs = plt.subplots(1, 4, figsize=(18.5, 4.4))
    fig.subplots_adjust(left=0.04, right=0.99, top=0.83, bottom=0.13, wspace=0.27)
    ax = axs[0]
    for info, s in sorted(runs, key=lambda r: (r[0]["surface_T"], -r[0]["dx"])):
        if abs(info["I"] - 20e9) > 1e6:
            continue
        t = 1e6 * np.array([r["t"] for r in info["log"]])
        d = 1e6 * np.array([r["depth"] for r in info["log"]])
        ax.plot(t, d, color=colour(info), lw=1.1, ls="--" if info["surface_T"] == "cell" else "-",
                label=label(info, s))
    T_c, (v_c, *_r) = solve_reference(20e9, a, e_of_T, p_cap=p_cap)
    T_n, (v_n, *_r) = solve_reference(20e9, a, e_of_T)
    # the model's speeds, through the point where the finest run first reaches 0.25 a
    info0 = min((r[0] for r in runs if abs(r[0]["I"] - 20e9) < 1e6 and r[0]["surface_T"] != "cell"),
                key=lambda i: i["dx"], default=None)
    if info0 is not None:
        t = np.array([r["t"] for r in info0["log"]])
        d = np.array([r["depth"] for r in info0["log"]])
        t_q, d_q = 1e6 * t[np.argmax(d >= 0.25 * a)], 0.25 * a * 1e6
        for v, ls, txt in ((v_n, ":", "model"), (v_c, "--", "model with capillary")):
            ax.plot([t_q, t_q + (65.0 - d_q) / v], [d_q, 65.0], color=MUTED, lw=0.9, ls=ls,
                    label=f"{txt}, {v:.2f} m/s")
    ax.axhspan(0.25 * a * 1e6, a * 1e6, color=GRID, alpha=0.5, lw=0)
    ax.text(81, 0.62 * a * 1e6, "first descent (v_0)", fontsize=7, color=MUTED, va="center", ha="right")
    ax.set_xlim(0, 82)
    ax.set_ylim(0, 72)
    ax.set_xlabel("time [µs]", fontsize=8.5)
    ax.set_ylabel("hole depth [µm]", fontsize=8.5)
    ax.set_title("(a) drilling at 20 GW/m², a = 30 µm", fontsize=9.5, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    style(ax)

    Is = np.linspace(6e9, 44e9, 39)
    curves = [solve_reference(I, a, e_of_T) for I in Is]
    curves_c = [solve_reference(I, a, e_of_T, p_cap=p_cap) for I in Is]
    ax = axs[1]
    ax.plot(Is / 1e9, [c[1][0] for c in curves], color=MUTED, lw=1.0, ls=":", label="model")
    ax.plot(Is / 1e9, [c[1][0] for c in curves_c], color=MUTED, lw=1.0, ls="--", label="model with capillary")
    for info, s in runs:
        c = colour(info)
        ax.plot([s["I_GW"]], [s["v_d_first"]], "o", color=c, ms=6)
        ax.plot([s["I_GW"]], [s["v_d"]], "o", color=c, ms=6, mfc="white")
    ax.plot([], [], "o", color=MUTED, label="solver, first descent (v_0)")
    ax.plot([], [], "o", color=MUTED, mfc="white", label="solver, 0.5 a to 2 a (v_d)")
    ax.set_xlim(0, 45)
    ax.set_ylim(0, None)
    ax.set_xlabel("absorbed intensity [GW/m²]", fontsize=8.5)
    ax.set_ylabel("drilling speed [m/s]", fontsize=8.5)
    ax.set_title("(b) drilling speed", fontsize=9.5, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    style(ax)

    ax = axs[2]
    ax.plot(Is / 1e9, [c[0] for c in curves], color=MUTED, lw=1.0, ls=":", label="model")
    ax.plot(Is / 1e9, [c[0] for c in curves_c], color=MUTED, lw=1.0, ls="--", label="model with capillary")
    ax.axhline(D["T_boil_K"] - K0, color=MUTED, lw=0.7, ls="-.")
    ax.text(44, D["T_boil_K"] - K0, "boiling point ", fontsize=7, color=MUTED, ha="right", va="bottom")
    for info, s in runs:
        ax.plot([s["I_GW"]], [s["T_s"]], "o", color=colour(info), ms=6)
    ax.set_xlim(0, 45)
    ax.set_xlabel("absorbed intensity [GW/m²]", fontsize=8.5)
    ax.set_ylabel("surface temperature at the bottom [°C]", fontsize=8.5)
    ax.set_title("(c) surface temperature (median over the window)", fontsize=9.5, loc="left")
    style(ax)
    seen = {}
    for info, s in sorted(runs, key=lambda r: (r[0]["surface_T"], -r[0]["dx"])):
        seen.setdefault(label(info, s).replace(" (unfinished)", ""), colour(info))
    handles = [plt.Line2D([], [], color=c, marker="o", ls="", ms=6) for c in seen.values()]
    ax.add_artist(ax.legend(handles, list(seen), fontsize=7, frameon=False, loc="upper left",
                            title="solver, cell size", title_fontsize=7))
    ax.legend(*axs[2].get_legend_handles_labels(), fontsize=7, frameon=False, loc="lower right")
    ax = axs[3]
    GREEN = "#2e9e6a"
    for info in sorted(logged, key=lambda i: (-i["I"], i.get("sigma_scale", 1.0), i["dx"])):
        d = 1e6 * np.array([r["depth"] for r in info["log"]])
        net = np.array([r["p_r"] - r["p_cap"] for r in info["log"]], float) / 1e5
        edges = np.arange(0.0, 62.5, 5.0)
        mid, med = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (d >= lo) & (d < hi) & np.isfinite(net)
            if sel.sum() >= 3:
                mid.append(0.5 * (lo + hi))
                med.append(np.median(net[sel]))
        sc = info.get("sigma_scale", 1.0)
        c = GREEN if sc != 1.0 else colour(info)
        mk = {10: "^", 20: "o", 40: "s"}.get(int(round(info["I"] / 1e9)), "D")
        ax.plot(mid, med, mk + "-", color=c, lw=1.1, ms=4.5,
                label=f"{info['I'] / 1e9:g} GW/m², {info['dx'] * 1e6:g} µm" + (f", σ × {sc:g}" if sc != 1.0 else ""))
    ax.axhline(0.0, color=MUTED, lw=0.7)
    ax.set_xlim(0, 62)
    ax.set_xlabel("hole depth [µm]", fontsize=8.5)
    ax.set_ylabel("recoil less capillary pressure at the bottom [bar]", fontsize=8.5)
    ax.set_title("(d) what drives the melt out (median per 5 µm)", fontsize=9.5, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    style(ax)
    fig.suptitle("Keyhole v1.1 diagnosis, step 2d: a stationary top-hat beam drills Ti-6Al-4V "
                 "(free-surface LBM, column deposit, no rays) against a Semak–Matsunawa type model",
                 fontsize=10.5, x=0.02, ha="left")
    png = png or os.path.join(HERE, "..", "..", "docs", "img", "keyhole_drill.png")
    fig.savefig(png, dpi=140)
    print("wrote", os.path.normpath(png))


def figure_sigma(out_dir, png=None):
    """Step 2e: drilling with the constant surface tension, with sigma(T) and with half sigma
    (extrapolated surface temperature, float64): (a) depth against time at 20 GW/m^2 (2.5 and
    3.33 um) and (b) at 10 GW/m^2 (2.5 um); at 20 GW/m^2, (c) the capillary pressure and (d) the
    recoil less the capillary pressure at the bottom against the depth (median per 5 um)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    TEXT, MUTED, GRID = "#191919", "#666666", "#e4e3df"
    VAR = {"const": ("#257de0", "constant σ = 1.65 N/m (v1.0)"),
           "sigT": ("#f47230", "σ(T) at the surface temperature (step 2e)"),
           "half": ("#00b894", "σ × 0.5 (step 2d test)")}
    LS = {2.5: "-", 3.33: "--"}
    runs = []
    for p in sorted(glob.glob(os.path.join(out_dir, "drill_I*.json"))):
        if p.endswith("drill_summary.json"):
            continue
        info = json.load(open(p))
        if (abs(info["radius"] - 30e-6) > 1e-9 or info["h_order"] != 1 or info["surface_T"] != "extrapolated"
                or info.get("beam", "column") != "column"
                or info.get("dtype", "float64") != "float64" or not info["log"]
                or not all("p_cap" in r for r in info["log"])):
            continue
        sc, st = info.get("sigma_scale", 1.0), bool(info.get("sigma_T"))
        var = {(1.0, False): "const", (1.0, True): "sigT", (0.5, False): "half"}.get((sc, st))
        dxu = round(info["dx"] * 1e6, 2)
        I_gw = int(round(info["I"] / 1e9))
        if var is not None and dxu in LS and I_gw in (10, 20):
            runs.append((var, dxu, I_gw, info))
    runs.sort(key=lambda r: (list(VAR).index(r[0]), -r[1]))

    def binned(info, values):
        d = 1e6 * np.array([r["depth"] for r in info["log"]])
        edges = np.arange(0.0, 62.5, 5.0)
        mid, med = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (d >= lo) & (d < hi) & np.isfinite(values)
            if sel.sum() >= 3:
                mid.append(0.5 * (lo + hi))
                med.append(np.median(values[sel]))
        return mid, med

    def style(ax):
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)

    def labels(ax, x, y, title):
        ax.set_xlabel(x, fontsize=8.5, color=TEXT)
        ax.set_ylabel(y, fontsize=8.5, color=TEXT)
        ax.set_title(title, fontsize=9.5, loc="left", color=TEXT)

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
    (ax_a, ax_b), (ax_c, ax_d) = axs
    for var, dxu, I_gw, info in runs:
        c = VAR[var][0]
        log = info["log"]
        t = 1e6 * np.array([r["t"] for r in log])
        d = 1e6 * np.array([r["depth"] for r in log])
        (ax_a if I_gw == 20 else ax_b).plot(t, d, color=c, ls=LS[dxu], lw=1.3)
        if I_gw != 20:
            continue
        pc = np.array([r["p_cap"] for r in log], float) / 1e5
        net = np.array([r["p_r"] for r in log], float) / 1e5 - pc
        for ax, y in ((ax_c, pc), (ax_d, net)):
            mid, med = binned(info, y)
            ax.plot(mid, med, "o", ls=LS[dxu], color=c, lw=1.3, ms=4.5)
    a_um = 30.0
    for ax, t_end in ((ax_a, 81), (ax_b, 121)):
        ax.axhline(a_um, color=MUTED, lw=0.7, ls=":")
        ax.text(1.0, a_um + 0.8, "a = 30 µm (beam radius)", fontsize=7.5, color=MUTED)
        ax.set_xlim(0, t_end)
        ax.set_ylim(0, 62)
    labels(ax_a, "time [µs]", "hole depth [µm]", "(a) depth, 20 GW/m² absorbed")
    labels(ax_b, "time [µs]", "hole depth [µm]", "(b) depth, 10 GW/m² absorbed (2.5 µm cells)")
    ax_c.set_xlim(0, 62)
    ax_c.set_ylim(bottom=0)
    labels(ax_c, "hole depth [µm]", "capillary pressure at the bottom [bar]",
           "(c) what holds the hole shut, 20 GW/m² (median per 5 µm)")
    ax_d.axhline(0.0, color=MUTED, lw=0.7)
    ax_d.set_xlim(0, 62)
    labels(ax_d, "hole depth [µm]", "recoil less capillary pressure at the bottom [bar]",
           "(d) what drives the melt out, 20 GW/m² (median per 5 µm)")
    handles = [Line2D([], [], color=c, lw=2.0, label=lab) for c, lab in VAR.values()]
    handles += [Line2D([], [], color=MUTED, lw=1.3, ls=ls, label=f"{dxu:g} µm cells") for dxu, ls in LS.items()]
    ax_a.legend(handles=handles, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.97),
                labelcolor=TEXT)
    for ax in axs.flat:
        style(ax)
    fig.suptitle("Keyhole v1.1 diagnosis, step 2e: the stationary top-hat beam of step 2d with the surface\n"
                 "tension of the capillary pressure taken at the wall temperature", fontsize=10.5, x=0.02,
                 ha="left", color=TEXT)
    png = png or os.path.join(HERE, "..", "..", "docs", "img", "keyhole_drill_sigmaT.png")
    fig.savefig(png, dpi=140, facecolor="white")
    print("wrote", os.path.normpath(png), f"({len(runs)} runs)")


def figure_rays(out_dir, png=None):
    """Step 2f: the column deposit against the solver's ray tracer (constant sigma, extrapolated
    surface temperature, float64): depth against time (a) at 20 GW/m^2, 3.33 um and (b) at
    10 GW/m^2, 2.5 um; at 20 GW/m^2, (c) the share of the absorbed power that lands on the
    bottom and (d) the bottom's temperature against the depth (median per 5 um)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    TEXT, MUTED, GRID = "#191919", "#666666", "#e4e3df"
    BEAM = {"column": ("#257de0", "column deposit (steps 2d, 2e)"),
            "rays-fixed": ("#f47230", "rays, the column runs' absorbed power"),
            "rays": ("#00b894", "rays, physical absorption (flat plate absorbs I)")}
    runs = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "drill_I*.json"))):
        info = json.load(open(p))
        if (abs(info["radius"] - 30e-6) > 1e-9 or info["h_order"] != 1 or info["surface_T"] != "extrapolated"
                or info.get("sigma_T") or info.get("sigma_scale", 1.0) != 1.0
                or info.get("dtype", "float64") != "float64" or not info["log"]):
            continue
        runs[(int(round(info["I"] / 1e9)), round(info["dx"] * 1e6, 2), info.get("beam", "column"))] = info

    def binned(info, key):
        d = 1e6 * np.array([r["depth"] for r in info["log"]])
        v = np.array([r.get(key, np.nan) for r in info["log"]], float)
        edges = np.arange(0.0, 62.5, 5.0)
        mid, med = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (d >= lo) & (d < hi) & np.isfinite(v)
            if sel.sum() >= 3:
                mid.append(0.5 * (lo + hi))
                med.append(np.median(v[sel]))
        return mid, med

    def style(ax):
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)

    def labels(ax, x, y, title):
        ax.set_xlabel(x, fontsize=8.5, color=TEXT)
        ax.set_ylabel(y, fontsize=8.5, color=TEXT)
        ax.set_title(title, fontsize=9.5, loc="left", color=TEXT)

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
    (ax_a, ax_b), (ax_c, ax_d) = axs
    for (I_gw, dxu, beam), info in runs.items():
        c = BEAM[beam][0]
        t = 1e6 * np.array([r["t"] for r in info["log"]])
        d = 1e6 * np.array([r["depth"] for r in info["log"]])
        if (I_gw, dxu) == (20, 3.33):
            ax_a.plot(t, d, color=c, lw=1.6)
            for ax, key, scale in ((ax_c, "power_bottom", 100.0), (ax_d, "T_bottom", 1.0)):
                mid, med = binned(info, key)
                ax.plot(mid, np.asarray(med) * scale, "o-", color=c, lw=1.6, ms=5)
        elif (I_gw, dxu) == (10, 2.5):
            ax_b.plot(t, d, color=c, lw=1.6)
    for ax, t_end in ((ax_a, 81), (ax_b, 121)):
        for k, lab in ((1, "a = 30 µm (beam radius)"), (2, "2 a")):
            ax.axhline(30.0 * k, color=MUTED, lw=0.7, ls=":")
            ax.text(1.0, 30.0 * k + 0.8, lab, fontsize=7.5, color=MUTED)
        ax.set_xlim(0, t_end)
        ax.set_ylim(0, 64)
    labels(ax_a, "time [µs]", "hole depth [µm]", "(a) depth, 20 GW/m² (3.33 µm cells)")
    labels(ax_b, "time [µs]", "hole depth [µm]", "(b) depth, 10 GW/m² (2.5 µm cells)")
    ax_c.set_xlim(0, 62)
    ax_c.set_ylim(0, 105)
    labels(ax_c, "hole depth [µm]", "absorbed power landing on the bottom [%]",
           "(c) power within a/6 of the deepest point, 20 GW/m² (median per 5 µm)")
    ax_d.set_xlim(0, 62)
    labels(ax_d, "hole depth [µm]", "bottom surface temperature [°C]",
           "(d) the bottom's temperature, 20 GW/m² (median per 5 µm)")
    handles = [Line2D([], [], color=c, lw=2.0, label=lab) for c, lab in BEAM.values()]
    ax_a.legend(handles=handles, fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93),
                labelcolor=TEXT)
    for ax in axs.flat:
        style(ax)
    fig.suptitle("Keyhole v1.1 diagnosis, step 2f: the stationary top-hat beam of step 2d absorbed by the\n"
                 "solver's ray tracer (Fresnel, multiple reflections) instead of the column deposit",
                 fontsize=10.5, x=0.02, ha="left", color=TEXT)
    png = png or os.path.join(HERE, "..", "..", "docs", "img", "keyhole_drill_rays.png")
    fig.savefig(png, dpi=140, facecolor="white")
    print("wrote", os.path.normpath(png), f"({len(runs)} runs)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["run", "table", "reference", "figure", "figure-sigma", "figure-rays"])
    ap.add_argument("--dx", type=float, default=2.5e-6)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--I", type=float, default=10e9, help="absorbed intensity inside the top-hat [W/m^2]")
    ap.add_argument("--radius", type=float, default=30e-6, help="top-hat radius a [m]")
    ap.add_argument("--margin", type=float, default=35e-6, help="metal beyond the beam on each side [m]")
    ap.add_argument("--metal", type=float, default=110e-6, help="plate thickness [m]")
    ap.add_argument("--gas", type=float, default=30e-6, help="gas above the plate [m]")
    ap.add_argument("--t-end", type=float, default=80e-6)
    ap.add_argument("--stop-depth", type=float, default=60e-6, help="stop once the hole is this deep [m]")
    ap.add_argument("--log-every", type=float, default=0.5e-6)
    ap.add_argument("--surface-T", default="extrapolated", choices=["cell", "extrapolated"])
    ap.add_argument("--h-order", type=int, default=1, choices=[1, 2])
    ap.add_argument("--smagorinsky", type=float, default=0.15)
    ap.add_argument("--sigma-scale", type=float, default=1.0,
                    help="surface tension (the capillary pressure, not the Marangoni slope) times this: a test of the capillary limit")
    ap.add_argument("--sigma-T", action="store_true",
                    help="surface tension of the capillary pressure at the surface temperature (FreeSurfaceMeltPool.sigma_T)")
    ap.add_argument("--beam", default="column", choices=["column", "rays", "rays-fixed"],
                    help="column: all of I into the top metal of each column; rays: the solver's ray tracer "
                         "(Fresnel, reflections), a flat plate absorbing I; rays-fixed: the rays rescaled to the "
                         "column runs' absorbed power (step 2f)")
    ap.add_argument("--ray-every", type=int, default=10, help="steps between ray traces (as keyhole_ti64.py)")
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--redo", action="store_true", help="rerun a run that has already finished")
    args = ap.parse_args()
    if args.what == "run":
        run(args)
    elif args.what == "table":
        table(args.out)
    elif args.what == "figure":
        figure(args.out)
    elif args.what == "figure-sigma":
        figure_sigma(args.out)
    elif args.what == "figure-rays":
        figure_rays(args.out)
    else:                                  # the model alone, for the intensities of the runs
        e_of_T = e_table()
        p_cap = 2.0 * D["sigma_N_m"] / args.radius
        print(f"a {args.radius * 1e6:g} um, capillary 2 sigma / a {p_cap / 1e5:.2f} bar")
        st = sigma_T_defaults()
        p_cap_T = lambda T: 2.0 * sigma_at(T, st) / args.radius     # noqa: E731
        for I in (10e9, 20e9, 40e9):
            for pc, name in ((0.0, ""), (p_cap, " (capillary)"), (p_cap_T, " (capillary, sigma(T_s))")):
                T, (v, v_ej, v_ev, uB, _) = solve_reference(I, args.radius, e_of_T, p_cap=pc)
                print(f"I {I / 1e9:4.0f} GW/m^2{name:26s}: T_s {T:6.0f} C  "
                      f"sigma {sigma_at(T, st) if callable(pc) else D['sigma_N_m']:.3f} N/m  "
                      f"p_r {recoil(T) / 1e5:6.2f} bar  u_B {uB:5.1f} m/s  v {v:5.2f} m/s (ejection {v_ej:.2f}, "
                      f"evaporation {v_ev:.3f})  evaporation {q_evap(T) / I:.2f} of I")


if __name__ == "__main__":
    main()
