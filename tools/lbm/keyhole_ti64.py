"""Keyhole stage 2: single tracks on bare Ti-6Al-4V with the free-surface melt pool, ray-traced
laser (Fresnel, multiple reflections) and bubble pressures, against the operando X-ray keyhole
depths of Cunningham et al., Science 363 (2019) 849 (as compiled by Gan et al. 2021,
benchmarks/literature/data/gan2021_keyhole_xray.json).

Physics: Gan et al.'s Ti-6Al-4V property set (benchmarks/literature/ti64_material.py; ``--props
mohr2020`` swaps in the liquid properties measured by Mohr et al. 2020, benchmarks/literature/ti64/); recoil
0.54 p_sat (pure Ti; ``--vapour alloy``: Ti, Al and V by Raoult's law, ``--gamma-al`` the Al
activity), evaporation cooling, Marangoni (-2.6e-4 N/(m K)), radiation (0.3), gravity, heat
carried with the lattice mass. Laser: 1/e^2 radius 47.5 um, rays every ``--ray-every`` steps,
flat-melt absorptivity 0.26 (k = n). Bubbles: isothermal ideal gas, ambient pressure at
pinch-off, updated every ``--bubble-every`` steps. ``--jets F``: the vapour thrown off each hot
wall pushes the wall it reaches with F times the emitting cell's recoil force (VapourJets; off
by default). Time step dt = dx / (250 m/s): lattice Mach
0.1 at 25 m/s, the speeds recoil reaches at the keyhole wall, and room for recoil pressures up to
~80 atm (wall temperatures to ~5,100 C) within the lattice's density-jump cap. With dx / (100
m/s) the cap and the speed limiter act in hundreds of cells and the keyhole sprays into
fragments (5 um CPU check).

Cases (r0 = 47.5 um; measured depth, Gan's Ke):
  T1 129.4 W 0.4 m/s (85 um, Ke 5.8)    T2 209.3 W 1.1 m/s (79 um, Ke 4.2)
  T3 260.2 W 0.6 m/s (169 um, Ke 10.9)  T4 312.5 W 0.9 m/s (172 um, Ke 9.8)
  T5 364.8 W 0.7 m/s (257 um, Ke 15.1)  T6 468.0 W 0.7 m/s (351 um, Ke 20.7)

Closed keyholes (``--scenario``):
  track     a straight track, the laser switched off abruptly at its end (skywriting) and the
            closing keyhole followed for ``--cool`` (default);
  ramp      the same with the power ramped linearly to zero over the last ``--ramp`` of track;
  turn      a galvanometer turn point (Martin et al., Nat. Commun. 10 (2019) 1987): deceleration
            at ``--accel``, a ``--hatch`` shift, acceleration back, at constant power;
  turn-ke   the same turn with the power lowered as the beam slows to keep Gan's keyhole number
            constant (floored at 20 % so the pool stays molten): a mitigation schedule.
Martin et al.'s turn cases: M100, M200, M300 (W) at 1.0 m/s with a 50 um beam (r0 25 um) on
Ti-6Al-4V; they saw pores at all powers with constant power, none with power modulation.

Fusion-zone cases (Cook and Ritchie 2023, r0 71 um, bare plate, cross-sections): C5 240 W
0.6 m/s, C6 300 W 0.6 m/s, C10 120 W 0.15 m/s, C11 360 W 0.6 m/s (fusion depth 148, 204, 181,
253 um from the final surface). The run's peak temperatures (``_final.npz``) give the fusion zone;
tools/lbm/fusion_zone_check.py compares it.

A stationary spot (``--scenario spot``, the default for NSPOT): the beam held still for
``--dwell`` on a square plate 2 ``--half-width`` across (default 500 um, 300 um thick). NSPOT is
NIST mds2-2525's shot: 102 W for 2.0 ms, r0 61.25 um; measured absorptance 0.323 before the
keyhole opens (0-0.7 ms; the flat-surface value --props measured takes, so not a test) and
0.652 +/- 0.063 at 1.5-2.0 ms, keyhole open from 0.85 ms, X-ray depth 80 +/- 24 um at 0.92-1.48
ms and 116 +/- 25 um at 1.5-2.0 ms. The second window tests the absorption of a deep, narrow
keyhole with no scan; tools/lbm/nist_spot_check.py compares a run with these windows.

Every ``--every`` steps a line of diagnostics is appended to the JSON (keyhole depth, front-wall
tangent, opening, absorbed fraction, bounces, where the absorbed power lands (``power_*``:
shares by depth quarter ahead of and behind the deepest point and on the rim, and ``T_abs_*``:
the temperature there; tpmsfem.process.keyhole.power_landing), bubbles, peak temperature and
speed, limiter and recoil-cap counts), and a centreline section (fill, temperature) to the NPZ.
A checkpoint is written every ``--checkpoint`` minutes; rerunning the same command resumes from
it.

    python tools/lbm/keyhole_ti64.py T3 --dx 2.5e-6          # GPU (CuPy): set TPMSFEM_BACKEND=cupy
    python tools/lbm/keyhole_ti64.py T3 --dx 5e-6 --track 150e-6   # small CPU check
    python tools/lbm/keyhole_ti64.py M200 --scenario turn             # Martin turn point
    python tools/lbm/keyhole_ti64.py T3 --scenario ramp --ramp 100e-6
    python tools/lbm/keyhole_ti64.py NSPOT --props measured --vapour alloy --k-over-n 0.5 --surface-T extrapolated
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "benchmarks", "literature"))
import ti64_material as TM  # noqa: E402

import tpmsfem as tf  # noqa: E402
from tpmsfem.backend import asnumpy  # noqa: E402
from tpmsfem.process import Laser, ScanVector  # noqa: E402
from tpmsfem.process.freesurface import FreeSurfaceMeltPool  # noqa: E402
from tpmsfem.process import defects as DF  # noqa: E402
from tpmsfem.process.keyhole import (BubbleModel, RayTracer, VapourJets, keyhole_metrics, melt_diagnostics,  # noqa: E402
                                     power_landing)
from tpmsfem.process.scanpath import ramp_down, turn_point  # noqa: E402
from runfiles import read_json, resume, savez, write_json  # noqa: E402
from snapshots import Snapshots  # noqa: E402
from tpmsfem.process.powder import rain_powder, voxelise  # noqa: E402

DATA = os.path.join(HERE, "..", "..", "benchmarks", "literature", "data", "gan2021_keyhole_xray.json")
CASES = {"T1": (129.36, 0.4), "T2": (209.302, 1.1), "T3": (260.174, 0.6), "T4": (312.5, 0.9),
         "T5": (364.826, 0.7), "T6": (468.023, 0.7)}
MARTIN = {"M100": (100.0, 1.0), "M200": (200.0, 1.0), "M300": (300.0, 1.0)}     # 50 um beam, turn points
# Zhang et al., IJHMT 250 (2025) 127279: X-ray keyhole depths (mean +/- sd, stable period) on bare
# plates; Z200 is NIST mds2-2525's scan, whose measured absorptance is 0.495 (benchmarks/literature/ti64/)
ZHANG = {"Z200": (200.0, 0.7, 60e-6, 55e-6, 5e-6, 0.50), "Z196": (196.0, 1.0, 50e-6, 72e-6, 3e-6, None)}
# NIST mds2-2525's stationary spot (Simonds et al. 2022): 102 W for 2.0 ms on a bare plate, 1/e^2
# diameter 122.5 um; measured absorptance 0.323 +/- 0.026 before the keyhole opens (0-0.7 ms) and
# 0.652 +/- 0.063 at 1.5-2.0 ms; keyhole open from 0.85 ms; X-ray depth 116 +/- 25 um at 1.5-2.0 ms
# (benchmarks/literature/ti64/nist_mds2525_xray.py). (P, r0, dwell, depth, sd, absorptance)
SPOT = {"NSPOT": (102.0, 61.25e-6, 2.0e-3, 116e-6, 25e-6, 0.652)}
# Cook and Ritchie, Opt. Laser Technol. 162 (2023) 109247: keyhole-mode single tracks on a bare
# Ti-6Al-4V plate, fusion zone and HAZ measured on cross-sections from the FINAL surface (their
# Table 1); 1/e^2 radius 71 um at the plate surface. (P W, v m/s, fusion depth, fusion width, HAZ
# depth, HAZ width [m]). A test of the fusion zone, not of the keyhole depth (tools/lbm/fusion_zone_check.py)
COOK = {"C5": (240.0, 0.6, 148.1e-6, 211.3e-6, 169.3e-6, 263.5e-6),
        "C6": (300.0, 0.6, 204.0e-6, 247.0e-6, 217.9e-6, 310.2e-6),
        "C10": (120.0, 0.15, 181.2e-6, 235.6e-6, 204.0e-6, 305.1e-6),
        "C11": (360.0, 0.6, 252.9e-6, 236.0e-6, 278.1e-6, 331.2e-6)}
R0_COOK = 71e-6
R0 = 47.5e-6
R0_MARTIN = 25e-6


def ke_steady(P, v, r0, T0=25.0):
    """Gan et al.'s keyhole number of a steady track on Ti-6Al-4V (liquid properties)."""
    d = TM.GAN2021
    kw = dict(eta_min=d["eta_min"], rho=d["rho_liquid"], cp=830.0, alpha=33.4 / (d["rho_liquid"] * 830.0),
              T_l=d["T_liquidus_K"] - 273.15, T0=T0)
    return float(DF.keyhole_state(P, v, r0, **kw)["Ke"]), kw


def measured(P, v):
    for r in json.load(open(DATA))["rows"]:
        if r["material"] == "Ti-6Al-4V" and abs(r["P_W"] - P) < 0.05 and abs(r["v_m_s"] - v) < 1e-6 and r["r0_m"] == R0:
            return r
    raise KeyError((P, v))


def build(args):
    if args.backend:
        tf.set_backend(args.backend)
    if args.case in CASES:
        P, v = CASES[args.case]
    elif args.case in ZHANG:
        P, v = ZHANG[args.case][:2]
        args.r0 = args.r0 or ZHANG[args.case][2]
    elif args.case in MARTIN:
        P, v = MARTIN[args.case]
    elif args.case in COOK:
        P, v = COOK[args.case][:2]
        args.r0 = args.r0 or R0_COOK
    elif args.case in SPOT:
        P, v = SPOT[args.case][0], 0.0
        args.r0 = args.r0 or SPOT[args.case][1]
        args.dwell = args.dwell or SPOT[args.case][2]
    else:
        P, v = args.P, args.v
    r0 = args.r0 or (R0_MARTIN if args.case in MARTIN else R0)
    scen = args.scenario or ("turn" if args.case in MARTIN else "spot" if args.case in SPOT else "track")
    if scen == "spot":
        v = 0.0
        args.dwell = args.dwell or 2.0e-3
    meas = measured(P, v) if args.case in CASES else None
    if args.case in ZHANG:
        z = ZHANG[args.case]
        meas = dict(e_m=z[3], e_sd_m=z[4], eta=z[5], source="Zhang et al. 2025 (X-ray)")
    if args.case in SPOT:
        z = SPOT[args.case]
        meas = dict(e_m=z[3], e_sd_m=z[4], eta=z[5], source="NIST mds2-2525 stationary spot (X-ray, absorptance)")
    fusion = None
    if args.case in COOK:                        # a fusion-zone case: no measured keyhole depth
        c = COOK[args.case]
        fusion = dict(measured_fusion_depth=c[2], measured_fusion_width=c[3], measured_haz_depth=c[4],
                      measured_haz_width=c[5], measured_source="Cook and Ritchie 2023 (cross-sections, "
                      "from the final surface)", T_haz_K=1280.0)
        if args.half_width is None:              # HAZ up to 330 um wide
            args.half_width = 250e-6
    if meas is None and scen == "spot":
        sys.exit("--scenario spot needs a case with a measured depth (NSPOT)")
    e_exp = (meas["e_m"] if meas else fusion["measured_fusion_depth"] if fusion
             else float(DF.keyhole_depth(ke_steady(P, v, r0)[0], r0)))
    dx = args.dx
    turn = scen.startswith("turn")
    accel = args.accel
    T_dec = v / accel
    if turn:                                     # full speed, deceleration to the reversal, and back
        run_len = args.approach * v + 0.5 * v * T_dec
        back_len = 0.5 * v * T_dec + args.depart * v   # the return leg: acceleration, then full speed
        # the domain holds both legs with ``lead`` clear of the wall at the start of the approach
        # and at the end of the return (which is longer when depart > approach)
        lx = args.lead + max(run_len, back_len) + args.tail
        e_exp = 2.0 * e_exp                      # the keyhole deepens in the turn
    elif scen == "spot":                         # a square plate centred on the beam
        if args.half_width is None:              # the pool of a 2 ms dwell reaches ~150-200 um
            args.half_width = 250e-6
        lx = 2 * args.half_width
    else:
        lx = args.lead + args.track + args.tail
    if args.half_width is None:                  # 3 radii + 30 um either side of the track(s)
        args.half_width = max(100e-6, 3.0 * r0 + 30e-6) if args.case in MARTIN else 150e-6
    if args.plate is None and turn:              # Martin et al.: 500 um plates; 400 um holds the turn keyhole
        args.plate = 400e-6
    if args.plate is None and scen == "spot":    # room below a keyhole that may overshoot 151 um
        args.plate = 300e-6
    plate = args.plate or max(250e-6, 1.5 * e_exp + 80e-6)
    if args.gas is None:                         # melt piles up at the reversal: 50 um was reached at M200
        args.gas = 150e-6 if turn else 50e-6
    ly = 2 * args.half_width + (args.hatch if turn else 0.0)
    layer = args.powder_layer or 0.0
    n = (int(round(lx / dx)) + 2, int(round(ly / dx)) + 2, int(round((plate + layer + args.gas) / dx)) + 2)
    npl = int(round(plate / dx))
    metal = np.zeros(n)
    metal[1:-1, 1:-1, 1:npl + 1] = 1.0
    bed = None
    if layer > 0.0:                              # a powder layer on the plate (Ti-6Al-4V, 15-45 um)
        bed = rain_powder((dx, dx + lx, dx, dx + ly), (npl + 1) * dx, layer, seed=args.seed)
        bed_fill, bed_label = voxelise(bed, dx, n, labels=True)
        bed_label[:, :, :npl + 1] = -1           # the plate is dense metal
        metal = np.maximum(metal, bed_fill)
    d = TM.property_set(args.props)
    dt = args.dt or dx / 250.0
    ev = TM.evaporation(d, args.vapour, args.gamma_al)
    from tpmsfem.process.freesurface import ArrheniusViscosity
    visc_model = ArrheniusViscosity() if getattr(args, "mu_T", False) else None
    md = FreeSurfaceMeltPool(TM.material(d), dx, metal, dt=dt, viscosity=d["viscosity_Pa_s"], sigma=d["sigma_N_m"],
                             mushy_C=1e9, T0=25.0, T_max=9000.0, dsigma_dT=d["dsigma_dT"], evaporation=ev,
                             recoil_factor=0.54, emissivity=d["emissivity"], energy_transport="lbm",
                             dtype=np.dtype(args.dtype).type,
                             thermal_expansion=getattr(args, "buoyancy", 0.0),
                             viscosity_model=visc_model,
                             evap_mass_loss=getattr(args, "evap_mass_loss", False),
                             contact_angle=getattr(args, "contact_angle", None),
                             heat_window=getattr(args, "heat_window", False),
                             record_solidification=getattr(args, "record_solidification", False),
                             track_composition=getattr(args, "track_composition", False))
    tilt_rad = tuple(np.deg2rad(float(v)) for v in getattr(args, "beam_tilt", "0,0").split(","))
    md.rays = RayTracer(A0=args.A0 or d["eta_min"], k_over_n=args.k_over_n,
                        profile=getattr(args, "beam_profile", "gaussian"),
                        ring_fraction=getattr(args, "ring_fraction", 0.0),
                        defocus=getattr(args, "defocus", 0.0),
                        rayleigh=getattr(args, "rayleigh", 0.0),
                        tilt=tilt_rad,
                        plume_k=getattr(args, "plume_k", 0.0))
    md.ray_every = args.ray_every
    if args.jets > 0.0:                          # the vapour of one wall pushing the walls it reaches
        md.jets = VapourJets(factor=args.jets)
        md.jet_every = args.jet_every
    if not args.no_bubbles:
        inert = getattr(args, "bubble_inert", 1.0)
        md.bubbles = BubbleModel(gamma=1.0, open_sides=bed is not None,
                                 evaporation=ev if inert < 1.0 else None, inert_fraction=inert)
        md.bubble_every = args.bubble_every
    if args.recoil_cap is not None:
        md.recoil_cap = args.recoil_cap
    md.lbm.smagorinsky = args.smagorinsky
    md.surface_T = args.surface_T
    md.sigma_T = args.sigma_T
    md.lbm.h_order = args.h_order
    if getattr(args, "record_solidification", False):
        md.solidification_every = 5
    powder_info = {}
    if bed is not None and args.powder_k > 0:    # point-like particle contacts (see FreeSurfaceMeltPool.set_powder)
        c, k, k1 = md.set_powder(bed_label, target=args.powder_k)
        powder_info = dict(powder_k=args.powder_k, powder_contact=c, powder_k_eff=k, powder_k_uncorrected=k1)
        print(f"powder contacts: factor {c:.4f}, bed conductivity {k:.3f} of the solid (uncorrected {k1:.3f})",
              flush=True)
    y = dx + 0.5 * ly
    x0 = dx + args.lead
    extra = {}
    if scen == "track":
        path = [ScanVector(x0, y, x0 + args.track, y, v)]
        extra.update(x_start=x0, x_end=x0 + args.track)
    elif scen == "spot":                         # the beam stays put for the dwell (1 nm: a finite segment)
        x0 = dx + 0.5 * lx
        path = [ScanVector(x0, y, x0 + 1e-9, y, 1e-9 / args.dwell)]
        extra.update(dwell=args.dwell, x_spot=x0, measured_depth_sd=meas["e_sd_m"],
                     measured_windows=dict(flat_absorptance=dict(t_ms=[0.0, 0.7], eta=0.323, sd=0.026),
                                           keyhole_onset_ms=0.85,
                                           early=dict(t_ms=[0.92, 1.48], depth_um=80.0, sd=24.0),
                                           late=dict(t_ms=[1.5, 2.0], depth_um=116.0, sd=25.0,
                                                     eta=0.652, eta_sd=0.063)))
    elif scen == "ramp":
        path = ramp_down(x0, y, x0 + args.track, y, v, P, args.ramp, n=20)
        extra.update(ramp=args.ramp)
    elif turn:
        y = dx + args.half_width                  # first track; the return track is a hatch higher
        x_turn = x0 + max(run_len, back_len)      # the return ends at x0 or later
        x0 = x_turn - run_len
        power = None
        if scen == "turn-ke":
            Ke0, kw = ke_steady(P, v, r0)
            floor = 0.2 * P
            power = lambda t, vv: float(np.clip(DF.keyhole_power(Ke0, max(vv, 1e-3), r0, **kw), floor, P))  # noqa: E731
            extra.update(Ke_target=Ke0)
        path, t_start = turn_point(x_turn, y, v, args.hatch, accel, approach=args.approach, depart=args.depart,
                                   dt_seg=args.seg_time, power=power)
        extra.update(accel=accel, hatch=args.hatch, x_turn=x_turn, t_turn=-t_start,
                     approach=args.approach, depart=args.depart, y_return=y + args.hatch, x_start=x0,
                     x_end=x_turn - back_len)
    else:
        raise ValueError(scen)
    z_surf = (npl + 1) * dx
    md.z_surface = z_surf
    info = dict(case=args.case, scenario=scen, P=P, v=v, r0=r0, dx=dx, dt=dt, shape=list(n), plate=plate,
                z_surface=z_surf, y=y, measured_depth=meas["e_m"] if meas else None,
                measured_eta=meas["eta"] if meas else None, Ke=ke_steady(P, v, r0)[0] if v > 0 else None,
                dtype=args.dtype,
                surface_T=args.surface_T, h_order=args.h_order, sigma_T=args.sigma_T, **extra)
    if fusion:
        info.update(fusion, T_liquidus_K=d["T_liquidus_K"])
    if bed is not None:                          # depths stay measured from the plate surface
        info.update(powder_layer=layer, particles=int(len(bed.radii)), powder_packing=float(bed.packing_density),
                    seed=args.seed, **powder_info)
    return md, path, Laser(P, 0.0, r0), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--P", type=float)
    ap.add_argument("--v", type=float)
    ap.add_argument("--r0", type=float, default=None, help="1/e^2 beam radius [m]")
    ap.add_argument("--scenario", default=None, choices=["track", "ramp", "turn", "turn-ke", "spot"],
                    help="default: turn for M cases, spot for NSPOT (a stationary beam), else track")
    ap.add_argument("--dwell", type=float, default=None, help="beam-on time of a spot [s] (NSPOT: 2.0 ms)")
    ap.add_argument("--ramp", type=float, default=100e-6, help="ramp-down length [m] (scenario ramp)")
    ap.add_argument("--accel", type=float, default=1.11e3, help="mirror deceleration [m/s^2] (turns)")
    ap.add_argument("--hatch", type=float, default=50e-6)
    ap.add_argument("--approach", type=float, default=100e-6, help="time at full speed before the turn [s]")
    ap.add_argument("--depart", type=float, default=200e-6, help="time at full speed after the turn [s]")
    ap.add_argument("--seg-time", type=float, default=5e-6, help="time per path segment in turns [s]")
    ap.add_argument("--dx", type=float, default=2.5e-6)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--track", type=float, default=500e-6)
    ap.add_argument("--lead", type=float, default=100e-6)
    ap.add_argument("--tail", type=float, default=150e-6)
    ap.add_argument("--half-width", type=float, default=None, help="[m] default 150 um; 100 um for M cases")
    ap.add_argument("--plate", type=float, default=None)
    ap.add_argument("--powder-layer", type=float, default=0.0, metavar="M",
                    help="a powder layer of this thickness [m] on the plate (0: bare plate)")
    ap.add_argument("--powder-k", type=float, default=0.02, metavar="FRAC",
                    help="conductivity of the unmelted powder bed / solid, set through point-like particle "
                         "contacts (0: every touching face conducts like solid metal, as before)")
    ap.add_argument("--seed", type=int, default=1, help="random seed of the powder layer and of --perturb")
    ap.add_argument("--perturb", type=float, default=0.0, metavar="EPS",
                    help="add random noise of this size to the metal's lattice populations at the start (seeded "
                         "by --seed; results go to *_p<seed>* files): an ensemble of runs shows how much a "
                         "chaotic quantity (the crater after an abrupt turn-off) varies by itself")
    ap.add_argument("--gas", type=float, default=None, help="[m] gas above the plate; default 50 um, 150 um for turns")
    ap.add_argument("--cool", type=float, default=100e-6, help="cooling time after the track [s]")
    ap.add_argument("--every", type=int, default=0, help="diagnostics every N steps (default: 1 us)")
    ap.add_argument("--ray-every", type=int, default=10)
    ap.add_argument("--bubble-every", type=int, default=10)
    ap.add_argument("--k-over-n", type=float, default=1.0)
    ap.add_argument("--recoil-cap", type=float, default=None)
    ap.add_argument("--smagorinsky", type=float, default=0.15, help="sub-grid (LES) constant; 0: off")
    ap.add_argument("--surface-T", default="cell", choices=["cell", "extrapolated"],
                    help="temperature that evaporation and recoil read: the interface cell's mean (v1.0) or the "
                         "near-surface profile extrapolated to the interface; 'extrapolated' adds _sTx to the "
                         "file names")
    ap.add_argument("--h-order", type=int, default=1, choices=[1, 2],
                    help="enthalpy carried with the melt's mass flux: 1 upwind (v1.0), 2 second order with a "
                         "van Leer limiter (FreeSurfaceLBM.h_order); 2 adds _h2 to the file names")
    ap.add_argument("--sigma-T", action="store_true",
                    help="capillary (Laplace) pressure with the surface tension at the temperature the recoil "
                         "reads, sigma + dsigma/dT (T - T_liquidus) (FreeSurfaceMeltPool.sigma_T; v1.0: constant "
                         "sigma); adds _sigT to the file names")
    ap.add_argument("--no-bubbles", action="store_true")
    ap.add_argument("--jets", type=float, default=0.0, metavar="FACTOR",
                    help="vapour jets (tpmsfem.process.keyhole.VapourJets): each hot wall cell's recoil force "
                         "times FACTOR pushes the wall its vapour reaches; 1: a straight jet that stagnates "
                         "there (the upper bound); 0: off (default). Files *_jet<FACTOR>*")
    ap.add_argument("--props", default="gan2021", choices=TM.SETS,
                    help="Ti-6Al-4V property set: gan2021 (v1.0); mohr2020 (Gan's set with the liquid rho, c_p, "
                         "k, sigma and viscosity measured by Mohr et al. 2020); measured (mohr2020 with NIST's "
                         "flat-surface absorptivity 0.32); benchmarks/literature/ti64/")
    ap.add_argument("--A0", type=float, default=None,
                    help="flat-surface absorptivity of the ray tracer (default: the property set's, 0.26 or "
                         "0.32 for --props measured)")
    ap.add_argument("--vapour", default="ti", choices=["ti", "alloy"],
                    help="recoil and evaporation: ti (pure-Ti Clausius-Clapeyron, v1.0) or alloy (Ti, Al and V "
                         "by Raoult's law; ~3x the recoil at 3500 K; benchmarks/literature/ti64/)")
    ap.add_argument("--gamma-al", type=float, default=1.0, metavar="G",
                    help="Al activity coefficient in the melt with --vapour alloy (1: ideal)")
    ap.add_argument("--beam-profile", default="gaussian", choices=["gaussian", "tophat", "ring"],
                    help="laser beam profile for the ray tracer (default: gaussian)")
    ap.add_argument("--ring-fraction", type=float, default=0.0, metavar="F",
                    help="ring power fraction (0..1) for hybrid core+ring Gaussian beam")
    ap.add_argument("--defocus", type=float, default=0.0, metavar="M",
                    help="focal-plane offset above the plate surface [m] (requires --rayleigh > 0)")
    ap.add_argument("--rayleigh", type=float, default=0.0, metavar="M",
                    help="laser Rayleigh length z_R [m] for beam divergence/defocus (0: collimated)")
    ap.add_argument("--beam-tilt", default="0,0", metavar="DX,DY",
                    help="galvo incidence tilt angles (deg_x,deg_y) from vertical -z")
    ap.add_argument("--plume-k", type=float, default=0.0, metavar="INV_M",
                    help="Beer-Lambert vapour-plume attenuation coefficient [1/m] below plate surface (0: off)")
    ap.add_argument("--evap-mass-loss", action="store_true",
                    help="remove Hertz-Knudsen-Langmuir evaporated mass from interface cells")
    ap.add_argument("--bubble-inert", type=float, default=1.0, metavar="FRAC",
                    help="non-condensable shielding-gas fraction in pinched-off hot bubbles (<1 enables vapour condensation)")
    ap.add_argument("--buoyancy", type=float, default=0.0, metavar="BETA",
                    help="Boussinesq thermal expansion coefficient [1/K] for liquid buoyancy (e.g. 1.1e-4; 0: off)")
    ap.add_argument("--mu-T", action="store_true",
                    help="temperature-dependent Arrhenius liquid viscosity mu(T)")
    ap.add_argument("--contact-angle", type=float, default=None, metavar="DEG",
                    help="wetting contact angle [deg] at walls/obstacles (None: neutral 90 deg mirror)")
    ap.add_argument("--heat-window", action="store_true",
                    help="restrict heat conduction/enthalpy updates to thermally active bounding box")
    ap.add_argument("--record-solidification", action="store_true",
                    help="record G, R, cooling rate and growth direction at liquidus crossings")
    ap.add_argument("--track-composition", action="store_true",
                    help="track volatile-element (Al) compositional depletion in molten metal (requires --vapour alloy)")
    ap.add_argument("--jet-every", type=int, default=10, help="steps between vapour-jet updates")
    ap.add_argument("--checkpoint", type=float, default=20.0, help="minutes between checkpoints")
    ap.add_argument("--redo", action="store_true", help="rerun a case that has already finished")
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"],
                    help="float32: several times faster on GeForce GPUs; results go to *_f32* files")
    ap.add_argument("--profile", type=int, default=0, metavar="N",
                    help="time N steps (after 30 warm-up steps), print where the time goes, and exit")
    ap.add_argument("--window", action="store_true",
                    help="run the flow only in a box around the hot metal and the beam (heat everywhere): "
                         "2-3x faster when the melt fills a small part of the domain")
    ap.add_argument("--snapshots", type=float, default=0.0, metavar="US",
                    help="write the whole 3-D domain every US microseconds to <tag>_snap/ (0: off), for "
                         "ParaView movies; about 10 MB per snapshot for a turn run")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--label", default="", help="appended to the run's file names (e.g. box-size studies)")
    ap.add_argument("--out", default=os.path.join(HERE, "keyhole_runs"))
    args = ap.parse_args()
    md, path, laser, info = build(args)
    md.window = args.window
    info["window"] = args.window
    os.makedirs(args.out, exist_ok=True)
    tag = (f"{args.case}_dx{args.dx * 1e6:g}um" if info["scenario"] in ("track", "spot")
           else f"{args.case}_{info['scenario']}_dx{args.dx * 1e6:g}um")
    if args.powder_layer:
        tag += f"_powder{args.powder_layer * 1e6:g}um"
        if args.powder_k > 0:                    # with point-like contacts (runs before them: no suffix)
            tag += f"_k{100 * args.powder_k:g}"
    if args.surface_T == "extrapolated":         # never resumes or overwrites a v1.0-physics run
        tag += "_sTx"
    if args.h_order == 2:
        tag += "_h2"
    if args.sigma_T:
        tag += "_sigT"
    if args.jets > 0.0:
        tag += f"_jet{args.jets:g}"
        info.update(jets=args.jets, jet_every=args.jet_every)
    if args.vapour == "alloy":
        tag += "_vapAlloy" + (f"G{args.gamma_al:g}" if args.gamma_al != 1.0 else "")
        info.update(vapour="alloy", gamma_al=args.gamma_al)
    if args.props != "gan2021":
        tag += f"_{args.props}"
        info["props"] = args.props
    if args.A0:
        tag += f"_A0{args.A0:g}"
        info["A0"] = args.A0
    if args.k_over_n != 1.0:
        tag += f"_kn{args.k_over_n:g}"
        info["k_over_n"] = args.k_over_n
    if args.beam_profile != "gaussian" or args.ring_fraction > 0.0:
        tag += f"_{args.beam_profile}" + (f"R{args.ring_fraction:g}" if args.ring_fraction > 0.0 else "")
        info.update(beam_profile=args.beam_profile, ring_fraction=args.ring_fraction)
    if args.rayleigh > 0.0:
        tag += f"_df{args.defocus * 1e6:g}um"
        info.update(defocus=args.defocus, rayleigh=args.rayleigh)
    if args.beam_tilt != "0,0":
        tag += f"_tilt{args.beam_tilt.replace(',', '_')}"
        info["beam_tilt_deg"] = args.beam_tilt
    if args.plume_k > 0.0:
        tag += f"_plume{args.plume_k:g}"
        info["plume_k"] = args.plume_k
    if args.evap_mass_loss:
        tag += "_evapM"
        info["evap_mass_loss"] = True
    if args.bubble_inert < 1.0:
        tag += f"_bInert{args.bubble_inert:g}"
        info["bubble_inert"] = args.bubble_inert
    if args.buoyancy != 0.0:
        tag += "_buoy"
        info["buoyancy"] = args.buoyancy
    if args.mu_T:
        tag += "_muT"
        info["mu_T"] = True
    if args.contact_angle is not None:
        tag += f"_ca{args.contact_angle:g}"
        info["contact_angle_deg"] = args.contact_angle
    if args.heat_window:
        info["heat_window"] = True
    if args.record_solidification:
        info["record_solidification"] = True
    if args.label:
        tag += f"_{args.label}"
    if args.perturb:
        tag += f"_p{args.seed}"
        xp = md.xp
        rng = np.random.default_rng(args.seed)
        noise = xp.asarray(rng.standard_normal(md.lbm.f.shape).astype(np.dtype(args.dtype)))
        metal = md.metal()[None]
        md.lbm.f = (md.lbm.f + xp.where(metal, args.perturb * noise, 0.0)).astype(md.lbm.f.dtype)
        info.update(perturb=args.perturb, seed=args.seed)
    if args.dtype == "float32":
        tag += "_f32"
    if args.profile:
        from lbm_profile import profile, report
        r = profile(md, laser, path, args.profile)
        report(r)
        json.dump(dict(case=tag, window=args.window, **r),
                  open(os.path.join(args.out, f"{tag}{'_window' if args.window else ''}_profile.json"), "w"), indent=1)
        return
    js, npz, ck = (os.path.join(args.out, f"{tag}{s}") for s in (".json", "_sections.npz", "_checkpoint.npz"))
    if not args.redo and not os.path.exists(ck) and read_json(js).get("finished"):
        print(f"{tag}: already finished ({js}); --redo to run it again", flush=True)
        return
    log, sections = [], []
    if os.path.exists(ck) and os.path.exists(js):
        old = read_json(js).get("shape")
        if old is not None and list(old) != list(info["shape"]):
            sys.exit(f"{tag}: the checkpoint is for a {old} domain, this script now builds {info['shape']}. "
                     f"Move {ck} away (or delete it) to start again with the new domain.")
    if os.path.exists(ck) and resume(md, ck):
        if os.path.exists(js):
            log = read_json(js).get("log", [])
        if os.path.exists(npz):
            z = np.load(npz)
            sections = [(float(t), z["fill"][i], z["T"][i]) + ((z["fill_return"][i], z["T_return"][i])
                                                                  if "fill_return" in z.files else ())
                        for i, t in enumerate(z["t"])]
        print(f"resumed at t = {md.t * 1e6:.1f} us", flush=True)
    every = args.every or max(1, int(round(1e-6 / info["dt"])))
    snaps = Snapshots(os.path.join(args.out, f"{tag}_snap"), args.snapshots * 1e-6, md.t)
    info["snapshot_interval_us"] = args.snapshots or None
    jc = int(round(info["y"] / info["dx"]))
    jr = int(round(info["y_return"] / info["dx"])) if "y_return" in info else None   # turns: the return track
    t_wall = [time.time(), time.time()]

    def save():
        info.update(log=log, finished=False)
        write_json(info, js)
        if sections:
            ret = {}
            if all(len(s) == 5 for s in sections):
                ret = dict(fill_return=np.stack([s[3] for s in sections]), T_return=np.stack([s[4] for s in sections]))
            savez(npz, t=np.array([s[0] for s in sections]),
                                fill=np.stack([s[1] for s in sections]), T=np.stack([s[2] for s in sections]), **ret)

    # keep the last ray trace's absorbed power density for the landing diagnostics (a closure,
    # not an array on md: the active window copies md's full-size arrays)
    ray_q = {}
    trace = md._ray_source

    def ray_source(x_l, y_l, power, radius):
        ray_q["q"] = trace(x_l, y_l, power, radius)
        return ray_q["q"]
    md._ray_source = ray_source
    last = {}

    def cb(m, t, x_l, y_l):
        row = dict(t=t, x_l=x_l, laser_on=x_l is not None)
        if x_l is not None:
            moved = x_l - last["x"] if last else 0.0
            direction = float(np.sign(moved)) if moved else last.get("dir", 1.0)
            last.update(x=x_l, y=y_l, dir=direction)
            row.update(keyhole_metrics(m, x_l, y_l, info["r0"], info["z_surface"]))
            row.update({f"ray_{k}": v for k, v in m.ray_stats.items()})
            if m.jets is not None:
                row.update({f"jet_{k}": v for k, v in m.jet_stats.items()})
            if "q" in ray_q:                     # where the absorbed power lands
                row.update(power_landing(m, ray_q["q"], x_l, info["z_surface"], row["depth"], row["x_bottom"],
                                         direction))
        elif last:                                   # laser off: follow the closing keyhole where the beam stopped
            row.update(keyhole_metrics(m, last["x"], last["y"], info["r0"], info["z_surface"]))
            row["x_last"] = last["x"]
        if m.bubbles is not None:
            row["bubbles"] = [dict(volume_um3=b["volume"] * (m.dx * 1e6) ** 3, pressure=b["pressure"],
                                   centroid_um=[c * m.dx * 1e6 for c in b["centroid"]],
                                   depth_um=1e6 * info["z_surface"] - b["centroid"][2] * m.dx * 1e6,
                                   T_wall_max=b["T_wall_max"], frozen=b["frozen"], pore=b["pore"])
                              for b in m.bubbles.bubbles]
            row["bubbles_formed"], row["bubbles_released"] = m.bubbles.formed, m.bubbles.released
        row.update(melt_diagnostics(m))          # T_max over metal; u_max of the pool, droplets apart
        row.update(limited=int(m.lbm.limited), recoil_clipped=int(m.recoil_clipped),
                   mass=float(m.lbm.total_mass()), wall_s=time.time() - t_wall[0])
        log.append(row)
        # the section's temperature only where there is metal (emptied cells keep a stale T): NaN elsewhere
        metal = m.metal()
        sec = (t,)
        for j in ((jc,) if jr is None else (jc, jr)):
            T_sec = np.where(asnumpy(metal[:, j, :]), asnumpy(m.T[:, j, :]), np.nan)
            sec += (asnumpy(m.lbm.fill[:, j, :]).astype(np.float16), T_sec.astype(np.float16))
        sections.append(sec)
        snaps(m, t)
        if len(log) % 10 == 0:
            d = row.get("depth", float("nan"))
            front = sum(row.get(f"power_front_q{i}", float("nan")) for i in range(1, 5))
            low = row.get("power_front_q3", float("nan")) + row.get("power_front_q4", float("nan"))
            print(f"t {t * 1e6:7.1f} us  depth {d * 1e6:6.1f} um  absorbed {row.get('ray_absorbed', float('nan')):.2f}  "
                  f"lands: front {front:.2f} (lower half {low:.2f}) rim {row.get('power_rim', float('nan')):.2f}  "
                  + (f"jets {row.get('jet_landed', 0.0):.2f} (p_max {row.get('jet_p_max_Pa', 0.0) / 1e5:.1f} bar)  "
                     if m.jets is not None else "") +
                  f"bubbles {len(row.get('bubbles', []))} (pores {sum(b['pore'] for b in row.get('bubbles', []))})  "
                  f"T_max {row['T_max']:6.0f} C  u_max {row['u_max']:5.1f} m/s  "
                  f"drops {row['drops']} (u {row['u_max_drops']:4.1f} m/s)  "
                  f"lim {row['limited']} clip {row['recoil_clipped']}  ({row['wall_s']:.0f} s)", flush=True)
        if time.time() - t_wall[1] > 60.0 * args.checkpoint:
            md.save_state(ck)
            save()
            t_wall[1] = time.time()

    print(f"{tag}: {info['P']} W, {info['v']} m/s, cells {info['shape']} ({np.prod(info['shape']) / 1e6:.2f} M), "
          f"dt {info['dt'] * 1e9:.0f} ns, tau {md.tau:.4f}", flush=True)
    res = md.run(laser, path, t_extra=args.cool, callback=cb, callback_every=every)
    info.update(log=log, finished=True, mass_error=res.mass_error, energy_balance=res.energy_balance,
                energy_residual=res.energy_residual, absorbed_J=res.absorbed, steps=res.steps, seconds=res.seconds,
                window_stats=dict(md.window_stats), heat_window_stats=dict(md.heat_window_stats),
                evap_mass_lost=float(md.evap_mass_lost), evap_energy_lost=float(md.evap_energy_lost),
                mlups=res.mlups)
    if res.solidification is not None:
        from tpmsfem.process.solidification import gr_fields, summary as sol_summary
        ok_sol = gr_fields(res.solidification)[0]
        if int(ok_sol.sum()) > 0:
            info["solidification"] = sol_summary(res.solidification)
    if res.solute is not None:
        melted_m = ((res.flag == 1) | (res.flag == 2)) & (res.T_peak >= md.Ts)
        info["composition"] = dict(
            species=md.solute_name,
            x0=float(md.solute_x0),
            x_min=float(res.solute[melted_m].min()) if np.any(melted_m) else float(md.solute_x0),
            x_mean_melted=float(res.solute[melted_m].mean()) if np.any(melted_m) else float(md.solute_x0),
            solute_lost_kg=float(md.solute_lost),
        )
    final = dict(flag=res.flag.astype(np.int8), fill=res.fill.astype(np.float16), T_peak=res.T_peak.astype(np.float16))
    if res.solute is not None:
        final["solute"] = res.solute.astype(np.float16)
    savez(os.path.join(args.out, f"{tag}_final.npz"), **final)
    save()
    info["finished"] = True
    write_json(info, js)
    if os.path.exists(ck):
        os.remove(ck)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
