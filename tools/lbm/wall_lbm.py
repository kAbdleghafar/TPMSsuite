"""A thin wall built from powder with the free-surface flow solver, one or more tracks per layer.

It measures what the heat-only printer (print_gyroid_powderbed.py) has to be told or leaves out: the
width one track adds to a wall (``--melt-width``), how deep it melts (``--z-comp``), and pores. The
laser, layer and powder defaults are those of that printer. The physics is that of the X-ray-checked
keyhole runs (keyhole_ti64.py): ray-traced absorption, recoil, evaporation, Marangoni flow, bubbles
and dt = dx / (250 m/s).

    python tools/lbm/wall_lbm.py --out wall_lbm                                  # one track per layer
    python tools/lbm/wall_lbm.py --lines 2 --spacing 27e-6 --out wall_lbm_2      # the 97 um gyroid wall
    python tools/lbm/wall_lbm.py --props ss316l --layers 1 --bare --out track    # a 316L track on a bare plate

A run stopped between layers goes on from the last finished one when the same command is repeated.
Files in ``--out``: wall.json (settings, layers, result), wall.npz (fill, T_peak, powder of the
wall), pool.npz (melt pool in the middle of the last layer), state.npz (checkpoint).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "benchmarks", "literature"))
import ss316l_material  # noqa: E402
import ti64_material  # noqa: E402

from tpmsfem.backend import asnumpy, set_backend  # noqa: E402
from tpmsfem.process import Laser, ScanVector  # noqa: E402
from tpmsfem.process.freesurface import GAS, FreeSurfaceMeltPool  # noqa: E402
from tpmsfem.process.keyhole import BubbleModel, RayTracer  # noqa: E402
from tpmsfem.process.thermomech import depowder_mask  # noqa: E402


def track_path(L, lines, spacing, x0, x1, yc, v, jump):
    """The tracks of layer ``L``: along x, the direction alternating between tracks and layers."""
    path = []
    for i in range(lines):
        y = yc + (i - 0.5 * (lines - 1)) * spacing
        a, b = (x0, x1) if (L + i) % 2 == 0 else (x1, x0)
        if path:
            path.append(ScanVector(path[-1].x1, path[-1].y1, a, y, jump, 0.0))
        path.append(ScanVector(a, y, b, y, v))
    return path


def measure_wall(fill, T_peak, powder, dx, n_plate, nl, ends, Ts, T_sinter):
    """Thickness and pores of the wall above the plate (the first ``n_plate`` cells), ``ends`` cells away
    from the ends of the tracks. The top of the wall is where its melted thickness, averaged along
    it, falls below half of its largest value (droplets stick to the sides higher up). The first layer
    and the uppermost one are left out. Thickness is volume over side area, as measured for the
    walls of the heat-only printer."""
    solid = depowder_mask(fill, T_peak, T_solidus=Ts, T_sinter=T_sinter)
    metal = solid & (T_peak >= Ts) & ~powder
    m, s = metal[ends:-ends, :, n_plate:], solid[ends:-ends, :, n_plate:]
    prof = m.sum(axis=1).mean(axis=0)
    top = int(np.flatnonzero(prof >= 0.5 * prof.max())[-1]) + 1
    k1 = top - nl
    out = dict(height_um=float(top * dx * 1e6))
    if k1 <= nl:
        return dict(out, note="too few layers to measure the thickness")
    lay = slice(nl, k1)
    tm, ts = (a[:, :, lay].sum(axis=1) * dx * 1e6 for a in (m, s))
    # gas that nothing connects to the outside, in the measured part
    lab, _ = ndimage.label(~solid)
    edge = np.unique(np.concatenate([lab[[0, -1]].ravel(), lab[:, [0, -1]].ravel(), lab[:, :, -1].ravel()]))
    hole = ~np.isin(lab, np.union1d(edge, [0]))[ends:-ends, :, n_plate:][:, :, lay]
    _, n_hole = ndimage.label(hole)
    return dict(out, thickness_metal_um=float(tm.mean()), thickness_solid_um=float(ts.mean()),
                thickness_p10_um=float(np.percentile(ts, 10)), thickness_p90_um=float(np.percentile(ts, 90)),
                missing_share=float((ts == 0).mean()), pores=int(n_hole),
                pore_share=float(hole.sum() / max(int(s[:, :, lay].sum() + hole.sum()), 1)),
                measured_height_um=float((k1 - nl) * dx * 1e6))


def build(args):
    set_backend(args.backend)
    os.makedirs(args.out, exist_ok=True)
    dx, dt = args.dx, args.dt or args.dx / 250.0
    nl, npl, ngas = (int(round(a / dx)) for a in (args.layer, args.plate, args.gas))
    nx = int(round((args.length + 2 * args.lead) / dx)) + 2
    ny = int(round((args.width + (args.lines - 1) * args.spacing) / dx)) + 2
    nz = npl + nl + ngas + 2
    layer, floor = nl * dx, (1 + npl) * dx
    if args.bare and args.layers > 1:
        raise SystemExit("--bare is a single track on a plate: use --layers 1")
    TM = ss316l_material if args.props == "ss316l" else ti64_material
    d = TM.property_set(args.props)
    metal = np.zeros((nx, ny, nz))
    metal[1:-1, 1:-1, 1:1 + npl] = 1.0
    md = FreeSurfaceMeltPool(
        TM.material(d), dx, metal, dt=dt, viscosity=d["viscosity_Pa_s"], sigma=d["sigma_N_m"], mushy_C=1e9, T0=25.0,
        T_max=9000.0, dsigma_dT=d["dsigma_dT"], evaporation=TM.evaporation(d), recoil_factor=0.54,
        emissivity=d["emissivity"], energy_transport="lbm", dtype=np.dtype(args.dtype).type, heat_window=True)
    md.rays, md.ray_every = RayTracer(A0=args.A0 or d["eta_min"]), args.ray_every
    md.bubbles, md.bubble_every = BubbleModel(gamma=1.0, open_sides=True), 10
    md.lbm.smagorinsky = 0.15
    md.window = True
    md.sigma_T = bool(d.get("sigma_T", False))
    md.z_surface = floor if args.bare else floor + layer

    settings = {k: getattr(args, k) for k in ("P", "v", "r0", "layer", "layers", "lines", "spacing", "length", "lead",
                                              "width", "plate", "gas", "d50", "d_min", "d_max", "powder_k", "props",
                                              "A0", "dtype", "T_sinter", "seed")}
    settings.update(dx=dx, dt=dt, shape=[nx, ny, nz])
    if args.bare:
        settings["bare"] = True
    f_json, f_npz, f_ck = (os.path.join(args.out, f) for f in ("wall.json", "wall.npz", "state.npz"))
    shape = (nx - 2, ny - 2, npl + args.layers * nl + ngas)
    fill, T_pk, powder = np.zeros(shape, np.float32), np.full(shape, 25.0, np.float32), np.zeros(shape, bool)
    slab_Tp = np.full(md.shape, 25.0, np.float32)
    slab_Tp[1:-1, 1:-1, 1:1 + npl] = md.Tl                       # the plate is metal
    rows = []
    if os.path.exists(f_json) and os.path.exists(f_ck):
        old = json.load(open(f_json))
        if old["settings"] != json.loads(json.dumps(settings)):
            raise SystemExit(f"{args.out} holds a run with other settings; choose another --out")
        rows = old["layers"]
        a = np.load(f_npz)
        fill, T_pk, powder = a["fill"], a["T_peak"], a["powder"]
        ck = np.load(f_ck.replace("state", "slab"))
        # the state after the last finished layer: a stop between the files leaves the older pair
        if len(rows) != int(ck["done"]):
            raise SystemExit("the checkpoint and wall.json differ: delete the folder and start again")
        md.load_state(f_ck)
        slab_Tp = ck["T_peak"]
        print(f"going on after layer {len(rows)}", flush=True)

    laser = Laser(args.P, 0.0, args.r0)
    x0, x1, yc = dx + args.lead, dx + args.lead + args.length, 0.5 * ny * dx
    scan = (args.lines * args.length + (args.lines - 1) * args.spacing) / args.v
    est = (scan + args.cool) / dt
    print(f"{args.layers} layers, {args.lines} track(s) each; {nx} x {ny} x {nz} = {nx * ny * nz / 1e6:.2f} M cells, "
          f"dt = {dt * 1e9:.0f} ns, about {est:.0f} steps per layer", flush=True)

    for L in range(len(rows), args.layers):
        t0 = time.perf_counter()
        if L:
            md.shift_z_slab(nl)
            slab_Tp[:, :, 1:nz - 1 - nl] = slab_Tp[:, :, 1 + nl:nz - 1].copy()
            slab_Tp[:, :, nz - 1 - nl:] = 25.0
        # seconds pass between layers: the part is cold again
        md.H[...] = md.H_ref
        md.T[...] = md.T0
        gas = asnumpy(md.lbm.flag) == GAS
        packing = 0.0
        if args.bare:
            md.powder_label = md.xp.full(md.shape, -1, dtype=np.int32)
        else:
            packing = md.recoat(layer, floor=floor, d50=args.d50, d_min=args.d_min, d_max=args.d_max, seed=args.seed + L,
                                target_k=args.powder_k, sub=2).packing_density
        slab_Tp[gas] = 25.0
        # the metal under the powder, on the wall's centre line
        lab = asnumpy(md.powder_label)
        dense = (asnumpy(md.lbm.fill) >= 0.5) & (lab < 0) & (slab_Tp >= md.Ts)
        base = nz - np.argmax(dense[:, :, ::-1], axis=2)          # index above the uppermost dense cell

        log, pool = [], {}

        def watch(m, t, xl, yl):
            if xl is None or not 0.3 < t / scan < 0.95:
                return
            hot = asnumpy((m.T >= m.Ts) & m.metal())
            if hot.any():
                log.append((float(asnumpy(m.T).max()), float(m.ray_stats.get("absorbed", np.nan)),
                            float(hot.any(axis=(0, 2)).sum() * dx * 1e6), float(hot.any(axis=(1, 2)).sum() * dx * 1e6)))
            if L == args.layers - 1 and not pool and t / scan > 0.55:
                pool.update(T=asnumpy(m.T).astype(np.float32), fill=asnumpy(m.lbm.fill).astype(np.float32), t=t, xl=xl,
                            yl=yl, dx=dx, z0=((L * nl) - npl - 1) * dx)

        res = md.run(laser, track_path(L, args.lines, args.spacing, x0, x1, yc, args.v, 15.0), t_extra=args.cool,
                     callback=watch, callback_every=max(1, int(round(4e-6 / dt))))
        Tp = asnumpy(res.T_peak)
        steps, mass, energy = res.steps, res.mass_error, res.energy_balance
        molten = lambda: int(((md.T >= md.Ts) & md.metal()).sum())
        most = int(((Tp >= md.Ts)).sum())
        # until 0.5 % of the melted cells are left (droplets in the powder stay hot for long)
        for _ in range(8):
            if molten() <= 0.005 * most:
                break
            more = md.run(laser, [], t_extra=md.t + 5e-5)
            Tp, steps = np.maximum(Tp, asnumpy(more.T_peak)), steps + more.steps
        left = molten() / max(most, 1)
        slab_Tp = np.maximum(slab_Tp, Tp.astype(np.float32))

        k0 = L * nl
        sl, inner = np.s_[:, :, k0:k0 + nz - 2], np.s_[1:-1, 1:-1, 1:-1]
        fill[sl], T_pk[sl] = asnumpy(md.lbm.fill)[inner], slab_Tp[inner]
        powder[sl] = (asnumpy(md.powder_label)[inner] >= 0)
        # the track itself: what this layer melted, away from its ends
        e = int(round((args.lead + args.ends) / dx)) + 1
        now = (Tp >= md.Ts)[e:-e]
        w = now.any(axis=2).sum(axis=1) * dx * 1e6
        k = np.arange(nz)
        deep = np.where(now, base[e:-e][:, :, None] - k, 0).max(axis=(1, 2)) * dx * 1e6
        # its width at the surface of the metal below the powder, as in a cross-section of a single track
        top = np.take_along_axis(now, (base[e:-e] - 1).clip(0)[:, :, None], axis=2)[:, :, 0]
        lg = np.array(log) if log else np.full((1, 4), np.nan)
        row = dict(layer=L, packing=float(packing), melted_width_um=float(w.mean()),
                   surface_width_um=float(top.sum(axis=1).mean() * dx * 1e6),
                   remelt_depth_um=float(deep.mean()), remelt_depth_max_um=float(deep.max()),
                   pool_width_um=float(lg[:, 2].mean()), pool_length_um=float(lg[:, 3].mean()),
                   T_max_C=float(lg[:, 0].max()), absorbed=float(lg[:, 1].mean()), u_max=float(res.u_max),
                   mass_error=float(mass), energy_error=float(energy), energy_residual=float(res.energy_residual),
                   still_molten=left,
                   recoil_clipped=int(md.recoil_clipped),
                   limited=int(md.lbm.limited), steps=int(steps), seconds=time.perf_counter() - t0)
        rows.append(row)
        ends = int(round((args.lead + args.ends) / dx))
        result = measure_wall(fill, T_pk, powder, dx, npl, nl, ends, md.Ts, args.T_sinter) if L >= 2 else {}
        np.savez_compressed(f_npz, fill=fill, T_peak=T_pk, powder=powder, dx=dx, n_plate=npl)
        if pool:
            np.savez_compressed(os.path.join(args.out, "pool.npz"), **pool)
        md.save_state(f_ck)
        np.savez_compressed(f_ck.replace("state", "slab"), T_peak=slab_Tp, done=L + 1)
        with open(f_json, "w") as fh:
            json.dump(dict(settings=settings, layers=rows, result=result), fh, indent=1)
        print(f"layer {L + 1}/{args.layers}: melted width {row['melted_width_um']:.0f} um, {row['remelt_depth_um']:.0f} um "
              f"deep into the metal, absorbed {row['absorbed']:.2f}, T max {row['T_max_C']:.0f} C, mass error "
              f"{row['mass_error']:.0e}, {100 * left:.1f} % still molten, {steps} steps, {row['seconds']:.0f} s", flush=True)
        if "thickness_solid_um" in result:
            print(f"   wall so far: {result['thickness_solid_um']:.0f} um thick ({result['thickness_metal_um']:.0f} um "
                  f"melted; 10-90 %: {result['thickness_p10_um']:.0f}-{result['thickness_p90_um']:.0f}), "
                  f"{result['pores']} pores, {100 * result['pore_share']:.2f} %", flush=True)
    print(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--P", type=float, default=210.0, help="laser power [W]")
    ap.add_argument("--v", type=float, default=1.5, help="scan speed [m/s]")
    ap.add_argument("--r0", type=float, default=38e-6, help="1/e^2 beam radius [m]")
    ap.add_argument("--layer", type=float, default=50e-6)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--lines", type=int, default=1, help="tracks per layer")
    ap.add_argument("--spacing", type=float, default=27e-6, help="distance between the tracks of a layer [m]")
    ap.add_argument("--length", type=float, default=400e-6, help="track length [m]")
    ap.add_argument("--lead", type=float, default=50e-6, help="powder before and after the track [m]")
    ap.add_argument("--ends", type=float, default=80e-6, help="track length left out of the measurement at each end [m]")
    ap.add_argument("--width", type=float, default=300e-6, help="domain across the wall [m]")
    ap.add_argument("--plate", type=float, default=150e-6, help="depth kept below the new layer [m]")
    ap.add_argument("--gas", type=float, default=80e-6, help="gas above the powder [m]")
    ap.add_argument("--cool", type=float, default=200e-6, help="cooling after the scan [s]; goes on while melt is left")
    ap.add_argument("--dx", type=float, default=5e-6)
    ap.add_argument("--dt", type=float, default=0.0, help="time step [s]; 0: dx / (250 m/s)")
    ap.add_argument("--d50", type=float, default=28e-6)
    ap.add_argument("--d-min", type=float, default=16e-6)
    ap.add_argument("--d-max", type=float, default=40e-6)
    ap.add_argument("--powder-k", type=float, default=0.02, help="powder conductivity over that of the solid")
    ap.add_argument("--props", default="gan2021", choices=(*ti64_material.SETS, "ss316l"))
    ap.add_argument("--bare", action="store_true", help="no powder: one track on a bare plate")
    ap.add_argument("--A0", type=float, default=0.0, help="absorptivity of the flat melt; 0: that of --props")
    ap.add_argument("--ray-every", type=int, default=10)
    ap.add_argument("--T-sinter", type=float, default=1350.0, help="powder above this stays on the wall [C]")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--backend", default="cupy")
    ap.add_argument("--out", default="wall_lbm")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
