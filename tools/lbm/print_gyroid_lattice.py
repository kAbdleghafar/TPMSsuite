"""Multi-layer free-surface powder-bed LBM printer & J2 elastoplastic compression bench
for 3-D TPMS lattices (default: 2x2x2 Gyroid sheet, 1.0 mm unit cell = 2.0 x 2.0 x 2.0 mm).

Uses a fixed compact moving z-slab on GPU (`FreeSurfaceMeltPool.shift_z_slab`) so arbitrarily
tall builds (30-50+ layers) run with constant VRAM and full checkpoint-resumability after
every layer, followed by depowdering and GPU J2 elastoplastic uniaxial compression testing
comparing Nominal CAD vs. As-Built Printed (with and without locked-in residual stress).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from tpmsfem.backend import asnumpy, set_backend
from tpmsfem.fem.materials import Material, TI6AL4V_LPBF, ThermalProperties
from tpmsfem.geometry import TPMS
from tpmsfem.process.freesurface import ArrheniusViscosity, FreeSurfaceMeltPool, INTERFACE, LIQUID
from tpmsfem.process.keyhole import BubbleModel, RayTracer
from tpmsfem.process.meltpool import AlloyEvaporation, Laser, ScanVector, Vapour
from tpmsfem.process.powder import rain_powder, spread_powder_dem, voxelise
from tpmsfem.process.scanpath import slice_scan_path
from tpmsfem.process.thermomech import depowder_mask, uniaxial_compression_test


def make_ti64_thermal():
    T = np.array([25.0, 1605.0, 1655.0, 6000.0])
    k = np.array([7.0, 27.0, 33.4, 33.4])
    cp_arr = np.array([550.0, 760.0, 831.0, 831.0])
    th = ThermalProperties.from_si(T, k, cp_arr, 4430.0, 2.86e5, 1605.0, 1655.0)
    return Material(name="Ti-6Al-4V", E=110_000.0, nu=0.32, yield_stress=950.0, hardening=1_000.0, thermal=th)


def make_ti64_evap():
    return AlloyEvaporation(components=(
        Vapour("Ti", x=0.864, T_boil=3287.0, H_vap=425000.0, M=0.04787),
        Vapour("Al", x=0.100, T_boil=2470.0, H_vap=294000.0, M=0.02698),
        Vapour("V",  x=0.036, T_boil=3407.0, H_vap=459000.0, M=0.05094),
    ))


def build_layer_scanpath(gyr, z_mm: float, L_xy_mm: float, margin_mm: float, layer_idx: int,
                         hatch_mm: float, hatch_offset_mm: float, speed_mm_s: float,
                         contour: bool = False, contour_offset_mm: float = 0.02,
                         jump_speed_mm_s: float = 15000.0, rotation_deg: float = 67.0):
    """Slice ``gyr`` at ``z_mm`` inside [0, L_xy_mm]^2 and return ScanVectors in SI [m, m/s],
    shifted by ``margin_mm`` into the LBM domain."""
    ang = (layer_idx * rotation_deg) % 180.0
    vecs_mm, st = slice_scan_path(
        gyr, z_mm, (0.0, L_xy_mm, 0.0, L_xy_mm),
        hatch=hatch_mm, speed=speed_mm_s, angle_deg=ang,
        contour=contour, contour_offset=contour_offset_mm,
        hatch_offset=hatch_offset_mm, jump_speed=jump_speed_mm_s,
        h=0.005, min_vector=0.02,
    )
    vecs_m = [
        ScanVector(
            (v.x0 + margin_mm) * 1e-3, (v.y0 + margin_mm) * 1e-3,
            (v.x1 + margin_mm) * 1e-3, (v.y1 + margin_mm) * 1e-3,
            v.speed * 1e-3, v.power,
        )
        for v in vecs_mm
    ]
    return vecs_m, st


def run_build(args):
    set_backend(args.backend)
    os.makedirs(args.out, exist_ok=True)

    dx = args.dx
    dt = args.dt
    nz_layer = int(round(args.layer / dx))
    layer_m = nz_layer * dx
    L_xy_mm = args.cell_size * args.repeat
    L_z_mm = args.cell_size * args.repeat
    n_layers = int(np.ceil((L_z_mm * 1e-3) / layer_m))
    margin_m = max(6 * dx, 90e-6)
    margin_mm = margin_m * 1e3

    # Active GPU moving z-slab geometry:
    # interior x,y cover [margin, margin + L_xy] + right margin; z has n_plate solid + nz_layer powder + gas
    nx_part = int(round((L_xy_mm * 1e-3) / dx))
    nx = nx_part + 2 * int(round(margin_m / dx)) + 2
    ny = nx
    n_plate = args.n_plate                    # solidified depth retained below fresh powder layer
    n_gas = args.n_gas
    nz_slab = 1 + n_plate + nz_layer + n_gas + 1
    z_total_arch = n_plate + n_layers * nz_layer + nz_layer

    gyr = TPMS("gyroid", cell_size=args.cell_size, kind=args.kind, density=args.density)
    mat = make_ti64_thermal()
    ev = make_ti64_evap()

    print(f"Gyroid {args.repeat}x{args.repeat}x{args.repeat} ({args.kind}, L={args.cell_size}mm, rho={args.density}): "
          f"total {L_xy_mm:.2f}x{L_xy_mm:.2f}x{L_z_mm:.2f} mm", flush=True)
    print(f"Grid: dx={dx*1e6:.1f} um, dt={dt*1e9:.0f} ns, layer={layer_m*1e6:.0f} um ({nz_layer} cells), "
          f"n_layers={n_layers}, active slab=({nx},{ny},{nz_slab}) ({nx*ny*nz_slab/1e6:.2f} M cells)", flush=True)

    # Initial dense build plate in bottom n_plate interior cells [1 : 1 + n_plate]
    metal = np.zeros((nx, ny, nz_slab), dtype=np.float64)
    metal[1:-1, 1:-1, 1:1 + n_plate] = 1.0

    md = FreeSurfaceMeltPool(
        mat, dx, metal, dt=dt, viscosity=3.2e-3, sigma=1.49, mushy_C=1e9,
        T0=25.0, T_max=9000.0, dsigma_dT=-2.6e-4, evaporation=ev, recoil_factor=0.54,
        emissivity=0.40, energy_transport="lbm", dtype=np.float32,
        thermal_expansion=1.1e-4, viscosity_model=ArrheniusViscosity(),
        evap_mass_loss=True, heat_window=True,
    )
    md.rays = RayTracer(A0=0.32, k_over_n=1.0, plume_k=800.0)
    md.ray_every = args.ray_every
    if not args.no_bubbles:
        md.bubbles = BubbleModel(gamma=1.0, open_sides=True, evaporation=ev, inert_fraction=0.35)
        md.bubble_every = 15
    md.lbm.smagorinsky = 0.15
    md.surface_T = "extrapolated"
    md.sigma_T = True
    md.window = args.window
    md.window_margin = 6
    md.window_halo = 4

    ck_slab = os.path.join(args.out, "slab_state.npz")
    ck_arch = os.path.join(args.out, "build_archive.npz")
    ck_meta = os.path.join(args.out, "build_meta.json")

    build_fill = np.zeros((nx, ny, z_total_arch), dtype=np.float16)
    build_Tpeak = np.full((nx, ny, z_total_arch), 25.0, dtype=np.float16)
    T_peak_slab = np.full((nx, ny, nz_slab), 25.0, dtype=np.float32)
    T_peak_slab[1:-1, 1:-1, 1:1 + n_plate] = 2000.0      # build plate is solid metal
    layer_logs = []
    start_layer = 0

    if args.resume and os.path.exists(ck_slab) and os.path.exists(ck_arch) and os.path.exists(ck_meta):
        with open(ck_meta) as fh:
            meta = json.load(fh)
        start_layer = int(meta["completed_layers"])
        layer_logs = meta.get("layers", [])
        md.load_state(ck_slab)
        md.z_offset = float(meta.get("z_offset", start_layer * layer_m))
        ad = np.load(ck_arch)
        build_fill[:] = ad["build_fill"]
        build_Tpeak[:] = ad["build_Tpeak"]
        T_peak_slab[:] = ad["T_peak_slab"]
        print(f"RESUMED from layer {start_layer}/{n_layers}", flush=True)

    end_layer = min(n_layers, start_layer + args.max_layers) if args.max_layers > 0 else n_layers
    laser = Laser(power=args.P, absorptivity=0.0, radius=args.r0)
    floor_m = (1 + n_plate) * dx

    for L in range(start_layer, end_layer):
        t_L0 = time.perf_counter()
        # 1. Recoat fresh powder layer on top of solidified slab surface (fixed floor_m = (1 + n_plate)*dx)
        bed = md.recoat(
            layer_m, floor=floor_m,
            d50=args.d50, d_min=args.d_min, d_max=args.d_max,
            seed=1000 + L, target_k=0.02, method=args.recoat_method,
            sub=2,
        )
        # Newly recoated powder cells start at cold T_peak = T0
        new_p = asnumpy(md.powder_label >= 0)
        T_peak_slab[new_p] = 25.0
        md.z_surface = floor_m + layer_m

        # 2. Generate Gyroid slice scanpath at global layer mid-height
        z_mm = (L + 0.5) * layer_m * 1e3
        path, st_scan = build_layer_scanpath(
            gyr, z_mm, L_xy_mm, margin_mm, L,
            hatch_mm=args.hatch * 1e3, hatch_offset_mm=args.hatch_offset * 1e3,
            speed_mm_s=args.v * 1e3, contour=args.contour,
            contour_offset_mm=args.contour_offset * 1e3,
            jump_speed_mm_s=args.jump_speed * 1e3, rotation_deg=67.0,
        )
        if not path:
            print(f"Layer {L:02d}: empty slice, skipping scan", flush=True)
            res = None
        else:
            cb_fn = None
            cb_every = 0
            if args.frames_per_layer > 0:
                fdir = os.path.join(args.out, "frames")
                os.makedirs(fdir, exist_ok=True)
                t_scan = float(st_scan["scan_time_s"])
                n_scan_steps = max(1, int(round(t_scan / dt)))
                f_targets = [
                    max(1, int(round((k + 0.5) / args.frames_per_layer * n_scan_steps)))
                    for k in range(args.frames_per_layer)
                ]
                f_state = {"next_idx": 0}
                cb_every = max(1, n_scan_steps // (args.frames_per_layer * 8))

                def cb_fn(m, t_cur, xl, yl, _L=L, _fdir=fdir, _ft=f_targets, _fs=f_state):
                    step_cur = int(round(t_cur / m.dt))
                    while _fs["next_idx"] < len(_ft) and step_cur >= _ft[_fs["next_idx"]]:
                        fi = _fs["next_idx"]
                        _fs["next_idx"] += 1
                        np.savez_compressed(
                            os.path.join(_fdir, f"L{_L:03d}_f{fi:02d}.npz"),
                            layer=_L, frame=fi, t=float(t_cur),
                            xl=np.nan if xl is None else float(xl),
                            yl=np.nan if yl is None else float(yl),
                            fill=asnumpy(m.lbm.fill).astype(np.float16),
                            T=asnumpy(m.T).astype(np.float16),
                            T_peak=asnumpy(m._T_peak).astype(np.float16),
                        )

            res = md.run(laser, path, t_extra=args.cool, verbose=args.verbose,
                         callback=cb_fn, callback_every=cb_every)
            T_peak_slab = np.maximum(T_peak_slab, res.T_peak.astype(np.float32))

        # Layer diagnostics before shifting slab
        melted_new = (T_peak_slab[1:-1, 1:-1, 1 + n_plate:1 + n_plate + nz_layer] >= mat.thermal.T_solidus)
        melt_frac = float(melted_new.mean())
        t_layer = time.perf_counter() - t_L0
        row = dict(
            layer=L, z_mm=z_mm,
            n_particles=len(bed), packing=float(bed.packing_density),
            hatch_vectors=st_scan["hatch_vectors"], scan_time_ms=st_scan["scan_time_s"] * 1e3,
            melted_layer_frac=melt_frac,
            seconds=t_layer,
            mlups=float(res.mlups) if res else 0.0,
            mass_error=float(res.mass_error) if res else 0.0,
            u_max=float(res.u_max) if res else 0.0,
            window_share=(md.window_stats["cell_share"] / max(md.window_stats["windowed"], 1))
            if md.window_stats["windowed"] > 0 else 1.0,
        )
        layer_logs.append(row)
        print(f"Layer {L + 1:02d}/{n_layers} (z={z_mm:.3f}mm): "
              f"{st_scan['hatch_vectors']} vecs ({st_scan['scan_time_s']*1e3:.2f}ms), "
              f"melted={melt_frac*100:.1f}%, {t_layer:.1f}s ({row['mlups']:.1f} MLUPS, "
              f"win={row['window_share']*100:.0f}%), mass_err={row['mass_error']:.1e}", flush=True)

        # 3. Archive bottom nz_layer interior cells and shift active slab down by nz_layer
        arch = md.shift_z_slab(nz_layer, T_peak=T_peak_slab)
        k0 = L * nz_layer
        build_fill[:, :, k0:k0 + nz_layer] = arch["fill"].astype(np.float16)
        build_Tpeak[:, :, k0:k0 + nz_layer] = arch["T_peak"].astype(np.float16)
        # Shift T_peak_slab in lockstep
        k_keep = nz_slab - 1 - nz_layer
        T_peak_slab[:, :, 1:k_keep] = T_peak_slab[:, :, 1 + nz_layer:nz_slab - 1]
        T_peak_slab[:, :, k_keep:nz_slab - 1] = 25.0

        # If this is the final layer, also write the remaining active solid layers into build_archive
        if L + 1 == n_layers:
            rem_start = n_layers * nz_layer
            n_rem = min(n_plate + nz_layer, z_total_arch - rem_start)
            build_fill[:, :, rem_start:rem_start + n_rem] = asnumpy(md.lbm.fill[:, :, 1:1 + n_rem]).astype(np.float16)
            build_Tpeak[:, :, rem_start:rem_start + n_rem] = T_peak_slab[:, :, 1:1 + n_rem].astype(np.float16)

        # 4. Atomic checkpoint after every layer
        md.save_state(ck_slab)
        np.savez_compressed(ck_arch, build_fill=build_fill, build_Tpeak=build_Tpeak, T_peak_slab=T_peak_slab)
        meta_out = dict(
            completed_layers=L + 1, n_layers=n_layers,
            dx_um=dx * 1e6, dt_ns=dt * 1e9, layer_um=layer_m * 1e6, nz_layer=nz_layer,
            n_plate=n_plate, margin_m=margin_m, L_xy_mm=L_xy_mm, L_z_mm=L_z_mm,
            cell_size=args.cell_size, repeat=args.repeat, kind=args.kind, density=args.density,
            z_offset=float(getattr(md, "z_offset", 0.0)),
            layers=layer_logs,
        )
        with open(ck_meta, "w") as fh:
            json.dump(meta_out, fh, indent=2)

    if args.mech_test and os.path.exists(ck_arch):
        run_mech_tests(args)


def run_mech_tests(args):
    set_backend(args.backend)
    ck_arch = os.path.join(args.out, "build_archive.npz")
    ck_meta = os.path.join(args.out, "build_meta.json")
    with open(ck_meta) as fh:
        meta = json.load(fh)
    ad = np.load(ck_arch)
    build_fill = ad["build_fill"].astype(np.float32)
    build_Tpeak = ad["build_Tpeak"].astype(np.float32)

    dx = meta["dx_um"] * 1e-6
    h_mm = meta["dx_um"] * 1e-3
    n_plate = int(meta["n_plate"])
    L_xy_mm = float(meta["L_xy_mm"])
    L_z_mm = float(meta["L_z_mm"])
    margin_m = float(meta["margin_m"])

    # Crop lateral margins and build plate -> exact [0, L_xy] x [0, L_xy] x [0, L_z] printed cube
    i0 = 1 + int(round(margin_m / dx))
    nx_part = int(round((L_xy_mm * 1e-3) / dx))
    nz_part = int(round((L_z_mm * 1e-3) / dx))
    fill_crop = build_fill[i0:i0 + nx_part, i0:i0 + nx_part, n_plate:n_plate + nz_part]
    Tp_crop = build_Tpeak[i0:i0 + nx_part, i0:i0 + nx_part, n_plate:n_plate + nz_part]

    # 1. Depowder as-built printed Gyroid (keeps fused metal + optionally thermally sintered satellites)
    solid_printed = depowder_mask(
        fill_crop, Tp_crop, T_solidus=1605.0, T_sinter=args.T_sinter, fill_threshold=0.5,
    )

    # 2. Nominal CAD Gyroid on the EXACT same voxel grid
    gyr = TPMS("gyroid", cell_size=meta["cell_size"], kind=meta["kind"], density=meta["density"])
    xs = (np.arange(nx_part) + 0.5) * h_mm
    zs = (np.arange(nz_part) + 0.5) * h_mm
    X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
    solid_cad = np.asarray(gyr(X, Y, Z)) < 0.0

    # Optional coarsening for FEM if desired (default 1 = full 15 um resolution!)
    c = int(args.mech_coarsen)
    if c > 1:
        def _coarse_bool(m):
            a, b, d = (s // c for s in m.shape)
            return m[:a*c, :b*c, :d*c].reshape(a, c, b, c, d, c).mean(axis=(1, 3, 5)) >= 0.5
        def _coarse_max(m):
            a, b, d = (s // c for s in m.shape)
            return m[:a*c, :b*c, :d*c].reshape(a, c, b, c, d, c).max(axis=(1, 3, 5))
        solid_printed = _coarse_bool(solid_printed)
        solid_cad = _coarse_bool(solid_cad)
        Tp_crop = _coarse_max(Tp_crop)
        h_mm = h_mm * c

    strains = tuple(float(v) for v in args.strains.split(","))
    print("\n" + "=" * 72, flush=True)
    print(f"MECHANICAL COMPRESSION BENCHMARK (Ti-6Al-4V J2 plasticity, h={h_mm*1e3:.1f} um)", flush=True)
    print(f"  Nominal CAD voxels:     {int(solid_cad.sum()):,} (rho={solid_cad.mean():.3f})", flush=True)
    print(f"  As-Built Printed voxels:{int(solid_printed.sum()):,} (rho={solid_printed.mean():.3f})", flush=True)
    print("=" * 72, flush=True)

    res_cad = uniaxial_compression_test(
        solid_cad, h_mm, TI6AL4V_LPBF, strain_steps=strains, solver="gmg", tol=1e-5, verbose=True,
    )
    print(f"[CAD]        E={res_cad.E_eff_MPa/1e3:.2f} GPa, sig02={res_cad.sigma_02_MPa} MPa, "
          f"peak={res_cad.sigma_peak_MPa:.1f} MPa ({res_cad.seconds:.1f}s)", flush=True)

    res_ab = uniaxial_compression_test(
        solid_printed, h_mm, TI6AL4V_LPBF, strain_steps=strains, solver="gmg", tol=1e-5, verbose=True,
    )
    print(f"[AS-BUILT]   E={res_ab.E_eff_MPa/1e3:.2f} GPa, sig02={res_ab.sigma_02_MPa} MPa, "
          f"peak={res_ab.sigma_peak_MPa:.1f} MPa, pores={res_ab.n_pores} ({res_ab.pore_fraction*100:.2f}%), "
          f"({res_ab.seconds:.1f}s)", flush=True)

    res_ab_rs = uniaxial_compression_test(
        solid_printed, h_mm, TI6AL4V_LPBF, strain_steps=strains, T_peak_grid=Tp_crop,
        alpha_cte=9.5e-6, T_relax=800.0, T0=25.0, solver="gmg", tol=1e-5, verbose=True,
    )
    print(f"[AS-BUILT+RS] E={res_ab_rs.E_eff_MPa/1e3:.2f} GPa, sig02={res_ab_rs.sigma_02_MPa} MPa, "
          f"peak={res_ab_rs.sigma_peak_MPa:.1f} MPa ({res_ab_rs.seconds:.1f}s)", flush=True)

    mech_summary = dict(
        cad=res_cad.summary(),
        as_built=res_ab.summary(),
        as_built_with_rs=res_ab_rs.summary(),
        curves=dict(
            cad=dict(strain=res_cad.strains.tolist(), stress_MPa=res_cad.stresses_MPa.tolist()),
            as_built=dict(strain=res_ab.strains.tolist(), stress_MPa=res_ab.stresses_MPa.tolist()),
            as_built_with_rs=dict(strain=res_ab_rs.strains.tolist(), stress_MPa=res_ab_rs.stresses_MPa.tolist()),
        ),
    )
    with open(os.path.join(args.out, "mech_results.json"), "w") as fh:
        json.dump(mech_summary, fh, indent=2)
    np.savez_compressed(
        os.path.join(args.out, "mech_fields.npz"),
        h_mm=h_mm,
        cad_solid=res_cad.solid_mask,
        cad_vm=res_cad.sigma_vm_final.astype(np.float32),
        cad_ep=res_cad.eps_p_final.astype(np.float32),
        ab_solid=res_ab.solid_mask,
        ab_pores=res_ab.pore_mask,
        ab_vm=res_ab.sigma_vm_final.astype(np.float32),
        ab_ep=res_ab.eps_p_final.astype(np.float32),
        ab_rs_vm=res_ab_rs.sigma_vm_final.astype(np.float32),
        ab_rs_ep=res_ab_rs.eps_p_final.astype(np.float32),
    )
    print("SAVED mech_results.json and mech_fields.npz to", args.out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-size", type=float, default=1.0, help="Gyroid unit cell size [mm]")
    ap.add_argument("--repeat", type=int, default=2, help="Number of unit cells along each axis")
    ap.add_argument("--kind", default="sheet", choices=["sheet", "skeletal"])
    ap.add_argument("--density", type=float, default=0.30, help="Nominal Gyroid relative density")
    ap.add_argument("--dx", type=float, default=15e-6, help="LBM voxel size [m]")
    ap.add_argument("--dt", type=float, default=300e-9, help="LBM time step [s]")
    ap.add_argument("--layer", type=float, default=60e-6, help="Powder layer thickness [m]")
    ap.add_argument("--n-plate", type=int, default=10, help="Active solidified substrate cells below layer")
    ap.add_argument("--n-gas", type=int, default=14, help="Gas headroom cells above powder layer")
    ap.add_argument("--P", type=float, default=280.0, help="Laser power [W]")
    ap.add_argument("--v", type=float, default=1.5, help="Scan speed [m/s]")
    ap.add_argument("--r0", type=float, default=42e-6, help="1/e^2 beam radius [m]")
    ap.add_argument("--hatch", type=float, default=75e-6, help="Hatch spacing [m]")
    ap.add_argument("--hatch-offset", type=float, default=15e-6, help="Inward hatch offset [m]")
    ap.add_argument("--contour", action="store_true", help="Include slice perimeter contour pass")
    ap.add_argument("--contour-offset", type=float, default=20e-6, help="Inward contour offset [m]")
    ap.add_argument("--jump-speed", type=float, default=15.0, help="Laser-off jump speed [m/s]")
    ap.add_argument("--cool", type=float, default=200e-6, help="Inter-layer cooling time [s]")
    ap.add_argument("--d50", type=float, default=32e-6)
    ap.add_argument("--d-min", type=float, default=18e-6)
    ap.add_argument("--d-max", type=float, default=48e-6)
    ap.add_argument("--recoat-method", default="rain", choices=["rain", "dem"])
    ap.add_argument("--ray-every", type=int, default=12)
    ap.add_argument("--no-bubbles", action="store_true")
    ap.add_argument("--window", action="store_true", default=True)
    ap.add_argument("--no-window", dest="window", action="store_false")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-layers", type=int, default=0, help="Stop after N additional layers (0 = all)")
    ap.add_argument("--frames-per-layer", type=int, default=0, help="3-D movie snapshots per layer (0 = off)")
    ap.add_argument("--mech-test", action="store_true", help="Run CAD vs As-Built J2 compression tests")
    ap.add_argument("--mech-only", action="store_true", help="Skip printing; run mech tests on existing archive")
    ap.add_argument("--mech-coarsen", type=int, default=1)
    ap.add_argument("--T-sinter", type=float, default=1350.0, help="Sintering temperature for surface satellites [C]")
    ap.add_argument("--strains", default="0.002,0.005,0.010,0.015,0.020,0.025,0.030")
    ap.add_argument("--backend", default="cupy")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default="/content/gyroid_build")
    args = ap.parse_args()
    if args.mech_only:
        run_mech_tests(args)
    else:
        run_build(args)


if __name__ == "__main__":
    main()
