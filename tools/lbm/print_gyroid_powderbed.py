"""Fused-CUDA 40-layer discrete-powder-bed LPBF printer & J2 elastoplastic compression bench
for a 2x2x2 (1.0 mm unit cell = 2.0 x 2.0 x 2.0 mm) Ti-6Al-4V Gyroid sheet at dx = 10 um.

Physics
-------
* Discrete spherical Ti-6Al-4V powder particles (d50 = 28 um, 50 um layer) voxelised into
  every layer (loose powder conductivity k_powder = 0.02 k_solid; interstitial argon gas
  k_gas = 0.001 k_solid).
* Moving GPU z-slab (200 x 200 x 24) tracks temperature-dependent k(T), cp(T), latent heat
  of fusion (T_solidus = 1605 C, T_liquidus = 1655 C), Beer-Lambert Gaussian laser heating
  along 67-deg rotated slice_scan_path vectors, and Ti-6Al-4V alloy evaporative + radiative
  surface heat loss.
* Melted cells (T >= T_solidus) irreversibly consolidate from loose powder into dense solid
  metal (k = k_solid), while overhanging skins resting on low-conductivity loose powder
  naturally exhibit dross / burn-through and partially sintered surface satellites.
* Saves per-layer 3-D build snapshots for ParaView printing movies and runs 3-D GPU J2
  elastoplastic uniaxial compression tests comparing Nominal CAD vs. As-Built Printed
  (stress-relieved and with locked-in thermal residual stress).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from tpmsfem.backend import asnumpy, set_backend
from tpmsfem.fem.materials import Material, TI6AL4V_LPBF, ThermalProperties
from tpmsfem.geometry import TPMS
from tpmsfem.process.meltpool import AlloyEvaporation, Vapour
from tpmsfem.process.powder import rain_powder, voxelise
from tpmsfem.process.scanpath import slice_scan_path
from tpmsfem.process.thermomech import depowder_mask, uniaxial_compression_test

_CUDA_SRC = r"""
extern "C" {

__device__ __forceinline__ float lookup_uniform(const float* __restrict__ tab, const float v,
                                                const float v0, const float inv_dv, const int n) {
    float s = (v - v0) * inv_dv;
    if (s <= 0.0f) return tab[0];
    if (s >= (float)(n - 1)) return tab[n - 1];
    int i = (int)s;
    float f = s - (float)i;
    return tab[i] + f * (tab[i + 1] - tab[i]);
}

__device__ __forceinline__ float lookup_monotone(const float* __restrict__ xs, const float* __restrict__ ys,
                                                 const float x, const int n) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (xs[mid] <= x) lo = mid; else hi = mid;
    }
    float d = xs[hi] - xs[lo];
    float f = d > 1e-20f ? (x - xs[lo]) / d : 0.0f;
    return ys[lo] + f * (ys[hi] - ys[lo]);
}

// Compute effective conductivity per cell:
// state: 0 = gas (k_gas_fac * k_solid(T)), 1 = loose powder (k_pow_fac * k_solid(T)), 2 = dense metal (k_solid(T))
__global__ void pb_calc_k(
    const float* __restrict__ T, const signed char* __restrict__ state,
    const float* __restrict__ kT, const float t0, const float inv_dt_tab, const int ntab,
    const float k_pow_fac, const float k_gas_fac,
    float* __restrict__ kc, const int N)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N) return;
    signed char st = state[c];
    float ks = lookup_uniform(kT, T[c], t0, inv_dt_tab, ntab);
    if (st == 2) kc[c] = ks;
    else if (st == 1) kc[c] = ks * k_pow_fac;
    else kc[c] = ks * k_gas_fac;
}

// One explicit finite-volume enthalpy step with Gaussian Beer-Lambert laser + alloy evaporation + radiation
__global__ void pb_heat_step(
    const float* __restrict__ T_in, const float* __restrict__ H_in,
    const float* __restrict__ kc, signed char* __restrict__ state,
    const float* __restrict__ HH, const float* __restrict__ tt, const int ntab,
    const float dx, const float dt, const float Ts, const float H_ref,
    const float xl, const float yl, const float P_abs, const float inv_r2,
    const float laser_norm, const float depth_inv,
    const int k_top_active, const float emiss, const float T_amb,
    const float ev_pref0, const float ev_B0, const float ev_invTb0, const float ev_mLv0,
    const float ev_pref1, const float ev_B1, const float ev_invTb1, const float ev_mLv1,
    float* __restrict__ H_out, float* __restrict__ T_out, float* __restrict__ T_peak,
    const int nx, const int ny, const int nz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = nx * ny * nz;
    if (idx >= N) return;
    int k = idx % nz;
    int tmp = idx / nz;
    int j = tmp % ny;
    int i = tmp / ny;

    signed char st = state[idx];
    // Gas cells above top active layer stay cold; interstitial gas inside powder bed conducts weakly
    if (k > k_top_active) {
        H_out[idx] = H_ref;
        T_out[idx] = T_amb;
        return;
    }

    // Bottom z = 0 Dirichlet heat sink at T_amb (semi-infinite cold build plate below moving slab)
    if (k == 0) {
        H_out[idx] = H_ref;
        T_out[idx] = T_amb;
        return;
    }

    float Tc = T_in[idx];
    float ka = kc[idx];
    float inv_dx2 = 1.0f / (dx * dx);
    float div = 0.0f;

    // 6-neighbour harmonic conduction (adiabatic on x/y outer faces and above k_top_active)
    if (i > 0) {
        int nb = idx - ny * nz;
        float kb = kc[nb];
        float kf = (ka + kb > 1e-12f) ? (2.0f * ka * kb / (ka + kb)) : 0.0f;
        div += kf * (T_in[nb] - Tc) * inv_dx2;
    }
    if (i + 1 < nx) {
        int nb = idx + ny * nz;
        float kb = kc[nb];
        float kf = (ka + kb > 1e-12f) ? (2.0f * ka * kb / (ka + kb)) : 0.0f;
        div += kf * (T_in[nb] - Tc) * inv_dx2;
    }
    if (j > 0) {
        int nb = idx - nz;
        float kb = kc[nb];
        float kf = (ka + kb > 1e-12f) ? (2.0f * ka * kb / (ka + kb)) : 0.0f;
        div += kf * (T_in[nb] - Tc) * inv_dx2;
    }
    if (j + 1 < ny) {
        int nb = idx + nz;
        float kb = kc[nb];
        float kf = (ka + kb > 1e-12f) ? (2.0f * ka * kb / (ka + kb)) : 0.0f;
        div += kf * (T_in[nb] - Tc) * inv_dx2;
    }
    if (k > 0) {
        int nb = idx - 1;
        float kb = kc[nb];
        float kf = (ka + kb > 1e-12f) ? (2.0f * ka * kb / (ka + kb)) : 0.0f;
        div += kf * (T_in[nb] - Tc) * inv_dx2;
    }
    if (k < k_top_active) {
        int nb = idx + 1;
        float kb = kc[nb];
        float kf = (ka + kb > 1e-12f) ? (2.0f * ka * kb / (ka + kb)) : 0.0f;
        div += kf * (T_in[nb] - Tc) * inv_dx2;
    }

    // Laser Beer-Lambert absorption along column from k_top_active down through metal cells (st >= 1)
    float q_src = 0.0f;
    if (P_abs > 0.0f && st >= 1) {
        float xc = ((float)i + 0.5f) * dx;
        float yc = ((float)j + 0.5f) * dx;
        float r2 = (xc - xl) * (xc - xl) + (yc - yl) * (yc - yl);
        if (r2 * inv_r2 < 9.0f) {
            // count metal cells strictly above k in this column
            int above_m = 0;
            int col_base = (i * ny + j) * nz;
            for (int kk = k + 1; kk <= k_top_active; ++kk) {
                if (state[col_base + kk] >= 1) above_m++;
            }
            float s0 = (float)above_m * dx;
            float s1 = s0 + dx;
            float wz = (expf(-s0 * depth_inv) - expf(-s1 * depth_inv)) / dx;
            float qs = P_abs * laser_norm * expf(-2.0f * r2 * inv_r2);
            q_src = qs * wz;
        }
    }

    // Surface radiation + semi-implicit Ti/Al alloy evaporative cooling on exposed metal cells
    float q_loss = 0.0f;
    if (st >= 1) {
        bool exposed = (k == k_top_active) || (state[idx + 1] == 0);
        if (exposed && Tc > T_amb + 1.0f) {
            float Tk = fmaxf(Tc + 273.15f, 300.0f);
            float T0k = T_amb + 273.15f;
            float q_rad = emiss * 5.6703744e-8f * (Tk * Tk * Tk * Tk - T0k * T0k * T0k * T0k);
            float invTk = 1.0f / Tk;
            float invSqrtTk = rsqrtf(Tk);
            float e0 = fminf(ev_B0 * (ev_invTb0 - invTk), 35.0f);
            float e1 = fminf(ev_B1 * (ev_invTb1 - invTk), 35.0f);
            float q_ev = (ev_mLv0 * ev_pref0 * expf(e0) + ev_mLv1 * ev_pref1 * expf(e1)) * invSqrtTk;
            q_loss = (q_rad + q_ev) / dx;
        }
    }

    // Effective heat capacity: gas cells use 0.25x metal volumetric enthalpy to stay numerically stiff-free
    float cap_scale = (st >= 1) ? 1.0f : 0.35f;
    float dH = dt * (div + q_src - q_loss) / cap_scale;
    // Cap evaporative cooling per step so explicit loss never undershoots below T_amb
    float H_new = H_in[idx] + dH;
    if (H_new < H_ref) H_new = H_ref;
    float T_new = lookup_monotone(HH, tt, H_new, ntab);

    // Irreversible powder-to-dense consolidation upon melting, plus capillary consolidation of
    // interstitial powder voids engulfed by molten metal (leaving unengulfed voids as LOF pores)
    if (st == 1 && T_new >= Ts) {
        state[idx] = 2;
    } else if (st == 0 && T_new >= Ts) {
        bool nb_melt = (i > 0 && state[idx - ny * nz] == 2) ||
                       (i + 1 < nx && state[idx + ny * nz] == 2) ||
                       (j > 0 && state[idx - nz] == 2) ||
                       (j + 1 < ny && state[idx + nz] == 2) ||
                       (k > 0 && state[idx - 1] == 2);
        if (nb_melt) state[idx] = 2;
    }

    H_out[idx] = H_new;
    T_out[idx] = T_new;
    if (T_new > T_peak[idx]) T_peak[idx] = T_new;
}

} // extern "C"
"""


def make_ti64_thermal():
    T = np.array([25.0, 1605.0, 1655.0, 6000.0])
    k = np.array([7.0, 27.0, 33.4, 33.4])
    cp_arr = np.array([550.0, 760.0, 831.0, 831.0])
    th = ThermalProperties.from_si(T, k, cp_arr, 4430.0, 2.86e5, 1605.0, 1655.0)
    return Material(name="Ti-6Al-4V", E=110_000.0, nu=0.32, yield_stress=950.0, hardening=1_000.0, thermal=th)


def generate_powder_tile_pool(tile_m: float, layer_m: float, dx: float, *,
                              d50=28e-6, d_min=16e-6, d_max=40e-6, n_tiles=4):
    """Pre-generate ``n_tiles`` realistic spherical powder bed tiles of size ``tile_m x tile_m``
    and voxelise each to boolean (nt, nt, nz_layer) in ~1 s total (vs ~4 min/layer for 10,000 spheres)."""
    nt = int(round(tile_m / dx))
    nz_l = int(round(layer_m / dx))
    tiles = []
    packings = []
    for s in range(n_tiles):
        bed = rain_powder((0.0, tile_m, 0.0, tile_m), floor=0.0, layer=layer_m,
                          d50=d50, d_min=d_min, d_max=d_max, seed=500 + s, patience=200)
        fill = voxelise(bed, dx, (nt, nt, nz_l), origin=(0.0, 0.0, 0.0), sub=2, labels=False)
        tiles.append(fill >= 0.45)
        packings.append(float(bed.packing_density))
    return tiles, float(np.mean(packings))


def assemble_powder_layer(tiles, nx: int, ny: int, seed: int) -> np.ndarray:
    """Tile randomized, rotated/flipped discrete spherical powder patches across (nx, ny, nz_l)."""
    rng = np.random.default_rng(seed)
    nt, _, nz_l = tiles[0].shape
    out = np.zeros((nx, ny, nz_l), dtype=bool)
    for ix in range(0, nx, nt):
        for iy in range(0, ny, nt):
            t = tiles[int(rng.integers(0, len(tiles)))]
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                t = np.rot90(t, k_rot, axes=(0, 1))
            if rng.random() < 0.5:
                t = t[::-1, :, :]
            # random periodic shift within tile so tile boundaries never align across layers
            sx, sy = int(rng.integers(0, nt)), int(rng.integers(0, nt))
            t = np.roll(np.roll(t, sx, axis=0), sy, axis=1)
            mx = min(nt, nx - ix)
            my = min(nt, ny - iy)
            out[ix:ix + mx, iy:iy + my, :] = t[:mx, :my, :]
    return out


def build_layer_scanpath(gyr, z_mm: float, L_xy_mm: float, margin_mm: float, layer_idx: int,
                         hatch_mm: float, hatch_offset_mm: float, speed_mm_s: float,
                         jump_speed_mm_s: float = 15000.0, rotation_deg: float = 67.0):
    ang = (layer_idx * rotation_deg) % 180.0
    vecs_mm, st = slice_scan_path(
        gyr, z_mm, (0.0, L_xy_mm, 0.0, L_xy_mm),
        hatch=hatch_mm, speed=speed_mm_s, angle_deg=ang,
        contour=False, contour_offset=0.0, hatch_offset=hatch_offset_mm,
        jump_speed=jump_speed_mm_s, h=0.005, min_vector=0.02,
    )
    vecs = [
        (
            (v.x0 + margin_mm) * 1e-3, (v.y0 + margin_mm) * 1e-3,
            (v.x1 + margin_mm) * 1e-3, (v.y1 + margin_mm) * 1e-3,
            v.speed * 1e-3, -1.0 if v.power is None else float(v.power),
        )
        for v in vecs_mm
    ]
    return vecs, st


def run_print_and_test(args):
    import cupy as cp

    os.makedirs(args.out, exist_ok=True)
    frames_dir = os.path.join(args.out, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    dx = args.dx
    nz_layer = int(round(args.layer / dx))
    layer_m = nz_layer * dx
    L_xy_mm = args.cell_size * args.repeat
    L_z_mm = args.cell_size * args.repeat
    n_layers = int(round((L_z_mm * 1e-3) / layer_m))
    margin_cells = 6
    margin_m = margin_cells * dx
    margin_mm = margin_m * 1e3

    nx_part = int(round((L_xy_mm * 1e-3) / dx))
    nx = nx_part + 2 * margin_cells
    ny = nx
    n_sub = 16                          # 160 um active solid/powder substrate below new layer
    nz_slab = n_sub + nz_layer + 2      # 23 cells active GPU slab (~1.04 M cells!)
    k_top_active = n_sub + nz_layer - 1

    mat = make_ti64_thermal()
    th = mat.thermal
    tt, HH = th.enthalpy_table(T_lo=-25.0, T_hi=8000.0, dT=1.0)
    HH_si = (HH * 1e6).astype(np.float32)
    tt_f32 = tt.astype(np.float32)
    kT_f32 = th.conductivity(tt).astype(np.float32)
    rho0 = th.rho * 1e12
    rc = rho0 * np.interp(tt, th.T, th.cp) * 1e-6
    alpha_max = float((th.conductivity(tt) / rc).max())
    dt = min(args.dt, 0.80 * dx * dx / (6.0 * alpha_max))
    H_ref = float(np.interp(args.T0, tt, HH * 1e6))

    # Ti and Al evaporation parameters (dominant Ti-6Al-4V vapour components)
    R_GAS = 8.314462618
    ev = AlloyEvaporation(components=(
        Vapour("Ti", x=0.864, T_boil=3287.0, H_vap=425000.0, M=0.04787),
        Vapour("Al", x=0.100, T_boil=2470.0, H_vap=294000.0, M=0.02698),
    ))
    c0, c1 = ev.components
    ev_pref0 = np.float32(c0.x * c0.gamma * ev.p0)
    ev_B0 = np.float32(c0.H_vap / R_GAS)
    ev_invTb0 = np.float32(1.0 / (c0.T_boil + 273.15))
    ev_mLv0 = np.float32((1.0 - ev.beta_r) * np.sqrt(c0.M / (2.0 * np.pi * R_GAS)) * (c0.H_vap / c0.M))
    ev_pref1 = np.float32(c1.x * c1.gamma * ev.p0)
    ev_B1 = np.float32(c1.H_vap / R_GAS)
    ev_invTb1 = np.float32(1.0 / (c1.T_boil + 273.15))
    ev_mLv1 = np.float32((1.0 - ev.beta_r) * np.sqrt(c1.M / (2.0 * np.pi * R_GAS)) * (c1.H_vap / c1.M))

    mod = cp.RawModule(code=_CUDA_SRC)
    k_calc = mod.get_function("pb_calc_k")
    k_step = mod.get_function("pb_heat_step")

    dev = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = dev["name"].decode() if isinstance(dev["name"], bytes) else str(dev["name"])
    print(f"GPU: {gpu_name}", flush=True)
    print(f"Printing 2x2x2 Gyroid sheet ({L_xy_mm:.2f}x{L_xy_mm:.2f}x{L_z_mm:.2f} mm, rho={args.density}): "
          f"dx={dx*1e6:.0f} um, layer={layer_m*1e6:.0f} um ({n_layers} layers), dt={dt*1e6:.2f} us, "
          f"slab=({nx},{ny},{nz_slab}) ({nx*ny*nz_slab/1e6:.2f} M cells)", flush=True)

    t_p0 = time.perf_counter()
    tiles, mean_pack = generate_powder_tile_pool(0.50e-3, layer_m, dx, d50=28e-6, d_min=16e-6, d_max=40e-6, n_tiles=4)
    print(f"Powder tile pool ready in {time.perf_counter() - t_p0:.2f}s (packing={mean_pack:.3f})", flush=True)

    # Full 3-D build archive (crop lateral margins right away -> exact nx_part x nx_part x n_layers*nz_layer)
    nz_part = n_layers * nz_layer
    build_state = np.zeros((nx_part, nx_part, nz_part), dtype=np.int8)      # 0=gas, 1=unmelted powder, 2=fused solid
    build_Tpeak = np.full((nx_part, nx_part, nz_part), args.T0, dtype=np.float16)

    # GPU slab buffers
    N = nx * ny * nz_slab
    block = 256
    grid = ((N + block - 1) // block,)
    tt_d = cp.asarray(tt_f32)
    HH_d = cp.asarray(HH_si)
    kT_d = cp.asarray(kT_f32)
    ntab = np.int32(len(tt_f32))
    t0_tab = np.float32(tt_f32[0])
    inv_dt_tab = np.float32(1.0 / (tt_f32[1] - tt_f32[0]))

    T_cur = cp.full((nx, ny, nz_slab), args.T0, dtype=cp.float32)
    T_nxt = cp.empty_like(T_cur)
    H_cur = cp.full((nx, ny, nz_slab), H_ref, dtype=cp.float32)
    H_nxt = cp.empty_like(H_cur)
    T_pk = cp.full((nx, ny, nz_slab), args.T0, dtype=cp.float32)
    kc = cp.empty_like(T_cur)
    state = cp.zeros((nx, ny, nz_slab), dtype=cp.int8)
    # Initial dense baseplate in [0 : n_sub]
    state[:, :, :n_sub] = 2

    gyr = TPMS("gyroid", cell_size=args.cell_size, kind="sheet", density=args.density)
    inv_r2 = np.float32(1.0 / (args.r0 * args.r0))
    laser_norm = np.float32(2.0 / (np.pi * args.r0 * args.r0))
    depth_inv = np.float32(1.0 / args.depth)
    P_abs_nom = float(args.P * args.absorptivity)

    t_build0 = time.perf_counter()
    layer_logs = []
    sl_part = (slice(margin_cells, margin_cells + nx_part), slice(margin_cells, margin_cells + nx_part))

    for L in range(n_layers):
        t_L0 = time.perf_counter()
        # 1. Recoat fresh discrete spherical powder layer into [n_sub : n_sub + nz_layer]
        pow_mask = assemble_powder_layer(tiles, nx, ny, seed=1000 + L)
        state[:, :, n_sub:n_sub + nz_layer] = cp.asarray(pow_mask.astype(np.int8))
        state[:, :, n_sub + nz_layer:] = 0
        T_cur[:, :, n_sub:] = args.T0
        H_cur[:, :, n_sub:] = H_ref
        T_pk[:, :, n_sub:] = args.T0

        # 2. Slice Gyroid sheet at layer mid-height
        z_mm = (L + 0.5) * layer_m * 1e3
        vecs, st_scan = build_layer_scanpath(
            gyr, z_mm, L_xy_mm, margin_mm, L,
            hatch_mm=args.hatch * 1e3, hatch_offset_mm=args.hatch_offset * 1e3,
            speed_mm_s=args.v * 1e3, jump_speed_mm_s=15000.0, rotation_deg=67.0,
        )

        # Precompute segment timeline
        seg = []
        tc = 0.0
        for (x0, y0, x1, y1, spd, pwr) in vecs:
            dist = float(np.hypot(x1 - x0, y1 - y0))
            dur = dist / max(spd, 1e-6)
            seg.append((tc, tc + dur, x0, y0, x1, y1, pwr))
            tc += dur
        t_end = tc + args.cool
        n_steps = int(np.ceil(t_end / dt))
        n_scan_steps = max(1, int(np.ceil(tc / dt)))

        # Frame trigger steps (e.g. 2 frames during scan per layer)
        f_targets = [
            max(1, int(round((kf + 0.65) / args.frames_per_layer * n_scan_steps)))
            for kf in range(args.frames_per_layer)
        ] if args.frames_per_layer > 0 else []
        f_idx = 0

        iseg = 0
        for step in range(n_steps):
            tm = (step + 0.5) * dt
            while iseg < len(seg) and seg[iseg][1] <= tm:
                iseg += 1
            xl = yl = -1.0
            P_abs = 0.0
            if iseg < len(seg) and seg[iseg][0] <= tm:
                a, b, x0, y0, x1, y1, pwr = seg[iseg]
                if pwr != 0.0:
                    s = (tm - a) / max(b - a, 1e-12)
                    xl = x0 + s * (x1 - x0)
                    yl = y0 + s * (y1 - y0)
                    P_abs = P_abs_nom if pwr < 0.0 else float(pwr * args.absorptivity)

            k_calc(grid, (block,), (
                T_cur, state, kT_d, t0_tab, inv_dt_tab, ntab,
                np.float32(args.powder_k), np.float32(args.gas_k), kc, np.int32(N),
            ))
            k_step(grid, (block,), (
                T_cur, H_cur, kc, state, HH_d, tt_d, ntab,
                np.float32(dx), np.float32(dt), np.float32(th.T_solidus), np.float32(H_ref),
                np.float32(xl), np.float32(yl), np.float32(P_abs), inv_r2,
                laser_norm, depth_inv, np.int32(k_top_active), np.float32(0.40), np.float32(args.T0),
                ev_pref0, ev_B0, ev_invTb0, ev_mLv0,
                ev_pref1, ev_B1, ev_invTb1, ev_mLv1,
                H_nxt, T_nxt, T_pk, np.int32(nx), np.int32(ny), np.int32(nz_slab),
            ))
            T_cur, T_nxt = T_nxt, T_cur
            H_cur, H_nxt = H_nxt, H_cur

            if f_idx < len(f_targets) and step >= f_targets[f_idx]:
                # Save compact live hot frame for ParaView movie!
                st_snap = asnumpy(state[sl_part[0], sl_part[1], n_sub:n_sub + nz_layer])
                T_snap = asnumpy(T_cur[sl_part[0], sl_part[1], n_sub - 4:n_sub + nz_layer]).astype(np.float16)
                np.savez_compressed(
                    os.path.join(frames_dir, f"L{L:03d}_f{f_idx:02d}.npz"),
                    layer=L, frame=f_idx, z_mm=z_mm,
                    xl_mm=float((xl - margin_m) * 1e3) if P_abs > 0 else np.nan,
                    yl_mm=float((yl - margin_m) * 1e3) if P_abs > 0 else np.nan,
                    layer_state=st_snap,
                    slab_T=T_snap,
                )
                f_idx += 1

        # 3. Record newly printed layer + remelting updates into permanent 3-D build archive
        st_host = asnumpy(state[sl_part[0], sl_part[1], :n_sub + nz_layer])
        tp_host = asnumpy(T_pk[sl_part[0], sl_part[1], :n_sub + nz_layer])
        # Global z index of slab index n_sub is L * nz_layer
        # Copy remelted overlap below n_sub (for L > 0) and newly printed [n_sub : n_sub + nz_layer]
        k_glob_start = L * nz_layer
        k_prev_ov = min(k_glob_start, n_sub)
        if k_prev_ov > 0:
            s_ov = slice(n_sub - k_prev_ov, n_sub)
            g_ov = slice(k_glob_start - k_prev_ov, k_glob_start)
            build_state[:, :, g_ov] = np.maximum(build_state[:, :, g_ov], st_host[:, :, s_ov])
            build_Tpeak[:, :, g_ov] = np.maximum(build_Tpeak[:, :, g_ov], tp_host[:, :, s_ov].astype(np.float16))
        build_state[:, :, k_glob_start:k_glob_start + nz_layer] = st_host[:, :, n_sub:n_sub + nz_layer]
        build_Tpeak[:, :, k_glob_start:k_glob_start + nz_layer] = tp_host[:, :, n_sub:n_sub + nz_layer].astype(np.float16)

        # Inter-layer recoat cooling (relax slab toward mild preheat T0 + 40 C, shift slab down by nz_layer)
        # Shifting slab downward by nz_layer keeps exact top of Layer L at index n_sub - 1!
        state[:, :, :n_sub] = state[:, :, nz_layer:n_sub + nz_layer]
        state[:, :, n_sub:] = 0
        T_pk[:, :, :n_sub] = T_pk[:, :, nz_layer:n_sub + nz_layer]
        T_pk[:, :, n_sub:] = args.T0
        # Inter-layer dwell (~5 s real recoater time cools slab to ~80 C preheat before next layer)
        T_preheat = args.T0 + 55.0
        H_preheat = float(np.interp(T_preheat, tt, HH * 1e6))
        T_cur[:, :, :n_sub] = T_preheat
        H_cur[:, :, :n_sub] = H_preheat
        T_cur[:, :, n_sub:] = args.T0
        H_cur[:, :, n_sub:] = H_ref

        dt_L = time.perf_counter() - t_L0
        fused_frac = float((build_state[:, :, k_glob_start:k_glob_start + nz_layer] == 2).mean())
        row = dict(layer=L, z_mm=z_mm, vectors=st_scan["hatch_vectors"],
                   scan_ms=st_scan["scan_time_s"] * 1e3, fused_frac=fused_frac, seconds=dt_L)
        layer_logs.append(row)
        if L % 4 == 0 or L == n_layers - 1:
            print(f"  Layer {L + 1:02d}/{n_layers} (z={z_mm:.3f}mm): "
                  f"{st_scan['hatch_vectors']} vecs, fused={fused_frac*100:.1f}%, {dt_L:.2f}s", flush=True)

    t_print = time.perf_counter() - t_build0
    print(f"ALL {n_layers} LAYERS PRINTED in {t_print:.1f}s! Archiving full {nx_part}x{nx_part}x{nz_part} volume...", flush=True)

    # Depowder printed 2x2x2 Gyroid sheet (fused metal state==2 + sintered satellites T_peak >= T_sinter)
    fill_for_dep = (build_state >= 1).astype(np.float32)
    solid_printed = depowder_mask(
        fill_for_dep, build_Tpeak.astype(np.float32),
        T_solidus=th.T_solidus, T_sinter=args.T_sinter, fill_threshold=0.5,
    )
    # Nominal CAD Gyroid on the EXACT same 200x200x200 grid
    h_mm = dx * 1e3
    xs = (np.arange(nx_part) + 0.5) * h_mm
    zs = (np.arange(nz_part) + 0.5) * h_mm
    X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
    solid_cad = np.asarray(gyr(X, Y, Z)) < 0.0

    # Geometric fidelity metrics at FULL dx = 10 um resolution!
    inter = int((solid_printed & solid_cad).sum())
    union = int((solid_printed | solid_cad).sum())
    iou = float(inter / max(union, 1))
    overmelt_frac = float((solid_printed & ~solid_cad).sum() / max(int(solid_cad.sum()), 1))
    undermelt_frac = float((~solid_printed & solid_cad).sum() / max(int(solid_cad.sum()), 1))
    print(f"FULL 10 um GEOMETRY: CAD rho={solid_cad.mean():.3f} ({int(solid_cad.sum()):,} vox), "
          f"Printed rho={solid_printed.mean():.3f} ({int(solid_printed.sum()):,} vox), "
          f"IoU={iou:.3f}, overmelt=+{overmelt_frac*100:.1f}%, undermelt=-{undermelt_frac*100:.1f}%", flush=True)

    print_meta = dict(
        gpu=gpu_name,
        geometry=dict(
            cell_size_mm=args.cell_size, repeat=args.repeat, kind="sheet", density_nominal=args.density,
            dx_um=dx * 1e6, layer_um=layer_m * 1e6, n_layers=n_layers,
            cad_rho=float(solid_cad.mean()), printed_rho=float(solid_printed.mean()),
            iou=iou, overmelt_frac=overmelt_frac, undermelt_frac=undermelt_frac,
        ),
        process=dict(
            P_W=args.P, absorptivity=args.absorptivity, v_m_s=args.v, r0_um=args.r0 * 1e6,
            hatch_um=args.hatch * 1e6, powder_k=args.powder_k, powder_packing=mean_pack,
            T_sinter=args.T_sinter, print_seconds=t_print, dt_us=dt * 1e6,
            layers=layer_logs,
        ),
    )
    with open(os.path.join(args.out, "print_meta.json"), "w") as fh:
        json.dump(print_meta, fh, indent=2)
    np.savez_compressed(
        os.path.join(args.out, "gyroid_printed_10um.npz"),
        dx_um=dx * 1e6,
        solid_printed=solid_printed,
        solid_cad=solid_cad,
        build_state=build_state,
        build_Tpeak=build_Tpeak,
    )
    if args.print_only:
        print("PRINT STAGE COMPLETE! Saved gyroid_printed_10um.npz and print_meta.json.", flush=True)
        return
    run_mech_stage(args)


def run_mech_stage(args):
    set_backend("cupy")
    with open(os.path.join(args.out, "print_meta.json")) as fh:
        print_meta = json.load(fh)
    P = np.load(os.path.join(args.out, "gyroid_printed_10um.npz"))
    solid_cad = P["solid_cad"].astype(bool)
    solid_printed = P["solid_printed"].astype(bool)
    build_Tpeak = P["build_Tpeak"].astype(np.float32)
    h_mm = float(P["dx_um"]) * 1e-3

    c = int(args.mech_coarsen)
    if c > 1:
        def _c_bool(m):
            a, b, d = (s // c for s in m.shape)
            return m[:a*c, :b*c, :d*c].reshape(a, c, b, c, d, c).mean(axis=(1, 3, 5)) >= 0.5
        def _c_max(m):
            a, b, d = (s // c for s in m.shape)
            return m[:a*c, :b*c, :d*c].reshape(a, c, b, c, d, c).max(axis=(1, 3, 5))
        s_cad_m = _c_bool(solid_cad)
        s_ab_m = _c_bool(solid_printed)
        tp_m = _c_max(build_Tpeak)
        h_fem = h_mm * c
    else:
        s_cad_m = solid_cad
        s_ab_m = solid_printed
        tp_m = build_Tpeak
        h_fem = h_mm

    strains = tuple(float(v) for v in args.strains.split(","))
    print("\n" + "=" * 72, flush=True)
    print(f"GPU J2 ELASTOPLASTIC COMPRESSION TESTS (Ti-6Al-4V, h_fem={h_fem*1e3:.0f} um)", flush=True)
    print("=" * 72, flush=True)

    def _s02(v):
        return f"{v:.1f} MPa" if v is not None else "n/a"

    res_cad = uniaxial_compression_test(
        s_cad_m, h_fem, TI6AL4V_LPBF, strain_steps=strains, solver="gmg", tol=args.fem_tol, verbose=False,
    )
    print(f"[CAD]         rho={res_cad.relative_density:.3f} | E={res_cad.E_eff_MPa/1e3:.2f} GPa | "
          f"sig02={_s02(res_cad.sigma_02_MPa)} | peak={res_cad.sigma_peak_MPa:.1f} MPa ({res_cad.seconds:.1f}s)", flush=True)

    res_ab = uniaxial_compression_test(
        s_ab_m, h_fem, TI6AL4V_LPBF, strain_steps=strains, solver="gmg", tol=args.fem_tol, verbose=False,
    )
    print(f"[AS-BUILT]    rho={res_ab.relative_density:.3f} | E={res_ab.E_eff_MPa/1e3:.2f} GPa | "
          f"sig02={_s02(res_ab.sigma_02_MPa)} | peak={res_ab.sigma_peak_MPa:.1f} MPa | "
          f"pores={res_ab.n_pores} ({res_ab.pore_fraction*100:.2f}%) ({res_ab.seconds:.1f}s)", flush=True)

    res_ab_rs = uniaxial_compression_test(
        s_ab_m, h_fem, TI6AL4V_LPBF, strain_steps=strains, T_peak_grid=tp_m,
        T_solidus=1605.0, alpha_cte=9.5e-6, T_relax=800.0, T0=args.T0,
        solver="gmg", tol=args.fem_tol, verbose=False,
    )
    print(f"[AS-BUILT+RS] rho={res_ab_rs.relative_density:.3f} | E={res_ab_rs.E_eff_MPa/1e3:.2f} GPa | "
          f"sig02={_s02(res_ab_rs.sigma_02_MPa)} | peak={res_ab_rs.sigma_peak_MPa:.1f} MPa ({res_ab_rs.seconds:.1f}s)", flush=True)

    out_json = dict(
        **print_meta,
        mechanical=dict(
            h_fem_um=h_fem * 1e3,
            cad=res_cad.summary(),
            as_built=res_ab.summary(),
            as_built_with_rs=res_ab_rs.summary(),
            curves=dict(
                cad=dict(strain=res_cad.strains.tolist(), stress_MPa=res_cad.stresses_MPa.tolist()),
                as_built=dict(strain=res_ab.strains.tolist(), stress_MPa=res_ab.stresses_MPa.tolist()),
                as_built_with_rs=dict(strain=res_ab_rs.strains.tolist(), stress_MPa=res_ab_rs.stresses_MPa.tolist()),
            ),
        ),
    )
    with open(os.path.join(args.out, "gyroid_results.json"), "w") as fh:
        json.dump(out_json, fh, indent=2)
    np.savez_compressed(
        os.path.join(args.out, "gyroid_mech_fields.npz"),
        h_fem_mm=h_fem,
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
    print("ALL DONE! Saved results to", args.out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-size", type=float, default=1.0)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--density", type=float, default=0.30)
    ap.add_argument("--dx", type=float, default=10e-6)
    ap.add_argument("--dt", type=float, default=1.5e-6)
    ap.add_argument("--layer", type=float, default=50e-6)
    ap.add_argument("--P", type=float, default=210.0)
    ap.add_argument("--absorptivity", type=float, default=0.38)
    ap.add_argument("--v", type=float, default=1.5)
    ap.add_argument("--r0", type=float, default=38e-6)
    ap.add_argument("--depth", type=float, default=28e-6)
    ap.add_argument("--hatch", type=float, default=70e-6)
    ap.add_argument("--hatch-offset", type=float, default=18e-6)
    ap.add_argument("--cool", type=float, default=300e-6)
    ap.add_argument("--powder-k", type=float, default=0.02)
    ap.add_argument("--gas-k", type=float, default=0.001)
    ap.add_argument("--T0", type=float, default=25.0)
    ap.add_argument("--T-sinter", type=float, default=1350.0)
    ap.add_argument("--frames-per-layer", type=int, default=2)
    ap.add_argument("--mech-coarsen", type=int, default=2, help="FEM coarsen factor (2 => 20 um, 5 vox/wall)")
    ap.add_argument("--fem-tol", type=float, default=1e-4)
    ap.add_argument("--strains", default="0.002,0.006,0.012,0.020,0.030")
    ap.add_argument("--print-only", action="store_true")
    ap.add_argument("--mech-only", action="store_true")
    ap.add_argument("--out", default="/content/gyroid_pb_10um")
    args = ap.parse_args()
    if args.mech_only:
        run_mech_stage(args)
    else:
        run_print_and_test(args)


if __name__ == "__main__":
    main()
