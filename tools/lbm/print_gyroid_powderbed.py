"""Layer-by-layer LPBF print of a Ti-6Al-4V gyroid sheet from a discrete powder bed, then its
residual stress and compression (GPU). Default: 2x2x2 cells of 1 mm at dx = 10 um.

This is a heat-conduction model with a settling rule for the melt. It has **no melt flow**: no
Marangoni flow, recoil or keyhole, and so no keyhole pores and no balling
(``print_gyroid_lattice.py`` uses the free-surface flow solver).

Model
-----
* Spherical powder (d50 = 28 um) voxelised into every layer; loose powder conducts
  ``--powder-k``, the gas between the grains ``--gas-k`` of the solid.
* Moving slab with k(T), cp(T), latent heat, a Gaussian beam absorbed over ``--depth`` along
  67-degree rotated hatches, and evaporation and radiation at the surface.
* A powder cell becomes metal when it melts. Molten metal then sinks into the gas below it, one
  cell per ``dx / --v-settle``, and the gas rises to the surface (``pb_settle``). Metal and heat
  move with the cell, so no metal is created: a melted powder layer sinks to about its packing
  fraction, and the next recoat fills the hollow up to the blade. Gas that the melt freezes over
  stays as a pore. The settling is vertical only: capillary levelling between columns is not
  modelled, so surfaces are rougher than a flow model gives.
* ``--extra-layers`` are printed above the part and cut off, because the top of a build always
  lies below the blade.
* The slab is set to a uniform preheat between layers; heat does not build up over the part.
* The residual stress is a layer-by-layer thermal contraction (not calibrated), and the
  compression test starts from it after the part is cut off the plate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

from tpmsfem.backend import asnumpy, set_backend
from tpmsfem.fem.materials import Material, SS316L, TI6AL4V_LPBF, ThermalProperties
from tpmsfem.geometry import TPMS
from tpmsfem.process.meltpool import AlloyEvaporation, Vapour
from tpmsfem.process.powder import rain_powder, voxelise
from tpmsfem.process.scanpath import slice_scan_path
from tpmsfem.fem.fracture import TI6AL4V_LI2024, BaoWierzbicki
from tpmsfem.process.thermomech import depowder_mask, solve_residual_stress, uniaxial_compression_test

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "zenodo"))
from stored import stored  # noqa: E402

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

    if (st == 1 && T_new >= Ts) state[idx] = 2;       // melted powder is metal from now on

    H_out[idx] = H_new;
    T_out[idx] = T_new;
    if (T_new > T_peak[idx]) T_peak[idx] = T_new;
}

// =========================================================================
// Fused RKL2 (Runge-Kutta-Legendre 2nd-order super-time-stepping) kernels
// with O(1) uniform H -> (T, k_solid) lookup tables for dx = 5 um builds.
// =========================================================================
__device__ __forceinline__ float eval_rhs_diffusion_laser(
    const int idx, const int i, const int j, const int k,
    const int nx, const int ny, const int nz, const int k_top_active,
    const float* __restrict__ H, const signed char* __restrict__ state,
    const float* __restrict__ T_of_H, const float* __restrict__ k_of_H,
    const float H_min, const float inv_dH, const int nhtab,
    const float k_pow_fac, const float k_gas_fac,
    const float dx, const float inv_dx2,
    const float xl, const float yl, const float P_abs, const float inv_r2,
    const float laser_norm, const float depth_inv)
{
    signed char st = state[idx];
    float Hc = H[idx];
    float Tc = lookup_uniform(T_of_H, Hc, H_min, inv_dH, nhtab);
    float ks = lookup_uniform(k_of_H, Hc, H_min, inv_dH, nhtab);
    float ka = (st == 2) ? ks : ((st == 1) ? ks * k_pow_fac : ks * k_gas_fac);

    float div = 0.0f;
    #define NB_FLUX(nb_idx) { \
        signed char nst = state[(nb_idx)]; \
        float Hn = H[(nb_idx)]; \
        float Tn = lookup_uniform(T_of_H, Hn, H_min, inv_dH, nhtab); \
        float ksn = lookup_uniform(k_of_H, Hn, H_min, inv_dH, nhtab); \
        float kb = (nst == 2) ? ksn : ((nst == 1) ? ksn * k_pow_fac : ksn * k_gas_fac); \
        float kf = (ka + kb > 1e-12f) ? (2.0f * ka * kb / (ka + kb)) : 0.0f; \
        div += kf * (Tn - Tc) * inv_dx2; \
    }
    if (i > 0)          NB_FLUX(idx - ny * nz)
    if (i + 1 < nx)     NB_FLUX(idx + ny * nz)
    if (j > 0)          NB_FLUX(idx - nz)
    if (j + 1 < ny)     NB_FLUX(idx + nz)
    if (k > 0)          NB_FLUX(idx - 1)
    if (k < k_top_active) NB_FLUX(idx + 1)
    #undef NB_FLUX

    float q_src = 0.0f;
    if (P_abs > 0.0f && st >= 1) {
        float xc = ((float)i + 0.5f) * dx;
        float yc = ((float)j + 0.5f) * dx;
        float r2 = (xc - xl) * (xc - xl) + (yc - yl) * (yc - yl);
        if (r2 * inv_r2 < 9.0f) {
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

    float cap_scale = (st >= 1) ? 1.0f : 0.35f;
    return (div + q_src) / cap_scale;
}

__global__ void pb_rkl2_stage0(
    const float* __restrict__ H0, const signed char* __restrict__ state,
    const float* __restrict__ T_of_H, const float* __restrict__ k_of_H,
    const float H_min, const float inv_dH, const int nhtab,
    const float k_pow_fac, const float k_gas_fac,
    const float dx, const float dt_mu_t1, const float H_ref,
    const float xl, const float yl, const float P_abs, const float inv_r2,
    const float laser_norm, const float depth_inv, const int k_top_active,
    float* __restrict__ L0_out, float* __restrict__ Y1_out,
    const int nx, const int ny, const int nz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = nx * ny * nz;
    if (idx >= N) return;
    int k = idx % nz;
    int tmp = idx / nz;
    int j = tmp % ny;
    int i = tmp / ny;
    if (k == 0 || k > k_top_active) {
        L0_out[idx] = 0.0f;
        Y1_out[idx] = H_ref;
        return;
    }
    float rhs = eval_rhs_diffusion_laser(
        idx, i, j, k, nx, ny, nz, k_top_active,
        H0, state, T_of_H, k_of_H, H_min, inv_dH, nhtab, k_pow_fac, k_gas_fac,
        dx, 1.0f / (dx * dx), xl, yl, P_abs, inv_r2, laser_norm, depth_inv);
    L0_out[idx] = rhs;
    float y1 = H0[idx] + dt_mu_t1 * rhs;
    if (y1 < H_ref) y1 = H_ref;
    Y1_out[idx] = y1;
}

__global__ void pb_rkl2_stageJ(
    const float* __restrict__ H0, const float* __restrict__ L0,
    const float* __restrict__ Y_jm1, const float* __restrict__ Y_jm2,
    const signed char* __restrict__ state,
    const float* __restrict__ T_of_H, const float* __restrict__ k_of_H,
    const float H_min, const float inv_dH, const int nhtab,
    const float k_pow_fac, const float k_gas_fac,
    const float dx, const float mu_j, const float nu_j,
    const float dt_mu_tj, const float dt_gamma_tj, const float H_ref,
    const float xl, const float yl, const float P_abs, const float inv_r2,
    const float laser_norm, const float depth_inv, const int k_top_active,
    float* __restrict__ Y_j_out,
    const int nx, const int ny, const int nz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = nx * ny * nz;
    if (idx >= N) return;
    int k = idx % nz;
    int tmp = idx / nz;
    int j = tmp % ny;
    int i = tmp / ny;
    if (k == 0 || k > k_top_active) {
        Y_j_out[idx] = H_ref;
        return;
    }
    float rhs = eval_rhs_diffusion_laser(
        idx, i, j, k, nx, ny, nz, k_top_active,
        Y_jm1, state, T_of_H, k_of_H, H_min, inv_dH, nhtab, k_pow_fac, k_gas_fac,
        dx, 1.0f / (dx * dx), xl, yl, P_abs, inv_r2, laser_norm, depth_inv);
    float yj = mu_j * Y_jm1[idx] + nu_j * Y_jm2[idx] + (1.0f - mu_j - nu_j) * H0[idx]
             + dt_mu_tj * rhs + dt_gamma_tj * L0[idx];
    if (yj < H_ref) yj = H_ref;
    Y_j_out[idx] = yj;
}

// Pointwise sub-stepped radiation + Ti/Al alloy evaporation cooling, T_peak & phase consolidation
__global__ void pb_rkl2_finalize(
    float* __restrict__ H, float* __restrict__ T_out, float* __restrict__ T_peak,
    signed char* __restrict__ state,
    const float* __restrict__ T_of_H,
    const float H_min, const float inv_dH, const int nhtab,
    const float dx, const float dt_macro, const float Ts, const float H_ref,
    const int k_top_active, const float emiss, const float T_amb,
    const float ev_pref0, const float ev_B0, const float ev_invTb0, const float ev_mLv0,
    const float ev_pref1, const float ev_B1, const float ev_invTb1, const float ev_mLv1,
    const int nx, const int ny, const int nz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = nx * ny * nz;
    if (idx >= N) return;
    int k = idx % nz;
    int tmp = idx / nz;
    int j = tmp % ny;
    int i = tmp / ny;
    if (k == 0 || k > k_top_active) {
        H[idx] = H_ref;
        T_out[idx] = T_amb;
        return;
    }
    signed char st = state[idx];
    float Hc = H[idx];
    float Tc = lookup_uniform(T_of_H, Hc, H_min, inv_dH, nhtab);

    // Sub-stepped surface radiation + alloy evaporative cooling (4 substeps for smooth high-T clamping)
    if (st >= 1) {
        bool exposed = (k == k_top_active) || (state[idx + 1] == 0);
        if (exposed && Tc > T_amb + 1.0f) {
            float dt_sub = 0.25f * dt_macro;
            float T0k = T_amb + 273.15f;
            float T0k4 = T0k * T0k * T0k * T0k;
            for (int sub = 0; sub < 4; ++sub) {
                if (Tc <= T_amb + 1.0f) break;
                float Tk = fmaxf(Tc + 273.15f, 300.0f);
                float q_rad = emiss * 5.6703744e-8f * (Tk * Tk * Tk * Tk - T0k4);
                float invTk = 1.0f / Tk;
                float invSqrtTk = rsqrtf(Tk);
                float e0 = fminf(ev_B0 * (ev_invTb0 - invTk), 35.0f);
                float e1 = fminf(ev_B1 * (ev_invTb1 - invTk), 35.0f);
                float q_ev = (ev_mLv0 * ev_pref0 * expf(e0) + ev_mLv1 * ev_pref1 * expf(e1)) * invSqrtTk;
                float dH = dt_sub * (q_rad + q_ev) / dx;
                Hc = fmaxf(Hc - dH, H_ref);
                Tc = lookup_uniform(T_of_H, Hc, H_min, inv_dH, nhtab);
            }
        }
    }

    if (st == 1 && Tc >= Ts) state[idx] = 2;          // melted powder is metal from now on

    H[idx] = Hc;
    T_out[idx] = Tc;
    if (Tc > T_peak[idx]) T_peak[idx] = Tc;
}

// Molten metal sinks by one cell into the gas below it; the gas moves up. One thread per column.
// The cell moves with its enthalpy, temperature and peak temperature: metal and heat are conserved.
__global__ void pb_settle(
    signed char* __restrict__ state, float* __restrict__ H, float* __restrict__ T,
    float* __restrict__ T_peak, const float Ts, const int k_top_active,
    const int nx, const int ny, const int nz)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= nx * ny) return;
    int base = col * nz;
    for (int k = 1; k < k_top_active; ++k) {
        int a = base + k, b = a + 1;
        if (state[a] == 0 && state[b] == 2 && T[b] >= Ts) {
            float t;
            state[a] = 2; state[b] = 0;
            t = H[a]; H[a] = H[b]; H[b] = t;
            t = T[a]; T[a] = T[b]; T[b] = t;
            t = T_peak[a]; T_peak[a] = T_peak[b]; T_peak[b] = t;
        }
    }
}

} // extern "C"
"""


def make_ti64_thermal():
    T = np.array([25.0, 1605.0, 1655.0, 6000.0])
    k = np.array([7.0, 27.0, 33.4, 33.4])
    cp_arr = np.array([550.0, 760.0, 831.0, 831.0])
    th = ThermalProperties.from_si(T, k, cp_arr, 4430.0, 2.86e5, 1605.0, 1655.0)
    return Material(name="Ti-6Al-4V", E=110_000.0, nu=0.32, yield_stress=950.0, hardening=1_000.0, thermal=th)


def make_316l_thermal():
    """Solid 9.23 + 0.0139 T and liquid 5.5 + 0.0133 T W/m/K, solid 415 + 0.1838 T and liquid 830 J/kg/K (T in K), latent
    heat 2.6e5 J/kg, 7950 kg/m^3, 1658-1723 K: the 316L values listed with the tracks of ``--material 316L`` in
    ``calibrate_powderbed.py`` (PMC10890519, Table 2)."""
    T = np.array([25.0, 1385.0, 1450.0, 2817.0, 6000.0])
    k = np.array([13.4, 32.3, 28.4, 46.6, 46.6])
    cp_arr = np.array([470.0, 720.0, 830.0, 830.0, 830.0])
    th = ThermalProperties.from_si(T, k, cp_arr, 7950.0, 2.6e5, 1385.0, 1450.0)
    return Material(name="316L", E=SS316L.E, nu=SS316L.nu, yield_stress=SS316L.yield_stress, hardening=SS316L.hardening,
                    thermal=th)


# per alloy: thermal model, mechanical preset, thermal expansion [1/K], solidus [C], minimum measured absorptivity and
# melting enthalpy [J/m^3] of Ye et al. (Table 1), the two dominant vapours. The 316L vapours, expansion and strength
# are typical handbook values, and its stress relaxation still uses the 800 C of Ti-6Al-4V: not calibrated
ALLOYS = {
    "Ti-6Al-4V": dict(thermal=make_ti64_thermal, mech=TI6AL4V_LPBF, alpha=9.5e-6, T_melt=1605.0, Am=0.26, Hm=5.233e9, vapours=(
        Vapour("Ti", x=0.864, T_boil=3287.0, H_vap=425000.0, M=0.04787),
        Vapour("Al", x=0.100, T_boil=2470.0, H_vap=294000.0, M=0.02698))),
    "316L": dict(thermal=make_316l_thermal, mech=SS316L, alpha=18e-6, T_melt=1385.0, Am=0.28, Hm=8.999e9, vapours=(
        Vapour("Fe", x=0.66, T_boil=2861.0, H_vap=340000.0, M=0.05585),
        Vapour("Cr", x=0.18, T_boil=2671.0, H_vap=339500.0, M=0.05200))),
}


def measured_absorptivity(P, v, r0, material="Ti-6Al-4V"):
    """Share of the laser power an alloy absorbs, from the calorimetry of Ye et al. (LLNL-JRNL-763217, eq. 6), one law for
    Ti-6Al-4V, 316L and In625: 0.70 (1 - exp(-0.66 x)) with x = Am P / (pi Hm v r0^2), and not below Am, the smallest
    value they measured (their Table 1: Am = 0.26, Hm = 5233 J/cm^3 for Ti-6Al-4V; 0.28 and 8999 for 316L). ``P`` [W],
    ``v`` [m/s], ``r0`` 1/e^2 beam radius [m]. Fitted above the start of keyhole melting (x about 1 to 12); near
    x = 1-2 their data scatter by about 0.1."""
    a = ALLOYS[material]
    x = a["Am"] * P / (np.pi * a["Hm"] * v * r0 ** 2)
    return float(max(a["Am"], 0.70 * (1.0 - np.exp(-0.66 * x))))


def evaporation_constants(material="Ti-6Al-4V"):
    """The two dominant vapours of the alloy: for each its pressure factor, H_vap / R, 1 / T_boil and flux factor, in the
    order the kernels take them."""
    R_GAS = 8.314462618
    ev = AlloyEvaporation(components=ALLOYS[material]["vapours"])
    out = []
    for c in ev.components:
        out += [c.x * c.gamma * ev.p0, c.H_vap / R_GAS, 1.0 / (c.T_boil + 273.15),
                (1.0 - ev.beta_r) * np.sqrt(c.M / (2.0 * np.pi * R_GAS)) * (c.H_vap / c.M)]
    return tuple(np.float32(q) for q in out)


def generate_powder_tile_pool(tile_m: float, layer_m: float, dx: float, *,
                              d50=28e-6, d_min=16e-6, d_max=40e-6, n_tiles=4):
    """``n_tiles`` powder beds of ``tile_m x tile_m`` and depth ``layer_m``, voxelised to boolean
    (nt, nt, nz): tiling them is far cheaper than spreading every layer grain by grain."""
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


def recoat_state(state, bed, k_top: int):
    """Cells of ``state`` (0 gas, 1 powder, 2 metal) that a fresh layer fills with powder: every
    ``bed`` cell with open gas above it, up to the blade at ``k_top`` (exclusive). ``bed`` covers
    the top ``bed.shape[2]`` cells below the blade. Gas enclosed under metal or powder is not
    reached. The powder ends where it meets the surface, so grains there are cut."""
    n = bed.shape[2]
    top = state[:, :, k_top - n:k_top]
    open_ = (top[:, :, ::-1] != 0).cumsum(axis=2)[:, :, ::-1] == 0
    return open_ & bed


def compare_with_design(solid, metal, design_at, max_low):
    """Shape of the print against the design, after moving the design down to where the print lies.

    A melted layer sinks to about its packing fraction, so the whole part ends up below the slices
    it was scanned from: by ``layer (1 / packing - 1)`` in the steady state. ``design_at(m)`` is the
    design ``m`` cells higher up. Returns the shift with the largest overlap (0..``max_low``
    cells) and the overlap (intersection over union), the share of the design that is metal, and
    the solid outside the design over the design volume, at that shift and without it."""
    def at(m):
        q = design_at(m)
        n = max(int(q.sum()), 1)
        both = int((solid & q).sum())
        return dict(iou=both / max(int(solid.sum()) + int(q.sum()) - both, 1),
                    metal_in_design=float((metal & q).sum() / n),
                    solid_outside=float((solid & ~q).sum() / n))
    rows = [at(m) for m in range(max_low + 1)]
    best = int(np.argmax([r["iou"] for r in rows]))
    return dict(low_cells=best, aligned=rows[best], as_scanned=rows[0])


def build_layer_scanpath(gyr, z_mm: float, L_xy_mm: float, margin_mm: float, layer_idx: int,
                         hatch_mm: float, hatch_offset_mm: float, speed_mm_s: float,
                         jump_speed_mm_s: float = 15000.0, rotation_deg: float = 67.0,
                         contour: bool = False, contour_offset_mm: float = 0.03,
                         melt_width_mm: float | None = None, z_comp_mm: float = 0.0):
    ang = (layer_idx * rotation_deg) % 180.0
    vecs_mm, st = slice_scan_path(
        gyr, z_mm, (0.0, L_xy_mm, 0.0, L_xy_mm),
        hatch=hatch_mm, speed=speed_mm_s, angle_deg=ang,
        contour=contour, contour_offset=contour_offset_mm, hatch_offset=hatch_offset_mm,
        jump_speed=jump_speed_mm_s, h=0.0025 if melt_width_mm else 0.005, min_vector=0.02,
        melt_width=melt_width_mm, z_comp=z_comp_mm,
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
    n_part_layers = int(round((L_z_mm * 1e-3) / layer_m))
    n_layers = n_part_layers + max(0, int(args.extra_layers))
    margin_cells = max(6, int(round(40e-6 / dx)))
    margin_m = margin_cells * dx
    margin_mm = margin_m * 1e3

    nx_part = int(round((L_xy_mm * 1e-3) / dx))
    nx = nx_part + 2 * margin_cells
    ny = nx
    # depth kept below the new layer: the hollow left by the melted layer and the metal under it
    n_sub = max(16, int(round(args.depth_below / dx)))
    nz_slab = n_sub + nz_layer + 2
    k_top_active = n_sub + nz_layer - 1

    mat = ALLOYS[args.material]["thermal"]()
    th = mat.thermal
    tt, HH = th.enthalpy_table(T_lo=-25.0, T_hi=8000.0, dT=1.0)
    HH_si = (HH * 1e6).astype(np.float32)
    tt_f32 = tt.astype(np.float32)
    kT_f32 = th.conductivity(tt).astype(np.float32)
    rho0 = th.rho * 1e12
    rc = rho0 * np.interp(tt, th.T, th.cp) * 1e-6
    alpha_max = float((th.conductivity(tt) / rc).max())
    dt_cfl = dx * dx / (6.0 * alpha_max)
    rkl_s = int(args.rkl2_stages)
    if rkl_s >= 2:
        dt_rkl_lim = 0.25 * (rkl_s * rkl_s + rkl_s - 2) * dt_cfl
        dt = min(args.dt, 0.72 * dt_rkl_lim)
    else:
        dt = min(args.dt, 0.80 * dt_cfl)
    H_ref = float(np.interp(args.T0, tt, HH * 1e6))

    # Uniform O(1) lookup tables T(H) and k_solid(H) for RKL2 fused kernels
    nhtab = 4096
    H_min = float(HH_si[0])
    H_max = float(HH_si[-1])
    H_unif = np.linspace(H_min, H_max, nhtab, dtype=np.float64)
    T_of_H_f32 = np.interp(H_unif, HH_si.astype(np.float64), tt).astype(np.float32)
    k_of_H_f32 = th.conductivity(T_of_H_f32.astype(np.float64)).astype(np.float32)
    inv_dH = np.float32((nhtab - 1) / (H_max - H_min))

    # Precompute RKL2 recurrence coefficients (Meyer, Balsara & Aslam 2014)
    rkl_coeffs = []
    dt_mu_t1 = np.float32(0.0)
    if rkl_s >= 2:
        b = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        for j in range(3, rkl_s + 1):
            b.append((j * j + j - 2.0) / (2.0 * j * (j + 1.0)))
        w1 = 4.0 / (rkl_s * rkl_s + rkl_s - 2.0)
        dt_mu_t1 = np.float32(dt * b[1] * w1)
        for j in range(2, rkl_s + 1):
            mu_j = (2.0 * j - 1.0) / j * (b[j] / b[j - 1])
            nu_j = -(j - 1.0) / j * (b[j] / b[j - 2])
            mu_tj = mu_j * w1
            gamma_tj = -(1.0 - b[j - 1]) * mu_tj
            rkl_coeffs.append((
                np.float32(mu_j), np.float32(nu_j),
                np.float32(dt * mu_tj), np.float32(dt * gamma_tj),
            ))

    ev_pref0, ev_B0, ev_invTb0, ev_mLv0, ev_pref1, ev_B1, ev_invTb1, ev_mLv1 = evaporation_constants(args.material)

    mod = cp.RawModule(code=_CUDA_SRC)
    k_calc = mod.get_function("pb_calc_k")
    k_step = mod.get_function("pb_heat_step")
    k_rkl0 = mod.get_function("pb_rkl2_stage0")
    k_rklJ = mod.get_function("pb_rkl2_stageJ")
    k_rklF = mod.get_function("pb_rkl2_finalize")
    k_settle = mod.get_function("pb_settle")

    dev = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = dev["name"].decode() if isinstance(dev["name"], bytes) else str(dev["name"])
    scheme_str = f"RKL2(s={rkl_s})" if rkl_s >= 2 else "Explicit"
    print(f"GPU: {gpu_name}", flush=True)
    print(f"Printing {args.repeat}x{args.repeat}x{args.repeat} Gyroid sheet ({L_xy_mm:.2f}x{L_xy_mm:.2f}x{L_z_mm:.2f} mm, rho={args.density}): "
          f"dx={dx*1e6:.1f} um, layer={layer_m*1e6:.0f} um ({n_layers} layers), {scheme_str} dt={dt*1e6:.2f} us, "
          f"slab=({nx},{ny},{nz_slab}) ({nx*ny*nz_slab/1e6:.2f} M cells)", flush=True)

    t_p0 = time.perf_counter()
    tile_m = 0.25e-3
    n_bed = min(3 * nz_layer, n_sub + nz_layer - 1)              # a recoat fills hollows up to this depth
    tiles, mean_pack = generate_powder_tile_pool(tile_m, n_bed * dx, dx, d50=28e-6, d_min=16e-6, d_max=40e-6, n_tiles=4)
    print(f"Powder tile pool ready in {time.perf_counter() - t_p0:.2f}s (packing={mean_pack:.3f})", flush=True)

    # Full 3-D build archive (crop lateral margins right away -> exact nx_part x nx_part x n_layers*nz_layer)
    nz_part = n_layers * nz_layer
    build_state = np.zeros((nx_part, nx_part, nz_part), dtype=np.int8)      # 0=gas, 1=unmelted powder, 2=fused solid
    build_Tpeak = np.full((nx_part, nx_part, nz_part), args.T0, dtype=np.float16)

    # GPU slab buffers
    N = nx * ny * nz_slab
    block = 256
    grid = ((N + block - 1) // block,)
    grid_col = ((nx * ny + block - 1) // block,)
    settle_every = max(1, int(round(dx / (args.v_settle * dt)))) if args.v_settle > 0.0 else 0
    tt_d = cp.asarray(tt_f32)
    HH_d = cp.asarray(HH_si)
    kT_d = cp.asarray(kT_f32)
    T_of_H_d = cp.asarray(T_of_H_f32)
    k_of_H_d = cp.asarray(k_of_H_f32)
    ntab = np.int32(len(tt_f32))
    nhtab_i32 = np.int32(nhtab)
    H_min_f32 = np.float32(H_min)
    t0_tab = np.float32(tt_f32[0])
    inv_dt_tab = np.float32(1.0 / (tt_f32[1] - tt_f32[0]))

    T_cur = cp.full((nx, ny, nz_slab), args.T0, dtype=cp.float32)
    T_nxt = cp.empty_like(T_cur)
    H_cur = cp.full((nx, ny, nz_slab), H_ref, dtype=cp.float32)
    H_nxt = cp.empty_like(H_cur)
    T_pk = cp.full((nx, ny, nz_slab), args.T0, dtype=cp.float32)
    kc = cp.empty_like(T_cur) if rkl_s < 2 else None
    if rkl_s >= 2:
        L0_d = cp.empty_like(H_cur)
        Y_a = cp.empty_like(H_cur)
        Y_b = cp.empty_like(H_cur)
        Y_c = cp.empty_like(H_cur)
    state = cp.zeros((nx, ny, nz_slab), dtype=cp.int8)
    # Initial dense baseplate in [0 : n_sub]
    state[:, :, :n_sub] = 2

    gyr = TPMS("gyroid", cell_size=args.cell_size, kind="sheet", density=args.density)
    r_heat = float(np.hypot(args.r0, args.melt_spread))      # beam radius widened by what flow spreads
    inv_r2 = np.float32(1.0 / (r_heat * r_heat))
    laser_norm = np.float32(2.0 / (np.pi * r_heat * r_heat))
    depth_inv = np.float32(1.0 / args.depth)
    P_abs_nom = float(args.P * args.absorptivity)
    dx_f32 = np.float32(dx)
    dt_f32 = np.float32(dt)
    Ts_f32 = np.float32(th.T_solidus)
    H_ref_f32 = np.float32(H_ref)
    pow_k_f32 = np.float32(args.powder_k)
    gas_k_f32 = np.float32(args.gas_k)
    k_top_i32 = np.int32(k_top_active)
    emiss_f32 = np.float32(0.40)
    T0_f32 = np.float32(args.T0)
    nx_i32, ny_i32, nz_i32, N_i32 = np.int32(nx), np.int32(ny), np.int32(nz_slab), np.int32(N)

    t_build0 = time.perf_counter()
    layer_logs = []
    sl_part = (slice(margin_cells, margin_cells + nx_part), slice(margin_cells, margin_cells + nx_part))

    for L in range(n_layers):
        t_L0 = time.perf_counter()
        # 1. Recoat fresh discrete spherical powder layer into [n_sub : n_sub + nz_layer]
        # and into the hollows the melted layers left below it
        state[:, :, n_sub:] = 0
        T_cur[:, :, n_sub:] = args.T0
        H_cur[:, :, n_sub:] = H_ref
        T_pk[:, :, n_sub:] = args.T0
        k_blade = n_sub + nz_layer
        bed = cp.asarray(assemble_powder_layer(tiles, nx, ny, seed=1000 + L))
        new = recoat_state(state, bed, k_blade)
        sl_bed = (slice(None), slice(None), slice(k_blade - n_bed, k_blade))
        for arr, val in ((state, 1), (T_cur, args.T0), (H_cur, H_ref), (T_pk, args.T0)):
            arr[sl_bed] = cp.where(new, cp.asarray(val, dtype=arr.dtype), arr[sl_bed])

        # 2. Slice Gyroid sheet at layer mid-height
        z_mm = (L + 0.5) * layer_m * 1e3
        vecs, st_scan = build_layer_scanpath(
            gyr, z_mm, L_xy_mm, margin_mm, L,
            hatch_mm=args.hatch * 1e3, hatch_offset_mm=args.hatch_offset * 1e3,
            speed_mm_s=args.v * 1e3, jump_speed_mm_s=15000.0, rotation_deg=67.0,
            contour=args.contour, contour_offset_mm=args.contour_offset * 1e3,
            melt_width_mm=args.melt_width * 1e3 or None, z_comp_mm=args.z_comp * 1e3,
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

            xl_f32 = np.float32(xl)
            yl_f32 = np.float32(yl)
            P_abs_f32 = np.float32(P_abs)

            if rkl_s >= 2:
                k_rkl0(grid, (block,), (
                    H_cur, state, T_of_H_d, k_of_H_d, H_min_f32, inv_dH, nhtab_i32,
                    pow_k_f32, gas_k_f32, dx_f32, dt_mu_t1, H_ref_f32,
                    xl_f32, yl_f32, P_abs_f32, inv_r2, laser_norm, depth_inv, k_top_i32,
                    L0_d, Y_a, nx_i32, ny_i32, nz_i32,
                ))
                Y_jm2, Y_jm1, Y_out = H_cur, Y_a, Y_b
                for (mu_j, nu_j, dt_mu_tj, dt_gamma_tj) in rkl_coeffs:
                    k_rklJ(grid, (block,), (
                        H_cur, L0_d, Y_jm1, Y_jm2, state, T_of_H_d, k_of_H_d,
                        H_min_f32, inv_dH, nhtab_i32, pow_k_f32, gas_k_f32,
                        dx_f32, mu_j, nu_j, dt_mu_tj, dt_gamma_tj, H_ref_f32,
                        xl_f32, yl_f32, P_abs_f32, inv_r2, laser_norm, depth_inv, k_top_i32,
                        Y_out, nx_i32, ny_i32, nz_i32,
                    ))
                    # Rotate buffers without overwriting H_cur
                    if Y_jm2 is H_cur:
                        Y_jm2, Y_jm1, Y_out = Y_a, Y_b, Y_c
                    else:
                        Y_jm2, Y_jm1, Y_out = Y_jm1, Y_out, Y_jm2
                # Y_jm1 now holds Y_s -> swap into H_cur and finalize cooling/phase
                H_cur, Y_jm1 = Y_jm1, H_cur
                if Y_a is H_cur:
                    Y_a = Y_jm1
                elif Y_b is H_cur:
                    Y_b = Y_jm1
                else:
                    Y_c = Y_jm1
                k_rklF(grid, (block,), (
                    H_cur, T_cur, T_pk, state, T_of_H_d, H_min_f32, inv_dH, nhtab_i32,
                    dx_f32, dt_f32, Ts_f32, H_ref_f32, k_top_i32, emiss_f32, T0_f32,
                    ev_pref0, ev_B0, ev_invTb0, ev_mLv0,
                    ev_pref1, ev_B1, ev_invTb1, ev_mLv1,
                    nx_i32, ny_i32, nz_i32,
                ))
            else:
                k_calc(grid, (block,), (
                    T_cur, state, kT_d, t0_tab, inv_dt_tab, ntab,
                    pow_k_f32, gas_k_f32, kc, N_i32,
                ))
                k_step(grid, (block,), (
                    T_cur, H_cur, kc, state, HH_d, tt_d, ntab,
                    dx_f32, dt_f32, Ts_f32, H_ref_f32,
                    xl_f32, yl_f32, P_abs_f32, inv_r2,
                    laser_norm, depth_inv, k_top_i32, emiss_f32, T0_f32,
                    ev_pref0, ev_B0, ev_invTb0, ev_mLv0,
                    ev_pref1, ev_B1, ev_invTb1, ev_mLv1,
                    H_nxt, T_nxt, T_pk, nx_i32, ny_i32, nz_i32,
                ))
                T_cur, T_nxt = T_nxt, T_cur
                H_cur, H_nxt = H_nxt, H_cur

            if settle_every and step % settle_every == 0:
                k_settle(grid_col, (block,), (state, H_cur, T_cur, T_pk, Ts_f32, k_top_i32, nx_i32, ny_i32, nz_i32))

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
            # the slab holds the current state of these cells: metal has moved down since
            build_state[:, :, g_ov] = st_host[:, :, s_ov]
            build_Tpeak[:, :, g_ov] = tp_host[:, :, s_ov].astype(np.float16)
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
        # share of metal two layers down, in the cells the design fills (its own layer still sinks)
        k_chk = k_glob_start - 2 * nz_layer
        dens = np.nan
        if k_chk >= 0:
            zc = ((k_chk + 0.5 * nz_layer) * dx + layer_m * (1.0 / mean_pack - 1.0)) * 1e3   # melt has sunk
            xc = (np.arange(nx_part) + 0.5) * dx * 1e3
            des = np.asarray(gyr(xc[:, None], xc[None, :], np.full((1, 1), zc))) < 0.0
            dens = float((build_state[:, :, k_chk:k_chk + nz_layer] == 2)[des].mean())
        row = dict(layer=L, z_mm=z_mm, vectors=st_scan["hatch_vectors"],
                   scan_ms=st_scan["scan_time_s"] * 1e3, fused_frac=fused_frac, metal_in_design=dens if dens == dens else None, seconds=dt_L)
        layer_logs.append(row)
        if L % 4 == 0 or L == n_layers - 1:
            print(f"  Layer {L + 1:02d}/{n_layers} (z={z_mm:.3f}mm): "
                  f"{st_scan['hatch_vectors']} vecs, fused={fused_frac*100:.1f}%, "
                  f"metal in design two layers down={dens*100:.1f}%, {dt_L:.2f}s", flush=True)

    t_print = time.perf_counter() - t_build0
    print(f"ALL {n_layers} LAYERS PRINTED in {t_print:.1f}s! Archiving full {nx_part}x{nx_part}x{nz_part} volume...", flush=True)

    # cut off the extra layers
    nz_part = n_part_layers * nz_layer
    build_state, build_Tpeak = build_state[:, :, :nz_part], build_Tpeak[:, :, :nz_part]

    # Depowder printed 2x2x2 Gyroid sheet (fused metal state==2 + sintered satellites T_peak >= T_sinter)
    fill_for_dep = (build_state >= 1).astype(np.float32)
    solid_printed = depowder_mask(
        fill_for_dep, build_Tpeak.astype(np.float32),
        T_solidus=th.T_solidus, T_sinter=args.T_sinter, fill_threshold=0.5,
    )
    del fill_for_dep
    # Nominal CAD Gyroid on the EXACT same voxel grid (chunked along z to keep peak RAM low at 5 um)
    h_mm = dx * 1e3
    xs = (np.arange(nx_part) + 0.5) * h_mm

    def design_at(m):                         # in chunks along z: low memory at 5 um
        out = np.empty((nx_part, nx_part, nz_part), dtype=bool)
        for k0 in range(0, nz_part, 32):
            zs = (np.arange(k0, min(k0 + 32, nz_part)) + 0.5 + m) * h_mm
            out[:, :, k0:k0 + len(zs)] = np.asarray(
                gyr(xs[:, None, None], xs[None, :, None], zs[None, None, :])) < 0.0
        return out

    solid_cad = design_at(0)
    shape = compare_with_design(solid_printed, build_state == 2, design_at, 2 * nz_layer)
    al, raw = shape["aligned"], shape["as_scanned"]
    print(f"FULL {dx*1e6:.1f} um GEOMETRY: CAD rho={solid_cad.mean():.3f}, printed rho={solid_printed.mean():.3f}. "
          f"The part lies {shape['low_cells'] * dx * 1e6:.0f} um below its slices; aligned: "
          f"IoU={al['iou']:.3f}, metal in design={al['metal_in_design']*100:.1f}%, "
          f"solid outside=+{al['solid_outside']*100:.1f}% (as scanned: IoU={raw['iou']:.3f}, "
          f"{raw['metal_in_design']*100:.1f}%, +{raw['solid_outside']*100:.1f}%)", flush=True)

    print_meta = dict(
        gpu=gpu_name,
        geometry=dict(
            cell_size_mm=args.cell_size, repeat=args.repeat, kind="sheet", density_nominal=args.density,
            dx_um=dx * 1e6, layer_um=layer_m * 1e6, n_layers=n_layers,
            cad_rho=float(solid_cad.mean()), printed_rho=float(solid_printed.mean()),
            part_low_um=shape["low_cells"] * dx * 1e6, aligned=al, as_scanned=raw,
        ),
        process=dict(
            material=args.material, P_W=args.P, absorptivity=args.absorptivity, v_m_s=args.v, r0_um=args.r0 * 1e6, melt_spread_um=args.melt_spread * 1e6,
            hatch_um=args.hatch * 1e6, contour=bool(args.contour or args.melt_width),
            melt_width_um=args.melt_width * 1e6, z_comp_um=args.z_comp * 1e6,
            powder_k=args.powder_k, powder_packing=mean_pack,
            T_sinter=args.T_sinter, v_settle_m_s=args.v_settle, extra_layers=n_layers - n_part_layers,
            print_seconds=t_print, dt_us=dt * 1e6,
            rkl2_stages=rkl_s, layers=layer_logs,
        ),
    )
    with open(os.path.join(args.out, "print_meta.json"), "w") as fh:
        json.dump(print_meta, fh, indent=2)
    npz_path = os.path.join(args.out, "gyroid_printed.npz")
    np.savez_compressed(
        npz_path,
        dx_um=dx * 1e6,
        solid_printed=solid_printed,
        solid_cad=solid_cad,
        build_state=build_state,
        build_Tpeak=build_Tpeak,
    )
    if args.print_only:
        print(f"PRINT STAGE COMPLETE! Saved {npz_path} and print_meta.json.", flush=True)
        return
    run_residual_stress_stage(args)
    run_mech_stage(args)


def _load_printed_npz(out_dir: str):
    p_new = os.path.join(out_dir, "gyroid_printed.npz")
    p_old = os.path.join(out_dir, "gyroid_printed_10um.npz")
    return np.load(p_old if os.path.exists(p_old) and not os.path.exists(p_new) else stored(p_new))


def run_residual_stress_stage(args):
    """Solve 3-D J2 elastoplastic as-built thermal residual stress (baseplate-clamped z = 0)
    and save full stress tensor components + distortion + pore SCF."""
    set_backend("cupy")
    with open(os.path.join(args.out, "print_meta.json")) as fh:
        print_meta = json.load(fh)
    P = _load_printed_npz(args.out)
    solid_printed = P["solid_printed"].astype(bool)
    build_Tpeak = P["build_Tpeak"].astype(np.float32)
    dx_m = float(P["dx_um"]) * 1e-6

    c = int(args.rs_coarsen)
    if c > 1:
        a, b, d = (s // c for s in solid_printed.shape)
        s_rs = solid_printed[:a*c, :b*c, :d*c].reshape(a, c, b, c, d, c).mean(axis=(1, 3, 5)) >= 0.5
        tp_rs = build_Tpeak[:a*c, :b*c, :d*c].reshape(a, c, b, c, d, c).max(axis=(1, 3, 5))
        dx_rs = dx_m * c
    else:
        s_rs = solid_printed
        tp_rs = build_Tpeak
        dx_rs = dx_m

    print("\n" + "=" * 72, flush=True)
    print(f"GPU 3-D J2 AS-BUILT RESIDUAL STRESS SOLVE ({args.material}, h_fem={dx_rs*1e6:.1f} um, "
          f"grid={s_rs.shape}, solid={int(s_rs.sum()):,} vox)", flush=True)
    print("=" * 72, flush=True)

    # solve_residual_stress expects LBMResult-like object with dx [m], fill, T_peak, flag
    lbm_proxy = SimpleNamespace(
        dx=dx_rs,
        fill=s_rs.astype(np.float32),
        T_peak=tp_rs.astype(np.float32),
        flag=np.zeros(s_rs.shape, dtype=np.int8),
    )
    rs = solve_residual_stress(
        lbm_proxy,
        ALLOYS[args.material]["mech"],
        alpha_cte=ALLOYS[args.material]["alpha"],
        T_relax=800.0,
        T0=args.T0,
        T_melt=ALLOYS[args.material]["T_melt"],
        fill_threshold=0.5,
        coarsen=1,
        layer_mm=args.rs_layer * 1e3,
        pore_reference=args.pore_scf,
        solver="gmg",
        n_inc=2,
        tol=args.fem_tol,
        verbose=False,
    )
    summ = rs.summary()
    print(f"[RESIDUAL STRESS] n_elem={summ['n_elements']:,} | max_vm={summ['max_vm_MPa']:.1f} MPa | "
          f"p95_vm={summ['p95_vm_MPa']:.1f} MPa | med_vm={summ['fz_median_vm_MPa']:.1f} MPa | "
          f"max_disp={summ['max_disp_um']:.2f} um | pores={summ['n_pores']} | "
          f"pore_max_vm={summ['pore_max_vm_MPa']} | SCF={summ['pore_scf']} ({summ['seconds']:.1f}s)", flush=True)

    # Compute additional tensor stats on valid solid voxels
    valid = np.isfinite(rs.sigma_vm)
    vm_v = rs.sigma_vm[valid]
    sxx_v = rs.sigma_xx[valid]
    syy_v = rs.sigma_yy[valid]
    szz_v = rs.sigma_zz[valid]
    sh_v = rs.sigma_h[valid]
    summ["mean_vm_MPa"] = float(vm_v.mean())
    summ["sxx_min_MPa"] = float(sxx_v.min())
    summ["sxx_max_MPa"] = float(sxx_v.max())
    summ["sxx_p95_MPa"] = float(np.percentile(sxx_v, 95))
    summ["sxx_p05_MPa"] = float(np.percentile(sxx_v, 5))
    summ["szz_min_MPa"] = float(szz_v.min())
    summ["szz_max_MPa"] = float(szz_v.max())
    summ["szz_p95_MPa"] = float(np.percentile(szz_v, 95))
    summ["szz_p05_MPa"] = float(np.percentile(szz_v, 5))
    summ["sh_mean_MPa"] = float(sh_v.mean())
    summ["tensile_frac_sxx"] = float((sxx_v > 0.0).mean())
    summ["tensile_frac_szz"] = float((szz_v > 0.0).mean())

    # Map nodal displacement magnitude onto voxel grid (cell-averaged from 8 hex nodes)
    disp_mag_um_node = np.linalg.norm(rs.displacement_mm, axis=1) * 1e3
    disp_mag_um_cell = disp_mag_um_node[rs.mesh.cells].mean(axis=1)
    disp_grid_um = np.full(rs.solid_mask.shape, np.nan, dtype=np.float32)
    ijk = rs.mesh.cell_data["ijk"]
    disp_grid_um[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = disp_mag_um_cell.astype(np.float32)

    with open(os.path.join(args.out, "gyroid_rs_summary.json"), "w") as fh:
        json.dump(dict(**print_meta, residual_stress=summ), fh, indent=2)
    np.savez_compressed(
        os.path.join(args.out, "gyroid_residual_stress.npz"),
        h_fem_mm=rs.h_mm,
        solid_mask=rs.solid_mask,
        melted_mask=rs.melted_mask,
        pore_mask=rs.pore_mask,
        sigma_vm=rs.sigma_vm.astype(np.float32),
        sigma_xx=rs.sigma_xx.astype(np.float32),
        sigma_yy=rs.sigma_yy.astype(np.float32),
        sigma_zz=rs.sigma_zz.astype(np.float32),
        sigma_h=rs.sigma_h.astype(np.float32),
        disp_mag_um=disp_grid_um,
    )
    print("RESIDUAL STRESS STAGE COMPLETE! Saved gyroid_residual_stress.npz & gyroid_rs_summary.json.", flush=True)


def run_mech_stage(args):
    set_backend("cupy")
    with open(os.path.join(args.out, "print_meta.json")) as fh:
        print_meta = json.load(fh)
    P = _load_printed_npz(args.out)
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

    metal, law = ALLOYS[args.material]["mech"], None
    if args.fracture == "li2024":          # the fracture constants were fitted with this hardening curve: use both
        if args.material != "Ti-6Al-4V":
            raise SystemExit("--fracture li2024 holds for Ti-6Al-4V only")
        metal, law = TI6AL4V_LI2024, BaoWierzbicki()
    strains = tuple(float(v) for v in args.strains.split(",")) if args.strains else (
        (0.002, 0.006, 0.012, 0.020, 0.030) if law is None else tuple(np.arange(1, 41) * 0.0025))
    print("\n" + "=" * 72, flush=True)
    print(f"GPU J2 ELASTOPLASTIC COMPRESSION TESTS ({args.material}, h_fem={h_fem*1e3:.0f} um)", flush=True)
    print("=" * 72, flush=True)

    def _s02(v):
        return f"{v:.1f} MPa" if v is not None else "n/a"

    res_cad = uniaxial_compression_test(
        s_cad_m, h_fem, metal, strain_steps=strains, fracture=law, solver="gmg", tol=args.fem_tol, verbose=False,
    )
    print(f"[CAD]         rho={res_cad.relative_density:.3f} | E={res_cad.E_eff_MPa/1e3:.2f} GPa | "
          f"sig02={_s02(res_cad.sigma_02_MPa)} | peak={res_cad.sigma_peak_MPa:.1f} MPa ({res_cad.seconds:.1f}s)", flush=True)

    res_ab = uniaxial_compression_test(
        s_ab_m, h_fem, metal, strain_steps=strains, fracture=law, solver="gmg", tol=args.fem_tol, verbose=False,
    )
    print(f"[AS-BUILT]    rho={res_ab.relative_density:.3f} | E={res_ab.E_eff_MPa/1e3:.2f} GPa | "
          f"sig02={_s02(res_ab.sigma_02_MPa)} | peak={res_ab.sigma_peak_MPa:.1f} MPa | "
          f"pores={res_ab.n_pores} ({res_ab.pore_fraction*100:.2f}%) ({res_ab.seconds:.1f}s)", flush=True)

    res_ab_rs = uniaxial_compression_test(
        s_ab_m, h_fem, metal, strain_steps=strains, fracture=law, T_peak_grid=tp_m,
        layer_mm=args.rs_layer * 1e3, alpha_cte=ALLOYS[args.material]["alpha"], T_relax=800.0, T0=args.T0,
        solver="gmg", tol=args.fem_tol, verbose=False,
    )
    print(f"[AS-BUILT+RS] rho={res_ab_rs.relative_density:.3f} | E={res_ab_rs.E_eff_MPa/1e3:.2f} GPa | "
          f"sig02={_s02(res_ab_rs.sigma_02_MPa)} | peak={res_ab_rs.sigma_peak_MPa:.1f} MPa ({res_ab_rs.seconds:.1f}s)", flush=True)
    cracks = {}
    if law is not None:
        for tag, res in (("cad", res_cad), ("ab", res_ab), ("ab_rs", res_ab_rs)):
            first, more = (f"none up to {res.strains[-1]:.1%}" if e is None else f"{e:.1%} strain"
                           for e in (res.first_crack_strain, res.strain_at_cracked_share()))
            print(f"[{tag}] first crack: {first}; 0.05 % of the metal cracked: {more}", flush=True)
            cracks[tag + "_crack"] = res.crack_strain.astype(np.float32)
            cracks[tag + "_damage"] = res.damage_final.astype(np.float32)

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
        **cracks,
    )
    print("ALL DONE! Saved results to", args.out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-size", type=float, default=1.0)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--density", type=float, default=0.30)
    ap.add_argument("--dx", type=float, default=10e-6)
    ap.add_argument("--dt", type=float, default=1.5e-6)
    ap.add_argument("--rkl2-stages", type=int, default=0,
                    help="RKL2 super-time-stepping stages (0=explicit, 10 recommended for dx=5 um)")
    ap.add_argument("--layer", type=float, default=50e-6)
    ap.add_argument("--material", choices=sorted(ALLOYS), default="Ti-6Al-4V",
                    help="the melt spread and depth were fitted on Ti-6Al-4V; 316L uses them unchanged")
    ap.add_argument("--P", type=float, default=210.0)
    ap.add_argument("--absorptivity", type=lambda q: q if q == "auto" else float(q), default=0.38,
                    help="absorbed share of the laser power, or 'auto': measured law (measured_absorptivity)")
    ap.add_argument("--v", type=float, default=1.5)
    ap.add_argument("--r0", type=float, default=38e-6)
    ap.add_argument("--depth", type=float, default=28e-6)
    ap.add_argument("--melt-spread", type=float, default=0.0,
                    help="radius added in quadrature to --r0 for the sideways transport of the melt flow [m]; "
                         "calibrated on measured Ti-6Al-4V tracks: 55e-6 with --absorptivity 0.68 --depth 60e-6")
    ap.add_argument("--hatch", type=float, default=70e-6)
    ap.add_argument("--hatch-offset", type=float, default=18e-6)
    ap.add_argument("--v-settle", type=float, default=2.0,
                    help="speed [m/s] at which melt sinks into gas below it (0: off, melted powder stays porous)")
    ap.add_argument("--extra-layers", type=int, default=3, help="layers printed above the part and cut off")
    ap.add_argument("--depth-below", type=float, default=200e-6, help="slab depth kept below the new layer [m]")
    ap.add_argument("--rs-layer", type=float, default=200e-6, help="super-layer height of the residual-stress build [m]")
    ap.add_argument("--pore-scf", action="store_true",
                    help="stress concentration of the pores (a second residual-stress build with the pores filled)")
    ap.add_argument("--contour", action="store_true", help="scan the outline of each slice before the hatches")
    ap.add_argument("--contour-offset", type=float, default=30e-6, help="inward offset of the outline scan [m]")
    ap.add_argument("--melt-width", type=float, default=0.0,
                    help="width melted by one track [m]: outline scan half of it inside the edge of the slice, one "
                         "centre line where two do not fit (replaces --contour and both offsets; 0: off)")
    ap.add_argument("--z-comp", type=float, default=0.0,
                    help="height left out at the underside of every overhang, which the melt reaches from above [m]")
    ap.add_argument("--cool", type=float, default=300e-6)
    ap.add_argument("--powder-k", type=float, default=0.02)
    ap.add_argument("--gas-k", type=float, default=0.001)
    ap.add_argument("--T0", type=float, default=25.0)
    ap.add_argument("--T-sinter", type=float, default=1350.0)
    ap.add_argument("--frames-per-layer", type=int, default=2)
    ap.add_argument("--rs-coarsen", type=int, default=3, help="Residual-stress FEM coarsen factor (3 @ 5 um => 15 um)")
    ap.add_argument("--mech-coarsen", type=int, default=2, help="Compression FEM coarsen factor")
    ap.add_argument("--fem-tol", type=float, default=1e-4)
    ap.add_argument("--strains", default="", help="overall strains of the compression test, comma-separated "
                    "(default: 5 steps to 3 %%, with --fracture 40 steps to 10 %%)")
    ap.add_argument("--fracture", choices=("none", "li2024"), default="none",
                    help="let the metal crack in the compression test; li2024: hardening and fracture strain of heat-treated "
                         "Ti-6Al-4V from Li et al., Addit. Manuf. 86 (2024) 104192")
    ap.add_argument("--print-only", action="store_true")
    ap.add_argument("--rs-only", action="store_true")
    ap.add_argument("--mech-only", action="store_true")
    ap.add_argument("--out", default="/content/gyroid_pb_10um")
    args = ap.parse_args()
    if args.absorptivity == "auto":
        args.absorptivity = measured_absorptivity(args.P, args.v, args.r0, args.material)
        print(f"Absorbed share of the laser power from the measured law: {args.absorptivity:.2f}", flush=True)
    if args.rs_only:
        run_residual_stress_stage(args)
    elif args.mech_only:
        run_mech_stage(args)
    else:
        run_print_and_test(args)


if __name__ == "__main__":
    main()
