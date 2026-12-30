"""Fused CUDA kernels (CuPy) for the free-surface lattice Boltzmann step.

The GPU counterpart of :mod:`tpmsfem.process.freesurface_kernels` (numba): one thread per
cell does the pull streaming, wall bounce-back, gas-side reconstruction, interface mass
exchange with the one-way rules, the link fluxes that carry the enthalpy, the moments, Darcy
damping, the speed limiter, the Smagorinsky relaxation time and the TRT collision with Guo
forcing, in the same order of operations as the numba kernel. The neighbour stencils used by
the interface bookkeeping (any / sum / several sums over the 18 neighbours) are kernels too.
Periodic neighbour indices, as ``np.roll``. Templated on the floating-point type.
"""
from __future__ import annotations

import numpy as np

_SRC = r"""
#define GAS 0
#define INTERFACE 1
#define LIQUID 2
#define WALL 3
__constant__ int CX[19] = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
__constant__ int CY[19] = {0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1};
__constant__ int CZ[19] = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1};
__constant__ int OPP[19] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
__constant__ double WD[19] = {1.0/3.0,
    1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0,
    1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0,
    1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0};

__device__ __forceinline__ int wrap(int a, int n) { return a < 0 ? a + n : (a >= n ? a - n : a); }

// FreeSurfaceLBM's _face: the donor's value h1 plus half its van Leer limited slope (h2 the cell
// beyond the donor, h0 the receiver); both cells of a link call it with the same three values
template<typename REAL>
__device__ __forceinline__ REAL link_face(const REAL h2, const REAL h1, const REAL h0)
{
    const REAL a = h1 - h2, b = h0 - h1;
    const REAL ab = a * b;
    return ab > (REAL)0.0 ? h1 + (REAL)0.5 * ((REAL)2.0 * ab / (a + b)) : h1;
}

template<typename REAL>
__global__ void fs_stream_collide(
    const REAL* __restrict__ f, const signed char* __restrict__ flag, const REAL* __restrict__ mass,
    const REAL* __restrict__ eps, const REAL* __restrict__ rho_g, const REAL* __restrict__ u_prev,
    const REAL* __restrict__ h, const unsigned char* __restrict__ solid, const REAL* __restrict__ Fext,
    const REAL* __restrict__ Karr, const REAL Kconst, const REAL gx, const REAL gy, const REAL gz,
    const REAL wp, const REAL wm, const REAL u_limit, const int carry, const int has_solid,
    const int has_force, const int has_K, const signed char* __restrict__ itype,
    const REAL tau0, const REAL magic, const REAL cs, const int shifted,
    REAL* __restrict__ f_out, REAL* __restrict__ rho_out, REAL* __restrict__ u_out,
    REAL* __restrict__ mass_out, REAL* __restrict__ E_in, REAL* __restrict__ M_in, REAL* __restrict__ M_out,
    unsigned long long* limited, const int nx, const int ny, const int nz,
    const int order, REAL* __restrict__ E_out, REAL* __restrict__ H_lo, REAL* __restrict__ H_hi,
    const REAL* __restrict__ tau_arr, const int has_tau,
    const REAL* __restrict__ wall_sdf, const int has_sdf)
{
    const long long N = (long long)nx * ny * nz;
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= N) return;
    const int k = (int)(c % nz);
    const int j = (int)((c / nz) % ny);
    const int i = (int)(c / ((long long)ny * nz));
    const signed char fl = flag[c];
    if (fl != LIQUID && fl != INTERFACE) {
        for (int q = 0; q < 19; ++q) f_out[q * N + c] = f[q * N + c];
        rho_out[c] = (REAL)1.0;
        u_out[c] = (REAL)0.0; u_out[N + c] = (REAL)0.0; u_out[2 * N + c] = (REAL)0.0;
        mass_out[c] = mass[c];
        if (carry) { E_in[c] = (REAL)0.0; M_in[c] = (REAL)0.0; M_out[c] = (REAL)0.0; }
        if (carry && order == 2) { E_out[c] = (REAL)0.0; H_lo[c] = h[c]; H_hi[c] = h[c]; }
        return;
    }
    const bool itf = fl == INTERFACE;
    const REAL rg = rho_g[c];
    const REAL ux0 = u_prev[c], uy0 = u_prev[N + c], uz0 = u_prev[2 * N + c];
    const REAL usq0 = ux0 * ux0 + uy0 * uy0 + uz0 * uz0;
    REAL dm = 0.0, ein = 0.0, min_ = 0.0, mout = 0.0, eout = 0.0;
    const REAL hc = carry ? h[c] : (REAL)0.0;
    REAL lo = hc, hi = hc;
    const REAL ex_ = eps[c];
    const bool sol = has_solid ? (solid[c] != 0) : false;
    const signed char a_t = itype[c];
    REAL fs[19];
    fs[0] = f[c];
    for (int q = 1; q < 19; ++q) {
        const int o = OPP[q];
        const int ii = wrap(i - CX[q], nx), jj = wrap(j - CY[q], ny), kk = wrap(k - CZ[q], nz);
        const long long s = ((long long)ii * ny + jj) * nz + kk;
        const signed char sf = flag[s];
        const REAL fo = f[o * N + c];
        REAL fi;
        if (sf == WALL) {
            fi = fo;
            if (has_sdf) {
                const REAL pc = wall_sdf[c], ps = wall_sdf[s];
                if (pc > (REAL)0.0 && ps < (REAL)0.0) {
                    REAL qw = pc / (pc - ps);
                    if (qw < (REAL)1e-3) qw = (REAL)1e-3;
                    else if (qw > (REAL)1.0) qw = (REAL)1.0;
                    if (qw < (REAL)0.5) {
                        const int ib = wrap(i + CX[q], nx), jb = wrap(j + CY[q], ny), kb = wrap(k + CZ[q], nz);
                        const long long b = ((long long)ib * ny + jb) * nz + kb;
                        const signed char bf = flag[b];
                        if (bf == LIQUID || bf == INTERFACE)
                            fi = (REAL)2.0 * qw * fo + ((REAL)1.0 - (REAL)2.0 * qw) * f[o * N + b];
                    } else {
                        const REAL inv = (REAL)0.5 / qw;
                        fi = inv * fo + ((REAL)1.0 - inv) * f[q * N + c];
                    }
                    fs[0] -= (fi - fo);
                }
            }
        } else {
            fi = f[q * N + s];
        }
        REAL ex = fi - fo;
        REAL J = 0.0;
        if (itf) {
            REAL wgt;
            if (sf == GAS) {
                const REAL cu = CX[q] * ux0 + CY[q] * uy0 + CZ[q] * uz0;
                if (shifted) {      // stored f - w: feq_q - w + feq_o - w - (f_o - w), w_q = w_o
                    const REAL drg = rg - (REAL)1.0;
                    fi = ((REAL)WD[q] * (drg + rg * ((REAL)3.0 * cu + (REAL)4.5 * cu * cu - (REAL)1.5 * usq0))
                          + (REAL)WD[o] * (drg + rg * ((REAL)-3.0 * cu + (REAL)4.5 * cu * cu - (REAL)1.5 * usq0)) - fo);
                } else {
                    fi = ((REAL)WD[q] * rg * ((REAL)1.0 + (REAL)3.0 * cu + (REAL)4.5 * cu * cu - (REAL)1.5 * usq0)
                          + (REAL)WD[o] * rg * ((REAL)1.0 - (REAL)3.0 * cu + (REAL)4.5 * cu * cu - (REAL)1.5 * usq0) - fo);
                }
            }
            if (sf == LIQUID) {
                wgt = 1.0;
            } else if (sf == INTERFACE) {
                wgt = (REAL)0.5 * (ex_ + eps[s]);
                if (sol && solid[s]) wgt = 0.0;
                const signed char b_t = itype[s];
                if (a_t != b_t) {
                    if (a_t == 1 || b_t == 2) ex = ex < (REAL)0.0 ? ex : (REAL)0.0;
                    else ex = ex > (REAL)0.0 ? ex : (REAL)0.0;
                }
            } else {
                wgt = 0.0;
            }
            dm += wgt * ex;
            J = wgt * ex;
        } else {
            if (sf == LIQUID || sf == INTERFACE) J = ex;
        }
        if (carry && order == 2) {
            if (J != (REAL)0.0) {
                const REAL hn = h[s];
                lo = hn < lo ? hn : lo;
                hi = hn > hi ? hn : hi;
                if (J > (REAL)0.0) {          // from n = x - c; the cell beyond is x - 2c
                    const long long s2 = ((long long)wrap(ii - CX[q], nx) * ny + wrap(jj - CY[q], ny)) * nz
                                         + wrap(kk - CZ[q], nz);
                    const signed char f2 = flag[s2];
                    const REAL fv = (f2 == LIQUID || f2 == INTERFACE) ? link_face<REAL>(h[s2], hn, hc) : hn;
                    min_ += J; ein += J * fv;
                } else {                      // to n; the cell beyond the donor x is x + c
                    const long long s2 = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz
                                         + wrap(k + CZ[q], nz);
                    const signed char f2 = flag[s2];
                    const REAL fv = (f2 == LIQUID || f2 == INTERFACE) ? link_face<REAL>(h[s2], hc, hn) : hc;
                    mout -= J; eout -= J * fv;
                }
            }
        } else if (carry) {
            if (J > (REAL)0.0) { min_ += J; ein += J * h[s]; }
            else { mout -= J; }
        }
        fs[q] = fi;
    }
    REAL rho = 0.0, jx = 0.0, jy = 0.0, jz = 0.0;
    for (int q = 0; q < 19; ++q) {
        rho += fs[q];          // shifted: the sum is drho = rho - 1, a small, well-resolved number
        jx += CX[q] * fs[q];
        jy += CY[q] * fs[q];
        jz += CZ[q] * fs[q];
    }
    const REAL drho = rho;
    if (shifted) rho = (REAL)1.0 + drho;
    REAL Fx = rho * gx + (has_force ? Fext[c] : (REAL)0.0);
    REAL Fy = rho * gy + (has_force ? Fext[N + c] : (REAL)0.0);
    REAL Fz = rho * gz + (has_force ? Fext[2 * N + c] : (REAL)0.0);
    const REAL Kd = has_K ? Karr[c] : Kconst;
    const REAL den = rho * ((REAL)1.0 + (REAL)0.5 * Kd);
    REAL ux = (jx + (REAL)0.5 * Fx) / den;
    REAL uy = (jy + (REAL)0.5 * Fy) / den;
    REAL uz = (jz + (REAL)0.5 * Fz) / den;
    if (u_limit > (REAL)0.0) {
        const REAL sp = sqrt(ux * ux + uy * uy + uz * uz);
        if (sp > u_limit) {
            const REAL sc = u_limit / sp;
            ux *= sc; uy *= sc; uz *= sc;
            atomicAdd(limited, 1ULL);
        }
    }
    Fx -= Kd * rho * ux;
    Fy -= Kd * rho * uy;
    Fz -= Kd * rho * uz;
    const REAL usq = ux * ux + uy * uy + uz * uz;
    const REAL uF = ux * Fx + uy * Fy + uz * Fz;
    REAL feq[19];
    for (int q = 0; q < 19; ++q) {
        const REAL cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz;
        if (shifted)
            feq[q] = (REAL)WD[q] * (drho + rho * ((REAL)3.0 * cu + (REAL)4.5 * cu * cu - (REAL)1.5 * usq));
        else
            feq[q] = (REAL)WD[q] * rho * ((REAL)1.0 + (REAL)3.0 * cu + (REAL)4.5 * cu * cu - (REAL)1.5 * usq);
    }
    REAL wpc = wp, wmc = wm;
    const REAL tloc = has_tau ? tau_arr[c] : tau0;
    if (cs > (REAL)0.0) {
        REAL pxx = 0.0, pyy = 0.0, pzz = 0.0, pxy = 0.0, pxz = 0.0, pyz = 0.0;
        for (int q = 0; q < 19; ++q) {
            const REAL nq = fs[q] - feq[q];
            pxx += CX[q] * CX[q] * nq;
            pyy += CY[q] * CY[q] * nq;
            pzz += CZ[q] * CZ[q] * nq;
            pxy += CX[q] * CY[q] * nq;
            pxz += CX[q] * CZ[q] * nq;
            pyz += CY[q] * CZ[q] * nq;
        }
        const REAL pn = sqrt(pxx * pxx + pyy * pyy + pzz * pzz + (REAL)2.0 * (pxy * pxy + pxz * pxz + pyz * pyz));
        const REAL te = (REAL)0.5 * (tloc + sqrt(tloc * tloc + (REAL)(18.0 * 1.4142135623730951) * cs * cs * pn / rho));
        wpc = (REAL)1.0 / te;
        wmc = (REAL)1.0 / (magic / (te - (REAL)0.5) + (REAL)0.5);
    } else if (has_tau) {
        wpc = (REAL)1.0 / tloc;
        wmc = (REAL)1.0 / (magic / (tloc - (REAL)0.5) + (REAL)0.5);
    }
    for (int q = 0; q < 19; ++q) {
        const int o = OPP[q];
        const REAL fp = (REAL)0.5 * (fs[q] + fs[o]);
        const REAL fm = (REAL)0.5 * (fs[q] - fs[o]);
        const REAL ep = (REAL)0.5 * (feq[q] + feq[o]);
        const REAL em = (REAL)0.5 * (feq[q] - feq[o]);
        const REAL cF = CX[q] * Fx + CY[q] * Fy + CZ[q] * Fz;
        const REAL cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz;
        const REAL Sp = (REAL)WD[q] * ((REAL)9.0 * cu * cF - (REAL)3.0 * uF);
        const REAL Sm = (REAL)WD[q] * (REAL)3.0 * cF;
        f_out[q * N + c] = (fs[q] - wpc * (fp - ep) - wmc * (fm - em)
                            + ((REAL)1.0 - (REAL)0.5 * wpc) * Sp + ((REAL)1.0 - (REAL)0.5 * wmc) * Sm);
    }
    rho_out[c] = rho;
    u_out[c] = ux; u_out[N + c] = uy; u_out[2 * N + c] = uz;
    mass_out[c] = itf ? mass[c] + dm : rho;
    if (carry) { E_in[c] = ein; M_in[c] = min_; M_out[c] = mout; }
    if (carry && order == 2) { E_out[c] = eout; H_lo[c] = lo; H_hi[c] = hi; }
}

// sums over the 18 neighbours x + c of nf stacked fields A (nf, N)
template<typename REAL>
__global__ void fs_nb_sum(const REAL* __restrict__ A, REAL* __restrict__ out, const int nf,
                          const int nx, const int ny, const int nz)
{
    const long long N = (long long)nx * ny * nz;
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= N) return;
    const int k = (int)(c % nz);
    const int j = (int)((c / nz) % ny);
    const int i = (int)(c / ((long long)ny * nz));
    REAL acc[8];
    for (int f = 0; f < nf; ++f) acc[f] = 0.0;
    for (int q = 1; q < 19; ++q) {
        const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
        for (int f = 0; f < nf; ++f) acc[f] += A[f * N + s];
    }
    for (int f = 0; f < nf; ++f) out[f * N + c] = acc[f];
}

// value of the neighbour along axis ax (d = +1 / -1); across a wall the cell's own value
template<typename REAL>
__device__ __forceinline__ REAL mirror(const REAL* __restrict__ a, const signed char* __restrict__ flag,
                                       long long c, int i, int j, int k, int ax, int d, int nx, int ny, int nz)
{
    int ii = i, jj = j, kk = k;
    if (ax == 0) ii = wrap(i + d, nx); else if (ax == 1) jj = wrap(j + d, ny); else kk = wrap(k + d, nz);
    const long long s = ((long long)ii * ny + jj) * nz + kk;
    return flag[s] == WALL ? a[c] : a[s];
}

#define CELL_IJK \
    const long long N = (long long)nx * ny * nz; \
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x; \
    if (c >= N) return; \
    const int k = (int)(c % nz); \
    const int j = (int)((c / nz) % ny); \
    const int i = (int)(c / ((long long)ny * nz));

// one [1 2 1] smoothing pass along axis ax, walls as mirrors
template<typename REAL>
__global__ void fs_smooth_axis(const REAL* __restrict__ e, const signed char* __restrict__ flag, REAL* __restrict__ out,
                               const int ax, const int nx, const int ny, const int nz)
{
    CELL_IJK
    out[c] = (REAL)0.25 * (mirror(e, flag, c, i, j, k, ax, -1, nx, ny, nz) + (REAL)2.0 * e[c]
                           + mirror(e, flag, c, i, j, k, ax, 1, nx, ny, nz));
}

// unit normal from the central-difference gradient of the smoothed fill
template<typename REAL>
__global__ void fs_normal(const REAL* __restrict__ e, const signed char* __restrict__ flag, REAL* __restrict__ n,
                          const int nx, const int ny, const int nz)
{
    CELL_IJK
    REAL g[3];
    for (int ax = 0; ax < 3; ++ax)
        g[ax] = (REAL)0.5 * (mirror(e, flag, c, i, j, k, ax, 1, nx, ny, nz) - mirror(e, flag, c, i, j, k, ax, -1, nx, ny, nz));
    const REAL norm = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) + (REAL)1e-12;
    n[c] = g[0] / norm; n[N + c] = g[1] / norm; n[2 * N + c] = g[2] / norm;
}

// contact-angle normal correction at triple-line cells adjacent to WALL
template<typename REAL>
__global__ void fs_wetting_normal(const REAL* __restrict__ n_in, const signed char* __restrict__ flag,
                                  const REAL* __restrict__ wall_sdf, const int has_sdf,
                                  const REAL cos_th, const REAL sin_th, REAL* __restrict__ n_out,
                                  const int nx, const int ny, const int nz)
{
    CELL_IJK
    const REAL nx0 = n_in[c], ny0 = n_in[N + c], nz0 = n_in[2 * N + c];
    n_out[c] = nx0; n_out[N + c] = ny0; n_out[2 * N + c] = nz0;
    if (flag[c] == WALL) return;
    const long long sxp = ((long long)wrap(i + 1, nx) * ny + j) * nz + k;
    const long long sxm = ((long long)wrap(i - 1, nx) * ny + j) * nz + k;
    const long long syp = ((long long)i * ny + wrap(j + 1, ny)) * nz + k;
    const long long sym = ((long long)i * ny + wrap(j - 1, ny)) * nz + k;
    const long long szp = ((long long)i * ny + j) * nz + wrap(k + 1, nz);
    const long long szm = ((long long)i * ny + j) * nz + wrap(k - 1, nz);
    const bool adj_wall = (flag[sxp] == WALL || flag[sxm] == WALL ||
                           flag[syp] == WALL || flag[sym] == WALL ||
                           flag[szp] == WALL || flag[szm] == WALL);
    if (!adj_wall) return;
    bool use_sdf = false;
    if (has_sdf) {
        use_sdf = (wall_sdf[sxp] < (REAL)0.0 || wall_sdf[sxm] < (REAL)0.0 ||
                   wall_sdf[syp] < (REAL)0.0 || wall_sdf[sym] < (REAL)0.0 ||
                   wall_sdf[szp] < (REAL)0.0 || wall_sdf[szm] < (REAL)0.0);
    }
    REAL wx, wy, wz;
    if (use_sdf) {
        wx = (REAL)0.5 * (wall_sdf[sxp] - wall_sdf[sxm]);
        wy = (REAL)0.5 * (wall_sdf[syp] - wall_sdf[sym]);
        wz = (REAL)0.5 * (wall_sdf[szp] - wall_sdf[szm]);
    } else {
        wx = (REAL)0.5 * ((flag[sxp] != WALL ? (REAL)1.0 : (REAL)0.0) - (flag[sxm] != WALL ? (REAL)1.0 : (REAL)0.0));
        wy = (REAL)0.5 * ((flag[syp] != WALL ? (REAL)1.0 : (REAL)0.0) - (flag[sym] != WALL ? (REAL)1.0 : (REAL)0.0));
        wz = (REAL)0.5 * ((flag[szp] != WALL ? (REAL)1.0 : (REAL)0.0) - (flag[szm] != WALL ? (REAL)1.0 : (REAL)0.0));
    }
    const REAL wn = sqrt(wx * wx + wy * wy + wz * wz);
    if (wn < (REAL)1e-6) return;
    wx /= wn; wy /= wn; wz /= wn;
    const REAL n_mag = sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0);
    if (n_mag < (REAL)1e-4) return;
    const REAL ndw = nx0 * wx + ny0 * wy + nz0 * wz;
    REAL tx = nx0 - ndw * wx, ty = ny0 - ndw * wy, tz = nz0 - ndw * wz;
    const REAL tn = sqrt(tx * tx + ty * ty + tz * tz);
    if (tn < (REAL)1e-4) return;
    tx /= tn; ty /= tn; tz /= tn;
    n_out[c]         = -cos_th * wx + sin_th * tx;
    n_out[N + c]     = -cos_th * wy + sin_th * ty;
    n_out[2 * N + c] = -cos_th * wz + sin_th * tz;
}

// curvature: minus the divergence of the normal
template<typename REAL>
__global__ void fs_curvature(const REAL* __restrict__ n, const signed char* __restrict__ flag, REAL* __restrict__ kap,
                             const int nx, const int ny, const int nz)
{
    CELL_IJK
    REAL div = 0.0;
    for (int ax = 0; ax < 3; ++ax) {
        const REAL* na = n + ax * N;
        div += (REAL)0.5 * (mirror(na, flag, c, i, j, k, ax, 1, nx, ny, nz) - mirror(na, flag, c, i, j, k, ax, -1, nx, ny, nz));
    }
    kap[c] = -div;
}

// linear interpolation on a uniform table x0 + i dx (clamped at the ends, as np.interp)
template<typename REAL>
__device__ __forceinline__ REAL interp_uniform(REAL x, const REAL* __restrict__ fp, REAL x0, REAL dx, int n)
{
    const REAL s = (x - x0) / dx;
    if (!(s > (REAL)0.0)) return fp[0];
    if (s >= (REAL)(n - 1)) return fp[n - 1];
    int m = (int)s;
    if (m > n - 2) m = n - 2;
    const REAL xm = x0 + m * dx;
    return (fp[m + 1] - fp[m]) / dx * (x - xm) + fp[m];
}

// linear interpolation on a monotone table xp (binary search, clamped)
template<typename REAL>
__device__ __forceinline__ REAL interp_sorted(REAL x, const REAL* __restrict__ xp, const REAL* __restrict__ fp, int n)
{
    if (!(x > xp[0])) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (xp[mid] <= x) lo = mid; else hi = mid;
    }
    return (fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo]) * (x - xp[lo]) + fp[lo];
}

// conductivity k(T) of every cell (uniform temperature table)
template<typename REAL>
__global__ void fs_conductivity(const REAL* __restrict__ T, const REAL* __restrict__ kT, REAL* __restrict__ kc,
                                const REAL t0, const REAL dtab, const int ntab, const long long N)
{
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= N) return;
    kc[c] = interp_uniform(T[c], kT, t0, dtab, ntab);
}

// one explicit enthalpy step: conduction over the six faces (harmonic-mean conductance,
// scaled by min(s_a, s_b)), optional upwind advection, sources with a floored capacity, and
// T(H). Writes H, T and the absorbed / lost energy density weights.
template<typename REAL>
__global__ void fs_heat(const REAL* __restrict__ T, const REAL* __restrict__ H, const REAL* __restrict__ kc,
                        const REAL* __restrict__ w, const signed char* __restrict__ flag, const REAL* __restrict__ u,
                        const REAL* __restrict__ q, const REAL* __restrict__ loss, const int has_q, const int has_loss,
                        const int advect, const REAL dx, const REAL dt, const REAL udx, const REAL eps_min,
                        const REAL* __restrict__ HH, const REAL* __restrict__ tt, const int ntab,
                        REAL* __restrict__ H_out, REAL* __restrict__ T_out, REAL* __restrict__ e_in, REAL* __restrict__ e_out,
                        const int* __restrict__ plab, const int has_lab, const REAL contact,
                        const int nx, const int ny, const int nz)
{
    CELL_IJK
    const bool m = flag[c] == INTERFACE || flag[c] == LIQUID;
    if (!m) { H_out[c] = H[c]; T_out[c] = T[c]; e_in[c] = 0.0; e_out[c] = 0.0; return; }
    const REAL mass = w[c] > (REAL)0.0 ? w[c] : (REAL)0.0;
    REAL sa = mass / eps_min;
    sa = sa < (REAL)0.0 ? (REAL)0.0 : (sa > (REAL)1.0 ? (REAL)1.0 : sa);
    const REAL Ta = T[c], ka = kc[c];
    REAL div = 0.0;
    const int idx[3] = {i, j, k};
    const int nn[3] = {nx, ny, nz};
    for (int ax = 0; ax < 3; ++ax) {
        for (int side = 0; side < 2; ++side) {              // +1 face (cell is "a"), then -1 face (cell is "b")
            const int d = side == 0 ? 1 : -1;
            const int p = idx[ax] + d;
            if (p < 0 || p >= nn[ax]) continue;                // the array version uses slices: no wrap
            int ii = i, jj = j, kk = k;
            if (ax == 0) ii = p; else if (ax == 1) jj = p; else kk = p;
            const long long s = ((long long)ii * ny + jj) * nz + kk;
            const signed char fs_ = flag[s];
            if (fs_ != INTERFACE && fs_ != LIQUID) continue;
            const REAL kb = kc[s];
            const REAL lo = ka < kb ? ka : kb, hi = ka < kb ? kb : ka;
            REAL kf = (REAL)2.0 * lo * hi / (lo + hi);
            if (has_lab) {                                     // powder contacts (set_powder)
                const int pa = plab[c], pb = plab[s];
                if (pa != pb && (pa >= 0 || pb >= 0)) kf = kf * contact;
            }
            const REAL mb = w[s] > (REAL)0.0 ? w[s] : (REAL)0.0;
            REAL sb = mb / eps_min;
            sb = sb < (REAL)0.0 ? (REAL)0.0 : (sb > (REAL)1.0 ? (REAL)1.0 : sb);
            // flux into the lower cell of the face, as in the array version
            const long long lo_c = side == 0 ? c : s, hi_c = side == 0 ? s : c;
            REAL flux = kf * (T[hi_c] - T[lo_c]) / dx;
            if (advect) {
                const REAL uf = (REAL)0.5 * (u[ax * N + lo_c] + u[ax * N + hi_c]) * udx;
                flux = flux - uf * (uf > (REAL)0.0 ? H[lo_c] : H[hi_c]);
            }
            flux = flux * (sa < sb ? sa : sb);
            if (side == 0) div += flux / dx; else div -= flux / dx;
        }
    }
    const REAL cap = mass > eps_min ? mass : eps_min;
    const bool live = mass > (REAL)1e-9;
    const REAL qc = has_q ? q[c] : (REAL)0.0;
    const REAL lc = has_loss ? loss[c] : (REAL)0.0;
    REAL Hn = H[c];
    if (live) {
        const REAL dH = dt * div / (mass > (REAL)1e-9 ? mass : (REAL)1e-9) + dt * (qc - lc) / cap;
        Hn = Hn + dH;
    }
    H_out[c] = Hn;
    T_out[c] = interp_sorted(Hn, HH, tt, ntab);
    const REAL frac = live ? mass / cap : (REAL)0.0;
    e_in[c] = frac * qc;
    e_out[c] = frac * lc;
}

extern "C" __global__ void fs_nb_any(const unsigned char* __restrict__ m, unsigned char* __restrict__ out,
                                     const int nx, const int ny, const int nz)
{
    const long long N = (long long)nx * ny * nz;
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= N) return;
    const int k = (int)(c % nz);
    const int j = (int)((c / nz) % ny);
    const int i = (int)(c / ((long long)ny * nz));
    unsigned char r = 0;
    for (int q = 1; q < 19; ++q) {
        const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
        if (m[s]) { r = 1; break; }
    }
    out[c] = r;
}

// ====================================================================== GPU ray tracer
template<typename REAL>
__device__ __forceinline__ double ray_sample(const REAL* __restrict__ f, double x, double y, double z,
                                             int nx, int ny, int nz)
{
    const double qx = x - 0.5, qy = y - 0.5, qz = z - 0.5;
    int i = (int)floor(qx); if (i < 0) i = 0; if (i > nx - 2) i = nx - 2;
    int j = (int)floor(qy); if (j < 0) j = 0; if (j > ny - 2) j = ny - 2;
    int k = (int)floor(qz); if (k < 0) k = 0; if (k > nz - 2) k = nz - 2;
    double tx = qx - i; if (tx < 0.0) tx = 0.0; if (tx > 1.0) tx = 1.0;
    double ty = qy - j; if (ty < 0.0) ty = 0.0; if (ty > 1.0) ty = 1.0;
    double tz = qz - k; if (tz < 0.0) tz = 0.0; if (tz > 1.0) tz = 1.0;
    const long long nyz = (long long)ny * nz;
    const long long b00 = (long long)i * nyz + (long long)j * nz + k;
    const long long b10 = b00 + nyz;
    const long long b01 = b00 + nz;
    const long long b11 = b10 + nz;
    const double c00 = (double)f[b00] * (1.0 - tx) + (double)f[b10] * tx;
    const double c10 = (double)f[b01] * (1.0 - tx) + (double)f[b11] * tx;
    const double c01 = (double)f[b00 + 1] * (1.0 - tx) + (double)f[b10 + 1] * tx;
    const double c11 = (double)f[b01 + 1] * (1.0 - tx) + (double)f[b11 + 1] * tx;
    const double c0 = c00 * (1.0 - ty) + c10 * ty;
    const double c1 = c01 * (1.0 - ty) + c11 * ty;
    return c0 * (1.0 - tz) + c1 * tz;
}

template<typename REAL>
__device__ __forceinline__ long long ray_deposit_cell(const REAL* __restrict__ f, const unsigned char* __restrict__ metal,
                                                      double x, double y, double z, double nix, double niy, double niz,
                                                      int nx, int ny, int nz)
{
    const double ss[2] = {0.5, 0.0};
    for (int t = 0; t < 2; ++t) {
        const int i = (int)floor(x + ss[t] * nix);
        const int j = (int)floor(y + ss[t] * niy);
        const int k = (int)floor(z + ss[t] * niz);
        if (i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz) {
            const long long idx = ((long long)i * ny + j) * nz + k;
            if (metal[idx]) return idx;
        }
    }
    const int i0 = (int)floor(x), j0 = (int)floor(y), k0 = (int)floor(z);
    double best = -1.0;
    long long bi = -1;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            for (int dk = -1; dk <= 1; ++dk) {
                const int i = i0 + di, j = j0 + dj, k = k0 + dk;
                if (i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz) {
                    const long long idx = ((long long)i * ny + j) * nz + k;
                    if (metal[idx] && (double)f[idx] > best) {
                        best = (double)f[idx];
                        bi = idx;
                    }
                }
            }
        }
    }
    return bi;
}

template<typename REAL>
__global__ void fs_ray_trace(
    const REAL* __restrict__ f, const unsigned char* __restrict__ metal,
    const double* __restrict__ xs, const double* __restrict__ ys,
    const double* __restrict__ ux, const double* __restrict__ uy, const double* __restrict__ uz,
    const double* __restrict__ ps, const int nr, const double z0,
    const double n_re, const double n_im, const double step, const int max_b, const double min_frac,
    const double plume_k, const double z_plume,
    const int nx, const int ny, const int nz,
    long long* __restrict__ hit_cell, double* __restrict__ hit_e, double* __restrict__ hit_cos,
    long long* __restrict__ fate, double* __restrict__ left, double* __restrict__ plume_lost)
{
    const int r = (int)(blockDim.x * blockIdx.x + threadIdx.x);
    if (r >= nr) return;
    const double N2r = n_re * n_re - n_im * n_im;
    const double N2i = 2.0 * n_re * n_im;
    const int max_steps = (int)(4.0 * (nx + ny + nz) / step) + 10;
    const double att = plume_k > 0.0 ? exp(-plume_k * step) : 1.0;

    double x = xs[r], y = ys[r], z = z0;
    double dx = ux[r], dy = uy[r], dz = uz[r];
    double P = ps[r];
    const double P0 = P;
    int nb_ = 0;
    double ploss = 0.0;
    fate[r] = 2;
    const long long base = (long long)r * max_b;

    while (true) {
        bool hit = false;
        double px = x, py = y, pz = z;
        int out = -1;
        for (int st = 0; st < max_steps; ++st) {
            x += dx * step;
            y += dy * step;
            z += dz * step;
            if (z > z0) { out = 0; break; }
            if (x < 1.0 || x >= nx - 1.0 || y < 1.0 || y >= ny - 1.0) { out = 1; break; }
            if (z < 1.0) { out = 3; break; }
            if (plume_k > 0.0 && z < z_plume) {
                const double Pn = P * att;
                ploss += P - Pn;
                P = Pn;
            }
            if (ray_sample(f, x, y, z, nx, ny, nz) >= 0.5) { hit = true; break; }
            px = x; py = y; pz = z;
        }
        if (!hit) {
            fate[r] = out >= 0 ? out : 1;
            left[r] = P;
            plume_lost[r] = ploss;
            break;
        }
        double ax = px, ay = py, az = pz;
        double bx = x, by = y, bz = z;
        for (int it = 0; it < 8; ++it) {
            const double mx = 0.5 * (ax + bx), my = 0.5 * (ay + by), mz = 0.5 * (az + bz);
            if (ray_sample(f, mx, my, mz, nx, ny, nz) >= 0.5) {
                bx = mx; by = my; bz = mz;
            } else {
                ax = mx; ay = my; az = mz;
            }
        }
        const double hx = 0.5 * (ax + bx), hy = 0.5 * (ay + by), hz = 0.5 * (az + bz);
        const double h = 0.5;
        double gx = ray_sample(f, hx + h, hy, hz, nx, ny, nz) - ray_sample(f, hx - h, hy, hz, nx, ny, nz);
        double gy = ray_sample(f, hx, hy + h, hz, nx, ny, nz) - ray_sample(f, hx, hy - h, hz, nx, ny, nz);
        double gz = ray_sample(f, hx, hy, hz + h, nx, ny, nz) - ray_sample(f, hx, hy, hz - h, nx, ny, nz);
        double gn = sqrt(gx * gx + gy * gy + gz * gz);
        if (gn < 1e-12) { gx = dx; gy = dy; gz = dz; gn = 1.0; }
        const double nix = gx / gn, niy = gy / gn, niz = gz / gn;
        double c = dx * nix + dy * niy + dz * niz;
        if (c < 1e-3) c = 1e-3;
        if (c > 1.0) c = 1.0;
        // w = sqrt(N2 - (1 - c^2))
        const double ar = N2r - (1.0 - c * c);
        const double ai = N2i;
        const double rad = hypot(ar, ai);
        const double wr = sqrt(fmax(0.5 * (rad + ar), 0.0));
        double wi = sqrt(fmax(0.5 * (rad - ar), 0.0));
        if (ai < 0.0) wi = -wi;
        // rs = (c - w) / (c + w)
        const double rs_nr = c - wr, rs_ni = -wi;
        const double rs_dr = c + wr, rs_di = wi;
        const double Rs = (rs_nr * rs_nr + rs_ni * rs_ni) / (rs_dr * rs_dr + rs_di * rs_di);
        // rp = (N2*c - w) / (N2*c + w)
        const double nc_r = N2r * c, nc_i = N2i * c;
        const double rp_nr = nc_r - wr, rp_ni = nc_i - wi;
        const double rp_dr = nc_r + wr, rp_di = nc_i + wi;
        const double Rp = (rp_nr * rp_nr + rp_ni * rp_ni) / (rp_dr * rp_dr + rp_di * rp_di);
        const double A = 1.0 - 0.5 * (Rs + Rp);
        const double E = P * A;
        hit_cell[base + nb_] = ray_deposit_cell(f, metal, hx, hy, hz, nix, niy, niz, nx, ny, nz);
        hit_e[base + nb_] = E;
        hit_cos[base + nb_] = c;
        P -= E;
        nb_ += 1;
        if (P < min_frac * P0 || nb_ >= max_b) {
            left[r] = P;
            plume_lost[r] = ploss;
            fate[r] = 2;
            break;
        }
        const double dn = dx * nix + dy * niy + dz * niz;
        dx = dx - 2.0 * dn * nix;
        dy = dy - 2.0 * dn * niy;
        dz = dz - 2.0 * dn * niz;
        const double dl = sqrt(dx * dx + dy * dy + dz * dz);
        dx /= dl; dy /= dl; dz /= dl;
        x = ax - 0.05 * nix; y = ay - 0.05 * niy; z = az - 0.05 * niz;
    }
}

// ====================================================================== Level 3A fused kernels

// Fused interface type (0: standard, 1: no liquid nb, 2: no gas nb)
extern "C" __global__ void fs_itype(const signed char* __restrict__ flag, signed char* __restrict__ itype,
                                    const int nx, const int ny, const int nz)
{
    CELL_IJK
    if (flag[c] != INTERFACE) { itype[c] = 0; return; }
    bool has_liq = false, has_gas = false;
    for (int q = 1; q < 19; ++q) {
        const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
        const signed char sf = flag[s];
        if (sf == LIQUID) has_liq = true;
        else if (sf == GAS) has_gas = true;
        if (has_liq && has_gas) break;
    }
    itype[c] = !has_liq ? (signed char)1 : (!has_gas ? (signed char)2 : (signed char)0);
}

// Fused T(H) lookup on metal cells (replaces slow cupy.interp)
template<typename REAL>
__global__ void fs_T_of_H(const signed char* __restrict__ flag, const REAL* __restrict__ H,
                          const REAL* __restrict__ T_in, const REAL* __restrict__ HH,
                          const REAL* __restrict__ tt, const int ntab, REAL* __restrict__ T_out,
                          const long long N)
{
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= N) return;
    const signed char fl = flag[c];
    if (fl == LIQUID || fl == INTERFACE)
        T_out[c] = interp_sorted(H[c], HH, tt, ntab);
    else
        T_out[c] = T_in[c];
}

// Fused solid/liquid Darcy damping + solid mask + optional Arrhenius tau_field
template<typename REAL>
__global__ void fs_couple(const REAL* __restrict__ T, const REAL Ts, const REAL inv_dT,
                          const REAL mushy_dt, const int has_visc, const REAL mu0, const REAL Ea_over_R,
                          const REAL mu_min, const REAL mu_max, const REAL visc_to_tau,
                          const REAL tau_lo, const REAL tau_hi,
                          REAL* __restrict__ damp_out, unsigned char* __restrict__ solid_out,
                          REAL* __restrict__ tau_out, const long long N)
{
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= N) return;
    const REAL Tc = T[c];
    REAL fl = (Tc - Ts) * inv_dT;
    if (fl < (REAL)0.0) fl = (REAL)0.0;
    else if (fl > (REAL)1.0) fl = (REAL)1.0;
    const REAL om = (REAL)1.0 - fl;
    damp_out[c] = mushy_dt * om * om / (fl * fl * fl + (REAL)1e-3);
    solid_out[c] = (Tc < Ts) ? (unsigned char)1 : (unsigned char)0;
    if (has_visc) {
        const double Tq = fmax((double)Tc, (double)Ts);
        const double Tk = fmax(Tq + 273.15, 300.0);
        double expo = (double)Ea_over_R / Tk;
        if (expo > 40.0) expo = 40.0;
        double mu = (double)mu0 * exp(expo);
        if (mu < (double)mu_min) mu = (double)mu_min;
        else if (mu > (double)mu_max) mu = (double)mu_max;
        double tau_T = 0.5 + (double)visc_to_tau * mu;
        if (tau_T < (double)tau_lo) tau_T = (double)tau_lo;
        else if (tau_T > (double)tau_hi) tau_T = (double)tau_hi;
        tau_out[c] = (REAL)tau_T;
    }
}

// Fused first-order carried scalar mix (_mix)
template<typename REAL>
__global__ void fs_mix(const unsigned char* __restrict__ mask, const REAL* __restrict__ h_in,
                       const REAL* __restrict__ m_before, const REAL* __restrict__ m_in,
                       const REAL* __restrict__ E_in, const REAL* __restrict__ m_out,
                       REAL* __restrict__ h_out, double* __restrict__ h_res, const long long N)
{
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= N) return;
    const REAL hc = h_in[c];
    if (!mask[c]) { h_out[c] = hc; return; }
    const REAL mb = m_before[c], mi = m_in[c], ei = E_in[c], mo = m_out[c];
    const REAL base = mb > mo ? (mb - mo) : (REAL)0.0;
    const REAL denom = base + mi;
    const REAL h_new = denom > (REAL)1e-12 ? (base * hc + ei) / denom : hc;
    const REAL m_after = mb + mi - mo;
    const double diff = (double)(mb * hc + ei - mo * hc) - (double)(m_after * h_new);
    if (diff != 0.0) atomicAdd(h_res, diff);
    h_out[c] = h_new;
}

// Fused second-order bounded carried scalar mix (_mix2)
template<typename REAL>
__global__ void fs_mix2(const unsigned char* __restrict__ mask, const REAL* __restrict__ h_in,
                        const REAL* __restrict__ m_before, const REAL* __restrict__ m_in,
                        const REAL* __restrict__ E_in, const REAL* __restrict__ m_out,
                        const REAL* __restrict__ E_out, const REAL* __restrict__ lo_arr,
                        const REAL* __restrict__ hi_arr, REAL* __restrict__ h_out,
                        double* __restrict__ h_res, const long long N)
{
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= N) return;
    const REAL hc = h_in[c];
    if (!mask[c]) { h_out[c] = hc; return; }
    const REAL mb = m_before[c], mi = m_in[c], ei = E_in[c], mo = m_out[c], eo = E_out[c];
    const REAL m_after = mb + mi - mo;
    const REAL exact = mb * hc + ei - eo;
    REAL h_new = m_after > (REAL)1e-12 ? exact / m_after : hc;
    const REAL lo = lo_arr[c], hi = hi_arr[c];
    if (h_new < lo) h_new = lo;
    if (h_new > hi) h_new = hi;
    const double diff = (double)exact - (double)(m_after * h_new);
    if (diff != 0.0) atomicAdd(h_res, diff);
    h_out[c] = h_new;
}

// Fused surface physics kernel: _surface_temperature + Evaporation/AlloyEvaporation +
// radiation + Marangoni + Boussinesq buoyancy + sigma_T + evap_mass_loss + recoil + bubbles
template<typename REAL>
__global__ void fs_surface_terms(
    const signed char* __restrict__ flag, const REAL* __restrict__ mass, const REAL* __restrict__ rho,
    const REAL* __restrict__ T, const REAL* __restrict__ H, const REAL* __restrict__ n_arr,
    const REAL* __restrict__ jet_p, const REAL* __restrict__ bub_dp,
    const double* __restrict__ ev_pref, const double* __restrict__ ev_B,
    const double* __restrict__ ev_invTb, const double* __restrict__ ev_mfac,
    const double* __restrict__ ev_Lv, const int n_sp,
    const double* __restrict__ depths, const double* __restrict__ L_w, const int n_depths,
    const int extrap_T, const double max_shift,
    const double dx, const double dt, const double rho0, const double Ts_sol, const double H_ref,
    const double emiss, const double T_amb, const double dsigma, const int has_marangoni,
    const double beta_buoy, const double T_buoy_ref, const double gx_lat, const double gy_lat, const double gz_lat,
    const int has_buoy, const int use_sigT, const double sigma_lat, const double sigma_phys,
    const double sig_T_ref, const double sig_min, const int evap_mass_loss,
    const double recoil_factor, const double recoil_cap,
    const int has_jet, const int has_bub, const int has_loss, const int has_F, const int has_gp,
    REAL* __restrict__ loss_out, REAL* __restrict__ F_out, REAL* __restrict__ gp_out,
    REAL* __restrict__ sig_out, REAL* __restrict__ mass_out,
    double* __restrict__ evap_stats, unsigned long long* __restrict__ clipped_cnt,
    const REAL* __restrict__ solute, const int solute_idx, const double solute_x0,
    const int nx, const int ny, const int nz)
{
    CELL_IJK
    const signed char fl = flag[c];
    const bool m = (fl == LIQUID || fl == INTERFACE);
    const bool itf = (fl == INTERFACE);
    if (use_sigT) sig_out[c] = (REAL)sigma_lat;
    if (!m) {
        if (has_loss) loss_out[c] = (REAL)0.0;
        if (has_F) { F_out[c] = (REAL)0.0; F_out[N + c] = (REAL)0.0; F_out[2 * N + c] = (REAL)0.0; }
        if (has_gp) gp_out[c] = (REAL)0.0;
        if (evap_mass_loss) mass_out[c] = mass[c];
        return;
    }
    const double Tc = (double)T[c];
    const double nx0 = (double)n_arr[c], ny0 = (double)n_arr[N + c], nz0 = (double)n_arr[2 * N + c];
    double delta = 0.0;
    double Ts = Tc;
    if (itf) {
        const long long sxp = ((long long)wrap(i + 1, nx) * ny + j) * nz + k;
        const long long sxm = ((long long)wrap(i - 1, nx) * ny + j) * nz + k;
        const long long syp = ((long long)i * ny + wrap(j + 1, ny)) * nz + k;
        const long long sym = ((long long)i * ny + wrap(j - 1, ny)) * nz + k;
        const long long szp = ((long long)i * ny + j) * nz + wrap(k + 1, nz);
        const long long szm = ((long long)i * ny + j) * nz + wrap(k - 1, nz);
        const int faces = (flag[sxp] == GAS) + (flag[sxm] == GAS) +
                          (flag[syp] == GAS) + (flag[sym] == GAS) +
                          (flag[szp] == GAS) + (flag[szm] == GAS);
        const double l1 = fmax(fabs(nx0) + fabs(ny0) + fabs(nz0), 1.0);
        delta = (double)faces / l1;
        if (extrap_T && n_depths > 0) {
            double fill_c = (double)mass[c] / (double)rho[c];
            if (fill_c < 0.0) fill_c = 0.0; else if (fill_c > 1.0) fill_c = 1.0;
            const double off = fill_c - 0.5;
            const double bx = (double)i + 0.5 - off * nx0;
            const double by = (double)j + 0.5 - off * ny0;
            const double bz = (double)k + 0.5 - off * nz0;
            double ext = 0.0;
            bool ok = true;
            const long long nyz = (long long)ny * nz;
            for (int d_i = 0; d_i < n_depths; ++d_i) {
                const double dd = depths[d_i];
                const double qx = bx + dd * nx0 - 0.5;
                const double qy = by + dd * ny0 - 0.5;
                const double qz = bz + dd * nz0 - 0.5;
                const int i0 = (int)floor(qx), j0 = (int)floor(qy), k0 = (int)floor(qz);
                const double tx = qx - i0, ty = qy - j0, tz = qz - k0;
                double acc = 0.0, wsum = 0.0;
                for (int a = 0; a < 2; ++a) {
                    int ii = i0 + a; if (ii < 0) ii = 0; else if (ii >= nx) ii = nx - 1;
                    const double wa = a ? tx : (1.0 - tx);
                    for (int b = 0; b < 2; ++b) {
                        int jj = j0 + b; if (jj < 0) jj = 0; else if (jj >= ny) jj = ny - 1;
                        const double wb = wa * (b ? ty : (1.0 - ty));
                        for (int cc = 0; cc < 2; ++cc) {
                            int kk = k0 + cc; if (kk < 0) kk = 0; else if (kk >= nz) kk = nz - 1;
                            const long long s = (long long)ii * nyz + (long long)jj * nz + kk;
                            const signed char sf = flag[s];
                            if (sf == LIQUID || sf == INTERFACE) {
                                const double w = wb * (cc ? tz : (1.0 - tz));
                                acc += w * (double)T[s];
                                wsum += w;
                            }
                        }
                    }
                }
                if (wsum <= 0.5) { ok = false; break; }
                ext += L_w[d_i] * (acc / fmax(wsum, 1e-12));
            }
            if (ok) {
                if (ext < Tc - max_shift) ext = Tc - max_shift;
                else if (ext > Tc + max_shift) ext = Tc + max_shift;
                Ts = ext;
            }
        }
    }
    if (use_sigT && itf) {
        const double Tq = fmax(Ts, Ts_sol);
        double sig = sigma_phys + dsigma * (Tq - sig_T_ref);
        const double smin = sig_min * sigma_phys;
        if (sig < smin) sig = smin;
        sig_out[c] = (REAL)(sigma_lat * (sig / sigma_phys));
    }
    // Evaporation & radiation (interface cells only; delta == 0 on liquid cells)
    double p_tot = 0.0, mdot_tot = 0.0, q_evap = 0.0;
    if (itf && n_sp > 0) {
        const double Tk = fmax(Ts + 273.15, 300.0);
        const double invTk = 1.0 / Tk;
        const double invSqrtTk = rsqrt(Tk);
        const double x_loc = (solute_idx >= 0) ? fmin(fmax((double)solute[c], 0.0), 1.0) : solute_x0;
        const double sc_vol = (solute_idx >= 0 && solute_x0 > 1e-12) ? (x_loc / solute_x0) : 1.0;
        const double sc_rem = (solute_idx >= 0 && (1.0 - solute_x0) > 1e-12) ? ((1.0 - x_loc) / (1.0 - solute_x0)) : 1.0;
        for (int s = 0; s < n_sp; ++s) {
            double expo = ev_B[s] * (ev_invTb[s] - invTk);
            if (expo > 50.0) expo = 50.0;
            const double comp_sc = (solute_idx >= 0) ? ((s == solute_idx) ? sc_vol : sc_rem) : 1.0;
            const double ps = ev_pref[s] * comp_sc * exp(expo);
            const double mds = ev_mfac[s] * ps * invSqrtTk;
            p_tot += ps;
            mdot_tot += mds;
            q_evap += mds * ev_Lv[s];
        }
    }
    if (has_loss) {
        if (itf && delta > 0.0) {
            double q = q_evap;
            if (emiss > 0.0) {
                const double T1 = Ts + 273.15, T0 = T_amb + 273.15;
                const double T1_2 = T1 * T1, T0_2 = T0 * T0;
                q += emiss * 5.670374419e-8 * (T1_2 * T1_2 - T0_2 * T0_2);
            }
            loss_out[c] = (REAL)(q * delta / dx);
        } else {
            loss_out[c] = (REAL)0.0;
        }
    }
    if (evap_mass_loss) {
        REAL mc = mass[c];
        if (itf && n_sp > 0 && delta > 0.0) {
            const double dm_raw = mdot_tot * delta * dt / (rho0 * dx);
            const double half_m = 0.5 * fmax((double)mc, 0.0);
            const double dm = dm_raw < half_m ? dm_raw : half_m;
            if (dm > 0.0) {
                mc = (REAL)((double)mc - dm);
                atomicAdd(&evap_stats[0], dm);
                atomicAdd(&evap_stats[1], dm * ((double)H[c] - H_ref));
            }
        }
        mass_out[c] = mc;
    }
    // Forces: Marangoni (interface & hot) + Boussinesq buoyancy (metal & hot)
    if (has_F) {
        double fx = 0.0, fy = 0.0, fz = 0.0;
        if (Tc > Ts_sol) {
            if (has_marangoni && itf && delta > 0.0) {
                const long long sxp = ((long long)wrap(i + 1, nx) * ny + j) * nz + k;
                const long long sxm = ((long long)wrap(i - 1, nx) * ny + j) * nz + k;
                const long long syp = ((long long)i * ny + wrap(j + 1, ny)) * nz + k;
                const long long sym = ((long long)i * ny + wrap(j - 1, ny)) * nz + k;
                const long long szp = ((long long)i * ny + j) * nz + wrap(k + 1, nz);
                const long long szm = ((long long)i * ny + j) * nz + wrap(k - 1, nz);
                const bool uxp = (flag[sxp] == LIQUID || flag[sxp] == INTERFACE);
                const bool uxm = (flag[sxm] == LIQUID || flag[sxm] == INTERFACE);
                const bool uyp = (flag[syp] == LIQUID || flag[syp] == INTERFACE);
                const bool uym = (flag[sym] == LIQUID || flag[sym] == INTERFACE);
                const bool uzp = (flag[szp] == LIQUID || flag[szp] == INTERFACE);
                const bool uzm = (flag[szm] == LIQUID || flag[szm] == INTERFACE);
                const double gtx = ((uxp && uxm) ? 0.5 : 1.0) * ((uxp ? (double)T[sxp] : Tc) - (uxm ? (double)T[sxm] : Tc)) / dx;
                const double gty = ((uyp && uym) ? 0.5 : 1.0) * ((uyp ? (double)T[syp] : Tc) - (uym ? (double)T[sym] : Tc)) / dx;
                const double gtz = ((uzp && uzm) ? 0.5 : 1.0) * ((uzp ? (double)T[szp] : Tc) - (uzm ? (double)T[szm] : Tc)) / dx;
                const double nT = nx0 * gtx + ny0 * gty + nz0 * gtz;
                const double fac = dsigma * (delta / dx) * (dt * dt / (rho0 * dx));
                fx += fac * (gtx - nx0 * nT);
                fy += fac * (gty - ny0 * nT);
                fz += fac * (gtz - nz0 * nT);
            }
            if (has_buoy) {
                const double b_fac = -beta_buoy * (Tc - T_buoy_ref);
                fx += gx_lat * b_fac;
                fy += gy_lat * b_fac;
                fz += gz_lat * b_fac;
            }
        }
        F_out[c] = (REAL)fx; F_out[N + c] = (REAL)fy; F_out[2 * N + c] = (REAL)fz;
    }
    // Gas pressure: recoil (+ vapour jets) + bubble pressure
    if (has_gp) {
        double gp = 0.0;
        if (itf) {
            const double p_scale = 3.0 * dt * dt / (rho0 * dx * dx);
            if (n_sp > 0 && recoil_factor > 0.0) {
                double pr = recoil_factor * p_tot + (has_jet ? (double)jet_p[c] : 0.0);
                double rp = pr * p_scale;
                if (rp > recoil_cap) {
                    atomicAdd(clipped_cnt, 1ULL);
                    rp = recoil_cap;
                }
                gp += rp;
            }
            if (has_bub) {
                double bp = (double)bub_dp[c] * p_scale;
                if (bp > recoil_cap) bp = recoil_cap;
                else if (bp < -recoil_cap) bp = -recoil_cap;
                gp += bp;
            }
        }
        gp_out[c] = (REAL)gp;
    }
}

// Fused interface conversion scan: identify fill/empty cells & excesses in 1 pass
template<typename REAL>
__global__ void fs_convert_scan(const signed char* __restrict__ flag, const REAL* __restrict__ mass,
                                const REAL* __restrict__ rho, const REAL off,
                                unsigned char* __restrict__ fill_m, unsigned char* __restrict__ empty_m,
                                REAL* __restrict__ ex_fill, REAL* __restrict__ ex_empty,
                                unsigned int* __restrict__ counts, const long long N)
{
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= N) return;
    if (flag[c] == INTERFACE) {
        const REAL mc = mass[c], rc = rho[c];
        if (mc > ((REAL)1.0 + off) * rc) {
            fill_m[c] = 1; empty_m[c] = 0;
            ex_fill[c] = mc - rc; ex_empty[c] = (REAL)0.0;
            atomicAdd(&counts[0], 1U);
            return;
        }
        if (mc < -off * rc) {
            fill_m[c] = 0; empty_m[c] = 1;
            ex_fill[c] = (REAL)0.0; ex_empty[c] = mc;
            atomicAdd(&counts[1], 1U);
            return;
        }
    }
    fill_m[c] = 0; empty_m[c] = 0;
    ex_fill[c] = (REAL)0.0; ex_empty[c] = (REAL)0.0;
}

// Fused new interface cell initialization (replaces nb_sums + nonzero + 19 scatter writes!)
template<typename REAL>
__global__ void fs_init_new_itf(const signed char* __restrict__ flag_in, const unsigned char* __restrict__ fill_m,
                                const unsigned char* __restrict__ empty_m,
                                const REAL* __restrict__ rho_in, const REAL* __restrict__ u_in,
                                const REAL* __restrict__ h_in, const int has_h, const int shifted,
                                signed char* __restrict__ flag_out, REAL* __restrict__ rho_out,
                                REAL* __restrict__ u_out, REAL* __restrict__ mass_io,
                                REAL* __restrict__ h_out, REAL* __restrict__ f_io,
                                const int nx, const int ny, const int nz)
{
    CELL_IJK
    const signed char fl = flag_in[c];
    if (fl == GAS) {
        bool adj_fill = false;
        for (int q = 1; q < 19; ++q) {
            const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
            if (fill_m[s]) { adj_fill = true; break; }
        }
        if (adj_fill) {
            REAL cnt = 0.0, sr = 0.0, sux = 0.0, suy = 0.0, suz = 0.0, sh = 0.0;
            for (int q = 1; q < 19; ++q) {
                const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
                const signed char sf = flag_in[s];
                if (sf == LIQUID || sf == INTERFACE) {
                    cnt += (REAL)1.0;
                    sr += rho_in[s];
                    sux += u_in[s]; suy += u_in[N + s]; suz += u_in[2 * N + s];
                    if (has_h) sh += h_in[s];
                }
            }
            const REAL r0 = cnt > (REAL)0.0 ? sr / cnt : (REAL)1.0;
            const REAL inv_c = cnt > (REAL)0.0 ? (REAL)1.0 / cnt : (REAL)1.0;
            const REAL ux = sux * inv_c, uy = suy * inv_c, uz = suz * inv_c;
            const REAL usq = ux * ux + uy * uy + uz * uz;
            const REAL dr = r0 - (REAL)1.0;
            for (int q = 0; q < 19; ++q) {
                const REAL cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz;
                if (shifted)
                    f_io[q * N + c] = (REAL)WD[q] * (dr + r0 * ((REAL)3.0 * cu + (REAL)4.5 * cu * cu - (REAL)1.5 * usq));
                else
                    f_io[q * N + c] = (REAL)WD[q] * r0 * ((REAL)1.0 + (REAL)3.0 * cu + (REAL)4.5 * cu * cu - (REAL)1.5 * usq);
            }
            rho_out[c] = r0;
            u_out[c] = ux; u_out[N + c] = uy; u_out[2 * N + c] = uz;
            mass_io[c] = (REAL)0.0;
            if (has_h) h_out[c] = cnt > (REAL)0.0 ? sh * inv_c : h_in[c];
            flag_out[c] = INTERFACE;
            return;
        }
        flag_out[c] = GAS;
        if (has_h) h_out[c] = h_in[c];
        return;
    }
    if (has_h) h_out[c] = h_in[c];
    if (fill_m[c]) {
        // fill -> LIQUID (unless next to an empty cell, in which case emptying turns it back to INTERFACE)
        bool adj_emp = false;
        for (int q = 1; q < 19; ++q) {
            const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
            if (empty_m[s]) { adj_emp = true; break; }
        }
        flag_out[c] = adj_emp ? INTERFACE : LIQUID;
        mass_io[c] = rho_in[c];
        return;
    }
    if (empty_m[c]) {
        flag_out[c] = GAS;
        mass_io[c] = (REAL)0.0;
        return;
    }
    if (fl == LIQUID) {
        bool adj_emp = false;
        for (int q = 1; q < 19; ++q) {
            const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
            if (empty_m[s]) { adj_emp = true; break; }
        }
        flag_out[c] = adj_emp ? INTERFACE : LIQUID;
        return;
    }
    flag_out[c] = fl;
}

// Fused _distribute pass 1: compute per-source share and orphan totals
template<typename REAL>
__global__ void fs_dist_share(const REAL* __restrict__ excess, const unsigned char* __restrict__ src_mask,
                              const unsigned char* __restrict__ recv_mask, const REAL* __restrict__ h,
                              const int has_h, REAL* __restrict__ share_out, double* __restrict__ orphans,
                              const int nx, const int ny, const int nz)
{
    CELL_IJK
    if (!src_mask[c]) { share_out[c] = (REAL)0.0; return; }
    int cnt = 0;
    for (int q = 1; q < 19; ++q) {
        const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
        if (recv_mask[s]) ++cnt;
    }
    const REAL ex = excess[c];
    if (cnt > 0) {
        share_out[c] = ex / (REAL)cnt;
    } else {
        share_out[c] = (REAL)0.0;
        if (ex != (REAL)0.0) {
            atomicAdd(&orphans[0], (double)ex);
            if (has_h) atomicAdd(&orphans[1], (double)ex * (double)h[c]);
        }
    }
}

// Fused _distribute pass 2: gather shares on recv_mask cells, update mass and carried h in one pass
template<typename REAL>
__global__ void fs_dist_apply(const REAL* __restrict__ share, const unsigned char* __restrict__ recv_mask,
                              const REAL* __restrict__ h_in, const int has_h,
                              REAL* __restrict__ mass_io, REAL* __restrict__ h_out,
                              double* __restrict__ h_res, const int nx, const int ny, const int nz)
{
    CELL_IJK
    const REAL hc = has_h ? h_in[c] : (REAL)0.0;
    if (!recv_mask[c]) {
        if (has_h) h_out[c] = hc;
        return;
    }
    REAL gp = 0.0, ghp = 0.0, gn = 0.0, ghn = 0.0;
    for (int q = 1; q < 19; ++q) {
        const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
        const REAL sh = share[s];
        if (sh > (REAL)0.0) {
            gp += sh;
            if (has_h) ghp += sh * h_in[s];
        } else if (sh < (REAL)0.0) {
            gn += sh;
            if (has_h) ghn += sh * h_in[s];
        }
    }
    const REAL mb = mass_io[c];
    if (has_h) {
        const REAL mo = -gn;
        const REAL base = mb > mo ? (mb - mo) : (REAL)0.0;
        const REAL denom = base + gp;
        const REAL h_new = denom > (REAL)1e-12 ? (base * hc + ghp) / denom : hc;
        const REAL m_after = mb + gp + gn;
        const double exact = (double)(mb * hc + ghp + ghn);
        const double diff = exact - (double)(m_after * h_new);
        if (diff != 0.0) atomicAdd(h_res, diff);
        h_out[c] = h_new;
    }
    mass_io[c] = mb + gp + gn;
}

// Fused _close_layer scan: detect lonely fragments, liquid-next-to-gas, and enclosed interface in 1 pass
template<typename REAL>
__global__ void fs_close_scan(const signed char* __restrict__ flag, const REAL* __restrict__ mass,
                              const REAL min_frag, unsigned char* __restrict__ lonely_m,
                              unsigned char* __restrict__ liq_gas_m, unsigned char* __restrict__ no_gas_m,
                              unsigned int* __restrict__ counts, const int nx, const int ny, const int nz)
{
    CELL_IJK
    const signed char fl = flag[c];
    lonely_m[c] = 0; liq_gas_m[c] = 0; no_gas_m[c] = 0;
    if (fl != LIQUID && fl != INTERFACE) return;
    bool has_gas = false, has_fl = false;
    for (int q = 1; q < 19; ++q) {
        const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
        const signed char sf = flag[s];
        if (sf == GAS) has_gas = true;
        else if (sf == LIQUID || sf == INTERFACE) has_fl = true;
        if (has_gas && has_fl) break;
    }
    if (fl == INTERFACE) {
        if (min_frag > (REAL)0.0 && !has_fl && mass[c] < min_frag) {
            lonely_m[c] = 1;
            atomicAdd(&counts[0], 1U);
        } else if (!has_gas) {
            no_gas_m[c] = 1;
            atomicAdd(&counts[2], 1U);
        }
    } else if (fl == LIQUID && has_gas) {
        liq_gas_m[c] = 1;
        atomicAdd(&counts[1], 1U);
    }
}

// Fused solidification G-R recorder (zero host syncs!)
template<typename REAL>
__global__ void fs_record_solidification(
    const signed char* __restrict__ flag, const REAL* __restrict__ T_now,
    REAL* __restrict__ T_prev, unsigned char* __restrict__ m_prev,
    const double Tl, const double t_prev_sol, const double dt_sol, const double h_mm,
    int* __restrict__ n_melt, double* __restrict__ t_melt, double* __restrict__ t_sol,
    double* __restrict__ cr, double* __restrict__ G_arr, double* __restrict__ gdir,
    const int nx, const int ny, const int nz)
{
    CELL_IJK
    const signed char fl = flag[c];
    const unsigned char mn = (fl == LIQUID || fl == INTERFACE) ? (unsigned char)1 : (unsigned char)0;
    const unsigned char mp = m_prev[c];
    const double Tn = (double)T_now[c];
    const double Tp = (double)T_prev[c];
    if (mn && Tn >= Tl && (!mp || Tp < Tl)) {
        const double frac = mp ? (Tl - Tp) / fmax(Tn - Tp, 1e-12) : 0.5;
        t_melt[c] = t_prev_sol + frac * dt_sol;
        n_melt[c] += 1;
    }
    if (mn && mp && Tp >= Tl && Tn < Tl) {
        const double frac = (Tp - Tl) / fmax(Tp - Tn, 1e-12);
        t_sol[c] = t_prev_sol + frac * dt_sol;
        cr[c] = (Tp - Tn) / dt_sol;
        const long long nyz = (long long)ny * nz;
        // metal-only thermal gradient [K/mm]
        double g[3];
        const int idx[3] = {i, j, k};
        const int nn[3] = {nx, ny, nz};
        for (int ax = 0; ax < 3; ++ax) {
            int ip = idx[ax] + 1; if (ip >= nn[ax]) ip = nn[ax] - 1;
            int im = idx[ax] - 1; if (im < 0) im = 0;
            long long sp = (ax == 0) ? ((long long)ip * nyz + (long long)j * nz + k)
                         : (ax == 1) ? ((long long)i * nyz + (long long)ip * nz + k)
                                     : ((long long)i * nyz + (long long)j * nz + ip);
            long long sm = (ax == 0) ? ((long long)im * nyz + (long long)j * nz + k)
                         : (ax == 1) ? ((long long)i * nyz + (long long)im * nz + k)
                                     : ((long long)i * nyz + (long long)j * nz + im);
            const bool bp = (ip != idx[ax]) && (flag[sp] == LIQUID || flag[sp] == INTERFACE);
            const bool bm = (im != idx[ax]) && (flag[sm] == LIQUID || flag[sm] == INTERFACE);
            const double T_p = bp ? (double)T_now[sp] : Tn;
            const double T_m = bm ? (double)T_now[sm] : Tn;
            const double span = (double)((int)bp + (int)bm) * h_mm;
            g[ax] = span > 0.0 ? (T_p - T_m) / fmax(span, 1e-30) : 0.0;
        }
        const double gmag = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        G_arr[c] = gmag;
        const double invg = 1.0 / fmax(gmag, 1e-30);
        gdir[3 * c + 0] = g[0] * invg;
        gdir[3 * c + 1] = g[1] * invg;
        gdir[3 * c + 2] = g[2] * invg;
    }
    T_prev[c] = T_now[c];
    m_prev[c] = mn;
}

// 18-neighbour max for int64 bubble labels on interface cells (replaces 18 roll+max launches)
extern "C" __global__ void fs_nb_max_i64(const long long* __restrict__ lab, const signed char* __restrict__ flag,
                                         long long* __restrict__ out, const int nx, const int ny, const int nz)
{
    CELL_IJK
    if (flag[c] != INTERFACE) { out[c] = 0LL; return; }
    long long mx = 0LL;
    for (int q = 1; q < 19; ++q) {
        const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
        const long long v = lab[s];
        if (v > mx) mx = v;
    }
    out[c] = mx;
}

// 18-neighbour signed max-abs for bubble pressure on interface cells (replaces 18 roll+max+min launches)
template<typename REAL>
__global__ void fs_nb_bubble_dp(const REAL* __restrict__ dp_gas, const signed char* __restrict__ flag,
                                REAL* __restrict__ out, const int nx, const int ny, const int nz)
{
    CELL_IJK
    if (flag[c] != INTERFACE) { out[c] = (REAL)0.0; return; }
    REAL hi = (REAL)0.0, lo = (REAL)0.0;
    for (int q = 1; q < 19; ++q) {
        const long long s = ((long long)wrap(i + CX[q], nx) * ny + wrap(j + CY[q], ny)) * nz + wrap(k + CZ[q], nz);
        const REAL v = dp_gas[s];
        if (v > hi) hi = v;
        if (v < lo) lo = v;
    }
    out[c] = (-lo > hi) ? lo : hi;
}

// Fused volatile-element compositional depletion step: conservative upwind advection +
// liquid diffusion in molten metal (T >= Ts) + selective Hertz-Knudsen-Langmuir depletion
template<typename REAL>
__global__ void fs_solute_step(
    const signed char* __restrict__ flag, const REAL* __restrict__ mass,
    const REAL* __restrict__ T, const REAL* __restrict__ u, const REAL* __restrict__ n_arr,
    const REAL* __restrict__ x_in,
    const double* __restrict__ ev_pref, const double* __restrict__ ev_B,
    const double* __restrict__ ev_invTb, const double* __restrict__ ev_mfac,
    const int n_sp, const int solute_idx, const double solute_x0,
    const double M_bar_over_M_vol, const double D_sol, const double Ts_sol,
    const double dx, const double dt, const double rho0, const double eps_min,
    REAL* __restrict__ x_out, double* __restrict__ sol_lost_out,
    const int nx, const int ny, const int nz)
{
    CELL_IJK
    const signed char fl = flag[c];
    const bool m = (fl == LIQUID || fl == INTERFACE);
    const double xc = (double)x_in[c];
    if (!m) { x_out[c] = (REAL)xc; return; }
    const double Tc = (double)T[c];
    if (Tc < Ts_sol) { x_out[c] = (REAL)xc; return; }
    const double mc = fmax((double)mass[c], 0.0);
    const double cap = fmax(mc, eps_min);
    const double sa = fmin(mc / eps_min, 1.0);
    const double udx = dx / dt;
    double div = 0.0;
    const int idx[3] = {i, j, k};
    const int nn[3] = {nx, ny, nz};
    for (int ax = 0; ax < 3; ++ax) {
        for (int side = 0; side < 2; ++side) {
            const int d = side == 0 ? 1 : -1;
            const int p = idx[ax] + d;
            if (p < 0 || p >= nn[ax]) continue;
            int ii = i, jj = j, kk = k;
            if (ax == 0) ii = p; else if (ax == 1) jj = p; else kk = p;
            const long long s = ((long long)ii * ny + jj) * nz + kk;
            const signed char fs_ = flag[s];
            if (fs_ != LIQUID && fs_ != INTERFACE) continue;
            if ((double)T[s] < Ts_sol) continue;
            const double mb = fmax((double)mass[s], 0.0);
            const double sb = fmin(mb / eps_min, 1.0);
            const long long lo_c = side == 0 ? c : s, hi_c = side == 0 ? s : c;
            const double xlo = (double)x_in[lo_c], xhi = (double)x_in[hi_c];
            double flux = D_sol * (xhi - xlo) / dx;
            const double uf = 0.5 * ((double)u[ax * N + lo_c] + (double)u[ax * N + hi_c]) * udx;
            flux -= uf * (uf > 0.0 ? xlo : xhi);
            flux *= fmin(sa, sb);
            if (side == 0) div += flux / dx; else div -= flux / dx;
        }
    }
    double dx_evap = 0.0;
    if (fl == INTERFACE && n_sp > 0 && solute_idx >= 0) {
        const long long sxp = ((long long)wrap(i + 1, nx) * ny + j) * nz + k;
        const long long sxm = ((long long)wrap(i - 1, nx) * ny + j) * nz + k;
        const long long syp = ((long long)i * ny + wrap(j + 1, ny)) * nz + k;
        const long long sym = ((long long)i * ny + wrap(j - 1, ny)) * nz + k;
        const long long szp = ((long long)i * ny + j) * nz + wrap(k + 1, nz);
        const long long szm = ((long long)i * ny + j) * nz + wrap(k - 1, nz);
        const int faces = (flag[sxp] == GAS) + (flag[sxm] == GAS) +
                          (flag[syp] == GAS) + (flag[sym] == GAS) +
                          (flag[szp] == GAS) + (flag[szm] == GAS);
        if (faces > 0) {
            const double l1 = fmax(fabs((double)n_arr[c]) + fabs((double)n_arr[N + c]) + fabs((double)n_arr[2 * N + c]), 1.0);
            const double delta = (double)faces / l1;
            const double Tk = fmax(Tc + 273.15, 300.0);
            const double invTk = 1.0 / Tk;
            const double invSqrtTk = rsqrt(Tk);
            const double x_loc = fmin(fmax(xc, 0.0), 1.0);
            const double sc_vol = solute_x0 > 1e-12 ? (x_loc / solute_x0) : 1.0;
            const double sc_rem = (1.0 - solute_x0) > 1e-12 ? ((1.0 - x_loc) / (1.0 - solute_x0)) : 1.0;
            double mdot_tot = 0.0, mdot_vol = 0.0;
            for (int s = 0; s < n_sp; ++s) {
                double expo = ev_B[s] * (ev_invTb[s] - invTk);
                if (expo > 50.0) expo = 50.0;
                const double comp_sc = (s == solute_idx) ? sc_vol : sc_rem;
                const double ps = ev_pref[s] * comp_sc * exp(expo);
                const double mds = ev_mfac[s] * ps * invSqrtTk;
                mdot_tot += mds;
                if (s == solute_idx) mdot_vol = mds;
            }
            const double net_rate = M_bar_over_M_vol * mdot_vol - x_loc * mdot_tot;
            dx_evap = -(dt * delta / (rho0 * dx * cap)) * net_rate;
            if (mdot_vol > 0.0) {
                atomicAdd(sol_lost_out, (mdot_vol * delta * dt) * (dx * dx));
            }
        }
    }
    double xn = xc + (mc > 1e-9 ? dt * div / mc : 0.0) + dx_evap;
    if (xn < 0.0) xn = 0.0; else if (xn > 1.0) xn = 1.0;
    x_out[c] = (REAL)xn;
}
"""

_MODULES = {}
BLOCK = 128


def _module(dtype):
    import cupy as cp
    dtype = np.dtype(dtype)
    if dtype not in (np.float64, np.float32):
        raise ValueError(f"CUDA free-surface kernels need float64 or float32, not {dtype}")
    if dtype not in _MODULES:
        T = "double" if dtype == np.float64 else "float"
        names = tuple(f"{b}<{T}>" for b in (
            "fs_stream_collide", "fs_nb_sum", "fs_smooth_axis", "fs_normal",
            "fs_wetting_normal", "fs_curvature", "fs_conductivity", "fs_heat",
            "fs_ray_trace", "fs_T_of_H", "fs_couple", "fs_mix", "fs_mix2",
            "fs_surface_terms", "fs_convert_scan", "fs_init_new_itf",
            "fs_dist_share", "fs_dist_apply", "fs_close_scan",
            "fs_record_solidification", "fs_nb_bubble_dp", "fs_solute_step",
        ))
        mod = cp.RawModule(code=_SRC, options=("-std=c++14",), name_expressions=names)
        fns = {n.split("<")[0]: mod.get_function(n) for n in names}
        fns["fs_nb_any"] = mod.get_function("fs_nb_any")
        fns["fs_itype"] = mod.get_function("fs_itype")
        fns["fs_nb_max_i64"] = mod.get_function("fs_nb_max_i64")
        _MODULES[dtype] = fns
    return _MODULES[dtype]


def _grid(n):
    return ((int(n) + BLOCK - 1) // BLOCK,), (BLOCK,)


def stream_collide(lbm, flag, itype, rho_g, eps):
    """One fused stream-collide pass of ``lbm`` (a FreeSurfaceLBM on CuPy). Returns
    (f, rho, u, mass, E_in, M_in, M_out, n_limited, order2); the carried-flux arrays are None when
    nothing is carried; order2 is (E_out, H_lo, H_hi) with ``lbm.h_order`` 2, else None."""
    import cupy as cp
    dt = np.dtype(lbm.dtype)
    R = dt.type
    k = _module(dt)["fs_stream_collide"]
    sh = lbm.shape
    N = int(np.prod(sh))
    carry = lbm.h is not None
    f_out = cp.empty_like(lbm.f)
    rho, mass = cp.empty(sh, dt), cp.empty(sh, dt)
    u = cp.empty((3,) + sh, dt)
    if carry:
        E_in, M_in, M_out = cp.empty(sh, dt), cp.empty(sh, dt), cp.empty(sh, dt)
        h = cp.ascontiguousarray(lbm.h, dtype=dt)
    else:
        E_in = M_in = M_out = h = cp.empty(1, dt)
    order = 2 if (carry and getattr(lbm, "h_order", 1) == 2) else 1
    if order == 2:
        E_out, H_lo, H_hi = cp.empty(sh, dt), cp.empty(sh, dt), cp.empty(sh, dt)
    else:
        E_out = H_lo = H_hi = cp.empty(1, dt)
    solid = lbm.solid
    has_solid = solid is not None
    solid = cp.ascontiguousarray(solid, dtype=cp.uint8) if has_solid else cp.empty(1, cp.uint8)
    has_force = lbm.force is not None
    force = cp.ascontiguousarray(lbm.force, dtype=dt) if has_force else cp.empty(1, dt)
    damp = lbm.damping
    has_K = damp is not None and not np.isscalar(damp)
    Karr = cp.ascontiguousarray(damp, dtype=dt) if has_K else cp.empty(1, dt)
    Kc = 0.0 if (damp is None or has_K) else float(damp)
    tau_f = getattr(lbm, "tau_field", None)
    has_tau = tau_f is not None
    tau_arr = cp.ascontiguousarray(tau_f, dtype=dt) if has_tau else cp.empty(1, dt)
    sdf = getattr(lbm, "wall_sdf", None)
    has_sdf = sdf is not None
    sdf_arr = cp.ascontiguousarray(sdf, dtype=dt) if has_sdf else cp.empty(1, dt)
    lim = cp.zeros(1, cp.uint64)
    g = lbm.g
    args = (cp.ascontiguousarray(lbm.f, dtype=dt), cp.ascontiguousarray(flag, dtype=cp.int8),
            cp.ascontiguousarray(lbm.mass, dtype=dt), cp.ascontiguousarray(eps, dtype=dt),
            cp.ascontiguousarray(rho_g, dtype=dt), cp.ascontiguousarray(lbm.u, dtype=dt), h, solid, force, Karr,
            R(Kc), R(g[0]), R(g[1]), R(g[2]), R(lbm.w_plus), R(lbm.w_minus), R(float(lbm.u_limit or 0.0)),
            np.int32(carry), np.int32(has_solid), np.int32(has_force), np.int32(has_K),
            cp.ascontiguousarray(itype, dtype=cp.int8), R(lbm.tau), R(lbm.magic), R(float(lbm.smagorinsky)),
            np.int32(bool(getattr(lbm, "shifted", False))), f_out, rho, u, mass, E_in, M_in, M_out, lim, np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2]),
            np.int32(order), E_out, H_lo, H_hi, tau_arr, np.int32(has_tau), sdf_arr, np.int32(has_sdf))
    k(*_grid(N), args)
    if not carry:
        E_in = M_in = M_out = None
    order2 = (E_out, H_lo, H_hi) if order == 2 else None
    return f_out, rho, u, mass, E_in, M_in, M_out, int(lim.get()[0]), order2


def ray_trace(fill, metal, xs, ys, ux, uy, uz, ps, z0, n_re, n_im, step, max_b, min_frac, plume_k, z_plume):
    """GPU-native Fresnel multi-reflection ray tracing on CuPy arrays ``fill`` and ``metal``.
    Returns (dep [W, shape=fill.shape], hit_cell, hit_e, hit_cos, fate, left, plume_lost)."""
    import cupy as cp
    dt = np.dtype(fill.dtype)
    if dt not in (np.float32, np.float64):
        fill = fill.astype(cp.float32)
        dt = np.dtype(np.float32)
    fill_c = cp.ascontiguousarray(fill, dtype=dt)
    metal_c = cp.ascontiguousarray(metal, dtype=cp.uint8)
    xs_d = cp.ascontiguousarray(cp.asarray(xs, dtype=cp.float64))
    ys_d = cp.ascontiguousarray(cp.asarray(ys, dtype=cp.float64))
    ux_d = cp.ascontiguousarray(cp.asarray(ux, dtype=cp.float64))
    uy_d = cp.ascontiguousarray(cp.asarray(uy, dtype=cp.float64))
    uz_d = cp.ascontiguousarray(cp.asarray(uz, dtype=cp.float64))
    ps_d = cp.ascontiguousarray(cp.asarray(ps, dtype=cp.float64))
    nr = int(xs_d.size)
    mb = int(max_b)
    hit_cell = cp.full((nr, mb), -1, dtype=cp.int64)
    hit_e = cp.zeros((nr, mb), dtype=cp.float64)
    hit_cos = cp.zeros((nr, mb), dtype=cp.float64)
    fate = cp.zeros(nr, dtype=cp.int64)
    left = cp.zeros(nr, dtype=cp.float64)
    plume_lost = cp.zeros(nr, dtype=cp.float64)
    nx, ny, nz = fill_c.shape
    if nr > 0:
        _module(dt)["fs_ray_trace"](*_grid(nr), (
            fill_c, metal_c, xs_d, ys_d, ux_d, uy_d, uz_d, ps_d,
            np.int32(nr), np.float64(z0), np.float64(n_re), np.float64(n_im),
            np.float64(step), np.int32(mb), np.float64(min_frac),
            np.float64(plume_k), np.float64(z_plume),
            np.int32(nx), np.int32(ny), np.int32(nz),
            hit_cell, hit_e, hit_cos, fate, left, plume_lost,
        ))
    ok = hit_cell >= 0
    dep = cp.bincount(hit_cell[ok], weights=hit_e[ok], minlength=int(fill_c.size)).reshape(fill_c.shape)
    return dep, hit_cell, hit_e, hit_cos, fate, left, plume_lost


def nb_sums(arrays, dtype):
    """Sums over the 18 neighbours of each array (as ``np.roll`` to x + c)."""
    import cupy as cp
    dt = np.dtype(dtype)
    out = []
    for s in range(0, len(arrays), 8):
        chunk = arrays[s:s + 8]
        A = cp.ascontiguousarray(cp.stack([cp.asarray(a, dtype=dt) for a in chunk]))
        sh = A.shape[1:]
        O = cp.empty_like(A)
        _module(dt)["fs_nb_sum"](*_grid(np.prod(sh)), (A, O, np.int32(len(chunk)), np.int32(sh[0]),
                                                      np.int32(sh[1]), np.int32(sh[2])))
        out.extend(O[f] for f in range(len(chunk)))
    return out


def nb_any(mask, dtype=np.float64):
    """True where any of the 18 neighbours is True."""
    import cupy as cp
    m = cp.ascontiguousarray(mask, dtype=cp.uint8)
    sh = m.shape
    out = cp.empty(sh, cp.uint8)
    _module(dtype)["fs_nb_any"](*_grid(m.size), (m, out, np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2])))
    return out.view(cp.bool_)


def smoothed_fill(flag, eps, smooth, dtype):
    """The fill level smoothed ``smooth`` times with a [1 2 1] filter per axis (walls mirror)."""
    import cupy as cp
    dt = np.dtype(dtype)
    k = _module(dt)["fs_smooth_axis"]
    flag = cp.ascontiguousarray(flag, dtype=cp.int8)
    e = cp.ascontiguousarray(eps, dtype=dt)
    sh = e.shape
    g = _grid(e.size)
    for _ in range(smooth):
        for ax in range(3):
            out = cp.empty_like(e)
            k(*g, (e, flag, out, np.int32(ax), np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2])))
            e = out
    return e


def normal_curvature(flag, eps, smooth, dtype, contact_angle=None, wall_sdf=None):
    """Unit normal (3, ...) and mean curvature of the smoothed fill, as
    ``FreeSurfaceLBM.normal_curvature``. When ``contact_angle`` [deg] is given, enforces the
    wetting angle at triple-line cells adjacent to WALL."""
    import cupy as cp
    dt = np.dtype(dtype)
    R = dt.type
    K = _module(dt)
    flag = cp.ascontiguousarray(flag, dtype=cp.int8)
    e = smoothed_fill(flag, eps, smooth, dt)
    sh = e.shape
    dims = (np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2]))
    g = _grid(e.size)
    n = cp.empty((3,) + sh, dt)
    K["fs_normal"](*g, (e, flag, n) + dims)
    if contact_angle is not None:
        th = np.radians(float(contact_angle))
        has_sdf = wall_sdf is not None
        sdf_arr = cp.ascontiguousarray(wall_sdf, dtype=dt) if has_sdf else cp.empty(1, dt)
        n_wet = cp.empty_like(n)
        K["fs_wetting_normal"](*g, (n, flag, sdf_arr, np.int32(has_sdf), R(np.cos(th)), R(np.sin(th)), n_wet) + dims)
        n = n_wet
    kap = cp.empty(sh, dt)
    K["fs_curvature"](*g, (n, flag, kap) + dims)
    return n, kap


def heat_step(flag, T, H, weight, u, q, loss, advect, dx, dt, eps_min, tt, kT, HH, dtype, label=None, contact=1.0):
    """One explicit enthalpy step of ``FreeSurfaceMeltPool._heat_step`` in two kernels.
    ``tt`` must be uniform. ``label``/``contact``: powder contacts (int32 particle per cell).
    Returns (H, T, e_in, e_out) with the energies [J] as floats."""
    import cupy as cp
    d = np.dtype(dtype)
    R = d.type
    K = _module(d)
    sh = T.shape
    N = int(np.prod(sh))
    T = cp.ascontiguousarray(T, dtype=d)
    H = cp.ascontiguousarray(H, dtype=d)
    kc = cp.empty(sh, d)
    t0, dtab = float(tt[0]), float(tt[1] - tt[0])
    K["fs_conductivity"](*_grid(N), (T, kT, kc, R(t0), R(dtab), np.int32(len(tt)), np.int64(N)))
    has_q = q is not None and not np.isscalar(q)
    has_loss = loss is not None
    qa = cp.ascontiguousarray(q, dtype=d) if has_q else cp.empty(1, d)
    la = cp.ascontiguousarray(loss, dtype=d) if has_loss else cp.empty(1, d)
    ua = cp.ascontiguousarray(u, dtype=d) if advect else cp.empty(1, d)
    H_out, T_out, e_in, e_out = cp.empty(sh, d), cp.empty(sh, d), cp.empty(sh, d), cp.empty(sh, d)
    lab = cp.ascontiguousarray(label, dtype=cp.int32) if label is not None else cp.empty(1, cp.int32)
    K["fs_heat"](*_grid(N), (T, H, kc, cp.ascontiguousarray(weight, dtype=d), cp.ascontiguousarray(flag, dtype=cp.int8),
                             ua, qa, la, np.int32(has_q), np.int32(has_loss), np.int32(advect), R(dx), R(dt), R(dx / dt),
                             R(eps_min), HH, tt, np.int32(len(tt)), H_out, T_out, e_in, e_out,
                             lab, np.int32(label is not None), R(contact),
                             np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2])))
    vol = dx ** 3 * dt
    ein = float(e_in.sum()) * vol if has_q else 0.0
    eout = float(e_out.sum()) * vol if has_loss else 0.0
    return H_out, T_out, ein, eout


# ====================================================================== Level 3A wrappers

def itype(flag, dtype=np.float64):
    """Fused 18-neighbour interface type (0 standard, 1 no liquid nb, 2 no gas nb)."""
    import cupy as cp
    flag_c = cp.ascontiguousarray(flag, dtype=cp.int8)
    sh = flag_c.shape
    out = cp.empty(sh, dtype=cp.int8)
    _module(dtype)["fs_itype"](*_grid(flag_c.size), (flag_c, out, np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2])))
    return out


def T_of_H(flag, H, T_in, HH, tt, dtype):
    """Fused T(H) table lookup on metal cells (replaces slow cupy.interp)."""
    import cupy as cp
    d = np.dtype(dtype)
    H_c = cp.ascontiguousarray(H, dtype=d)
    T_c = cp.ascontiguousarray(T_in, dtype=d)
    flag_c = cp.ascontiguousarray(flag, dtype=cp.int8)
    out = cp.empty_like(T_c)
    N = int(H_c.size)
    _module(d)["fs_T_of_H"](*_grid(N), (flag_c, H_c, T_c, HH, tt, np.int32(len(tt)), out, np.int64(N)))
    return out


def couple(T, Ts, Tl, mushy_C, dt, dx, rho0, dtype, viscosity_model=None, tau_bounds=(0.5001, 2.0)):
    """Fused solid/liquid Darcy damping, solid mask, and optional Arrhenius tau_field."""
    import cupy as cp
    d = np.dtype(dtype)
    R = d.type
    T_c = cp.ascontiguousarray(T, dtype=d)
    sh = T_c.shape
    N = int(T_c.size)
    damp = cp.empty(sh, dtype=d)
    solid = cp.empty(sh, dtype=cp.uint8)
    has_visc = viscosity_model is not None and hasattr(viscosity_model, "mu0") and hasattr(viscosity_model, "E_a")
    tau_out = cp.empty(sh, dtype=d) if has_visc else cp.empty(1, dtype=d)
    mu0 = float(viscosity_model.mu0) if has_visc else 0.0
    ea_r = float(viscosity_model.E_a) / 8.314462618 if has_visc else 0.0
    mu_min = float(viscosity_model.mu_min) if has_visc else 0.0
    mu_max = float(viscosity_model.mu_max) if has_visc else 0.0
    visc_to_tau = 3.0 * dt / (rho0 * dx * dx)
    _module(d)["fs_couple"](*_grid(N), (
        T_c, R(Ts), R(1.0 / max(Tl - Ts, 1e-9)), R(mushy_C * dt),
        np.int32(has_visc), R(mu0), R(ea_r), R(mu_min), R(mu_max), R(visc_to_tau),
        R(tau_bounds[0]), R(tau_bounds[1]), damp, solid, tau_out, np.int64(N),
    ))
    return damp, solid.view(cp.bool_), (tau_out if has_visc else None)


def mix(mask, h, m_before, m_in, E_in, m_out, dtype):
    """Fused first-order carried scalar mix; returns (h_new, residual_float)."""
    import cupy as cp
    d = np.dtype(dtype)
    h_c = cp.ascontiguousarray(h, dtype=d)
    h_out = cp.empty_like(h_c)
    res = cp.zeros(1, dtype=cp.float64)
    N = int(h_c.size)
    _module(d)["fs_mix"](*_grid(N), (
        cp.ascontiguousarray(mask, dtype=cp.uint8), h_c,
        cp.ascontiguousarray(m_before, dtype=d), cp.ascontiguousarray(m_in, dtype=d),
        cp.ascontiguousarray(E_in, dtype=d), cp.ascontiguousarray(m_out, dtype=d),
        h_out, res, np.int64(N),
    ))
    return h_out, float(res.get()[0])


def mix2(mask, h, m_before, m_in, E_in, m_out, E_out, lo, hi, dtype):
    """Fused second-order bounded carried scalar mix; returns (h_new, residual_float)."""
    import cupy as cp
    d = np.dtype(dtype)
    h_c = cp.ascontiguousarray(h, dtype=d)
    h_out = cp.empty_like(h_c)
    res = cp.zeros(1, dtype=cp.float64)
    N = int(h_c.size)
    _module(d)["fs_mix2"](*_grid(N), (
        cp.ascontiguousarray(mask, dtype=cp.uint8), h_c,
        cp.ascontiguousarray(m_before, dtype=d), cp.ascontiguousarray(m_in, dtype=d),
        cp.ascontiguousarray(E_in, dtype=d), cp.ascontiguousarray(m_out, dtype=d),
        cp.ascontiguousarray(E_out, dtype=d), cp.ascontiguousarray(lo, dtype=d),
        cp.ascontiguousarray(hi, dtype=d), h_out, res, np.int64(N),
    ))
    return h_out, float(res.get()[0])


_EVAP_CACHE = {}
_DEPTH_CACHE = {}


def _evap_params_gpu(ev):
    """Extract and cache GPU parameter arrays for Evaporation or AlloyEvaporation; returns None if unsupported."""
    import cupy as cp
    if ev is None:
        z = cp.empty(1, dtype=cp.float64)
        return (z, z, z, z, z, 0)
    key = id(ev)
    if key in _EVAP_CACHE and _EVAP_CACHE[key][0] is ev:
        return _EVAP_CACHE[key][1]
    R_GAS = 8.314462618
    from .meltpool import AlloyEvaporation, Evaporation
    if isinstance(ev, Evaporation):
        pref = np.array([ev.p0], dtype=np.float64)
        B = np.array([ev.L_v * ev.M / R_GAS], dtype=np.float64)
        invTb = np.array([1.0 / (ev.T_boil + 273.15)], dtype=np.float64)
        mfac = np.array([(1.0 - ev.beta_r) * np.sqrt(ev.M / (2.0 * np.pi * R_GAS))], dtype=np.float64)
        Lv = np.array([ev.L_v], dtype=np.float64)
    elif isinstance(ev, AlloyEvaporation) and len(ev.components) > 0:
        pref = np.array([c.x * c.gamma * ev.p0 for c in ev.components], dtype=np.float64)
        B = np.array([c.H_vap / R_GAS for c in ev.components], dtype=np.float64)
        invTb = np.array([1.0 / (c.T_boil + 273.15) for c in ev.components], dtype=np.float64)
        mfac = np.array([(1.0 - ev.beta_r) * np.sqrt(c.M / (2.0 * np.pi * R_GAS)) for c in ev.components], dtype=np.float64)
        Lv = np.array([c.H_vap / c.M for c in ev.components], dtype=np.float64)
    else:
        return None
    tup = (cp.asarray(pref), cp.asarray(B), cp.asarray(invTb), cp.asarray(mfac), cp.asarray(Lv), int(len(pref)))
    _EVAP_CACHE[key] = (ev, tup)
    return tup


def _depth_params_gpu(depths):
    import cupy as cp
    key = tuple(float(d) for d in depths)
    if key not in _DEPTH_CACHE:
        Lw = []
        for i, di in enumerate(key):
            L = 1.0
            for j, dj in enumerate(key):
                if j != i:
                    L *= dj / (dj - di)
            Lw.append(L)
        _DEPTH_CACHE[key] = (cp.asarray(key, dtype=cp.float64), cp.asarray(Lw, dtype=cp.float64), len(key))
    return _DEPTH_CACHE[key]


def surface_terms(md, n_arr):
    """Fused GPU surface physics for FreeSurfaceMeltPool._surface_terms.
    Returns None if the model uses a custom Python dsigma_dT or evaporation class (caller falls back),
    otherwise updates md.lbm.{force, gas_pressure, sigma_field, mass}, md.{evap_mass_lost,
    evap_energy_lost, recoil_clipped} and returns ``loss`` (or None)."""
    import cupy as cp
    if hasattr(md.dsigma_dT, "dsigma_dT"):
        return False
    evp = _evap_params_gpu(md.evaporation)
    if evp is None:
        return False
    d = np.dtype(md.dtype)
    sh = md.shape
    N = int(np.prod(sh))
    ev_pref, ev_B, ev_invTb, ev_mfac, ev_Lv, n_sp = evp
    extrap_T = (md.surface_T == "extrapolated")
    depths_d, Lw_d, n_depths = _depth_params_gpu(md.surface_T_depths)
    dsigma = float(md.dsigma_dT)
    has_marangoni = (dsigma != 0.0)
    has_buoy = (md.thermal_expansion != 0.0 and any(g != 0.0 for g in md.lbm.g))
    has_F = has_marangoni or has_buoy
    has_loss = (md.emissivity > 0.0 or n_sp > 0)
    use_sigT = bool(md.sigma_T and md.lbm.sigma != 0.0)
    has_recoil = (n_sp > 0 and md.recoil_factor > 0.0)
    has_bub = md._bubble_dp is not None
    has_gp = has_recoil or has_bub
    has_jet = md._jet_p is not None and has_recoil
    evap_ml = bool(md.evap_mass_loss and n_sp > 0)
    cap = float(md.recoil_cap) if md.recoil_cap else 1e30

    loss_out = cp.empty(sh, dtype=d) if has_loss else cp.empty(1, dtype=d)
    F_out = cp.empty((3,) + sh, dtype=d) if has_F else cp.empty(1, dtype=d)
    gp_out = cp.empty(sh, dtype=d) if has_gp else cp.empty(1, dtype=d)
    sig_out = cp.empty(sh, dtype=d) if use_sigT else cp.empty(1, dtype=d)
    mass_out = cp.empty(sh, dtype=d) if evap_ml else cp.empty(1, dtype=d)
    jet_arr = cp.ascontiguousarray(md._jet_p, dtype=d) if has_jet else cp.empty(1, dtype=d)
    bub_arr = cp.ascontiguousarray(md._bubble_dp, dtype=d) if has_bub else cp.empty(1, dtype=d)
    evap_stats = cp.zeros(2, dtype=cp.float64)
    clipped_cnt = cp.zeros(1, dtype=cp.uint64)

    has_sol = (getattr(md, "solute", None) is not None and getattr(md, "solute_index", -1) >= 0 and n_sp > 0)
    sol_arr = cp.ascontiguousarray(md.solute, dtype=d) if has_sol else cp.empty(1, dtype=d)
    sol_idx = int(md.solute_index) if has_sol else -1
    sol_x0 = float(md.solute_x0) if has_sol else 0.0

    _module(d)["fs_surface_terms"](*_grid(N), (
        cp.ascontiguousarray(md.lbm.flag, dtype=cp.int8),
        cp.ascontiguousarray(md.lbm.mass, dtype=d),
        cp.ascontiguousarray(md.lbm.rho, dtype=d),
        cp.ascontiguousarray(md.T, dtype=d),
        cp.ascontiguousarray(md.H, dtype=d),
        cp.ascontiguousarray(n_arr, dtype=d),
        jet_arr, bub_arr,
        ev_pref, ev_B, ev_invTb, ev_mfac, ev_Lv, np.int32(n_sp),
        depths_d, Lw_d, np.int32(n_depths),
        np.int32(extrap_T), np.float64(1500.0),
        np.float64(md.dx), np.float64(md.dt), np.float64(md.rho0), np.float64(md.Ts), np.float64(md.H_ref),
        np.float64(md.emissivity), np.float64(md.T_amb), np.float64(dsigma), np.int32(has_marangoni),
        np.float64(md.thermal_expansion), np.float64(md.buoyancy_T_ref),
        np.float64(md.lbm.g[0]), np.float64(md.lbm.g[1]), np.float64(md.lbm.g[2]),
        np.int32(has_buoy), np.int32(use_sigT), np.float64(md.lbm.sigma), np.float64(md.sigma),
        np.float64(md.sigma_T_ref), np.float64(md.sigma_min), np.int32(evap_ml),
        np.float64(md.recoil_factor), np.float64(cap),
        np.int32(has_jet), np.int32(has_bub), np.int32(has_loss), np.int32(has_F), np.int32(has_gp),
        loss_out, F_out, gp_out, sig_out, mass_out,
        evap_stats, clipped_cnt,
        sol_arr, np.int32(sol_idx), np.float64(sol_x0),
        np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2]),
    ))
    md.lbm.sigma_field = sig_out if use_sigT else None
    if has_F:
        md.lbm.force = F_out
    if evap_ml:
        md.lbm.mass = mass_out
        es = evap_stats.get()
        md.evap_mass_lost += float(es[0])
        md.evap_energy_lost += float(es[1]) * md.dx ** 3
    if has_recoil:
        md.recoil_clipped = max(md.recoil_clipped, int(clipped_cnt.get()[0]))
    if has_gp:
        md.lbm.gas_pressure = gp_out
    return (True, loss_out if has_loss else None)


def solute_step(md, n_arr):
    """Fused GPU volatile-element compositional depletion step (advection + liquid diffusion +
    selective Hertz-Knudsen-Langmuir evaporation sink)."""
    import cupy as cp
    evp = _evap_params_gpu(md.evaporation)
    if evp is None:
        return False
    ev_pref, ev_B, ev_invTb, ev_mfac, _ev_Lv, n_sp = evp
    d = np.dtype(md.dtype)
    sh = md.shape
    N = int(np.prod(sh))
    x_out = cp.empty(sh, dtype=d)
    sol_lost = cp.zeros(1, dtype=cp.float64)
    _module(d)["fs_solute_step"](*_grid(N), (
        cp.ascontiguousarray(md.lbm.flag, dtype=cp.int8),
        cp.ascontiguousarray(md.lbm.mass, dtype=d),
        cp.ascontiguousarray(md.T, dtype=d),
        cp.ascontiguousarray(md.lbm.u, dtype=d),
        cp.ascontiguousarray(n_arr, dtype=d),
        cp.ascontiguousarray(md.solute, dtype=d),
        ev_pref, ev_B, ev_invTb, ev_mfac,
        np.int32(n_sp), np.int32(md.solute_index), np.float64(md.solute_x0),
        np.float64(md._M_bar_over_M_vol), np.float64(md.D_solute), np.float64(md.Ts),
        np.float64(md.dx), np.float64(md.dt), np.float64(md.rho0), np.float64(md.eps_min),
        x_out, sol_lost,
        np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2]),
    ))
    md.solute = x_out
    md.solute_lost += float(sol_lost.get()[0])
    return True


def distribute_cuda(lbm, excess, src_mask, recv_mask):
    """Fused GPU mass (and carried enthalpy) redistribution replacing FreeSurfaceLBM._distribute."""
    import cupy as cp
    d = np.dtype(lbm.dtype)
    K = _module(d)
    sh = lbm.shape
    N = int(np.prod(sh))
    dims = (np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2]))
    g = _grid(N)
    has_h = lbm.h is not None
    h_in = cp.ascontiguousarray(lbm.h, dtype=d) if has_h else cp.empty(1, dtype=d)
    src_u8 = cp.ascontiguousarray(src_mask, dtype=cp.uint8)
    recv_u8 = cp.ascontiguousarray(recv_mask, dtype=cp.uint8)
    share = cp.empty(sh, dtype=d)
    orphans = cp.zeros(2, dtype=cp.float64)
    K["fs_dist_share"](*g, (cp.ascontiguousarray(excess, dtype=d), src_u8, recv_u8, h_in,
                            np.int32(has_h), share, orphans) + dims)
    h_out = cp.empty(sh, dtype=d) if has_h else cp.empty(1, dtype=d)
    h_res = cp.zeros(1, dtype=cp.float64)
    mass_io = cp.ascontiguousarray(lbm.mass, dtype=d)
    K["fs_dist_apply"](*g, (share, recv_u8, h_in, np.int32(has_h), mass_io, h_out, h_res) + dims)
    lbm.mass = mass_io
    if has_h:
        lbm.h = h_out
        lbm.h_residual += float(h_res.get()[0])
    orph = orphans.get()
    if orph[0] != 0.0:
        orphan = float(orph[0])
        n_itf = int(cp.sum(recv_mask))
        if n_itf:
            if has_h:
                applied = float(cp.sum(cp.where(recv_mask, lbm.h, 0.0))) * orphan / n_itf
                lbm.h_residual += float(orph[1]) - applied
            lbm.mass = lbm.mass + cp.where(recv_mask, orphan / n_itf, 0.0)
        else:
            lbm.lost_mass += orphan


def close_layer_cuda(lbm):
    """Fused GPU interface closing replacing FreeSurfaceLBM._close_layer."""
    import cupy as cp
    d = np.dtype(lbm.dtype)
    R = d.type
    K = _module(d)
    sh = lbm.shape
    N = int(np.prod(sh))
    dims = (np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2]))
    g = _grid(N)
    lonely = cp.empty(sh, dtype=cp.uint8)
    liq_gas = cp.empty(sh, dtype=cp.uint8)
    no_gas = cp.empty(sh, dtype=cp.uint8)
    counts = cp.zeros(3, dtype=cp.uint32)
    K["fs_close_scan"](*g, (cp.ascontiguousarray(lbm.flag, dtype=cp.int8),
                            cp.ascontiguousarray(lbm.mass, dtype=d), R(lbm.min_fragment),
                            lonely, liq_gas, no_gas, counts) + dims)
    c_h = counts.get()
    n_lon, n_lg, n_ng = int(c_h[0]), int(c_h[1]), int(c_h[2])
    if n_lon == 0 and n_lg == 0 and n_ng == 0:
        return
    if n_lon > 0:
        lon_b = lonely.view(cp.bool_)
        excess = lbm.mass.copy()
        lbm.flag = cp.where(lon_b, np.int8(0), lbm.flag).astype(cp.int8)
        lbm.mass = cp.where(lon_b, R(0.0), lbm.mass)
        lbm.fragments_removed += n_lon
        distribute_cuda(lbm, excess, lon_b, lbm.flag == 1)
        # rescan liq_gas and no_gas after lonely removal
        counts.fill(0)
        K["fs_close_scan"](*g, (cp.ascontiguousarray(lbm.flag, dtype=cp.int8),
                                cp.ascontiguousarray(lbm.mass, dtype=d), R(0.0),
                                lonely, liq_gas, no_gas, counts) + dims)
        c_h = counts.get()
        n_lg, n_ng = int(c_h[1]), int(c_h[2])
    if n_lg > 0:
        lbm.flag = cp.where(liq_gas.view(cp.bool_), np.int8(1), lbm.flag).astype(cp.int8)
    if n_ng > 0:
        ng_b = no_gas.view(cp.bool_)
        excess = lbm.mass - lbm.rho
        lbm.flag = cp.where(ng_b, np.int8(2), lbm.flag).astype(cp.int8)
        lbm.mass = cp.where(ng_b, lbm.rho, lbm.mass)
        distribute_cuda(lbm, excess, ng_b, lbm.flag == 1)


def convert_cuda(lbm):
    """Fused GPU interface conversion replacing FreeSurfaceLBM._convert."""
    import cupy as cp
    d = np.dtype(lbm.dtype)
    R = d.type
    K = _module(d)
    sh = lbm.shape
    N = int(np.prod(sh))
    dims = (np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2]))
    g = _grid(N)
    fill_m = cp.empty(sh, dtype=cp.uint8)
    empty_m = cp.empty(sh, dtype=cp.uint8)
    ex_fill = cp.empty(sh, dtype=d)
    ex_empty = cp.empty(sh, dtype=d)
    counts = cp.zeros(2, dtype=cp.uint32)
    K["fs_convert_scan"](*g, (cp.ascontiguousarray(lbm.flag, dtype=cp.int8),
                              cp.ascontiguousarray(lbm.mass, dtype=d),
                              cp.ascontiguousarray(lbm.rho, dtype=d),
                              R(lbm.off), fill_m, empty_m, ex_fill, ex_empty, counts, np.int64(N)))
    c_h = counts.get()
    n_fill, n_empty = int(c_h[0]), int(c_h[1])
    if n_fill == 0 and n_empty == 0:
        close_layer_cuda(lbm)
        return
    has_h = lbm.h is not None
    flag_out = cp.empty(sh, dtype=cp.int8)
    rho_out = lbm.rho.copy()
    u_out = lbm.u.copy()
    mass_io = lbm.mass.copy()
    h_in = cp.ascontiguousarray(lbm.h, dtype=d) if has_h else cp.empty(1, dtype=d)
    h_out = cp.empty(sh, dtype=d) if has_h else cp.empty(1, dtype=d)
    f_io = cp.ascontiguousarray(lbm.f, dtype=d)
    K["fs_init_new_itf"](*g, (cp.ascontiguousarray(lbm.flag, dtype=cp.int8),
                              fill_m, empty_m,
                              cp.ascontiguousarray(lbm.rho, dtype=d),
                              cp.ascontiguousarray(lbm.u, dtype=d),
                              h_in, np.int32(has_h), np.int32(bool(lbm.shifted)),
                              flag_out, rho_out, u_out, mass_io, h_out, f_io) + dims)
    lbm.flag, lbm.rho, lbm.u, lbm.mass, lbm.f = flag_out, rho_out, u_out, mass_io, f_io
    if has_h:
        lbm.h = h_out
    itf_now = lbm.flag == 1
    if n_fill > 0:
        distribute_cuda(lbm, ex_fill, fill_m.view(cp.bool_), itf_now)
    if n_empty > 0:
        distribute_cuda(lbm, ex_empty, empty_m.view(cp.bool_), itf_now)
    close_layer_cuda(lbm)


def record_solidification_cuda(flag, T_now, T_prev, m_prev, Tl, t_prev_sol, dt_sol, h_mm,
                               n_melt, t_melt, t_sol, cr, G_arr, gdir, dtype):
    """Fused zero-sync GPU solidification G-R recorder."""
    import cupy as cp
    d = np.dtype(dtype)
    sh = T_now.shape
    N = int(np.prod(sh))
    _module(d)["fs_record_solidification"](*_grid(N), (
        cp.ascontiguousarray(flag, dtype=cp.int8),
        cp.ascontiguousarray(T_now, dtype=d),
        T_prev, m_prev,
        np.float64(Tl), np.float64(t_prev_sol), np.float64(dt_sol), np.float64(h_mm),
        n_melt, t_melt, t_sol, cr, G_arr, gdir,
        np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2]),
    ))


def nb_max_i64(lab, flag, dtype=np.float64):
    """18-neighbour max of int64 ``lab`` on interface cells (1 kernel vs 18 rolls)."""
    import cupy as cp
    lab_c = cp.ascontiguousarray(lab, dtype=cp.int64)
    flag_c = cp.ascontiguousarray(flag, dtype=cp.int8)
    sh = lab_c.shape
    out = cp.empty(sh, dtype=cp.int64)
    _module(dtype)["fs_nb_max_i64"](*_grid(lab_c.size), (lab_c, flag_c, out, np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2])))
    return out


def nb_bubble_dp(dp_gas, flag, dtype):
    """18-neighbour signed max-abs bubble pressure on interface cells (1 kernel vs 54 ops)."""
    import cupy as cp
    d = np.dtype(dtype)
    dp_c = cp.ascontiguousarray(dp_gas, dtype=d)
    flag_c = cp.ascontiguousarray(flag, dtype=cp.int8)
    sh = dp_c.shape
    out = cp.empty(sh, dtype=d)
    _module(d)["fs_nb_bubble_dp"](*_grid(dp_c.size), (dp_c, flag_c, out, np.int32(sh[0]), np.int32(sh[1]), np.int32(sh[2])))
    return out

