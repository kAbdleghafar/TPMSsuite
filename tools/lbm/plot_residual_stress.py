"""Generate a pure-white 4-panel quantitative residual stress figure for the 5 um as-built Gyroid."""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "zenodo"))
from stored import stored  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.data, "gyroid_rs_summary.json")) as fh:
        meta = json.load(fh)
    rs = np.load(stored(os.path.join(args.data, "gyroid_residual_stress.npz")))
    summ = meta["residual_stress"]

    solid = rs["solid_mask"].astype(bool)
    pores = rs["pore_mask"].astype(bool)
    vm = rs["sigma_vm"].astype(np.float64)
    sxx = rs["sigma_xx"].astype(np.float64)
    szz = rs["sigma_zz"].astype(np.float64)
    disp_um = rs["disp_mag_um"].astype(np.float64)
    h_mm = float(rs["h_fem_mm"])
    nx, ny, nz = solid.shape

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#1a1a1a",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "font.size": 10,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Stress distribution histograms
    ax = axes[0, 0]
    valid = np.isfinite(vm)
    vm_v = vm[valid]
    sxx_v = sxx[valid]
    szz_v = szz[valid]
    bins_vm = np.linspace(0, 1050, 70)
    bins_s = np.linspace(-600, 600, 70)
    ax.hist(vm_v, bins=bins_vm, density=True, alpha=0.65, color="#c0392b", label=f"von Mises (med={summ['fz_median_vm_MPa']:.0f} MPa)")
    ax.hist(sxx_v, bins=bins_s, density=True, alpha=0.45, color="#2980b9", label=f"$\\sigma_{{xx}}$ (tensile={summ['tensile_frac_sxx']*100:.0f}%)")
    ax.hist(szz_v, bins=bins_s, density=True, alpha=0.40, color="#27ae60", label=f"$\\sigma_{{zz}}$ (tensile={summ['tensile_frac_szz']*100:.0f}%)")
    ax.axvline(950.0, color="#111111", ls="--", lw=1.2, label="Yield $\\sigma_{y0}$ = 950 MPa")
    ax.axvline(0.0, color="#666666", ls=":", lw=1.0)
    ax.set_xlim(-550, 1050)
    ax.set_xlabel("As-Built Residual Stress (MPa)")
    ax.set_ylabel("Probability Density")
    ax.set_title("(a) Residual Stress Distributions (As-Built, Baseplate-Clamped)", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    # Panel B: Through-height residual stress profile (z = 0 to 2.0 mm)
    ax = axes[0, 1]
    z_mm = (np.arange(nz) + 0.5) * h_mm
    vm_mean_z = np.full(nz, np.nan)
    vm_p95_z = np.full(nz, np.nan)
    sxx_mean_z = np.full(nz, np.nan)
    szz_mean_z = np.full(nz, np.nan)
    for k in range(nz):
        m = np.isfinite(vm[:, :, k])
        if m.any():
            vm_mean_z[k] = vm[:, :, k][m].mean()
            vm_p95_z[k] = np.percentile(vm[:, :, k][m], 95)
            sxx_mean_z[k] = sxx[:, :, k][m].mean()
            szz_mean_z[k] = szz[:, :, k][m].mean()
    ax.plot(z_mm, vm_p95_z, color="#8e1b1b", lw=2.0, label="95th-pct $\\sigma_{\\mathrm{vM}}$")
    ax.plot(z_mm, vm_mean_z, color="#e74c3c", lw=2.0, label="Mean $\\sigma_{\\mathrm{vM}}$")
    ax.plot(z_mm, sxx_mean_z, color="#2980b9", lw=1.8, label="Mean $\\sigma_{xx}$ (in-plane)")
    ax.plot(z_mm, szz_mean_z, color="#27ae60", lw=1.8, ls="--", label="Mean $\\sigma_{zz}$ (build dir.)")
    ax.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ax.set_xlabel("Build Height $z$ (mm)  [Baseplate Clamped at $z = 0$]")
    ax.set_ylabel("Residual Stress (MPa)")
    ax.set_title("(b) Residual Stress Profile Through Build Height", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    # Panel C: Near-baseplate XY cross-section (z = 0.15 mm) of sigma_xx
    ax = axes[1, 0]
    kz = max(1, min(nz - 1, int(round(0.15 / h_mm))))
    ext_xy = [0.0, nx * h_mm, 0.0, ny * h_mm]
    sl_xx = np.ma.masked_invalid(sxx[:, :, kz].T)
    cmap_div = plt.cm.RdBu_r.copy()
    cmap_div.set_bad("white")
    im_c = ax.imshow(sl_xx, origin="lower", extent=ext_xy, cmap=cmap_div, vmin=-450, vmax=450)
    # Overlay pores in black if any on slice
    py, px = np.where(pores[:, :, kz].T)
    if len(px) > 0:
        ax.scatter((px + 0.5) * h_mm, (py + 0.5) * h_mm, s=6, c="black", marker="s", label="LOF pores")
    cb_c = fig.colorbar(im_c, ax=ax, fraction=0.046, pad=0.04)
    cb_c.set_label("$\\sigma_{xx}$ (MPa)")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
    ax.set_title(f"(c) Near-Baseplate XY Slice ($z = {z_mm[kz]:.2f}$ mm): $\\sigma_{{xx}}$ Tensile/Comp.", fontweight="bold")

    # Panel D: Vertical XZ cross-section (y = 1.0 mm) of von Mises stress
    ax = axes[1, 1]
    jy = ny // 2
    ext_xz = [0.0, nx * h_mm, 0.0, nz * h_mm]
    sl_vm = np.ma.masked_invalid(vm[:, jy, :].T)
    cmap_vm = plt.cm.plasma.copy()
    cmap_vm.set_bad("white")
    im_d = ax.imshow(sl_vm, origin="lower", extent=ext_xz, cmap=cmap_vm, vmin=0, vmax=950)
    cb_d = fig.colorbar(im_d, ax=ax, fraction=0.046, pad=0.04)
    cb_d.set_label("$\\sigma_{\\mathrm{vM}}$ (MPa)")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("Build Height $z$ (mm)")
    ax.set_title(f"(d) Vertical XZ Slice ($y = {(jy+0.5)*h_mm:.2f}$ mm): $\\sigma_{{\\mathrm{{vM}}}}$ & Clamping Zone", fontweight="bold")

    g = meta["geometry"]
    fig.suptitle(
        f"5 µm LPBF Ti-6Al-4V Gyroid 2×2×2 — As-Built J2 Residual Stress Analysis\n"
        f"Print dx = {g['dx_um']:.0f} µm (40 layers) | h_FEM = {summ['h_um']:.0f} µm ({summ['n_elements']:,} hex8) | "
        f"Max vM = {summ['max_vm_MPa']:.0f} MPa | P95 = {summ['p95_vm_MPa']:.0f} MPa | "
        f"Max Distortion = {summ['max_disp_um']:.1f} µm",
        fontsize=12, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = os.path.join(args.out, "gyroid_5um_rs_analysis.png")
    fig.savefig(out_png, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved 4-panel residual stress plot: {out_png}", flush=True)


if __name__ == "__main__":
    main()
