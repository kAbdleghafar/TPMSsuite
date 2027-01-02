"""Figures 1-7 of the TPMSsuite v1.1 paper, drawn to the IMMI (Springer) artwork rules.

Rules applied: no titles inside the figures (captions carry them); widths 84 mm (one column)
or 174 mm (two columns); Arial/Helvetica, with Liberation Sans (metric-compatible) as the
fallback, 6.5-8 pt; panel labels a, b, c in bold lower case; every series told apart by
marker or line style as well as by color; no transparency (EPS). Each figure is written as
vector PDF and EPS and as a 600 dpi LZW TIFF to docs/img/immi/.

Everything is read from the result files of the validated runs; nothing is recomputed except
the closed-form keyhole law and the porosity criteria evaluated on the stored melt pools. The output
snapshots (Figs. 2b, 3d, 4d and 6b) are fields stored by immi_snapshots.py, which re-checks each one
against the validated result; Fig. 5c reads the flow-solver sections of tracks T2 and T6.
Run from anywhere:  python benchmarks/literature/immi_figures.py [1 2 3 4 5 6 7]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.append(os.path.join(ROOT, "tools", "zenodo"))
from stored import stored  # noqa: E402
os.chdir(ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(ROOT, "docs", "img", "immi")
RES = os.path.join(HERE, "results")
SNAP = os.path.join(RES, "immi_snapshots")              # output snapshots, written by immi_snapshots.py
MM = 1 / 25.4
ONE, TWO = 84 * MM, 174 * MM
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e3e3e3", "#ececec"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # first three categorical slots (all-pairs safe)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "lines.linewidth": 1.0, "legend.frameon": False, "legend.handlelength": 1.6,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "mathtext.cal": "Liberation Sans", "mathtext.sf": "Liberation Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "axes.spines.top": False, "axes.spines.right": False,
})


def style(ax, grid=True):
    if grid:
        ax.grid(True, color=GRID, lw=0.4)
        ax.set_axisbelow(True)


def label(ax, s, x=-0.16, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def pct(x):
    """Signed percentage with a true minus sign and no '-0'."""
    x = round(float(x))
    return f"{x:+d}%".replace("-", "\u2212") if x else "0%"


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, name)
    fig.savefig(base + ".pdf", metadata={"CreationDate": None})          # no date stamp: reruns give identical files
    fig.savefig(base + ".eps", metadata={"CreationDate": None})
    import io

    from PIL import Image

    buf = io.BytesIO()                       # TIFF without an alpha channel: RGB on white, LZW, 600 dpi
    fig.savefig(buf, format="png", dpi=600, facecolor="white")
    Image.open(buf).convert("RGB").save(base + ".tif", compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    w, h = fig.get_size_inches() / MM
    print(f"wrote {os.path.relpath(base, ROOT)}.pdf/.eps/.tif ({w:.0f} x {h:.0f} mm)")


# --------------------------------------------------------------------------- Fig. 1
STAGES = (
    ("1  Geometry", "Implicit TPMS fields: gyroid, Schwarz P, diamond, I-WP, Neovius, FKS",
     "Sheet or network, density-calibrated and graded; signed-distance Booleans", "plain"),
    ("2  Meshing and export", "Voxel hex8 mesher on CPU or GPU; marching cubes to Gmsh, TetGen, fTetWild",
     "Abaqus and CalculiX decks for cross-checks; ParaView files for every stage", "plain"),
    ("3  Mechanics and heat", "Matrix-free FE with multigrid; elasticity, J2 plasticity, homogenization, heat",
     "Validated: cell stiffness (4.1), thermo-mechanical build of the AM-Bench bridge (4.2)", "valid"),
    ("4  Laser process", "Scan paths, melt pool, keyhole and porosity maps, free-surface melt flow",
     "Validated: melt-pool size (4.3), keyhole depth (4.4), porosity regimes (4.5), keyhole flow (4.6)", "valid"),
    ("5  Microstructure", "Phase field of cells and segregation; 3-D grain cellular automaton",
     "Shipped with v1.1, not claimed as validated (Sect. 5)", "dash"),
)


def fig1():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    W, H = 174.0, 104.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    x0, bw, bh, gap, top = 12.0, 150.0, 15.0, 4.5, H - 3.0
    fill = "#e4effc"                                   # BLUE mixed with white, opaque (EPS has no alpha)
    ys = [top - bh - i * (bh + gap) for i in range(len(STAGES))]
    for (name, l1, l2, kind), y in zip(STAGES, ys):
        valid = kind == "valid"
        ax.add_patch(FancyBboxPatch((x0, y), bw, bh, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc=fill if valid else "white", ec=BLUE if valid else INK,
                                    lw=1.4 if valid else 0.7, ls="--" if kind == "dash" else "-"))
        tx = x0 + 3.5
        ax.text(tx, y + bh - 4.0, name, fontsize=8, fontweight="bold", va="center")
        ax.text(tx, y + bh - 8.6, l1, fontsize=7, va="center", color=MUTED if kind == "dash" else INK)
        ax.text(tx, y + bh - 12.4, l2, fontsize=7, va="center", color=MUTED if kind == "dash" else INK)
    for y_hi, y_lo in zip(ys[:-1], ys[1:]):
        ax.add_patch(FancyArrowPatch((x0 + bw / 2, y_hi), (x0 + bw / 2, y_lo + bh), arrowstyle="-|>",
                                     mutation_scale=7, lw=0.7, color=INK, shrinkA=0, shrinkB=0))
    ky = ys[-1] - 6.0
    ax.add_patch(FancyBboxPatch((x0, ky - 1.6), 6.0, 3.2, boxstyle="round,pad=0,rounding_size=0.6", fc=fill,
                                ec=BLUE, lw=1.2))
    ax.text(x0 + 8.0, ky, "stage with calculations validated in v1.1", fontsize=7, va="center")
    kx = x0 + 70.0
    ax.add_patch(FancyBboxPatch((kx, ky - 1.6), 6.0, 3.2, boxstyle="round,pad=0,rounding_size=0.6", fc="white",
                                ec=INK, lw=0.7, ls="--"))
    ax.text(kx + 8.0, ky, "shipped, not claimed", fontsize=7, va="center")
    save(fig, "Fig1")


def crop(img, pad=8):
    """Trim the white margin of a rendered RGB image."""
    m = (img[..., :3] < 0.98).any(axis=2)
    r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return img[max(r[0] - pad, 0):r[-1] + pad, max(c[0] - pad, 0):c[-1] + pad]


def snapshot(name):
    """A stored output snapshot (immi_snapshots.py) or its rendered image."""
    path = os.path.join(SNAP, name)
    if not os.path.exists(path):
        sys.exit(f"{os.path.relpath(path, ROOT)} is missing: run python benchmarks/literature/immi_snapshots.py")
    return plt.imread(path) if name.endswith(".png") else np.load(path)


def cbar(fig, rect, mappable, text, **kw):
    cb = fig.colorbar(mappable, cax=fig.add_axes(rect), **kw)
    cb.set_label(text, fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.5)
    return cb


# --------------------------------------------------------------------------- Fig. 2
def stiffness_rows():
    """(group, case label, TPMSsuite, published) for the validated stiffness cases."""
    import ahmed_barsoum_2022 as AB
    import van_viet_elrich_2025 as VV
    from common import richardson

    rows = []
    vv = json.load(open(os.path.join(RES, "van_viet_elrich_2025.json")))
    for name, pub in VV.PUBLISHED.items():
        vals = [vv[f"{name}|{n}"] for n in VV.RES]
        h = [VV.L / n for n in VV.RES][::-1]
        f = [v["E_y"] for v in vals][::-1]
        rr = richardson(h, f)
        best = rr["f_ext"] if rr["monotone"] else f[0]
        g = name.replace("cranial ", "cranial, ").replace("femur ", "femur, ").replace(" gt=2", "")
        rows.append(("Graded gyroid [11]", g.replace("g0=", "$G_0$ = ").replace("gc=", "$G_c$ = "), best, pub))
    store = json.load(open(os.path.join(RES, "ahmed_barsoum_2022_periodic.json")))
    topos, rhos = ("P-S", "IWP-S", "IWP-L"), (0.10, 0.20, 0.30)
    summ = AB.summarize(store, "periodic", topos, rhos)
    names = {"P-S": "P sheet", "IWP-S": "I-WP sheet", "IWP-L": "I-WP strut"}
    for topo in topos:
        lit = AB.REF["table3_gibson_ashby_E_over_E0"][topo]["literature"]
        for rho in rhos:
            r = summ[(topo, rho)]
            best = r["rich"]["f_ext"] if r["rich"]["monotone"] else r["fine"]
            rows.append((names[topo] + " [12]", f"ρ* = {rho:.1f}", best, lit[0] * rho ** lit[1]))
    return rows


def fig2():
    import immi_snapshots as SN
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    rows = stiffness_rows()
    groups = list(dict.fromkeys(r[0] for r in rows))
    mk = dict(zip(groups, ("o", "s", "^", "D")))
    col = dict(zip(groups, (BLUE, ORANGE, AQUA, INK)))
    fig = plt.figure(figsize=(TWO, 84 * MM))
    # a: differences from the published moduli
    ax = fig.add_axes([0.145, 0.12, 0.40, 0.80])
    y, heads, yy = [], [], 0.0
    for g in groups:                      # a header line above each group
        heads.append((g, yy))
        yy -= 1.0
        for r in rows:
            if r[0] == g:
                y.append(yy)
                yy -= 1.0
        yy -= 0.4
    ax.axvspan(-10, 10, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    for x in (-10, 10):
        ax.axvline(x, color=MUTED, lw=0.6, ls="--", zorder=1)
    for yi, (g, lab, ours, pub) in zip(y, rows):
        d = 100 * (ours / pub - 1)
        ax.plot([0, d], [yi, yi], color=col[g], lw=0.8, zorder=2)
        ax.plot(d, yi, marker=mk[g], ms=4.5, color=col[g], mec="white", mew=0.5, ls="none", zorder=3)
    for g, yh in heads:
        ax.text(-16.5, yh, g, fontsize=7, fontweight="bold", va="center", ha="right", clip_on=False)
        ax.plot(-15.2, yh, marker=mk[g], ms=4, color=col[g], mec="white", mew=0.4, ls="none", clip_on=False)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rows], fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-16, 16)
    ax.set_ylim(min(y) - 0.7, 0.6)
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax.set_xticklabels(["−15", "−10", "−5", "0", "+5", "+10", "+15"])
    ax.set_xlabel("difference from published modulus [%]")
    ax.grid(True, axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    label(ax, "a", x=-0.34, y=1.02)
    # b: stress in the P sheet cell at rho* = 0.2 (the largest difference in a)
    d = snapshot("cell.npz")
    ax = fig.add_axes([0.64, 0.06, 0.28, 0.88])
    ax.imshow(crop(snapshot("cell.png")), interpolation="lanczos")
    ax.set_axis_off()
    label(ax, "b", x=-0.16, y=0.97)
    ax.annotate("", xy=(-0.1, 0.72), xytext=(-0.1, 0.52), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=6))
    ax.text(-0.1, 0.49, "macro\nstrain\nalong z", transform=ax.transAxes, fontsize=6.5, va="top", ha="center")
    ax.text(0.5, -0.03, f"P sheet [12], ρ* = 0.2 (voxel fraction {float(d['vf']):.3f}),\n"
                        f"periodic unit cell, {int(d['n'])} voxels per side, IN718",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.5)
    cbar(fig, [0.935, 0.2, 0.013, 0.62], ScalarMappable(Normalize(*SN.CELL_CLIM), "viridis"),
         "von Mises stress / mean axial stress")
    save(fig, "Fig2")
    return rows


# --------------------------------------------------------------------------- Fig. 3
def fig3():
    import nist_ambench2018 as AB

    tm = os.path.join(RES, "ambench2018", "tm")
    runs = {t: json.load(open(os.path.join(tm, f"analysis_{t}.json"))) for t in ("base", "flow_e8", "flow_baseline")}
    fig = plt.figure(figsize=(TWO, 120 * MM))
    gs = fig.add_gridspec(1, 3, left=0.065, right=0.985, top=0.965, bottom=0.585, wspace=0.42)
    axs = [fig.add_subplot(gs[0, k]) for k in range(3)]
    # (a) ridge deflections
    ax = axs[0]
    ridges = np.arange(1, 12)
    for t, c, ls, mk, lab in (("base", BLUE, "-", "o", "build hardening (no calibration)"),
                              ("flow_e8", ORANGE, "--", "s", "hardening of a later build"),
                              ("flow_baseline", AQUA, ":", "^", "generic DED hardening")):
        ax.plot(ridges, runs[t]["deflection"], color=c, ls=ls, marker=mk, ms=3, mec="white", mew=0.4, label=lab)
    ax.plot([1], [AB.DEFLECTION_RIDGE1], marker="*", ms=8, color=INK, ls="none", label="measured, ridge 1")
    ax.set_xlabel("ridge number")
    ax.set_ylabel("ridge deflection after leg cut [mm]")
    ax.set_xticks([1, 3, 5, 7, 9, 11])
    ax.set_xlim(0.5, 11.5)
    ax.set_ylim(-0.05, 1.5)
    ax.legend(loc="upper right", fontsize=6)
    style(ax)
    label(ax, "a", x=-0.25)
    # (b) contour sigma_xx, averaged over the section thickness, through plate and part
    ax = axs[1]
    pr, pl = runs["base"]["profile"], runs["base"]["contour_plate_points"]
    z = np.r_[pl["z"], pr["z"]]
    meas = np.r_[pl["measured"], pr["measured"]].astype(float)
    pred = np.r_[pl["predicted"], pr["predicted"]].astype(float)
    edges = np.arange(-13.0, 12.51, 0.5)
    zc, mb, pb = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (z >= a) & (z < b)
        if s.sum() < 3:
            continue
        zc.append(0.5 * (a + b))
        mb.append(np.nanmean(meas[s]))
        pb.append(np.nanmean(pred[s]))
    ax.axhspan(-13.0, 0.0, color=BAND, lw=0, zorder=0)
    ax.text(0.97, 0.04, "build plate", transform=ax.transAxes, ha="right", fontsize=6.5, color=MUTED)
    ax.axhline(5.0, color=MUTED, lw=0.5, ls=":")
    ax.text(590, 5.25, "body", ha="right", va="bottom", fontsize=6, color=MUTED)
    ax.text(590, 4.75, "legs", ha="right", va="top", fontsize=6, color=MUTED)
    ax.axvline(0, color=MUTED, lw=0.5)
    ax.plot(mb, zc, color=INK, marker="o", ms=2.5, lw=0.9, label="measured")
    ax.plot(pb, zc, color=BLUE, ls="--", marker="s", ms=2.5, mec="white", mew=0.3, lw=0.9, label="predicted")
    ax.set_ylim(-13, 12.5)
    ax.set_xlabel("σxx at x = 31 mm, mean over thickness [MPa]")
    ax.set_ylabel("height above plate top, z [mm]")
    ax.set_xlim(-320, 620)
    ax.legend(loc="upper left", fontsize=6)
    style(ax)
    label(ax, "b", x=-0.25)
    st_part, st_plate = runs["base"]["contour_sxx"], runs["base"]["contour_sxx_plate"]
    ax.text(0.97, 0.15, f"all points: r = {st_part['r']:.2f} part,\n{st_plate['r']:.2f} plate",
            transform=ax.transAxes, ha="right", fontsize=6, color=MUTED)
    # (c) synchrotron eps_zz parity
    ax = axs[2]
    x = runs["base"]["xray_points"]
    m = np.array(x["ezz_meas"], float) * 1e6
    p = np.array(x["ezz_pred"], float) * 1e6
    ok = np.isfinite(m) & np.isfinite(p)
    lo = min(m[ok].min(), p[ok].min())
    hi = max(m[ok].max(), p[ok].max())
    lim = (1000 * np.floor(lo / 1000 - 0.2), 1000 * np.ceil(hi / 1000 + 0.2))
    ax.plot(lim, lim, color=MUTED, lw=0.6)
    ax.plot(m[ok], p[ok], ls="none", marker="o", ms=1.2, mew=0, color=BLUE, rasterized=True)
    st = runs["base"]["xray_ezz"]
    ax.text(0.04, 0.96, f"{st['n']} points\nr = {st['r']:.2f}\nRMSE {1e6 * st['rmse']:.0f} µε\n"
            f"bias {1e6 * st['bias']:+.0f} µε".replace("-", "\u2212"), transform=ax.transAxes, va="top", fontsize=6.5)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("measured εzz (synchrotron) [µε]")
    ax.set_ylabel("predicted εzz [µε]")
    style(ax)
    label(ax, "c", x=-0.3)
    # (d) as-built sigma_xx of the same run, on NIST's part geometry and the top of the plate strip
    import immi_snapshots as SN
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    ax = fig.add_axes([0.03, 0.0, 0.86, 0.47])
    ax.imshow(crop(snapshot("bridge.png")), interpolation="lanczos")
    ax.set_axis_off()
    label(ax, "d", x=0.0, y=0.9)
    ax.text(0.47, 0.86, f"contour cut, x = {SN.CONTOUR_X:.0f} mm", transform=ax.transAxes, fontsize=6.5, ha="right")
    cbar(fig, [0.905, 0.1, 0.012, 0.3], ScalarMappable(Normalize(*SN.BRIDGE_CLIM), "RdBu_r"), "as-built σxx [MPa]",
         extend="both")
    save(fig, "Fig3")


# --------------------------------------------------------------------------- Fig. 4
def fig4():
    import importlib

    store = json.load(open(os.path.join(RES, "ambench2018_tracks.json")))
    T = importlib.import_module("nist_ambench2018_tracks")
    cal = store["calibration"]
    fig = plt.figure(figsize=(TWO, 92 * MM))
    gs = fig.add_gridspec(1, 3, left=0.065, right=0.985, top=0.965, bottom=0.44, wspace=0.38)
    gb = fig.add_gridspec(1, 3, left=0.065, right=0.90, top=0.27, bottom=0.07, wspace=0.18)
    cases = list(T.CASES)
    axs = [fig.add_subplot(gs[0, k]) for k in range(3)]
    out = {}
    for ax, q, lab, lim, tag in zip(axs, ("width", "depth", "length"),
                                    ("melt-pool width [µm]", "melt-pool depth [µm]", "melt-pool length [µm]"),
                                    ((0, 175), (0, 50), (0, 450)), "abc"):
        for i, c in enumerate(cases):
            meas, sd = T.CASES[c][q]
            r = store[T.key_of(c, cal["A"], cal["f_z"], cal["h"], cal.get("delta", 0.0))]
            pred = r[q]
            out[(c, q)] = (meas, pred)
            ax.errorbar(i - 0.12, meas, yerr=sd, fmt="o", ms=4, color=INK, mfc="white", mew=0.8, elinewidth=0.7,
                        capsize=1.8, label="measured ± SD" if i == 0 else None)
            calib = c == "B" and q in ("width", "depth")
            ax.plot(i + 0.12, pred, marker="D" if calib else "s", ms=4, color=ORANGE if calib else BLUE, ls="none",
                    mec="white", mew=0.4,
                    label=("predicted" if i == 0 else None) if not calib else "fitted (case B, calibration)")
            ax.text(i + 0.24, pred, "fit" if calib else pct(100 * (pred / meas - 1)), fontsize=6, va="center",
                    color=MUTED)
        ax.set_xticks(range(len(cases)))
        ax.set_xticklabels(cases)
        ax.set_xlabel("case")
        ax.set_xlim(-0.5, len(cases) - 0.3)
        ax.set_ylim(*lim)
        ax.set_ylabel(lab)
        style(ax)
        label(ax, tag, x=-0.24)
    h, lb = [], []
    for ax in axs:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lb:
                h.append(hh)
                lb.append(ll)
    axs[2].legend(h, lb, loc="lower right", fontsize=6)
    # d: peak temperature in the cross-section of each case (the model is symmetric in y: mirrored)
    tr = snapshot("tracks.npz")
    y, z = tr["y"] * 1e3, tr["z"] * 1e3
    Y = np.r_[-y[::-1], y]
    sz = z > -75
    for k, c in enumerate(cases):
        ax = fig.add_subplot(gb[0, k])
        Tp = tr[c + "_T"]
        F = np.r_[Tp[::-1], Tp][:, sz]
        im = ax.pcolormesh(Y, z[sz], F.T, cmap="inferno", vmin=25, vmax=2400, shading="gouraud", rasterized=True)
        ax.contour(Y, z[sz], F.T, levels=[float(tr["T_sol"])], colors=["#5ec8f2"], linewidths=0.9)
        mw, md = T.CASES[c]["width"][0], T.CASES[c]["depth"][0]
        ax.plot([-mw / 2, -mw / 2, mw / 2, mw / 2], [-2, 6, 6, -2], color=INK, lw=0.8, clip_on=False)
        ax.plot([0, 0], [0, -md], color="white", lw=0.8, ls=(0, (2, 1.5)))
        ax.plot([-6, 6], [-md, -md], color="white", lw=0.8)
        ax.set_xlim(-140, 140)
        ax.set_ylim(-70, 10)
        ax.set_aspect("equal")
        ax.set_xlabel("y [µm]")
        if k == 0:
            ax.set_ylabel("z [µm]")
            label(ax, "d", x=-0.2, y=1.1)
        ax.text(-136, -66, f"case {c}: {T.CASES[c]['P']:.0f} W, {T.CASES[c]['v'] / 1000:.1f} m/s", color="white",
                fontsize=6.5)
    cax = ax.inset_axes([1.04, 0.0, 0.03, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("peak temperature [°C]", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.5)
    save(fig, "Fig4")
    return out


# --------------------------------------------------------------------------- Fig. 5
TL_TI64_C = 1933.0 - 273.15               # liquidus of the measured Ti-6Al-4V properties used by the runs


def keyhole_panel(ax, case, xlim, zlim):
    """Centre plane of a validated X-ray track (Sect. 4.6 settings) at its median keyhole depth over the last
    quarter of the laser-on time: solid, liquid (above the liquidus) and gas, with the measured depth."""
    from matplotlib.colors import ListedColormap

    base = os.path.join(KR, f"{case}_dx2.5um_sTx_vapAlloy_measured_kn0.5_f32")
    run = json.load(open(base + ".json"))
    sec = np.load(stored(base + "_sections.npz"))
    dx, zs = run["dx"], run["z_surface"]
    log = {round(r["t"] * 1e6): r for r in run["log"]}
    on = [r["t"] for r in run["log"] if r.get("laser_on")]
    t0 = on[0] + 0.75 * (on[-1] - on[0])
    cand = [(i, ti, log[round(ti * 1e6)]["depth"]) for i, ti in enumerate(sec["t"])
            if t0 < ti < on[-1] and round(ti * 1e6) in log]
    i, ti, dep = sorted(cand, key=lambda c: c[2])[len(cand) // 2]
    nx, nz = sec["fill"].shape[1:]
    X = ((np.arange(nx) + 0.5) * dx - log[round(ti * 1e6)]["x_l"]) * 1e6
    Z = ((np.arange(nz) + 0.5) * dx - zs) * 1e6
    sx, sz = (X > xlim[0] - 5) & (X < xlim[1] + 5), (Z > zlim[0] - 5) & (Z < zlim[1] + 5)
    f = sec["fill"][i].astype(np.float32)[np.ix_(sx, sz)]
    Tt = sec["T"][i].astype(np.float32)[np.ix_(sx, sz)]
    ph = np.where(f < 0.5, np.nan, np.where(Tt >= TL_TI64_C, 1.0, 0.0))
    cm = ListedColormap(["#c9ced6", ORANGE])
    cm.set_bad("white")
    ax.pcolormesh(X[sx], Z[sz], np.ma.masked_invalid(ph).T, cmap=cm, vmin=-0.5, vmax=1.5, shading="nearest",
                  rasterized=True)
    md = run["measured_depth"] * 1e6
    ax.axhline(0, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    ax.plot(xlim, [-md, -md], color=INK, lw=1.0, ls="--")
    ax.text(xlim[1] - 8, -md - 8, f"measured (X-ray) {md:.0f} µm", fontsize=6.5, va="top", ha="right",
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
    ax.text(xlim[0] + 8, zlim[1] - 6, f"{case}: {run['P']:.0f} W, {run['v']:.1f} m/s, t = {ti * 1e3:.2f} ms\n"
            f"simulated {dep * 1e6:.0f} µm ({pct(100 * (dep * 1e6 / md - 1))})", fontsize=6.5, va="top",
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
    ax.annotate("", xy=(0, 2), xytext=(0, 40), annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=6))
    ax.set_xlim(*xlim)
    ax.set_ylim(*zlim)
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.set_xlabel("x relative to the beam axis [µm]")
    ax.set_ylabel("z [µm]")
    return dict(case=case, t_ms=ti * 1e3, depth_um=dep * 1e6, measured_um=md)


def fig5():
    from matplotlib.patches import Patch
    from tpmsfem.process import defects as DF

    s = json.load(open(os.path.join(RES, "keyhole_maps.json")))["validation"]
    rows = s["rows"]
    mats = (("Ti-6Al-4V", BLUE, "o"), ("Al6061", ORANGE, "s"), ("SS316", AQUA, "^"))
    fig = plt.figure(figsize=(TWO, 142 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.82], left=0.07, right=0.985, top=0.96, bottom=0.115,
                          hspace=0.32, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    ke = np.linspace(0, 42, 200)
    ax.plot(ke, DF.keyhole_aspect_ratio(ke), color=INK, lw=1.0, label="e/r₀ = 0.4 (Ke − 1.4)")
    for m, c, mk in mats:
        sel = [r for r in rows if r["material"] == m]
        ax.plot([r["Ke_pub"] for r in sel], [r["aspect"] for r in sel], ls="none", marker=mk, ms=3.2, color=c,
                mec="white", mew=0.35, label=f"{m} ({len(sel)} tracks)")
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 14)
    ax.set_xlabel("keyhole number Ke")
    ax.set_ylabel("normalized keyhole depth e/r₀")
    ax.legend(loc="upper left")
    style(ax)
    label(ax, "a", x=-0.12)
    ax = fig.add_subplot(gs[0, 1])
    lim = 560
    ax.fill_between([0, lim], [0, 0.8 * lim], [0, 1.2 * lim], color=BAND, lw=0, label="±20%")
    ax.plot([0, lim], [0, lim], color=MUTED, lw=0.6)
    for m, c, mk in mats:
        sel = [r for r in rows if r["material"] == m]
        meas = np.array([r["e_um"] for r in sel])
        pred = np.array([r["r0_um"] for r in sel]) * DF.keyhole_aspect_ratio(np.array([r["Ke_pred"] for r in sel]))
        mm = s["materials"][m]["predictive"]
        ax.plot(meas, pred, ls="none", marker=mk, ms=3.2, color=c, mec="white", mew=0.35,
                label=f"{m}: RMSE {mm['rmse_um']:.0f} µm, bias {round(mm['bias_um']) or 0:+d} µm".replace("-", "−")
                .replace("Ti−6Al−4V", "Ti-6Al-4V"))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("measured keyhole depth (X-ray) [µm]")
    ax.set_ylabel("predicted keyhole depth [µm]")
    ax.legend(loc="upper left")
    style(ax)
    label(ax, "b", x=-0.2)
    # c: the shallowest and the deepest X-ray track in the free-surface flow solver (Sect. 4.6)
    out = []
    for k, (case, zlo) in enumerate((("T2", -240), ("T6", -410))):
        ax = fig.add_subplot(gs[1, k])
        out.append(keyhole_panel(ax, case, (-480, 110), (zlo, 60)))
        if k == 0:
            label(ax, "c", x=-0.12, y=1.02)
    fig.legend(handles=[Patch(fc="#c9ced6", label="solid metal"), Patch(fc=ORANGE, label="liquid (above the liquidus)"),
                        Patch(fc="white", ec=MUTED, lw=0.4, label="vapour and gas")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6.5, handlelength=1.2)
    save(fig, "Fig5")
    return out


# --------------------------------------------------------------------------- Fig. 6
def fig6():
    import porosity_maps as M

    L = M.LOCATELLI
    m = M.maps("IN625", 30, L["layer"], L["hatch"])
    P = np.array(M.POWERS, float)
    v = np.array(M.SPEEDS, float) / 1000.0
    V, PP = np.meshgrid(v, P)
    fig = plt.figure(figsize=(TWO, 86 * MM))
    ax = fig.add_axes([0.075, 0.27, 0.36, 0.71])
    im = ax.pcolormesh(v, P, np.clip(m["por"], 0, None), cmap="Blues", vmin=0, vmax=15, shading="gouraud",
                       rasterized=True)
    c1 = ax.contour(V, PP, m["crit"], [1.0], colors=[INK], linewidths=1.2)
    ax.clabel(c1, fmt={1.0: "fusion limit"}, fontsize=6)
    ck = ax.contour(V, PP, m["Ke"], [6.0, 16.0, 30.0], colors=[ORANGE], linewidths=[0.8, 1.3, 0.8],
                    linestyles=["--", "-", ":"])
    ax.clabel(ck, fmt={6.0: "Ke 6", 16.0: "Ke 16", 30.0: "Ke 30"}, fontsize=6)
    for pts, mk, col, lab in ((L["lof"], "v", INK, "lack of fusion"), (L["keyhole"], "s", ORANGE, "keyhole pores"),
                              (L["dense"], "o", AQUA, "dense (≈99.9 %)")):
        ax.plot([q[1] / 1000 for q in pts], [q[0] for q in pts], ls="none", marker=mk, ms=4.5, color=col, mec="white",
                mew=0.6, label=lab)
    import immi_snapshots as SN

    names = ("lack of fusion", "dense", "keyhole regime")
    for n, (Pp, vv) in enumerate(SN.PORE_POINTS, 1):
        ax.annotate(str(n), (vv / 1000, Pp), xytext=(5, 5), textcoords="offset points", fontsize=6.5,
                    fontweight="bold", bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec=INK, lw=0.5))
    ax.set_xlim(0.33, 2.57)
    ax.set_ylim(92, 308)
    ax.set_xlabel("scan speed [m/s]")
    ax.set_ylabel("laser power [W]")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.2, -0.17), ncol=3, fontsize=6, title="reported by Locatelli et al. [23]",
              title_fontsize=6, alignment="left", columnspacing=0.8, handletextpad=0.2)
    cbar(fig, [0.445, 0.27, 0.012, 0.71], im, "predicted lack-of-fusion porosity [%]")
    label(ax, "a", x=-0.2, y=0.985)
    # b: simulated cross-sections at points 1-3, with the neighbouring tracks the porosity estimate assumes
    pz = snapshot("pores.npz")
    y, z = pz["y"] * 1e3, pz["z"] * 1e3                  # plate top at z = 0, powder layer above it
    Y = np.r_[-y[::-1], y]
    hatch, layer = float(pz["hatch"]) * 1e3, float(pz["layer"]) * 1e3
    th = np.linspace(0, np.pi, 80)
    for k, (Pp, vv) in enumerate(SN.PORE_POINTS):
        tag = f"P{Pp:.0f}_v{vv:.0f}"
        ax = fig.add_axes([0.585, 0.70 - k * 0.295, 0.30, 0.25])
        Tp = pz[tag + "_T"]
        F = np.r_[Tp[::-1], Tp]
        im2 = ax.pcolormesh(Y, z, F.T, cmap="inferno", vmin=80, vmax=2400, shading="gouraud", rasterized=True)
        ax.contour(Y, z, F.T, levels=[float(pz["T_sol"])], colors=["#5ec8f2"], linewidths=0.9)
        W, Dp = pz[tag + "_wd"] * 1e3
        D = Dp + layer                                   # depth from the powder top
        for j in (-2, -1, 1, 2):                         # the neighbouring tracks, one hatch apart
            ax.plot(j * hatch + 0.5 * W * np.cos(th), layer - D * np.sin(th), color="white", lw=0.6, ls=(0, (2, 1.5)))
        ax.axhline(0, color="white", lw=0.4, ls=(0, (3, 2)))
        ax.text(-118, -70, f"{k + 1}  {Pp:.0f} W, {vv / 1000:.1f} m/s: {names[k]}", color="white", fontsize=6.5)
        ax.set_xlim(-120, 120)
        ax.set_ylim(-78, layer)
        ax.set_aspect("equal")
        ax.set_ylabel("z [µm]", fontsize=7)
        ax.tick_params(labelsize=6.5)
        if k < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("y [µm]")
        if k == 0:
            label(ax, "b", x=-0.24, y=1.0)
    cbar(fig, [0.905, 0.115, 0.012, 0.83], im2, "peak temperature [°C]")
    save(fig, "Fig6")


# --------------------------------------------------------------------------- Fig. 7
KR = os.path.join(ROOT, "tools", "lbm", "keyhole_runs")
NSPOT = os.path.join(KR, "NSPOT_dx2.5um_sTx_vapAlloy_measured_kn0.5_f32")
C10 = os.path.join(KR, "C10_dx2.5um_sTx_vapAlloy_measured_kn0.5_f32")


def fig7():
    """The two tests of Sect. 4.6 beyond the six X-ray tracks: NIST's stationary spot (a, b) and Cook and
    Ritchie's experiment 10 (c, d), from the stored runs."""
    sys.path.insert(0, os.path.join(ROOT, "tools", "lbm"))
    import fusion_zone_check as FZ
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap

    sp = json.load(open(NSPOT + ".json"))
    w = sp["measured_windows"]
    L = [r for r in sp["log"] if r.get("laser_on")]
    t = np.array([r["t"] for r in L]) * 1e3
    d = np.array([r["depth"] for r in L]) * 1e6
    a = np.array([r["ray_absorbed"] for r in L])

    fig = plt.figure(figsize=(TWO, 118 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], left=0.075, right=0.985, top=0.965, bottom=0.13,
                          hspace=0.42, wspace=0.40)

    def window(ax, lo, hi, m, sd, txt=None):
        ax.add_patch(plt.Rectangle((lo, m - sd), hi - lo, 2 * sd, fc=BAND, ec="none", zorder=1))
        ax.plot([lo, hi], [m, m], color=INK, lw=1.4, zorder=3, solid_capstyle="butt")
        if txt:
            ax.text(0.5 * (lo + hi), m + sd + 0.02 * ax.get_ylim()[1], txt, ha="center", va="bottom", fontsize=6.5,
                    zorder=4, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))

    # a: keyhole depth
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 230)
    ax.plot(t, d, color=BLUE, lw=0.5, zorder=2)
    for k in ("early", "late"):
        m = w[k]
        window(ax, m["t_ms"][0], m["t_ms"][1], m["depth_um"], m["sd"],
               f"{m['depth_um']:.0f} ± {m['sd']:.0f}")
    ax.axvline(w["keyhole_onset_ms"], color=INK, lw=0.6, ls="--", zorder=1)
    ax.text(w["keyhole_onset_ms"] + 0.02, 4, "measured\nonset", ha="left", va="bottom", fontsize=6.5, zorder=4,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("keyhole depth [µm]")
    style(ax)
    label(ax, "a", x=-0.13)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=0.8, label="simulated"),
                       Line2D([], [], color=INK, lw=1.4, label="measured (X-ray), mean ± SD")],
              loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=True, facecolor="white", edgecolor="none",
              framealpha=1.0)
    # b: absorbed fraction
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 1.0)
    ax.plot(t, a, color=BLUE, lw=0.5, zorder=2)
    fa = w["flat_absorptance"]
    window(ax, fa["t_ms"][0], fa["t_ms"][1], fa["eta"], fa["sd"], f"{fa['eta']:.2f} (A0)")
    lw_ = w["late"]
    window(ax, lw_["t_ms"][0], lw_["t_ms"][1], lw_["eta"], lw_["eta_sd"], f"{lw_['eta']:.2f} ± {lw_['eta_sd']:.2f}")
    ax.axvline(w["keyhole_onset_ms"], color=INK, lw=0.6, ls="--", zorder=1)
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("absorbed fraction of the beam")
    style(ax)
    label(ax, "b", x=-0.13)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=0.8, label="simulated (ray tracer)"),
                       Line2D([], [], color=INK, lw=1.4, label="measured (integrating sphere), mean ± SD")],
              loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)

    # c: C10 centre plane at the median keyhole depth of the second half of the track
    run = json.load(open(C10 + ".json"))
    sec = np.load(stored(C10 + "_sections.npz"))
    dx, zs = run["dx"], run["z_surface"]
    TL = run["T_liquidus_K"] - 273.15
    TH = run.get("T_haz_K", 1280.0) - 273.15
    log = {round(r["t"] * 1e6): r for r in run["log"]}
    cand = [(i, ti, log[round(ti * 1e6)]["depth"]) for i, ti in enumerate(sec["t"])
            if 1.7e-3 < ti < 3.0e-3 and round(ti * 1e6) in log]
    i, ti, dep = sorted(cand, key=lambda c: c[2])[len(cand) // 2]
    nx, nz = sec["fill"].shape[1:]
    X = ((np.arange(nx) + 0.5) * dx - log[round(ti * 1e6)]["x_l"]) * 1e6
    Z = ((np.arange(nz) + 0.5) * dx - zs) * 1e6
    sx, sz = (X > -330) & (X < 140), (Z > -250) & (Z < 40)
    f = sec["fill"][i].astype(np.float32)[np.ix_(sx, sz)]
    T = sec["T"][i].astype(np.float32)[np.ix_(sx, sz)]
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#e9edf1")
    ax = fig.add_subplot(gs[1, 0])
    im = ax.pcolormesh(X[sx], Z[sz], np.ma.masked_where(f < 0.5, T).T, cmap=cmap, vmin=25, vmax=3300,
                       shading="nearest", rasterized=True)
    ax.contour(X[sx], Z[sz], np.where(f >= 0.5, T, np.nan).T, levels=[TL], colors=["#5ec8f2"], linewidths=0.9)
    ax.axhline(0, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    ax.annotate("", xy=(0, 34), xytext=(0, 70), annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=6))
    ax.text(4, 62, "beam", fontsize=6.5, va="center", clip_on=False)
    ax.text(-322, -240, f"t = {ti * 1e3:.2f} ms, keyhole {dep * 1e6:.0f} µm deep", color="white", fontsize=6.5)
    ax.set_xlim(-330, 140)
    ax.set_ylim(-250, 40)
    ax.set_aspect("equal")
    ax.set_xlabel("x relative to the beam axis [µm]")
    ax.set_ylabel("z [µm]")
    label(ax, "c", x=-0.13)
    cax = ax.inset_axes([1.02, 0.0, 0.025, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("temperature [°C]", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.5)

    # d: C10 cross-section after the run, peak temperature
    fin = np.load(stored(C10 + "_final.npz"))
    fz = json.load(open(os.path.join(KR, "fusion_C10_kn0.5.json")))
    fill, _ = FZ.plate_metal(fin["fill"].astype(np.float32))
    Tp = fin["T_peak"].astype(np.float32)
    xm = 0.5 * sum(fz["window_x_um"]) * 1e-6
    ii = int(np.argmin(np.abs((np.arange(fill.shape[0]) + 0.5) * dx - xm)))
    Y = ((np.arange(fill.shape[1]) + 0.5) * dx - run["y"]) * 1e6
    F, T2 = fill[ii], Tp[ii]
    zone = np.full(F.shape, np.nan)
    zone[F >= 0.5] = 0
    zone[(F >= 0.5) & (T2 >= TH)] = 1
    zone[(F >= 0.5) & (T2 >= TL)] = 2
    zmap = ListedColormap(["#d6d8dc", "#f6dc9b", ORANGE])
    zmap.set_bad("white")
    sy, sz = (Y > -230) & (Y < 230), (Z > -250) & (Z < 40)
    ax = fig.add_subplot(gs[1, 1])
    ax.pcolormesh(Y[sy], Z[sz], np.ma.masked_invalid(zone[np.ix_(sy, sz)]).T, cmap=zmap, vmin=-0.5, vmax=2.5,
                  shading="nearest", rasterized=True)
    ax.axhline(0, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    j0 = int(np.argmin(np.abs(Y)))
    s_um = (FZ.column_surface(F[j0], dx)[0] - zs) * 1e6
    md, mw = fz["fusion_depth"]["measured_um"], fz["fusion_width"]["measured_um"]
    ax.plot([0, 0], [s_um, s_um - md], color=INK, lw=0.9)
    ax.plot([-7, 7], [s_um - md] * 2, color=INK, lw=0.9)
    ax.plot([-mw / 2, mw / 2], [s_um + 9] * 2, color=INK, lw=0.9)
    for e in (-mw / 2, mw / 2):
        ax.plot([e, e], [s_um + 5, s_um + 13], color=INK, lw=0.9)
    ax.text(0, s_um + 15, f"measured width {mw:.0f} µm", ha="center", va="bottom", fontsize=6.5)
    ax.text(10, s_um - md, f"measured depth {md:.0f} µm", va="center", fontsize=6.5,
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
    ax.set_xlim(-230, 230)
    ax.set_ylim(-250, 40)
    ax.set_aspect("equal")
    ax.set_xlabel("y [µm]")
    ax.set_ylabel("z [µm]")
    label(ax, "d", x=-0.13)
    ax.legend(handles=[Patch(fc=ORANGE, label=f"melted: {fz['fusion_depth']['mean_um']:.0f} µm deep, "
                                                f"{fz['fusion_width']['mean_um']:.0f} µm wide"),
                       Patch(fc="#f6dc9b", label="heat-affected (≥ 1280 K)"),
                       Patch(fc="#d6d8dc", label="unaffected")],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.5, handlelength=1.2,
              columnspacing=1.0)
    save(fig, "Fig7")


if __name__ == "__main__":
    want = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7"]
    for k in want:
        out = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7}[k]()
        if k == "2":
            for g, lab, ours, pub in out:
                print(f"  {lab:28s} {ours:9.4f} {pub:9.4f} {100 * (ours / pub - 1):+5.1f} %")
        if k == "4":
            for (c, q), (meas, pred) in out.items():
                print(f"  {c} {q:6s} {meas:7.1f} {pred:7.1f} {100 * (pred / meas - 1):+4.0f} %")
