"""Figures 1-6 of the TPMSsuite v1.0 paper, drawn to the IMMI (Springer) artwork rules.

Rules applied: no titles inside the figures (captions carry them); widths 84 mm (one column)
or 174 mm (two columns); Arial/Helvetica, with Liberation Sans (metric-compatible) as the
fallback, 6.5-8 pt; panel labels a, b, c in bold lower case; every series told apart by
marker or line style as well as by color; no transparency (EPS). Each figure is written as
vector PDF and EPS and as a 600 dpi LZW TIFF to docs/img/immi/.

Everything is read from the result files of the validated runs; nothing is recomputed except
the closed-form keyhole law and the porosity criteria evaluated on the stored melt pools.
Run from anywhere:  python benchmarks/literature/immi_figures.py [1 2 3 4 5 6]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(ROOT, "docs", "img", "immi")
RES = os.path.join(HERE, "results")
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
     "Validated: melt-pool size (4.3), keyhole depth (4.4), porosity regimes (4.5)", "valid"),
    ("5  Microstructure", "Phase field of cells and segregation; 3-D grain cellular automaton",
     "Shipped with v1.0, not claimed as validated (Sect. 5)", "dash"),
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
    ax.text(x0 + 8.0, ky, "stage with calculations validated in v1.0", fontsize=7, va="center")
    kx = x0 + 70.0
    ax.add_patch(FancyBboxPatch((kx, ky - 1.6), 6.0, 3.2, boxstyle="round,pad=0,rounding_size=0.6", fc="white",
                                ec=INK, lw=0.7, ls="--"))
    ax.text(kx + 8.0, ky, "shipped, not claimed", fontsize=7, va="center")
    save(fig, "Fig1")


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
    rows = stiffness_rows()
    groups = list(dict.fromkeys(r[0] for r in rows))
    mk = dict(zip(groups, ("o", "s", "^", "D")))
    col = dict(zip(groups, (BLUE, ORANGE, AQUA, INK)))
    fig, ax = plt.subplots(figsize=(ONE, 84 * MM))
    fig.subplots_adjust(left=0.28, right=0.96, top=0.99, bottom=0.12)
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
    ax.set_xticklabels(["\u221215", "\u221210", "\u22125", "0", "+5", "+10", "+15"])
    ax.set_xlabel("difference from published modulus [%]")
    ax.grid(True, axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    save(fig, "Fig2")
    return rows


# --------------------------------------------------------------------------- Fig. 3
def fig3():
    import nist_ambench2018 as AB

    tm = os.path.join(RES, "ambench2018", "tm")
    runs = {t: json.load(open(os.path.join(tm, f"analysis_{t}.json"))) for t in ("base", "flow_e8", "flow_baseline")}
    fig, axs = plt.subplots(1, 3, figsize=(TWO, 62 * MM))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.93, bottom=0.18, wspace=0.42)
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
    save(fig, "Fig3")


# --------------------------------------------------------------------------- Fig. 4
def fig4():
    import importlib

    store = json.load(open(os.path.join(RES, "ambench2018_tracks.json")))
    T = importlib.import_module("nist_ambench2018_tracks")
    cal = store["calibration"]
    fig, axs = plt.subplots(1, 3, figsize=(TWO, 55 * MM))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.93, bottom=0.17, wspace=0.38)
    cases = list(T.CASES)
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
    save(fig, "Fig4")
    return out


# --------------------------------------------------------------------------- Fig. 5
def fig5():
    from tpmsfem.process import defects as DF

    s = json.load(open(os.path.join(RES, "keyhole_maps.json")))["validation"]
    rows = s["rows"]
    mats = (("Ti-6Al-4V", BLUE, "o"), ("Al6061", ORANGE, "s"), ("SS316", AQUA, "^"))
    fig, axs = plt.subplots(1, 2, figsize=(TWO, 74 * MM))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.95, bottom=0.15, wspace=0.28)
    ax = axs[0]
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
    ax = axs[1]
    lim = 560
    ax.fill_between([0, lim], [0, 0.8 * lim], [0, 1.2 * lim], color=BAND, lw=0, label="±20%")
    ax.plot([0, lim], [0, lim], color=MUTED, lw=0.6)
    for m, c, mk in mats:
        sel = [r for r in rows if r["material"] == m]
        meas = np.array([r["e_um"] for r in sel])
        pred = np.array([r["r0_um"] for r in sel]) * DF.keyhole_aspect_ratio(np.array([r["Ke_pred"] for r in sel]))
        mm = s["materials"][m]["predictive"]
        ax.plot(meas, pred, ls="none", marker=mk, ms=3.2, color=c, mec="white", mew=0.35,
                label=f"{m}: RMSE {mm['rmse_um']:.0f} µm, bias {round(mm['bias_um']) or 0:+d} µm".replace("-", "\u2212")
                .replace("Ti\u22126Al\u22124V", "Ti-6Al-4V"))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("measured keyhole depth (X-ray) [µm]")
    ax.set_ylabel("predicted keyhole depth [µm]")
    ax.legend(loc="upper left")
    style(ax)
    label(ax, "b", x=-0.2)
    save(fig, "Fig5")


# --------------------------------------------------------------------------- Fig. 6
def fig6():
    import porosity_maps as M

    L = M.LOCATELLI
    m = M.maps("IN625", 30, L["layer"], L["hatch"])
    P = np.array(M.POWERS, float)
    v = np.array(M.SPEEDS, float) / 1000.0
    V, PP = np.meshgrid(v, P)
    fig, ax = plt.subplots(figsize=(ONE, 86 * MM))
    fig.subplots_adjust(left=0.15, right=0.8, top=0.98, bottom=0.27)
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
    ax.set_xlim(0.33, 2.57)
    ax.set_ylim(92, 308)
    ax.set_xlabel("scan speed [m/s]")
    ax.set_ylabel("laser power [W]")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.2, -0.17), ncol=3, fontsize=6, title="reported by Locatelli et al. [20]",
              title_fontsize=6, alignment="left", columnspacing=0.8, handletextpad=0.2)
    cax = fig.add_axes([0.83, 0.27, 0.03, 0.71])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("predicted lack-of-fusion porosity [%]", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.5)
    save(fig, "Fig6")


if __name__ == "__main__":
    want = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    for k in want:
        out = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6}[k]()
        if k == "2":
            for g, lab, ours, pub in out:
                print(f"  {lab:28s} {ours:9.4f} {pub:9.4f} {100 * (ours / pub - 1):+5.1f} %")
        if k == "4":
            for (c, q), (meas, pred) in out.items():
                print(f"  {c} {q:6s} {meas:7.1f} {pred:7.1f} {100 * (pred / meas - 1):+4.0f} %")
