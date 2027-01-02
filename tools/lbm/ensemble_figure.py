"""Figure of the float32 / float64 ensemble check and the active-window speed
(docs/img/keyhole_ensemble.png).

    python tools/lbm/ensemble_figure.py [--out docs/img/keyhole_ensemble.png]

(a) keyhole depth around the abrupt turn-off for the six T3 runs, (b) the end crater of each run,
(c) the track-end sections of the shallowest and the deepest crater, (d) the time per step of
M200 in float32 without and with the window.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "zenodo"))
from stored import stored  # noqa: E402
RUNS = os.path.join(HERE, "keyhole_runs")
BLUE, ORANGE = "#257de0", "#f47230"            # categorical slots 1 and 2 (float64, float32)
INK, INK2, GRID = "#191919", "#666666", "#e4e3df"


def series(path):
    d = json.load(open(path))
    L = d["log"]
    t = np.array([r["t"] for r in L]) * 1e6
    on = np.array([r["laser_on"] for r in L])
    dep = np.array([r["depth"] if r.get("depth") is not None else np.nan for r in L]) * 1e6
    t_off = t[np.argmax(~on)]
    return d, t - t_off, dep


def main(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    files = sorted(p for p in glob.glob(os.path.join(RUNS, "T3_dx3.33um*.json")) if "ramp" not in p)
    runs = []
    for p in files:
        d, t, dep = series(p)
        name = os.path.basename(p)[:-5]
        f32 = name.endswith("_f32")
        runs.append(dict(path=p, name=name, f32=f32, t=t, dep=dep, crater=dep[-1], d=d,
                         seed=name.split("_p")[1].split("_")[0] if "_p" in name else "1"))
    fig = plt.figure(figsize=(12, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.6, 0.8, 1.0], height_ratios=[1.0, 0.82])

    # (a) depth around the turn-off
    ax = fig.add_subplot(gs[0, :2])
    for r in runs:
        m = (r["t"] >= -60) & (r["t"] <= 200)
        ax.plot(r["t"][m], r["dep"][m], color=ORANGE if r["f32"] else BLUE, lw=1.4 if r["f32"] else 1.6,
                ls="-" if not r["f32"] else (0, (4, 1.5)), alpha=0.95)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axvspan(0, 30, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.text(15, 22, "all six agree\nto 10 µm", ha="center", va="top", fontsize=8, color=INK2)
    ax.text(125, 22, "then they part: the crater is decided\nin the last tens of µs before the melt freezes",
            ha="center", va="top", fontsize=8, color=INK2)
    ax.text(-58, 6, "laser on", fontsize=8, color=INK2, va="top")
    ax.text(32, 6, "laser off", fontsize=8, color=INK2, va="top")
    ax.set_xlim(-60, 200)
    ax.set_ylim(0, 160)
    ax.invert_yaxis()
    ax.set_xlabel("time from the turn-off [µs]")
    ax.set_ylabel("keyhole depth [µm]")
    ax.set_title("(a) T3, abrupt turn-off: keyhole depth in 6 runs (3 float64, 3 float32, perturbed by 1e-6)",
                 loc="left", fontsize=9, color=INK)
    ax.grid(True, color=GRID, lw=0.6)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=BLUE, lw=1.6), Line2D([], [], color=ORANGE, lw=1.4, ls=(0, (4, 1.5)))],
              ["float64", "float32"], frameon=False, loc="lower right", fontsize=8)

    # (b) craters
    ax = fig.add_subplot(gs[0, 2])
    c64 = [r["crater"] for r in runs if not r["f32"]]
    c32 = [r["crater"] for r in runs if r["f32"]]
    ax.axhspan(min(c64), max(c64), color=BLUE, alpha=0.10, lw=0)
    ax.text(1.5, min(c64) - 1.5, "float64 range", ha="center", va="bottom", fontsize=8, color=INK2)
    for x, cs, col, lab in ((0.7, c64, BLUE, "float64"), (2.3, c32, ORANGE, "float32")):
        ax.scatter(np.full(len(cs), x), cs, s=60, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        shown = []
        for v in sorted(cs):
            if shown and abs(v - shown[-1][0]) < 2.0:          # two runs at nearly the same depth
                shown[-1][1] += 1
            else:
                shown.append([v, 1])
        for v, n in shown:
            ax.text(x + 0.18, v, f"{v:.0f}" + (f" (x{n})" if n > 1 else ""), va="center", fontsize=8, color=INK)
        ax.text(x, 50, lab, ha="center", va="top", fontsize=8.5, color=INK)
    allc = c64 + c32
    ax.text(1.5, 97, f"mean {np.mean(allc):.0f} µm, std {np.std(allc):.0f} µm", ha="center", fontsize=8,
            color=INK2)
    ax.set_xlim(0, 3)
    ax.set_xticks([])
    ax.set_ylim(48, 100)
    ax.invert_yaxis()
    ax.set_ylabel("end crater [µm]")
    ax.set_title("(b) end crater of each run", loc="left", fontsize=9, color=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.6)

    # (c) the shallowest and deepest crater: track-end centreline sections
    shallow = min(runs, key=lambda r: r["crater"])
    deep = max(runs, key=lambda r: r["crater"])
    sub = gs[1, :2].subgridspec(1, 2)
    for k, (r, title) in enumerate(((shallow, "shallowest"), (deep, "deepest"))):
        ax = fig.add_subplot(sub[0, k])
        s = np.load(stored(r["path"].replace(".json", "_sections.npz")))
        fill = s["fill"][-1].astype(float)
        d = r["d"]
        dx = d["dx"] * 1e6
        nx, nz = fill.shape
        x = (np.arange(nx) + 0.5) * dx
        z = (np.arange(nz) + 0.5) * dx - d["z_surface"] * 1e6
        x_off = d["log"][-1].get("x_last") or d["log"][-1].get("x_l")
        xc = x_off * 1e6 if x_off else x.mean()
        sel_x = (x > xc - 170) & (x < xc + 80)
        sel_z = (z > -130) & (z < 30)
        ax.imshow(fill[np.ix_(sel_x, sel_z)].T, origin="lower", cmap="Greys", vmin=-0.15, vmax=1.6,
                  extent=[x[sel_x][0] - xc, x[sel_x][-1] - xc, z[sel_z][0], z[sel_z][-1]], aspect="equal")
        ax.contour(x[sel_x] - xc, z[sel_z], fill[np.ix_(sel_x, sel_z)].T, [0.5],
                   colors=ORANGE if r["f32"] else BLUE, linewidths=1.6)
        ax.axhline(0, color=INK2, lw=0.6, ls=":")
        prec = "float32" if r["f32"] else "float64"
        ax.set_title(f"(c) {title} crater: {r['crater']:.0f} µm ({prec}, seed {r['seed']})", loc="left",
                     fontsize=9, color=INK)
        ax.set_xlabel("x from where the laser stopped [µm]")
        if k == 0:
            ax.set_ylabel("z [µm] (0: plate surface)")

    # (d) speed
    ax = fig.add_subplot(gs[1, 2])
    prof = {}
    for key, f in (("whole domain", "M200_turn_dx3.33um_f32_profile.json"),
                   ("with --window", "M200_turn_dx3.33um_f32_window_profile.json")):
        p = json.load(open(os.path.join(RUNS, f)))
        ms = p["ms_per_step"]
        flow = sum(v for k, v in ms.items() if k.startswith(("lattice", "surface", "solid", "flow")))
        rest = p["total_ms"] - flow
        prof[key] = (flow, rest, p["total_ms"], p["mlups"])
    names = list(prof)
    y = np.arange(len(names))[::-1]
    flow = np.array([prof[n][0] for n in names])
    rest = np.array([prof[n][1] for n in names])
    ax.barh(y, flow, color="#3c6fb4", height=0.5, label="flow (scales with the box)")
    ax.barh(y, rest, left=flow + 0.8, color="#b9b8b4", height=0.5, label="heat, rays, bubbles, rest")
    for yi, n in zip(y, names):
        ax.text(prof[n][2] + 3, yi, f"{prof[n][2]:.0f} ms  ({prof[n][3]:.0f} MLUPS)", va="center", fontsize=8,
                color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 200)
    ax.set_axisbelow(True)
    ax.set_xlabel("time per step [ms]")
    ax.set_title("(d) M200, float32, L4: first 300 steps", loc="left", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[a.index("--out") + 1] if "--out" in a else os.path.join(HERE, "..", "..", "docs", "img",
                                                                    "keyhole_ensemble.png"))
