"""First crack of sheet gyroids in compression: the tested Ti-6Al-4V lattice of Li et al. 2024, and our print.

    python benchmarks/literature/li_gyroid_fracture.py ref --cells 3 --h 0.16        # a block of their lattice
    python benchmarks/literature/li_gyroid_fracture.py design --h 0.04               # gyroid_v10: what was asked for (tools/zenodo/stored.py gets it)
    python benchmarks/literature/li_gyroid_fracture.py print --h 0.04                # gyroid_v10: what the printer model made
    python benchmarks/literature/li_gyroid_fracture.py --figure                      # picture of the stored runs

H. Li et al., Additive Manufacturing 86 (2024) 104192: 5 x 5 x 10 cells of 4 mm, 27 % dense, laser powder-bed fusion,
800 C for 40 min. Their hardening curve and fracture constants are used in every run; nothing is fitted here.
Runs are added to ``results/li_gyroid_fracture/runs.json``. CPU times: 5 to 50 min per run.
"""
import argparse
import json
import os
import sys

import numpy as np

from tpmsfem.fem.fracture import TI6AL4V_LI2024, BaoWierzbicki
from tpmsfem.process.thermomech import uniaxial_compression_test

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "zenodo"))
from stored import stored  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
RUNS = os.path.join(HERE, "results", "li_gyroid_fracture", "runs.json")

# Read by eye off the measured curve in Fig. 6 of the paper: shortening [mm] of the 40 mm high lattice, force [kN] on 20 x 20 mm.
# The first part is softer than the lattice is: it holds the give of the testing machine.
TEST_MM = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5]
TEST_KN = [0, 5.8, 16.4, 24.9, 31.7, 35.7, 38.7, 40.3, 41.5, 42.4, 42.9, 43.3, 43.5, 43.6, 42.7, 41.5, 39.0, 36.2, 33.3, 31.5,
           30.4, 30.0]


def reference_block(cells, h, cell=4.0, density=0.27):
    c = (np.arange(int(round(cells * cell / h))) + 0.5) * h * 2 * np.pi / cell
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    g = np.abs(np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X))
    return g < np.quantile(g, density)


def printed_part(which, h):
    z = np.load(stored(os.path.join(ROOT, "gyroid_v10", "gyroid_printed.npz")))
    m = z["solid_cad" if which == "design" else "solid_printed"]
    c = int(round(h / 0.01))                                  # saved in 10 um voxels
    n = m.shape[0] // c
    return m.reshape(n, c, n, c, n, c).mean(axis=(1, 3, 5)) >= 0.5


def run(a):
    solid = reference_block(a.cells, a.h) if a.part == "ref" else printed_part(a.part, a.h)
    law = BaoWierzbicki()
    if a.ductility != 1.0:
        law = BaoWierzbicki(*(a.ductility * b for b in (law.B1, law.B2, law.B3, law.B4, law.B5)))
    r = uniaxial_compression_test(solid, a.h, TI6AL4V_LI2024, strain_steps=np.arange(1, round(a.to / 0.0025) + 1) * 0.0025,
                                  tol=1e-4, solver="gmg", fracture=law, verbose=a.verbose)
    name = f"{a.part}{a.cells if a.part == 'ref' else ''}_h{a.h:g}" + (f"_ductility{a.ductility:g}" if a.ductility != 1 else "")
    runs = json.load(open(RUNS)) if os.path.exists(RUNS) else {}
    runs[name] = record(r.summary(), r.strains, r.stresses_MPa, r.cracked_share)
    os.makedirs(os.path.dirname(RUNS), exist_ok=True)
    with open(RUNS, "w") as f:
        json.dump(runs, f, indent=1)
    print(name, json.dumps({k: v for k, v in runs[name].items() if not isinstance(v, list)}, indent=1))


def record(summary, strain, stress, share):
    out = {k: (float(f"{v:.5g}") if isinstance(v, float) else v) for k, v in summary.items()}
    return dict(out, strain=np.round(strain, 4).tolist(), stress_MPa=np.round(stress, 2).tolist(),
                cracked_share_curve=np.round(share, 6).tolist())


def figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = json.load(open(RUNS))
    ink, soft, blue, orange, teal = "#191919", "#666666", "#257de0", "#d9622b", "#0f8f7a"
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.edgecolor": "#bbbbbb", "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": soft, "ytick.color": soft})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=170)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Shortening [%]")

    a.plot(100 * np.array(TEST_MM) / 40, 1000 * np.array(TEST_KN) / 400, color=ink, lw=2)
    r = runs["ref3_h0.16"]
    a.plot(100 * np.array(r["strain"]), r["stress_MPa"], color=teal, lw=2)
    e = 100 * r["first_crack_strain"]
    s = np.interp(e, 100 * np.array(r["strain"]), r["stress_MPa"])
    a.plot(e, s, "o", ms=9, color=teal, mec="white", mew=2)
    a.annotate(f"first crack in\nthe model: {e:.1f} %", (e, s), xytext=(e, s - 22), ha="center", color=ink,
               arrowprops=dict(arrowstyle="-", color=soft, lw=0.8))
    a.text(4.9, 112, "Test", ha="center", fontweight="bold")
    a.text(5.5, 86, "Model", ha="center", fontweight="bold")
    a.text(13.8, 66, "the test loses 31 %\nof its load", ha="right", va="top", color=soft)
    a.set(xlim=(0, 14), ylim=(0, 122), ylabel="Load per area [MPa]")
    a.set_title("Tested lattice: the model misses the load drop", loc="left", fontsize=11.5)

    for key, name, col, tx in (("print", "Print", orange, (9.6, 0.40)), ("design", "Design", blue, (10.85, 0.10))):
        for h, ls in (("0.04", "-"), ("0.05", (0, (4, 2)))):
            r = runs[f"{key}_h{h}"]
            b.plot(100 * np.array(r["strain"]), 100 * np.array(r["cracked_share_curve"]), color=col, lw=2, ls=ls)
        b.text(*tx, name, ha="right" if key == "print" else "left", fontweight="bold")
    b.axhline(0.05, color=soft, lw=0.8)
    b.text(0.1, 0.056, "0.05 % cracked", color=soft, va="bottom")
    b.plot([], [], color=soft, lw=2, label="40 µm voxels")
    b.plot([], [], color=soft, lw=2, ls=(0, (4, 2)), label="50 µm voxels")
    b.legend(frameon=False, loc="upper left", labelcolor=ink)
    b.set(xlim=(0, 12), ylim=(0, 0.64), ylabel="Cracked metal [% of volume]")
    b.set_title("Our gyroid: the print cracks before the design", loc="left", fontsize=11.5)
    fig.tight_layout(w_pad=3)
    fig.savefig(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", nargs="?", choices=("ref", "design", "print"))
    ap.add_argument("--cells", type=int, default=3)
    ap.add_argument("--h", type=float, default=0.16, help="voxel size [mm]")
    ap.add_argument("--to", type=float, default=0.12, help="last overall strain")
    ap.add_argument("--ductility", type=float, default=1.0, help="factor on the fracture strain")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()
    if args.part:
        run(args)
    if args.figure:
        figure(os.path.join(ROOT, "docs", "img", "first_crack_curves.png"))
