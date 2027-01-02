"""The tested Ti-6Al-4V gyroid lattice of Li et al. 2024, crushed with large shape changes, fracture energy and contact.

    python benchmarks/large_strain_li.py --cells 2 4 --h 0.2          # 2 x 2 x 4 cells in 0.2 mm voxels, a quick look
    python benchmarks/large_strain_li.py --cells 5 10 --h 0.2         # the tested block

H. Li et al., Additive Manufacturing 86 (2024) 104192: 5 x 5 x 10 cells of 4 mm, 27 % dense. Hardening curve (Table 5), fracture locus
and fracture energy (Table 4) are theirs; nothing is fitted. Runs are added to ``large_strain/li.json``.

The measured curve holds the give of the testing machine. ``measured()`` takes it out: the straight part of the curve is made as steep
as the model, so the stiffness is not compared, only loads and the strains after yielding."""
import argparse
import json
import os
import sys
import time

import numpy as np

from tpmsfem.fem.fracture import TI6AL4V_LI2024, BaoWierzbicki
from tpmsfem.fem.large_strain import uniaxial_test

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "large_strain", "li.json")
sys.path.insert(0, os.path.join(HERE, "literature"))
from li_gyroid_fracture import TEST_KN, TEST_MM  # noqa: E402


def lattice(n, m, h, cell=4.0, density=0.27):
    """n x n x m cells of sheet gyroid."""
    x, z = [(np.arange(int(round(k * cell / h))) + 0.5) * h * 2 * np.pi / cell for k in (n, m)]
    X, Y, Z = np.meshgrid(x, x, z, indexing="ij")
    g = np.abs(np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X))
    return g < np.quantile(g, density)


def measured(modulus):
    """(strain, stress [MPa]) of the test on a machine without give, for a lattice of this stiffness [MPa]."""
    e, s = np.array(TEST_MM) / 40.0, 1000.0 * np.array(TEST_KN) / 400.0
    i = int(np.argmax(np.diff(s) / np.diff(e)))                         # the steepest piece
    slope = (s[i + 1] - s[i]) / (e[i + 1] - e[i])
    return e - (e[i] - s[i] / slope) - s * (1.0 / slope - 1.0 / modulus), s


def figure(path):
    """Test against the stored blocks of growing size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = json.load(open(OUT))
    ink, soft = "#191919", "#666666"
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": soft, "ytick.color": soft})
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200, layout="constrained")
    e, s = measured(runs["2x2x4_h0.2_speed4000"]["modulus_MPa"])        # the slowest run: fast ones start with a shock
    e, s = np.r_[0.0, e[e > 0]], np.r_[0.0, s[e > 0]]
    ax.plot(100 * e, s, color="#d9622b", lw=2, marker="o", ms=5, mec="white", mew=1, label="Test, 5 × 5 × 10 cells (give of the machine taken out)")
    for key, color in (("5x5x10_h0.2", "#1b4f91"), ("3x3x6_h0.2", "#4a90dd"), ("2x2x4_h0.2", "#9cc4f0")):
        r = runs[key]
        ax.plot(100 * np.array(r["strain"]), r["stress_MPa"], color=color, lw=2, label="Model, " + key.split("_")[0].replace("x", " × ") + " cells")
    ax.set(xlim=(0, 16), ylim=(0, 120), xlabel="Squeeze (%)", ylabel="Load per area of the block (MPa)")
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", fontsize=10)
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", type=int, nargs=2, default=(2, 4), metavar=("WIDE", "HIGH"))
    ap.add_argument("--h", type=float, default=0.2)
    ap.add_argument("--density", type=float, default=0.27, help="share of metal")
    ap.add_argument("--to", type=float, default=0.16)
    ap.add_argument("--speed", type=float, default=16000.0, help="mm/s")
    ap.add_argument("--energy", type=float, default=1.0, help="N/mm; 0: voxels break at once")
    ap.add_argument("--no-contact", action="store_true")
    ap.add_argument("--shapes")
    ap.add_argument("--figure", action="store_true", help="draw the stored curves against the test")
    a = ap.parse_args()
    if a.figure:
        figure(os.path.join(HERE, "..", "docs", "img", "large_strain_li_curves.png"))
        return
    t0, shapes = time.time(), []

    def watch(M):
        shapes.append((M.u.astype(np.float32), M.plastic_strain()[1].mean(axis=1).astype(np.float32), M.active_host.copy()))

    solid = lattice(*a.cells, a.h, density=a.density)
    r = uniaxial_test(solid, a.h, TI6AL4V_LI2024, -a.to, speed=a.speed, samples=160, contact=not a.no_contact, law=BaoWierzbicki(),
                      energy=a.energy or None, watch=watch if a.shapes else None, verbose=True)
    e, s = np.abs(r["strain"]), np.abs(r["stress"])
    i = int(s.argmax())
    lost = np.flatnonzero(s[i:] < 0.9 * s[i])
    low = (e > 0.0005) & (e < 0.003)
    M = r["model"]
    out = dict(voxels=int(solid.sum()), modulus_MPa=round(float(np.polyfit(e[low], s[low], 1)[0])) if low.sum() > 2 else None,
               peak_MPa=round(float(s[i]), 1), peak_strain=round(float(e[i]), 4),
               strain_10pct_lost=round(float(e[i + lost[0]]), 4) if len(lost) else None,
               lost_at_end=round(float(1 - s[-1] / s[i]), 3), broken_share=round(float(r["cracked_share"][-1]), 4),
               imbalance=round(float(r["imbalance"][e > 0.01].max()), 4), kinetic_share=round(float(r["kinetic_share"][e > 0.01].max()), 4),
               added_mass=round(float(r["added_mass"].max()), 4), crushed=M.crushed, inverted=M.inverted, steps=M.steps,
               seconds=round(time.time() - t0), strain=np.round(e, 4).tolist(), stress_MPa=np.round(s, 1).tolist(),
               broken=np.round(r["cracked_share"], 5).tolist())
    key = f"{a.cells[0]}x{a.cells[0]}x{a.cells[1]}_h{a.h:g}" + (f"_speed{a.speed:g}" if a.speed != 16000 else "") + \
        (f"_density{a.density:g}" if a.density != 0.27 else "") + (f"_energy{a.energy:g}" if a.energy != 1 else "") + ("_nocontact" if a.no_contact else "")
    runs = json.load(open(OUT)) if os.path.exists(OUT) else {}
    runs[key] = out
    with open(OUT, "w") as f:
        json.dump(runs, f, indent=1)
    print(key, json.dumps({q: v for q, v in out.items() if not isinstance(v, list)}), flush=True)
    if a.shapes:
        np.savez_compressed(a.shapes, points=M.mesh.points, cells=M.mesh.cells, u=np.array([x[0] for x in shapes[::4]]),
                            ep=np.array([x[1] for x in shapes[::4]]), alive=np.array([x[2] for x in shapes[::4]]), strain=e[::4], stress=s[::4])


if __name__ == "__main__":
    main()
