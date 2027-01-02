"""Small Ti-6Al-4V parts against another explicit solver, which shares no code with this one.

    python benchmarks/large_strain_parts.py bar                       # pulled, three pores
    python benchmarks/large_strain_parts.py cylinder --pores 1        # pressed, pore set 0, 1 or 2
    python benchmarks/large_strain_parts.py plate                     # pulled, with a slit
    python benchmarks/large_strain_parts.py bar --pores none          # the same bar without pores
    python benchmarks/large_strain_parts.py gyroid --pores none       # the printed gyroid of gyroid_v10, pressed; 1 h on 4 cores
    python benchmarks/large_strain_parts.py cell --pores none         # one of its eight cells

Shapes, hardening curve, pore positions, break rule and the results to compare with are those of the repository cg-hea-tpms
(examples/gpu_validation), passed on as numbers. Voxels of 0.025 mm; a voxel is metal if its centre is; both ends are held; a voxel
breaks when its mean plastic strain passes 0.62, whatever the stress state. Runs are added to ``large_strain/parts.json``."""
import argparse
import json
import os
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from tpmsfem.fem.fracture import JohnsonCookFracture
from tpmsfem.fem.large_strain import considere, uniaxial_test
from tpmsfem.fem.materials import FlowTable, Material

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "large_strain", "parts.json")
EP = np.r_[0.0, np.geomspace(1e-3, 3.0, 300)]
TI64 = Material("Ti6Al4V annealed x 0.945", 111_000.0, 0.3, yield_stress=783.0, density=4.43e-9,
                flow=FlowTable(EP, 1173.4 - 390.4 * np.exp(-EP / 0.18497)))
BREAK = JohnsonCookFracture(0.62, 0.0, 0.0, eta_cut=-np.inf)
PORES = dict(
    bar=[[(0.2730, 0.3283, 0.6523), (0.0559, 0.3018, 0.7766), (0.3098, 0.1750, 0.1621)]],
    cylinder=[[(0.3943, 0.4742, 0.3262), (0.0808, 0.4359, 0.3883), (0.4690, 0.3415, 0.1861), (0.2326, 0.3715, 0.1931)],
              [(0.5380, 0.2660, 0.3298), (0.2143, 0.5125, 0.1819), (0.2948, 0.0871, 0.2419), (0.1322, 0.1705, 0.4502)],
              [(0.1700, 0.1940, 0.4885), (0.0597, 0.3901, 0.4371), (0.2812, 0.4350, 0.2537), (0.2546, 0.1217, 0.2076)]],
    plate=[[]], gyroid=[], cell=[])
# the other solver: peak [MPa], strain at the peak, strain where 10 % of the load is lost
THEIRS = dict(bar0=(884, 0.13, 0.19), cylinder0=(1338, 0.215, 0.234), cylinder1=(None, None, 0.251), cylinder2=(None, None, 0.239),
              plate0=(661, 0.045, 0.09), gyroidnone=(132.1, None, 0.151))
TO = dict(bar=0.22, cylinder=-0.27, plate=0.11, gyroid=-0.18, cell=-0.18)
SPEED = dict(bar=4000.0, cylinder=4000.0, plate=4000.0, gyroid=8000.0, cell=4000.0)


def part(name, pores, h=0.025):
    """(mask, nominal area of the section [mm^2]). The bar and the cylinder are divided by pi R^2, as in the other solver; the voxels of the
    bar fill 3.4 % more than that, so its stress reads 3.4 % high. Those of the cylinder fill 1.0 % less."""
    if name in ("gyroid", "cell"):                            # print of gyroid_v10, its closed surface filled with 0.025 mm cubes
        z = np.load(os.path.join(HERE, "large_strain", "gyroid_printed_25um.npz"))
        m = np.unpackbits(z["s"], count=int(np.prod(z["n"]))).reshape(z["n"]).astype(bool)
        if name == "cell":
            m = m[:48, :48, :48]
            lab, _ = ndimage.label(m)
            m = lab == np.bincount(lab[lab > 0]).argmax()
        elif pores is not None:                               # 0.5 % of 0.075 mm pores inside the walls
            with open(os.path.join(HERE, "large_strain", "gyroid_pores.json")) as f:
                tree = cKDTree(json.load(f)[pores])
            at = np.argwhere(m)
            m[tuple(at[tree.query((at + 0.5) * h)[0] <= 0.0375].T)] = False
        return m, m.shape[0] * m.shape[1] * h * h
    box = dict(bar=(0.45, 0.45, 1.2), cylinder=(0.65, 0.65, 0.6), plate=(1.2, 0.15, 1.2))[name]
    X, Y, Z = np.meshgrid(*[(np.arange(int(round(b / h))) + 0.5) * h for b in box], indexing="ij")
    area = box[0] * box[1]
    if name == "plate":
        m = ~((X < 0.3) & (np.abs(Z - 0.6) < 0.01875))
    else:
        r, c = dict(bar=(0.2, 0.225), cylinder=(0.3, 0.325))[name]
        m = (X - c) ** 2 + (Y - c) ** 2 <= r * r
        if name != "plate":
            area = np.pi * r * r
    for x, y, z in ([] if pores is None else PORES[name][pores]):
        m &= (X - x) ** 2 + (Y - y) ** 2 + (Z - z) ** 2 > 0.0375 ** 2
    return m, area


def figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs, other = json.load(open(OUT)), json.load(open(os.path.join(HERE, "large_strain", "other_fe.json")))
    ink, soft, blue, orange = "#191919", "#666666", "#257de0", "#d9622b"
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": soft, "ytick.color": soft})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), dpi=170)
    for ax, (key, title, xlab, xmax) in zip(axes.flat, (
            ("bar0", "Pulled bar with pores", "Stretch [%]", 22), ("plate0", "Pulled plate with a slit", "Stretch [%]", 11),
            ("cylinder0", "Pressed cylinder with pores", "Shortening [%]", 27), ("gyroidnone", "Pressed printed gyroid", "Shortening [%]", 18))):
        for q, c, lw, z in ((other, orange, 4, 1), (runs, blue, 1.8, 2)):
            e, t = np.array(q[key]["strain"]), np.array(q[key]["stress_MPa"])
            k = (e >= (0.01 if q is other else 0)) & (e <= xmax / 100)
            ax.plot(100 * e[k], t[k], color=c, lw=lw, zorder=z, label="other explicit FE (from 1 %)" if q is other else "new solver")
        ax.set(title="", xlabel=xlab, xlim=(0, xmax), ylim=(0, None))
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Load per nominal area [MPa]")
    axes[0, 0].legend(frameon=False, loc="lower center")
    fig.tight_layout(w_pad=3, h_pad=2)
    fig.savefig(path)


def contact_figure(path):
    """Printed gyroid with pores and contact, both solvers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs, other = json.load(open(OUT)), json.load(open(os.path.join(HERE, "large_strain", "other_fe.json")))
    ink, soft = "#191919", "#666666"
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": soft, "ytick.color": soft})
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200, layout="constrained")
    for q, c, lw, t in ((other["gyroid0"], "#b5b5b5", 2, "Other solver, walls pass through each other"),
                        (other["gyroid0_contact"], "#d9622b", 4, "Other solver, with contact"),
                        (runs["gyroid0_contact"], "#257de0", 2, "This solver, with contact")):
        ax.plot(100 * np.abs(q["strain"]), np.abs(q["stress_MPa"]), color=c, lw=lw, label=t)
    ax.set(xlim=(0, 25), ylim=(0, 145), xlabel="Squeeze (%)", ylabel="Load per area of the block (MPa)")
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.06, 0.04), fontsize=10)
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", nargs="?", choices=PORES)
    ap.add_argument("--figure", action="store_true", help="draw the stored curves")
    ap.add_argument("--pores", default="0", choices=("0", "1", "2", "none"))
    ap.add_argument("--h", type=float, default=0.025)
    ap.add_argument("--slower", type=float, default=1.0, help="divide the speed by this")
    ap.add_argument("--to", type=float)
    ap.add_argument("--contact", action="store_true", help="walls and crack faces press on each other")
    ap.add_argument("--smeared", type=float, default=16.0, help="with contact: when a broken voxel is dropped")
    ap.add_argument("--shapes")
    a = ap.parse_args()
    if a.figure:
        figure(os.path.join(HERE, "..", "docs", "img", "large_strain_parts_curves.png"))
        contact_figure(os.path.join(HERE, "..", "docs", "img", "large_strain_gyroid_contact_curves.png"))
    if not a.part:
        return
    k = None if a.pores == "none" else int(a.pores)
    m, area = part(a.part, k, a.h)
    shapes, t0 = [], time.time()

    def watch(M):
        shapes.append((M.u.astype(np.float32), M.plastic_strain()[1].mean(axis=1).astype(np.float32), M.active_host.copy()))

    r = uniaxial_test(m, a.h, TI64, a.to or TO[a.part], speed=SPEED[a.part] / a.slower, area=area, law=BREAK, samples=150, contact=a.contact, smeared=a.smeared,
                      watch=watch if a.shapes else None)
    e, s = np.abs(r["strain"]), np.abs(r["stress"])
    i = int(s.argmax())
    lost = np.flatnonzero(s[i:] < 0.9 * s[i])
    gone = np.flatnonzero(r["cracked_share"] > 0)
    late = (e > 0.01) & (e <= (e[i + lost[0]] if len(lost) else 1))
    key = a.part + a.pores + ("_contact" if a.contact else "") + (f"_smeared{a.smeared:g}" if a.smeared != 16 else "") + (f"_h{a.h:g}" if a.h != 0.025 else "") + (f"_slower{a.slower:g}" if a.slower != 1 else "")
    out = dict(voxels=int(m.sum()), area_mm2=round(area, 5), metal_area_mm2=round(float(part(a.part, None, a.h)[0][:, :, 0].sum()) * a.h ** 2, 5), peak_MPa=round(float(s[i]), 1), peak_strain=round(float(e[i]), 4),
               strain_10pct_lost=round(float(e[i + lost[0]]), 4) if len(lost) else None,
               first_break=round(float(e[gone[0]]), 4) if len(gone) else None, theirs=THEIRS.get(a.part + a.pores),
               imbalance=round(float(r["imbalance"][late].max()), 4), kinetic_share=round(float(r["kinetic_share"][late].max()), 5),
               added_mass=round(float(r["added_mass"][late].max()), 5), crushed=r["model"].crushed,
               **(dict(pressing=int(r["model"].broken.sum()), overlap=round(r["model"].contact.overlap, 3), searches=r["model"].contact.searches) if a.contact else {}),
               steps=r["model"].steps, seconds=round(time.time() - t0), strain=np.round(e, 4).tolist(), stress_MPa=np.round(s, 1).tolist())
    runs = json.load(open(OUT)) if os.path.exists(OUT) else {}
    runs[key] = out
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(runs, f, indent=1)
    print(key, json.dumps({q: v for q, v in out.items() if not isinstance(v, list)}), flush=True)
    if a.shapes:
        M = r["model"]
        np.savez_compressed(a.shapes, points=M.mesh.points, cells=M.mesh.cells, u=np.array([x[0] for x in shapes]),
                            ep=np.array([x[1] for x in shapes]), alive=np.array([x[2] for x in shapes]), strain=e, stress=s)


if __name__ == "__main__":
    main()
