"""Predictions for a test that can settle Level 2: HCP in a solid Fe50Mn30Co10Cr10 bar, compressed and pulled.

Level 1b (femncocr_gyroid_hcp_1b.py) and the grain model of Level 2 (femncocr_hinge_crystal.py) agree in
tension, where both were fitted, and differ by a factor of about 1.6 in compression. This script gives the
numbers to plan the test with: the polycrystal of femncocr_crystal_calibration.py in both senses, with random
grains or <110> within 15 deg of the build direction, loaded along or across the build direction; three grain
sets each; and the number of grains a map must hold for a given statistical error.

The constants were fitted with random grains, and the tensile direction of the source study is not known. So
for the textured bars use the ratio of compression to tension, not the HCP values themselves.

    python benchmarks/literature/femncocr_bar_test.py run       # ~10 min on 3 cores (JOBS=3)
    python benchmarks/literature/femncocr_bar_test.py figure
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import femncocr_crystal_calibration as CAL  # noqa: E402
import femncocr_gyroid_hcp_1b as L1  # noqa: E402

from tpmsfem.fem.crystal import CrystalSolid  # noqa: E402
from tpmsfem.mesh import mask_to_mesh  # noqa: E402
from tpmsfem.post import fcc_faults as FF  # noqa: E402
from tpmsfem.post import hcp_kinetics as HK  # noqa: E402

STORE = os.path.join(HERE, "results", "femncocr_bar_test.json")
FIG = L1.FIG.replace("gyroid_hcp_1b.png", "bar_test.png")
EP = [0.02, 0.05, 0.10]                    # plastic strains reported
BARS = {"random": None, "fibre_along": 2, "fibre_across": 0}         # sample axis along the build direction; load is z
LABEL = {"random": "random grains", "fibre_along": "<110> fibre, loaded along the build",
         "fibre_across": "<110> fibre, loaded across the build"}


def rotations(n, seed, axis):
    if axis is None:
        return FF.random_rotations(n, seed=seed + 100)
    pool = FF.random_rotations(400 * n, seed=seed + 100)
    a = np.sort(np.abs(pool[:, :, axis]), axis=1)
    return pool[(a[:, 1] + a[:, 2]) / np.sqrt(2) > np.cos(np.radians(15.0))][:n]


def bar(name, sign, seed, eps_end=0.106, n=10, n_grains=100, step=0.004):
    """Uniaxial stress along z: curve (strain, stress, HCP), HCP and size of every grain at EP, lateral stress left."""
    law = CAL.fitted_law()
    mesh = mask_to_mesh(np.ones((n,) * 3, bool), (0, 0, 0), 1.0, periodic=(True,) * 3)
    grain = CAL.voronoi_periodic(n, n_grains, seed)[tuple(mesh.cell_data["ijk"].T)]
    md = CrystalSolid(mesh, law, rotations(n_grains, seed, BARS[name]), grain)
    md.fix([0], (0, 1, 2))
    K = law.isotropic()[0]
    dV = (1 + law.e_n) * (1 + law.e_t) ** 2 - 1
    size = np.bincount(grain, minlength=n_grains)
    eps, h, s_ax, f, d, left = 0.0, 0.0005, 0.0, law.f0, 0.0, 0.0
    rows, per_grain = [(0.0, 0.0, law.f0)], [np.full(n_grains, law.f0)]
    while eps < eps_end - 1e-12:
        h = min(h, eps_end - eps)
        eps += h
        tr = sign * abs(s_ax) / (3 * K) + dV * (f - law.f0)
        lat = 0.5 * (tr - sign * eps)
        md.set_mean_strain([lat + d / 2, lat - d / 2, sign * eps, 0, 0, 0])
        md.solve(1, dt=h, tol=1e-4)
        s = md.stress().mean((0, 1))
        s_ax, f = s[2] - 0.5 * (s[0] + s[1]), float(md.hcp_fraction().mean())
        # a textured bar flows unequally sideways: follow it until both lateral stresses are equal
        d -= 4.0 * h * (s[0] - s[1]) / max(abs(s_ax), 1.0)
        left = abs(s[0] - s[1]) / abs(s_ax)
        rows.append((eps, sign * s_ax, f))
        per_grain.append(np.bincount(grain, md.hcp_fraction().mean(axis=1), n_grains) / np.maximum(size, 1))
        h = min(h * 1.35, step)
    r, g = np.array(rows), np.array(per_grain)
    ep = r[:, 0] - r[:, 1] / CAL.E_MPA
    keep = size > 0
    return dict(name=name, sign=sign, seed=seed, strain_p=ep.tolist(), stress=r[:, 1].tolist(), hcp=r[:, 2].tolist(),
                grains=[[float(np.interp(e, ep, g[:, i])) for i in np.flatnonzero(keep)] for e in EP],
                size=size[keep].tolist(), lateral_stress_ratio=float(left))


def _bar(a):
    return bar(*a)


def level1b(ep, sign, n):
    """HCP of the Level 1b law in a bar."""
    s = 1.0 if sign > 0 else float(HK.StressStateFactor(L1.DV)(np.array([[0, 0, -1.0, 0, 0, 0]]))[0])
    return HK.femncocr_lpbf_two_point(n, L1.E_MPA).fraction(s * np.asarray(ep, float))


def grains_needed(sets, k, error=0.01, tries=2000):
    """Grains a map must hold so that the standard error of its area-weighted HCP is ``error``."""
    v = np.concatenate([np.array(r["grains"][k]) for r in sets])
    w = np.concatenate([np.array(r["size"], float) for r in sets])
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(v), (tries, 100))
    m = (v[i] * w[i]).sum(1) / w[i].sum(1)
    return float(100 * (m.std() / error) ** 2), float(np.sqrt(np.average((v - np.average(v, weights=w)) ** 2, weights=w)))


def run():
    todo = [(b, s, i) for i in range(3) for b in BARS for s in (1.0, -1.0)]
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 3))) as pool:
        runs = list(pool.map(_bar, todo))
    out = dict(plastic_strain=EP, bars={}, curves=[{k: v for k, v in r.items() if k not in ("grains", "size")} for r in runs])
    for b in BARS:
        o = out["bars"][b] = {}
        at = {}
        for s, name in ((1.0, "tension"), (-1.0, "compression")):
            sets = [r for r in runs if r["name"] == b and r["sign"] == s]
            f = at[name] = np.array([np.interp(EP, r["strain_p"], r["hcp"]) for r in sets])
            q = np.array([np.interp(EP, r["strain_p"], r["stress"]) for r in sets])
            need = [grains_needed(sets, k) for k in range(len(EP))]
            o[name] = dict(hcp=f.mean(0).tolist(), hcp_range=[f.min(0).tolist(), f.max(0).tolist()], stress_MPa=q.mean(0).tolist(),
                           grain_sd=[v[1] for v in need], grains_for_1_point=[v[0] for v in need],
                           lateral_stress_ratio=max(r["lateral_stress_ratio"] for r in sets))
        ratio = at["compression"] / at["tension"]
        o["ratio"], o["ratio_range"] = ratio.mean(0).tolist(), [ratio.min(0).tolist(), ratio.max(0).tolist()]
    out["level1b"] = {name: {f"n{n:g}": level1b(EP, s, n).tolist() for n in (1.0, 2.0)} for s, name in ((1.0, "tension"), (-1.0, "compression"))}
    json.dump(out, open(STORE, "w"), indent=1)
    p = lambda v: " ".join(f"{100 * x:5.1f}" for x in v)
    for b, o in out["bars"].items():
        for name in ("tension", "compression"):
            v = o[name]
            print(f"{b:13s}{name:12s} HCP {p(v['hcp'])} [{p(v['hcp_range'][0])} | {p(v['hcp_range'][1])}] %, stress",
                  np.round(v["stress_MPa"]), "grain sd", p(v["grain_sd"]), "grains for 1 point", np.round(v["grains_for_1_point"]),
                  f"lateral {v['lateral_stress_ratio']:.3f}")
        print(f"{b:13s}ratio {np.round(o['ratio'], 2)} {np.round(o['ratio_range'], 2).tolist()}")
    for k, v in out["level1b"].items():
        print("level 1b", k, {a: p(x) for a, x in v.items()})


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
    d = json.load(open(STORE))
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.4), gridspec_kw=dict(left=0.05, right=0.985, top=0.9, bottom=0.13, wspace=0.24))
    for ax in axs:
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    ax, e = axs[0], np.linspace(0, 0.10, 101)
    for sign, col, name in ((1.0, BLUE, "tension"), (-1.0, ORANGE, "compression")):
        f = np.array([np.interp(e, c["strain_p"], c["hcp"]) for c in d["curves"] if c["name"] == "random" and c["sign"] == sign])
        ax.fill_between(100 * e, 100 * f.min(0), 100 * f.max(0), color=col, alpha=0.3, lw=0)
        ax.plot(100 * e, 100 * f.mean(0), color=col, lw=1.8, label=f"Level 2, {name}")
        if sign < 0:
            ax.fill_between(100 * e, 100 * level1b(e, sign, 2.0), 100 * level1b(e, sign, 1.0), color="#c9c7c0", alpha=0.7, lw=0,
                            label="Level 1b, compression (n = 2 to 1)", zorder=0)
    ax.plot([10], [20.6], "o", color=INK, ms=6, label="measured, tension")
    ax.set(xlabel="plastic strain of the bar [%]", ylabel="HCP [%]", xlim=(0, 10.3), ylim=(0, None))
    ax.set_title("(a) solid bar, random grains", fontsize=9.5, loc="left", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax = axs[1]
    for i, b in enumerate(BARS):
        o = d["bars"][b]
        for k, (dx, col) in enumerate(((-0.22, "#9ec5f0"), (0.0, BLUE), (0.22, "#174a86"))):
            m, lo, hi = o["ratio"][k], o["ratio_range"][0][k], o["ratio_range"][1][k]
            ax.bar(i + dx, m, 0.2, color=col, label=f"{100 * EP[k]:.0f} % strain" if i == 0 else None)
            ax.plot([i + dx] * 2, [lo, hi], color=INK, lw=1.2)
    r = np.array([level1b(EP, -1.0, n) / level1b(EP, 1.0, n) for n in (1.0, 2.0)])
    ax.axhspan(r.min(), r.max(), color="#c9c7c0", alpha=0.7, lw=0, zorder=0, label="Level 1b, all three")
    print("Level 1b ratio", np.round(r, 2).tolist())
    ax.set_xticks(range(3), ["random", "<110> fibre,\nload along build", "<110> fibre,\nload across build"])
    ax.set(ylabel="HCP in compression / HCP in tension", ylim=(0, 1.25))
    ax.set_title("(b) the ratio to measure (lines: three grain sets)", fontsize=9.5, loc="left", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right", ncol=4, columnspacing=0.8, handlelength=1.4)
    ax, n = axs[2], np.logspace(1, 3.5, 60)
    for name, col in (("tension", BLUE), ("compression", ORANGE)):
        for k, ls in ((1, "--"), (2, "-")):
            ax.loglog(n, np.sqrt(d["bars"]["random"][name]["grains_for_1_point"][k] / n), ls, color=col, lw=1.6,
                      label=f"{name}, {100 * EP[k]:.0f} % strain")
    ax.set(xlabel="grains in the map", ylabel="standard error of the HCP fraction [points]", xlim=(10, 3000))
    ax.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.set_title("(c) how many grains to map", fontsize=9.5, loc="left", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.savefig(FIG, dpi=160)
    print("wrote", FIG)


if __name__ == "__main__":
    dict(run=run, figure=figure)[sys.argv[1]]()
