"""Level 1b of the FCC -> HCP question: the compressed Fe50Mn30Co10Cr10 gyroid with the
transformation coupled to the stresses, and with corrected Level 1a inputs.

Lattice, mesh and loading as in femncocr_gyroid_hcp.py (Level 1a). What changes:

1. Flow curve. The measured true stress-strain curve (Li et al., Micromachines 15 (2024) 123,
   Fig. 13c). Level 1a took the engineering tensile strength as a true stress, which gave a linear
   hardening of 1300 MPa; the measured rate is 3200 MPa at 2 % strain and 1900 MPa at 10 %.
2. Kinetics. Through both measured HCP fractions, 20.6 % at 10 % strain (printed in Fig. 16b) and
   28.1 % at 20 %; Level 1a used the second only. n = 1 and n = 2 bracket the shape below 10 %.
3. Coupling (tpmsfem.fem.transformation): stress-state factor from the leading-partial systems,
   volume change -0.9 % (and -1.7 %), hardening 500 MPa per unit HCP fraction (from the stress
   rise of Fe50Mn30Co10Cr10 over the stable Fe30Mn50Co10Cr10 in the same study).

    python benchmarks/literature/femncocr_gyroid_hcp_1b.py run oneway     # one case
    python benchmarks/literature/femncocr_gyroid_hcp_1b.py figure
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cantor_gyroid_faults as GF  # noqa: E402
import cantor_gyroid_solidification as CG  # noqa: E402

import tpmsfem as tf  # noqa: E402
from tpmsfem.fem import constitutive as C  # noqa: E402
from tpmsfem.fem.materials import FlowTable, Material  # noqa: E402
from tpmsfem.fem.transformation import TransformingSolid  # noqa: E402
from tpmsfem.post import hcp_kinetics as HK  # noqa: E402

RES = GF.RES
FIG = GF.FIG.replace("cantor_gyroid_faults.png", "femncocr_gyroid_hcp_1b.png")
STRAINS = [0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.02, 0.03, 0.04, 0.05]
STEP = 0.0025                      # largest nominal strain increment between transformation updates
E_MPA, NU, H_HCP = 200e3, 0.28, 500.0
DV = HK.volume_change(**HK.FEMNCOCR_LATTICE)
#       n (kinetics), volume change, stress-state factor, hardening, step refinement
CASES = {
    "oneway": (1.0, 0.0, False, 0.0, 1),       # no feedback; every law is evaluated from its plastic strain
    "n1": (1.0, DV, True, H_HCP, 1),
    "n2": (2.0, DV, True, H_HCP, 1),
    "n1_dv1.7": (1.0, -0.0168, True, H_HCP, 1),
    "n1_fine": (1.0, DV, True, H_HCP, 2),      # step check, to 2 % strain
    "n1_grains": (1.0, DV, "grains", H_HCP, 1),  # stress-state factor from the grain model (Level 2)
    "n2_grains": (2.0, DV, "grains", H_HCP, 1),
}


def store(case):
    return os.path.join(RES, f"femncocr_gyroid_hcp_1b_{case}.json")


def material():
    c = HK.FEMNCOCR_FLOW
    tail = (c["sigma"][-1] - c["sigma"][-2]) / (c["eps_p"][-1] - c["eps_p"][-2])
    return Material("Fe50Mn30Co10Cr10_LPBF", E=E_MPA, nu=NU, flow=FlowTable(c["eps_p"], c["sigma"], tail_slope=tail))


def stats(f):
    return dict(mean=float(f.mean()), p95=float(np.percentile(f, 95)), above10=float((f >= 0.10).mean()))


def run(case):
    n, dV, state, h, fine = CASES[case]
    t0 = time.time()
    mesh = GF.build_mesh()
    md = tf.SolidModel(mesh, material())
    z = mesh.points[:, 2]
    bot, top = np.flatnonzero(z < 1e-9), np.flatnonzero(z > z.max() - 1e-9)
    md.fix(bot)
    md.fix(top, (0, 1), 0.0)
    law = HK.femncocr_lpbf_two_point(n, E_MPA)
    if state == "grains":
        from femncocr_crystal_calibration import stress_state_factor
        factor = stress_state_factor()
    else:
        factor = HK.StressStateFactor(dV) if state else None
    ts = TransformingSolid(md, law, dV=dV, stress_factor=factor, hardening=h)
    others = dict(level1a_exponential=HK.femncocr_lpbf("exponential", E_MPA),
                  level1a_sigmoidal=HK.femncocr_lpbf("sigmoidal", E_MPA),
                  n1=HK.femncocr_lpbf_two_point(1.0, E_MPA), n2=HK.femncocr_lpbf_two_point(2.0, E_MPA))
    rows, last = [], 0.0
    for eps in STRAINS:
        if fine > 1 and eps > 0.0201:
            break
        md.fix(top, (2,), -eps * GF.HEIGHT)
        ts.solve(n_inc=fine * max(2, int(np.ceil((eps - last) / STEP - 1e-9))), tol=1e-6)
        last = eps
        sig = md.stress().mean(axis=1)
        peeq = md.plastic_strain()[1].mean(axis=1)
        f = ts.fraction().mean(axis=1)
        s = C.dev(sig)
        q = np.sqrt(1.5 * C.ddot(s, s))
        eta = C.trace(sig) / 3 / np.maximum(q, 1e-9)
        y = peeq > 1e-6
        row = dict(strain=eps, nominal_stress_MPa=float(abs(md.reactions()[top, 2].sum()) / CG.L_CELL ** 2),
                   yielded=float(y.mean()), peeq_mean=float(peeq.mean()), peeq_p95=float(np.percentile(peeq, 95)),
                   hcp=stats(f), yielded_in_compression=float((eta[y] < 0).mean()),
                   from_peeq={k: stats(l.fraction(peeq)) for k, l in others.items()})
        rows.append(row)
        print(f"{case} eps {100 * eps:4.1f} %: {row['nominal_stress_MPa']:6.2f} MPa, PEEQ p95 {100 * row['peeq_p95']:.2f} %, "
              f"HCP mean {100 * f.mean():.2f} p95 {100 * row['hcp']['p95']:.2f} %, {time.time() - t0:.0f} s", flush=True)
        json.dump(dict(case=case, n=n, dV=dV, stress_state=state, h_MPa=h, step=STEP / fine, steps=rows,
                       law=dict(f0=law.f0, alpha=float(law.alpha), beta=float(law.beta), n=law.n),
                       seconds=time.time() - t0), open(store(case), "w"), indent=1)
    if case == "n1":
        np.savez_compressed(store(case)[:-5] + ".npz", ijk=mesh.cell_data["ijk"].astype(np.int16),
                            hcp=f.astype(np.float32), peeq=peeq.astype(np.float32), triaxiality=eta.astype(np.float32))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
    r = {c: json.load(open(store(c))) for c in ("oneway", "n1", "n2")}
    d = np.load(store("n1")[:-5] + ".npz")
    fig = plt.figure(figsize=(14.5, 4.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.55], wspace=0.34, left=0.05, right=0.96, top=0.88, bottom=0.13)
    axs = [fig.add_subplot(gs[k]) for k in range(4)]
    for ax in axs[:3]:
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)

    ax, e = axs[0], np.linspace(0, 0.2, 400)
    old = [HK.femncocr_lpbf(k, E_MPA).fraction(e) for k in ("exponential", "sigmoidal")]
    ax.fill_between(100 * e, 100 * old[1], 100 * old[0], color="#c9c7c0", alpha=0.7, lw=0, label="Level 1a (20 % point only)")
    laws = {n: HK.femncocr_lpbf_two_point(n, E_MPA) for n in (1.0, 2.0)}
    for n, col in ((1.0, BLUE), (2.0, ORANGE)):
        ax.plot(100 * e, 100 * laws[n].fraction(e), color=col, lw=1.8, label=f"Level 1b, n = {n:g}")
    m = HK.FEMNCOCR_LPBF
    ep = [np.interp(v, laws[1.0].fraction(e), e) for v in (m["f_mid"], m["f"])]
    ax.plot([0, *(100 * np.array(ep))], [100 * m["f0"], 100 * m["f_mid"], 100 * m["f"]], "o", color=INK, ms=6,
            label="measured (EBSD, tension)")
    ax.set(xlabel="true plastic strain [%]", ylabel="HCP fraction [%]", xlim=(0, 20), ylim=(0, 32))
    ax.set_title("(a) HCP kinetics, LPBF Fe50Mn30Co10Cr10", fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    ax, c, g = axs[1], HK.FEMNCOCR_FLOW, HK.FE30MN50_FLOW
    ax.plot(100 * np.array(c["eps_p"]), c["sigma"], "o-", color=BLUE, lw=1.8, ms=4, label="Fe50Mn30Co10Cr10 (transforms)")
    ax.plot(100 * np.array(g["eps_p"]), g["sigma"], "s-", color=MUTED, lw=1.3, ms=3.5, label="Fe30Mn50Co10Cr10 (stays FCC)")
    ax.plot(100 * e, m["yield_MPa"] + 1300 * e, "--", color=INK, lw=1.1, label="used in Level 1a")
    ax.set(xlabel="true plastic strain [%]", ylabel="true stress [MPa]", xlim=(0, 20), ylim=(400, 950))
    ax.set_title("(b) measured flow curves", fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    ax = axs[2]
    x = [100 * v["strain"] for v in r["n1"]["steps"]]
    old = json.load(open(os.path.join(RES, "femncocr_gyroid_hcp.json")))["steps"]
    for k, style, lab in (("p95", "-", "95th percentile"), ("mean", "--", "lattice mean")):
        ax.fill_between([100 * v["strain"] for v in old], [100 * v[f"hcp_{k}_sigmoidal"] for v in old],
                        [100 * v[f"hcp_{k}_exponential"] for v in old], color="#c9c7c0", alpha=0.7, lw=0,
                        label="Level 1a, both" if k == "p95" else None)
        for case, col in (("n1", BLUE), ("n2", ORANGE)):
            ax.plot(x, [100 * v["hcp"][k] for v in r[case]["steps"]], style, color=col, lw=1.8,
                    label=f"{lab}, n = {r[case]['n']:g}")
    ax.set(xlabel="nominal compressive strain [%]", ylabel="HCP fraction [%]", xlim=(0, 5), ylim=(0, None))
    ax.set_title("(c) HCP in the compressed gyroid", fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    ax, ijk = axs[3], d["ijk"].astype(int)
    sel = ijk[:, 1] == (ijk[:, 1].max() + 1) // 2
    img = np.full((ijk[:, 0].max() + 1, ijk[:, 2].max() + 1), np.nan)
    img[ijk[sel, 0], ijk[sel, 2]] = 100 * d["hcp"][sel]
    im = ax.imshow(img.T, origin="lower", extent=[0, CG.L_CELL, 0, GF.HEIGHT], cmap="magma", vmin=0, vmax=20,
                   interpolation="nearest")
    ax.set(xlabel="x [mm]", ylabel="z [mm]")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title("(d) HCP at 5 %, n = 1", fontsize=9.5, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.08, pad=0.04, extend="max")
    cb.set_label("HCP fraction [%]", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    fig.savefig(FIG, dpi=140)
    print("wrote", FIG)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        figure()
