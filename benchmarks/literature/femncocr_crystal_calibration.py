"""Level 2, step 1: crystal-plasticity constants of LPBF Fe50Mn30Co10Cr10 from its tensile test.

A periodic voxel polycrystal (random orientations, Voronoi grains) is pulled to 20 % strain at zero
mean lateral stress. Small strains: applied strain and stress are compared with the measured true
ones. Order of the fit:

1. Slip hardening S(G) from the flow curve of Fe30Mn50Co10Cr10, which stays FCC (Li et al.,
   Micromachines 15 (2024) 123, Fig. 13c), without transformation. Its yield is refitted in step 2.
2. The slip resistance s0, the transformation resistance st0, and the hardening of both by HCP
   plates (h_slip, h_trans) from the flow curve of Fe50Mn30Co10Cr10 and its two HCP fractions
   (20.6 % at 10 %, 28.1 % at 20 %).

Elastic constants: CoCrFeMnNi, c11, c12, c44 = 172.1, 107.5, 92.0 GPa (Wu et al., from diffraction
moduli with Kroener's model, as tabulated in arXiv:2102.09055, Table 3.1), scaled by one factor to
the E = 200 GPa of the Level 1 studies. No measurement for Fe50Mn30Co10Cr10 was found.

    python benchmarks/literature/femncocr_crystal_calibration.py fit         # ~20 min on 4 cores
    python benchmarks/literature/femncocr_crystal_calibration.py check       # other grains, finer mesh, half steps
    python benchmarks/literature/femncocr_crystal_calibration.py states      # tension, shear, compression, the hinge's state
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402

from tpmsfem.fem import constitutive as C  # noqa: E402
from tpmsfem.fem.crystal import CrystalLaw, CrystalSolid, hcp_misfit  # noqa: E402
from tpmsfem.mesh import mask_to_mesh  # noqa: E402
from tpmsfem.post import fcc_faults as FF  # noqa: E402
from tpmsfem.post import hcp_kinetics as HK  # noqa: E402

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "femncocr_crystal_calibration.json")
E_MPA = 200e3
M_RATE = 0.02
CIJ = np.array([172.1e3, 107.5e3, 92.0e3])


def elastic():
    K, G = CrystalLaw(*CIJ, s0=1.0).isotropic()
    return CIJ * E_MPA / (9 * K * G / (3 * K + G))


def base_law(**kw):
    e_n, e_t = hcp_misfit(**HK.FEMNCOCR_LATTICE)
    return CrystalLaw(*elastic(), **{**dict(s0=180.0, m=M_RATE, e_n=e_n, e_t=e_t), **kw})


def voronoi_periodic(n, n_grains, seed):
    rng = np.random.default_rng(seed)
    p = rng.random((n_grains, 3)) * n
    x = np.stack(np.meshgrid(*[np.arange(n) + 0.5] * 3, indexing="ij"), -1).reshape(-1, 3)
    d2 = np.zeros((len(x), n_grains))
    for k in range(3):
        d = np.abs(x[:, k, None] - p[None, :, k])
        d2 += np.minimum(d, n - d) ** 2
    return d2.argmin(1).reshape(n, n, n)


def tension(law, eps_end=0.20, n=10, n_grains=100, seed=0, step=0.004, sign=1.0, rot=None):
    """Mean response of the polycrystal: columns strain, axial stress, HCP, accumulated slip."""
    mesh = mask_to_mesh(np.ones((n,) * 3, bool), (0, 0, 0), 1.0, periodic=(True,) * 3)
    ijk = mesh.cell_data["ijk"]
    grain = voronoi_periodic(n, n_grains, seed)[tuple(ijk.T)]
    rot = FF.random_rotations(n_grains, seed=seed + 100) if rot is None else rot
    md = CrystalSolid(mesh, law, rot, grain)
    md.fix([0], (0, 1, 2))
    K = law.isotropic()[0]
    dV = (1 + law.e_n) * (1 + law.e_t) ** 2 - 1
    # small steps through yield, then growing to ``step``
    eps, h, rows, s_ax, f = 0.0, 0.0005 * step / 0.004, [], 0.0, law.f0
    while eps < eps_end - 1e-12:
        h = min(h, eps_end - eps)
        eps += h
        tr = sign * abs(s_ax) / (3 * K) + dV * (f - law.f0)       # keeps the lateral stress near zero
        ax = sign * eps
        lat = 0.5 * (tr - ax)
        md.set_mean_strain([lat, lat, ax, 0, 0, 0])
        md.solve(1, dt=h, tol=1e-4)
        s = md.stress().mean((0, 1))
        s_ax, f = s[2] - 0.5 * (s[0] + s[1]), float(md.hcp_fraction().mean())
        rows.append((eps, sign * s_ax, f, float(md.slip.mean()), float(s[:3].mean())))
        h = min(h * 1.35, step)
    return np.array(rows), md


def curve(rows):
    """Stress and HCP at the plastic strains of the measured curves (0 -> 0.2 % offset)."""
    ep = rows[:, 0] - rows[:, 1] / E_MPA
    at = lambda e, k: np.interp(np.where(np.asarray(e) == 0, 0.002, e), ep, rows[:, k])
    return at


def _run(a):
    law, kw = a
    return tension(law, **kw)[0]


def fit():
    from scipy.optimize import least_squares

    t0 = time.time()
    pool = ProcessPoolExecutor(4)
    # --- 1. slip hardening from the alloy that stays FCC
    e, sig = np.array(HK.FE30MN50_FLOW["eps_p"]), np.array(HK.FE30MN50_FLOW["sigma"])
    voce = lambda p, G: p[0] + p[1] * -np.expm1(-G / p[2]) + p[3] * G
    p = np.array([217.5, 58.0, 0.28, 60.0])
    for it in range(4):
        r = tension(base_law(s0=p[0], S1=p[1], G1=p[2], h1=p[3]))[0]
        at = curve(r)
        G, M = at(e, 3), at(e, 1) / voce(p, at(e, 3))
        err = np.abs(at(e, 1) / sig - 1).max()
        print(f"stable alloy, pass {it}: s0 {p[0]:.1f} S1 {p[1]:.1f} G1 {p[2]:.3f} h1 {p[3]:.1f}, largest error {100 * err:.2f} %, "
              f"M {M[0]:.2f}-{M[-1]:.2f}, {time.time() - t0:.0f} s", flush=True)
        stable = dict(s0=p[0], S1=p[1], G1=p[2], h1=p[3], max_error=float(err))
        if err < 0.007:
            break
        p = least_squares(lambda q: voce(q, G) - sig / M, p, bounds=([50, 0, 0.01, 0], [400, 400, 2.0, 500]),
                          x_scale=[100, 50, 0.1, 100]).x
    slip = {k: float(stable[k]) for k in ("S1", "G1", "h1")}

    # --- 2. the metastable alloy: Gauss-Newton with finite differences, runs in parallel
    d, c = HK.FEMNCOCR_LPBF, HK.FEMNCOCR_FLOW
    l1 = HK.femncocr_lpbf_two_point(1.0, E_MPA)
    ef = np.linspace(0, 0.2, 4001)
    ep_f = np.interp([d["f_mid"], d["f"]], l1.fraction(ef), ef)                 # plastic strains of the two EBSD points
    e, sig = np.array(c["eps_p"]), np.array(c["sigma"])
    names, x = ["s0", "st0", "h_slip", "h_trans"], np.array([186.0, 185.0, 400.0, 600.0])
    make = lambda x: base_law(f0=d["f0"], **slip, **dict(zip(names, map(float, x))))
    f_exp, reach = np.array([d["f_mid"], d["f"]]), np.array([10.0, 12.0, 150.0, 250.0])      # largest step of a pass

    def resid(r):
        at = curve(r)
        return np.r_[(at(e, 1) / sig - 1) / 0.01, np.log(at(ep_f, 2) / f_exp) / 0.025]      # 2.5 % of the HCP weigh as 1 % of stress

    dx, lam = np.array([2.0, 2.0, 40.0, 40.0]), 1e-3
    best = None
    for it in range(12):
        runs = list(pool.map(_run, [(make(x), {})] + [(make(x + dx * (np.arange(4) == k)), {}) for k in range(4)]))
        r0 = resid(runs[0])
        cost = float(r0 @ r0)
        print(f"metastable alloy, pass {it}: {dict(zip(names, np.round(x, 1)))}, cost {cost:.2f}, HCP "
              f"{np.round(100 * curve(runs[0])(ep_f, 2), 2)} %, stress error {np.round(r0[:-2], 1)} %, {time.time() - t0:.0f} s", flush=True)
        if best is None or cost < best[0]:
            improved = best is None or cost < 0.95 * best[0]
            best = (cost, x.copy(), r0, runs[0])
            if not improved:
                break
            J = np.stack([(resid(q) - r0) / dx[k] for k, q in enumerate(runs[1:])], 1)
        else:
            reach = 0.4 * reach
        A = J.T @ J
        full = -np.linalg.solve(A + lam * np.diag(np.diag(A)), J.T @ best[2])
        x = np.maximum(best[1] + full / max(1.0, np.abs(full / reach).max()), [50, 50, 0, 0])
    cost, x, r0, r = best
    out = dict(elastic_MPa=elastic().tolist(), m=M_RATE, stable=stable, slip=slip, fit=dict(zip(names, map(float, x))),
               f0=d["f0"], stress_error_percent=r0[:-2].tolist(), hcp=curve(r)(ep_f, 2).tolist(), eps_p_hcp=ep_f.tolist(),
               columns=["strain", "stress", "hcp", "slip", "mean_stress"], curve=r.tolist(), seconds=time.time() - t0)
    json.dump(out, open(STORE, "w"), indent=1)
    print("wrote", STORE)


def fitted_law(**kw):
    d = json.load(open(STORE))
    return base_law(**{**d["slip"], **d["fit"], "f0": d["f0"], **kw})


def state(lode, eta, eps_end=0.10, n=10, n_grains=100, seed=0, step=0.005, law=None):
    """The polycrystal of :func:`tension` strained along a fixed Lode angle [deg] of the strain (0 tension,
    30 shear, 60 compression) at a stress triaxiality near ``eta``: columns plastic strain, HCP."""
    law = fitted_law() if law is None else law
    mesh = mask_to_mesh(np.ones((n,) * 3, bool), (0, 0, 0), 1.0, periodic=(True,) * 3)
    grain = voronoi_periodic(n, n_grains, seed)[tuple(mesh.cell_data["ijk"].T)]
    md = CrystalSolid(mesh, law, FF.random_rotations(n_grains, seed=seed + 100), grain)
    md.fix([0], (0, 1, 2))
    e = np.cos(np.radians(lode) + np.array([-2, 2, 0]) * np.pi / 3)              # von Mises strain 1, largest along z
    K, G = law.isotropic()
    dV = (1 + law.e_n) * (1 + law.e_t) ** 2 - 1
    eps, h, q, f, rows = 0.0, 0.0005, 0.0, law.f0, [(0.0, law.f0)]
    while eps < eps_end - 1e-12:
        h = min(h, eps_end - eps)
        eps += h
        tr = eta * q / K + dV * (f - law.f0)
        md.set_mean_strain(np.r_[e * eps + tr / 3, 0, 0, 0])
        md.solve(1, dt=h, tol=1e-4)
        q, f = float(C.von_mises(md.stress().mean((0, 1)))), float(md.hcp_fraction().mean())
        rows.append((max(eps - q / (3 * G), 0.0), f))
        h = min(h * 1.35, step)
    return np.array(rows)


STATES = {"tension": (0.0, 1 / 3), "shear": (30.0, 0.0), "hinge": (43.0, -0.19), "compression": (60.0, -1 / 3)}


def _state(a):
    return state(*a[0], **a[1])


def states():
    """How much slower HCP forms in other stress states than in tension: the factor s for which
    f(strain) = f_tension(s x strain), averaged over 2-9 % plastic strain and three grain sets."""
    todo = [(v, dict(seed=s)) for s in range(3) for v in STATES.values()]
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 4))) as pool:
        runs = list(pool.map(_state, todo))
    d = json.load(open(STORE))
    d["states"] = {}
    ep = np.linspace(0.02, 0.09, 15)
    for k, name in enumerate(STATES):
        s = []
        for i in range(3):
            t, r = runs[4 * i], runs[4 * i + k]
            s.append(np.interp(np.interp(ep, r[:, 0], r[:, 1]), t[:, 1], t[:, 0]) / ep)
        s = np.array(s)
        f = np.mean([np.interp([0.01, 0.02, 0.05, 0.09], runs[4 * i + k][:, 0], runs[4 * i + k][:, 1]) for i in range(3)], axis=0)
        d["states"][name] = dict(lode_deg=STATES[name][0], triaxiality=STATES[name][1], s=float(s.mean()),
                                 s_range=[float(s.min()), float(s.max())], hcp_at_1_2_5_9_percent=f.tolist())
        print(name, d["states"][name])
    json.dump(d, open(STORE, "w"), indent=1)


def stress_state_factor():
    s = json.load(open(STORE))["states"]
    k = ["tension", "shear", "hinge", "compression"]
    return HK.TabulatedStressState([s[v]["lode_deg"] for v in k], [s[v]["s"] for v in k])


def check():
    law = fitted_law()
    cases = dict(seed1=dict(seed=1), seed2=dict(seed=2), fine=dict(n=20), half_steps=dict(step=0.002),
                 compression=dict(sign=-1.0))
    with ProcessPoolExecutor(4) as pool:
        runs = dict(zip(cases, pool.map(_run, [(law, kw) for kw in cases.values()])))
    d = json.load(open(STORE))
    d["checks"] = {}
    for k, r in {"fit": np.array(d["curve"]), **runs}.items():
        at = curve(r)
        v = dict(stress={str(e): float(at(e, 1)) for e in (0.0, 0.02, 0.05, 0.1, 0.19)},
                 hcp={str(e): float(at(e, 2)) for e in (0.01, 0.02, 0.05, 0.1, 0.19)})
        d["checks"][k] = v
        print(f"{k:12s} stress", {a: round(b, 1) for a, b in v["stress"].items()}, "HCP %",
              {a: round(100 * b, 2) for a, b in v["hcp"].items()})
        if k == "compression":
            d["curve_compression"] = r.tolist()
    json.dump(d, open(STORE, "w"), indent=1)


if __name__ == "__main__":
    dict(fit=fit, check=check, states=states)[sys.argv[1]]()
