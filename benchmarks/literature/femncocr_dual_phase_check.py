"""Level 2 against published tests of quenched, dual-phase Fe50Mn30Co10Cr10 in tension and in compression.

Tension: HCP 28 / 48 / 73 % at 0 / 10 / 30 % local strain (EBSD maps of Li, Raabe and co-workers, as reproduced in
Fig. 2.12 of the review by W. Li et al., par.nsf.gov/servlets/purl/10265822).
Compression, 0.001 1/s: 45 / 75 / about 80 % at 0 / 20 / 37 % strain (EBSD; Jain et al., Int. J. Plast. 166 (2023) 103633).
The two materials are different heats of nearly the same composition. They transform faster than the LPBF alloy that
Level 2 was fitted to, so st0 and h_trans are refitted to the tension data alone, and compression is then predicted
from its own starting HCP. The flow stress of the tested bars is not fitted; two values of s0 are tried instead.
The law is run with ``sat``, which stops the transformation at 100 %.

    python benchmarks/literature/femncocr_dual_phase_check.py       # ~8 min on 4 cores
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import femncocr_bar_test as B  # noqa: E402

STORE = os.path.join(HERE, "results", "femncocr_dual_phase_check.json")
F0_T, EP_T, HCP_T = 0.28, [0.10, 0.30], np.array([0.48, 0.73])
F0_C, EP_C, HCP_C = 0.45, [0.20, 0.37], np.array([0.75, 0.80])
LAW = B.CAL.fitted_law


def hcp(a):
    """HCP at plastic strains ``ep`` of a bar with starting fraction ``f0``."""
    s0, st0, h_trans, f0, sign, ep, seed, n, grains = a
    B.CAL.fitted_law = lambda **kw: LAW(**{**kw, "s0": s0, "st0": st0, "h_trans": h_trans, "f0": f0, "sat": 6.0})
    B.EP = ep
    r = B.bar("random", sign, seed, eps_end=max(ep) + 0.012, n=n, n_grains=grains, step=0.008)
    return [*np.interp(ep, r["strain_p"], r["hcp"]), max(r["grains"][-1])]


def main():
    law = LAW()
    cases = {s0: np.array([s0 + (68.0 if s0 == law.s0 else 48.0), 42.0]) for s0 in (law.s0, 0.6 * law.s0)}
    d = np.array([12.0, 25.0])
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 4))) as pool:
        for it in range(3):
            todo = [(s0, *q, F0_T, 1.0, EP_T, 0, 8, 64) for s0, p in cases.items() for q in (p, p + [d[0], 0], p + [0, d[1]])]
            f = np.array(list(pool.map(hcp, todo))).reshape(len(cases), 3, 3)
            for (s0, p), g in zip(list(cases.items()), f):
                print(f"iteration {it}: s0 {s0:.0f}, st0 {p[0]:.0f}, h_trans {p[1]:.0f}: HCP in tension {np.round(100 * g[0, :2], 1)}, highest grain {100 * g[0, 2]:.0f}", flush=True)
                if it < 2:
                    J = ((g[1:] - g[0])[:, :2] / d[:, None]).T
                    dp = np.linalg.solve(J, HCP_T - g[0, :2])
                    cases[s0] = p + dp * min(1.0, 1.0 / np.abs(dp / [20.0, 35.0]).max())
        todo = [(s0, *p, f0, sign, ep, seed, 9, 90) for s0, p in cases.items() for seed in (0, 1)
                for f0, sign, ep in ((F0_T, 1.0, EP_T), (F0_C, -1.0, EP_C), (F0_C, 1.0, EP_C))]
        f = np.array(list(pool.map(hcp, todo))).reshape(len(cases), 2, 3, 3)
    print(f"highest grain {100 * f[..., 2].max():.0f} %")
    assert f[..., 2].max() < 1.0, "a grain passed 100 % HCP: the constants are too soft"
    f = f[..., :2]
    out = dict(measured=dict(tension=[F0_T, *HCP_T], compression=[F0_C, *HCP_C]), plastic_strain=dict(tension=EP_T, compression=EP_C), cases=[])
    for (s0, p), g in zip(cases.items(), f):
        out["cases"].append(dict(s0=s0, st0=p[0], h_trans=p[1], tension_fit=g[:, 0].tolist(), compression=g[:, 1].tolist(),
                                 tension_same_start=g[:, 2].tolist()))
        print(f"s0 {s0:.0f}: tension {np.round(100 * g[:, 0], 1).tolist()} (measured {100 * HCP_T}); compression from 45 % "
              f"{np.round(100 * g[:, 1], 1).tolist()} (measured {100 * HCP_C}); tension from 45 % {np.round(100 * g[:, 2], 1).tolist()}")
    json.dump(out, open(STORE, "w"), indent=1)


if __name__ == "__main__":
    main()
