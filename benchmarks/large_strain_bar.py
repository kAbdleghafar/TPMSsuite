"""Pulled bar against Considere's rule: the first test of the large-strain solver.

    python benchmarks/large_strain_bar.py --metal standin --n 5                 # 1 min
    python benchmarks/large_strain_bar.py --metal standin --n 5 --speed 1250    # the same at a quarter of the speed
    python benchmarks/large_strain_bar.py --metal standin --n 5 --slide         # ends free to thin: stays uniform

A 1 x 1 x 6 mm bar, one eighth modelled with ``n`` voxels per half width. Metals: ``li`` is the curve of Li et al. 2024, ``lpbf`` the
built-in Ti-6Al-4V. ``standin`` is NOT a measured curve: it is a Swift law from 750 MPa, made so that sigma / stretch peaks at
861 MPa and 15 % stretch. Runs are added to ``benchmarks/large_strain/bar.json``."""
import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from tpmsfem.fem.fracture import TI6AL4V_LI2024
from tpmsfem.fem.large_strain import considere, uniaxial_test
from tpmsfem.fem.materials import TI6AL4V_LPBF, FlowTable, Material

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "large_strain", "bar.json")


def standin(load=861.0, stretch=0.15, first=750.0, E=110_000.0):
    s = load * (1 + stretch)                                # true stress at the peak
    x = np.log(1 + stretch) - s / E                         # plastic strain there
    slope = s / (1 - s / E)                                 # d sigma / d eps_p where d sigma / d eps = sigma
    e0 = brentq(lambda a: s * (a / (x + a)) ** (slope * (x + a) / s) - first, 1e-3, 0.2)
    n = slope * (x + e0) / s
    ep = np.r_[0.0, np.geomspace(1e-3, 2.0, 200)]
    return Material("standin", E, 0.3, yield_stress=first, density=4.4e-9, flow=FlowTable(ep, s * ((ep + e0) / (x + e0)) ** n))


METALS = dict(li=TI6AL4V_LI2024, lpbf=replace(TI6AL4V_LPBF, density=4.43e-9), standin=standin())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", choices=METALS, default="standin")
    ap.add_argument("--n", type=int, default=5, help="voxels per half width (0.5 mm)")
    ap.add_argument("--half-length", type=float, default=3.0, help="[mm]")
    ap.add_argument("--speed", type=float, default=5000.0, help="speed of each end [mm/s]")
    ap.add_argument("--to", type=float, default=0.3, help="last stretch")
    ap.add_argument("--slide", action="store_true")
    ap.add_argument("--shapes", help="npz file for the deformed shapes")
    a = ap.parse_args()
    h, metal, t0, shapes = 0.5 / a.n, METALS[a.metal], time.time(), []
    solid = np.ones((a.n, a.n, int(round(a.half_length / h))), bool)
    r = uniaxial_test(solid, h, metal, a.to, speed=a.speed, symmetric=True, clamped=not a.slide, samples=120,
                      watch=lambda m: shapes.append((m.u.astype(np.float32), m.plastic_strain()[1].mean(axis=1).astype(np.float32))))
    m, s, e = r["model"], r["stress"], r["strain"]
    i, late, (load, at) = int(s.argmax()), e > 0.01, considere(metal)
    mid = m.mesh.points[:, 2] < 1e-9
    width = (m.mesh.points + m.u)[mid]
    out = dict(metal=a.metal, n=a.n, half_length_mm=a.half_length, speed_mm_s=a.speed, ends="slide" if a.slide else "clamped",
               peak_MPa=round(float(s[i]), 1), peak_stretch=round(float(e[i]), 4), theory_MPa=round(load, 1), theory_stretch=round(at, 4),
               end_MPa=round(float(s[-1]), 1), middle_width=round(float(width[:, 0].max() / 0.5), 3),
               imbalance=round(float(r["imbalance"][late].max()), 4), kinetic_share=round(float(r["kinetic_share"][late].max()), 5),
               steps=m.steps, seconds=round(time.time() - t0), stretch=np.round(e, 4).tolist(), stress_MPa=np.round(s, 2).tolist())
    runs = json.load(open(OUT)) if os.path.exists(OUT) else {}
    key = f"{a.metal}_n{a.n}_L{a.half_length:g}_v{a.speed:g}" + ("_slide" if a.slide else "")
    runs[key] = out
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(runs, f, indent=1)
    print(key, json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}))
    if a.shapes:
        np.savez_compressed(a.shapes, points=m.mesh.points, cells=m.mesh.cells, u=np.array([x[0] for x in shapes]),
                            ep=np.array([x[1] for x in shapes]), stretch=e, stress=s)


if __name__ == "__main__":
    main()
