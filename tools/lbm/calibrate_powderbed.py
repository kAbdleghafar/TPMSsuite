"""Melt widths and depths of the heat-only powder-bed printer against 28 measured Ti-6Al-4V tracks.

Runs the kernels of ``print_gyroid_powderbed.py`` on the single tracks of Wang et al. (LLNL-JRNL-737675,
Table 1: 50 um of powder on a plate, 54 um beam) and compares the bead width at the plate surface and the depth.
Half of the tracks (every second one by energy per length) choose the three values, the other half test them:

    python tools/lbm/calibrate_powderbed.py --cpu                              # the calibrated values
    python tools/lbm/calibrate_powderbed.py --cpu --melt-spread 0 --absorptivity 0.38 --depth 28e-6   # the old ones
    python tools/lbm/calibrate_powderbed.py --cpu --track 210 1.5 38e-6        # another laser setting
    python tools/lbm/calibrate_powderbed.py --cpu --material 316L --absorptivity auto   # 316L, nothing fitted

``--material 316L`` runs the four 316L tracks without powder of PMC10890519 (Table 3, 100 um spot) with the values
fitted on Ti-6Al-4V: a blind test of the change of alloy.

``--cpu`` compiles the kernels with g++ (about 1-6 s per track); without it they run on CuPy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile

import numpy as np

from tpmsfem.process.powder import rain_powder, voxelise

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
DATA = os.path.join(ROOT, "benchmarks", "literature", "data", "wang2017_ti64_tracks.json")
DATA_316L = os.path.join(ROOT, "benchmarks", "literature", "data", "ss316l_bare_tracks.json")
R0_WANG = 27e-6


def printer():
    spec = importlib.util.spec_from_file_location("print_gyroid_powderbed", os.path.join(HERE, "print_gyroid_powderbed.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_tracks():
    """All tracks by energy per length, and the ids of the fitted half."""
    with open(DATA) as fh:
        rows = json.load(fh)["tracks"]
    rows.sort(key=lambda r: (r["P_W"] / r["v_mm_s"], r["P_W"]))
    return rows, {r["id"] for r in rows[::2]}


class SingleTrack:
    """One track through one layer of powder on a plate, with the kernels of the printer."""

    def __init__(self, tool, cp, dx=10e-6, layer=50e-6, length=300e-6, seed=3, material="Ti-6Al-4V", powder=True):
        self.cp, self.dx, self.length = cp, dx, length
        mod = cp.RawModule(code=tool._CUDA_SRC)
        self.k_calc, self.k_step, self.k_settle = (mod.get_function(k) for k in ("pb_calc_k", "pb_heat_step", "pb_settle"))
        th = tool.ALLOYS[material]["thermal"]().thermal
        tt, H = th.enthalpy_table(T_lo=-25.0, T_hi=8000.0, dT=1.0)
        self.tab = tuple(cp.asarray(np.asarray(a, np.float32)) for a in (H * 1e6, tt, th.conductivity(tt)))
        self.t0, self.ntab, self.Ts = float(tt[0]), len(tt), float(th.T_solidus)
        self.H25 = float(np.interp(25.0, tt, H * 1e6))
        rho_cp = th.rho * 1e12 * np.interp(tt, th.T, th.cp) * 1e-6
        self.dt = 0.8 * dx * dx / (6.0 * float((th.conductivity(tt) / rho_cp).max()))
        self.ev = tool.evaporation_constants(material)
        self.nl, self.ns = round(layer / dx), round(220e-6 / dx)
        self.nx, self.ny = round((length + 100e-6) / dx), round(300e-6 / dx)
        self.nz = self.ns + self.nl + 2
        spheres = rain_powder((0, self.nx * dx, 0, self.ny * dx), floor=0.0, layer=self.nl * dx, d50=28e-6, d_min=10e-6,
                              d_max=45e-6, seed=seed, patience=80)
        self.bed = voxelise(spheres, dx, (self.nx, self.ny, self.nl), sub=2) >= 0.45
        self.top = self.nl if powder else 0
        if not powder:
            self.bed[:] = False

    def run(self, P, v, r0, melt_spread, absorptivity, depth, powder_k=0.02, gas_k=0.001):
        """Bead width at the plate surface and melted depth [um], averaged along the middle of the track."""
        cp, f, dx, nx, ny, nz = self.cp, np.float32, self.dx, self.nx, self.ny, self.nz
        N, k_top = nx * ny * nz, self.ns + self.top - 1
        state = np.zeros((nx, ny, nz), np.int8)
        state[:, :, :self.ns] = 2
        state[:, :, self.ns:self.ns + self.nl][self.bed] = 1
        state = cp.asarray(state)
        T, H = cp.full(state.shape, 25.0, dtype=f), cp.full(state.shape, self.H25, dtype=f)
        T2, H2, kc, Tp = T.copy(), H.copy(), T.copy(), T.copy()
        HH, tt, kT = self.tab
        r2 = r0 ** 2 + melt_spread ** 2
        i32, block = np.int32, 256
        grid, cols = ((N + block - 1) // block,), ((nx * ny + block - 1) // block,)
        n = int(self.length / v / self.dt)
        for q in range(n + 80):
            self.k_calc(grid, (block,), (T, state, kT, f(self.t0), f(1.0), i32(self.ntab), f(powder_k), f(gas_k), kc, i32(N)))
            self.k_step(grid, (block,), (
                T, H, kc, state, HH, tt, i32(self.ntab), f(dx), f(self.dt), f(self.Ts), f(self.H25),
                f(50e-6 + v * (q + 0.5) * self.dt), f(0.5 * ny * dx), f(P * absorptivity if q < n else 0.0), f(1.0 / r2),
                f(2.0 / (np.pi * r2)), f(1.0 / depth), i32(k_top), f(0.4), f(25.0), *self.ev, H2, T2, Tp,
                i32(nx), i32(ny), i32(nz)))
            T, T2, H, H2 = T2, T, H2, H
            if q % 4 == 0:
                self.k_settle(cols, (block,), (state, H, T, Tp, f(self.Ts), i32(k_top), i32(nx), i32(ny), i32(nz)))
        melted = (Tp >= self.Ts) & (state == 2)
        mid = slice(round(140e-6 / dx), round(300e-6 / dx))
        m = np.asarray(melted.get() if hasattr(melted, "get") else melted)[mid]
        return (float(m[:, :, self.ns if self.top else self.ns - 1].sum(axis=1).mean() * dx * 1e6),
                float(m[:, :, :self.ns].sum(axis=2).max(axis=1).mean() * dx * 1e6))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--melt-spread", type=float, default=55e-6)
    ap.add_argument("--absorptivity", type=lambda q: q if q == "auto" else float(q), default=0.68,
                    help="a value, or 'auto': the measured law of the printer (0.66-0.70 on the 28 tracks)")
    ap.add_argument("--depth", type=float, default=60e-6)
    ap.add_argument("--track", type=float, nargs=3, metavar=("P", "V", "R0"), help="one track [W, m/s, m] instead")
    ap.add_argument("--material", choices=("Ti-6Al-4V", "316L"), default="Ti-6Al-4V")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.cpu:
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        import pathlib

        from cuda_on_cpu import fake_cupy
        cp = fake_cupy(pathlib.Path(tempfile.mkdtemp()))
    else:
        import cupy as cp
    steel = args.material == "316L"
    sim = SingleTrack(printer(), cp, material=args.material, powder=not steel or bool(args.track))
    law = printer().measured_absorptivity

    def par(P, v, r0):
        return args.melt_spread, law(P, v, r0, args.material) if args.absorptivity == "auto" else args.absorptivity, args.depth

    if args.track:
        w, d = sim.run(*args.track, *par(*args.track))
        print(f"bead width {w:.0f} um, depth {d:.0f} um")
        return
    if steel:
        with open(DATA_316L) as fh:
            data = json.load(fh)
        for t in data["tracks"]:
            laser = (t["P_W"], t["v_m_s"], 0.5e-6 * data["spot_um"])
            w, d = sim.run(*laser, *par(*laser))
            print(f"{t['id']:>4} {t['P_W']:4d} W {t['v_m_s']:5.2f} m/s  absorbed {par(*laser)[1]:.2f}  width {w:4.0f} "
                  f"({t['width_um']:3d} measured)  depth {d:4.0f} ({t['depth_um']:3d} measured) um", flush=True)
        return
    rows, fitted = load_tracks()
    ratio = {True: [], False: []}
    for r in rows:
        laser = (r["P_W"], r["v_mm_s"] * 1e-3, R0_WANG)
        w, d = sim.run(*laser, *par(*laser))
        fit = r["id"] in fitted
        ratio[fit].append((w / r["width_um"], d / r["depth_um"]))
        print(f"{r['id']:>4} {r['P_W']:4d} W {r['v_mm_s']:5d} mm/s  {'fit ' if fit else 'test'}  width {w:4.0f} ({r['width_um']:3d} "
              f"measured)  depth {d:4.0f} ({r['depth_um']:3d} measured) um", flush=True)
    for fit, name in ((True, "fitted"), (False, "test")):
        a = np.array(ratio[fit])
        print(f"{name:>6}: model / measured, mean and spread: width {a[:, 0].mean():.2f} +- {a[:, 0].std():.2f}, "
              f"depth {a[:, 1].mean():.2f} +- {a[:, 1].std():.2f}")


if __name__ == "__main__":
    main()
