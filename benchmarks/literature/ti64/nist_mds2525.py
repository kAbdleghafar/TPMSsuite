"""Absorptance of Ti-6Al-4V from NIST's AM Bench 2022 challenge data (mds2-2525; Simonds et al.,
doi:10.18434/mds2-2525): integrating-sphere absorptance at 40 ns, simultaneous with X-ray
imaging (APS 32-ID-B), 1070 nm, 1/e^2 diameter 122.5 +/- 3.0 um at the sample, 7 deg incidence,
argon, bare SRM 654b plate.

    python benchmarks/literature/ti64/nist_mds2525.py DIR

reads the two calibrated CSVs from DIR (download them from the record:
"Spot on Bare Metal_Calibrated Absorption Data.csv", "Scan on Bare Metal_Calibrated Absorption
Data.csv"; spaces or underscores in the names) and prints the window means stored in
properties.json ("absorptance_nist_mds2525"). The CSVs are not kept in the repo (13 MB).
"""
import glob
import os
import sys

import numpy as np


def read(path):
    import pandas as pd
    d = pd.read_csv(path, na_values=["--"])
    return d.Time.values, d.InputLaser.values, d.AbsoluteAbsorption.values, d.RelativeAbsorption.values


def laser_window(t, L, k=250):
    """Laser on: the 10 us running mean of InputLaser above half its 99th percentile."""
    Ls = np.convolve(L, np.ones(k) / k, "same")
    on = Ls > 0.5 * np.percentile(Ls, 99)
    return t[on][0], t[on][-1]


def summary(path, windows):
    t, L, A, R = read(path)
    t0, t1 = laser_window(t, L)
    on = (t >= t0) & (t <= t1)
    P_rel = float(np.nanmedian((A / R)[on & (np.abs(R) > 5)]) * 100.0)      # W, AbsoluteAbsorption / Relative
    out = dict(laser_on_ms=round((t1 - t0) * 1e3, 3), P_W_from_columns=round(P_rel, 1),
               InputLaser_median=round(float(np.median(L[on])), 1))
    for name, (a, b) in windows.items():
        m = (t >= t0 + a) & (t < t0 + b)
        out[name] = dict(window_us=[a * 1e6, b * 1e6], mean=round(float(np.nanmean(R[m])) / 100, 3),
                         sd=round(float(np.nanstd(R[m])) / 100, 3))
    return out


def find(d, stem):
    hits = [p for p in glob.glob(os.path.join(d, "*.csv")) if os.path.basename(p).replace(" ", "_").startswith(stem)]
    if not hits:
        sys.exit(f"no {stem}*.csv in {d}")
    return hits[0]


def main(d):
    spot = summary(find(d, "Spot_on_Bare_Metal_Calibrated"),
                   dict(pre_keyhole=(0.0, 700e-6), keyhole_late=(1.5e-3, 2.0e-3)))
    scan = summary(find(d, "Scan_on_Bare_Metal_Calibrated"),
                   dict(transient_peak=(100e-6, 300e-6), steady=(500e-6, 1.9e-3)))
    print("spot (stationary ~2 ms):", spot)
    print("scan (0.7 m/s):", scan)
    return spot, scan


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
