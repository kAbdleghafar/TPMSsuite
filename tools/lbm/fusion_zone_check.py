"""Fusion zone of a finished track run (keyhole_ti64.py C5/C6/C10/C11) against Cook and Ritchie's
cross-sections (Opt. Laser Technol. 162 (2023) 109247, Table 1).

The run's ``_final.npz`` holds the peak temperature of every cell over the whole run (``T_peak``,
deg C) and the final metal (``fill``). For each cross-section (a plane x = const, one cell thick)
over the steady part of the track:

* final surface on the track centreline: the top of the metal column there (fill > 1/2 below,
  plus the fill of the partly filled cell on top), as Cook and Ritchie measure "from the final
  surface location (not the original plate level)". Only metal connected to the plate counts:
  spatter drops still in flight above the track are removed first;
* fusion depth: from that surface down to the bottom face of the lowest centreline cell whose peak
  temperature reached the liquidus (the run's property set: 1933 K for Mohr's set, Cook used
  1928 K); HAZ depth the same at 1280 K (their alpha+beta -> beta transition);
* fusion width: the span across the track of the columns whose top metal cell melted (Cook: the
  two points where the fusion boundary reaches the final surface); HAZ width the same at 1280 K.

The fusion depth below the original plate level is reported too. On a short simulated track the
melt carries metal backwards, so the second half can end below the plate level (and the first
half above it) where a long track would be nearly level; the two depths bracket that.

Steady part: from the middle of the track to 2 r0 before its end, where the laser stopped. The
verdict, fixed before the run: the mean fusion depth within +/- 20 % of the measured one. The
profile's change across the window is reported; more than 5 % of the mean means the pool had not
reached steady state, and the verdict is marked so.

    python tools/lbm/fusion_zone_check.py tools/lbm/keyhole_runs/C10_dx2.5um_sTx_vapAlloy_measured_kn0.5_f32.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "zenodo"))
from stored import stored  # noqa: E402

T_HAZ_K = 1280.0
K0 = 273.15


def column_surface(fill_col, dx):
    """Height of the final metal surface in a column: the top cell with fill > 1/2 plus the
    fill of the cell above it."""
    k = np.nonzero(fill_col > 0.5)[0]
    if k.size == 0:
        return np.nan, -1
    kt = int(k.max())
    above = float(fill_col[kt + 1]) if kt + 1 < fill_col.size else 0.0
    return (kt + 1 + min(max(above, 0.0), 1.0)) * dx, kt


def section(fill, T_peak, i, j, dx, T_C):
    """Depth from the final surface on the centreline column j and width at the surface of the
    zone that reached T_C, in the section x = cell i. Returns (depth, width, surface) [m]."""
    surf, kt = column_surface(fill[i, j], dx)
    if kt < 0:
        return np.nan, np.nan, np.nan
    hot = np.nonzero((T_peak[i, j, :kt + 1] >= T_C) & (fill[i, j, :kt + 1] > 0.5))[0]
    depth = surf - hot.min() * dx if hot.size else 0.0
    # width: columns whose top metal cell reached T_C, contiguous around the centreline
    ny = fill.shape[1]
    top_hot = np.zeros(ny, bool)
    for jj in range(ny):
        s, k = column_surface(fill[i, jj], dx)
        if k >= 0:
            top_hot[jj] = T_peak[i, jj, k] >= T_C
    if not top_hot[j]:
        return depth, 0.0, surf
    a = b = j
    while a - 1 >= 0 and top_hot[a - 1]:
        a -= 1
    while b + 1 < ny and top_hot[b + 1]:
        b += 1
    return depth, (b - a + 1) * dx, surf


def plate_metal(fill):
    """``fill`` with metal not connected to the plate (drops in flight) set to 0: the cells with
    fill > 1/2 face-connected to the plate's bottom metal layer (z cell 1), and the partly filled
    cells next to them."""
    lab, _ = ndimage.label(fill > 0.5)
    keep = np.unique(lab[:, :, 1])
    keep = keep[keep > 0]
    plate = np.isin(lab, keep)
    return np.where(ndimage.binary_dilation(plate), fill, 0.0).astype(np.float32), int((lab > 0).sum() - plate.sum())


def check(run, final):
    dx = run["dx"]
    fill, floating = plate_metal(np.asarray(final["fill"], np.float32))
    T_peak = np.asarray(final["T_peak"], np.float32)
    x0, x1, r0 = run["x_start"], run["x_end"], run["r0"]
    lo, hi = 0.5 * (x0 + x1), x1 - 2.0 * r0
    xs = (np.arange(fill.shape[0]) + 0.5) * dx
    idx = np.nonzero((xs >= lo) & (xs <= hi))[0]
    j = int(np.argmin(np.abs((np.arange(fill.shape[1]) + 0.5) * dx - run["y"])))
    T_l = run["T_liquidus_K"] - K0
    T_h = run.get("T_haz_K", T_HAZ_K) - K0
    rows = []
    for i in idx:
        fd, fw, surf = section(fill, T_peak, i, j, dx, T_l)
        hd, hw, _ = section(fill, T_peak, i, j, dx, T_h)
        rows.append((xs[i], fd, fw, hd, hw, surf - run["z_surface"]))
    a = np.array(rows)
    out = dict(case=run["case"], window_x_um=[lo * 1e6, hi * 1e6], sections=int(len(a)), dx_um=dx * 1e6,
               T_liquidus_K=run["T_liquidus_K"], T_haz_K=run.get("T_haz_K", T_HAZ_K),
               floating_metal_cells=floating)
    if len(a) == 0:
        out["note"] = "no sections in the steady window"
        return out
    for n, c, key in (("fusion_depth", 1, "measured_fusion_depth"), ("fusion_width", 2, "measured_fusion_width"),
                      ("haz_depth", 3, "measured_haz_depth"), ("haz_width", 4, "measured_haz_width")):
        v = a[:, c]
        m = run.get(key)
        r = dict(mean_um=float(np.mean(v) * 1e6), sd_um=float(np.std(v) * 1e6),
                 measured_um=None if m is None else m * 1e6)
        if m:
            r["error"] = float(np.mean(v) / m - 1.0)
        out[n] = r
    out["surface_rise_um"] = float(np.mean(a[:, 5]) * 1e6)     # final surface above the original plate
    out["fusion_depth_below_plate_um"] = float(np.mean(a[:, 1] - a[:, 5]) * 1e6)
    fd = a[:, 1]
    if len(a) > 2:
        slope = np.polyfit(a[:, 0], fd, 1)[0]                   # m per m
        change = slope * (a[-1, 0] - a[0, 0])
        out["fusion_depth_change_across_window_um"] = float(change * 1e6)
        out["steady"] = bool(abs(change) <= 0.05 * np.mean(fd))
    else:
        out["steady"] = None
    e = out["fusion_depth"].get("error")
    if e is not None:
        out["fusion_depth_pass"] = abs(e) <= 0.20
    out["profile"] = dict(x_um=(a[:, 0] * 1e6).round(2).tolist(), fusion_depth_um=(a[:, 1] * 1e6).round(2).tolist(),
                          fusion_width_um=(a[:, 2] * 1e6).round(2).tolist())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    run = json.load(open(a.run))
    if "measured_fusion_depth" not in run:
        sys.exit(f"{a.run}: not a fusion-zone case (no measured_fusion_depth)")
    npz = stored(a.run[:-len(".json")] + "_final.npz")
    if not os.path.exists(npz):
        sys.exit(f"{npz} is missing: the run has not finished")
    r = check(run, np.load(npz))
    print(f"{r['case']}: {r['sections']} sections at x = {r['window_x_um'][0]:.0f}-{r['window_x_um'][1]:.0f} um, "
          f"liquidus {r['T_liquidus_K']:g} K, HAZ {r['T_haz_K']:g} K")
    for n in ("fusion_depth", "fusion_width", "haz_depth", "haz_width"):
        x = r.get(n)
        if x:
            err = f", error {x['error']:+.0%}" if "error" in x else ""
            print(f"  {n:13s} {x['mean_um']:6.1f} +/- {x['sd_um']:4.1f} um (measured {x['measured_um']:.1f}{err})")
    if "fusion_depth_change_across_window_um" in r:
        print(f"  fusion depth changes by {r['fusion_depth_change_across_window_um']:+.1f} um across the window "
              f"(steady: {r['steady']}); final surface {r['surface_rise_um']:+.1f} um from the plate, "
              f"fusion depth below the plate {r['fusion_depth_below_plate_um']:.1f} um")
    if "fusion_depth_pass" in r:
        print(f"  verdict (+/-20 % on the fusion depth): {'pass' if r['fusion_depth_pass'] else 'fail'}"
              + ("" if r["steady"] else " (pool not steady: provisional)"))
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
