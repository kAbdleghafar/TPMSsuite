"""Compare a stationary-spot run (keyhole_ti64.py NSPOT) with NIST mds2-2525's measured windows.

The measured values are in the run's JSON (``measured_windows``, from keyhole_ti64.SPOT):
absorptance 0.323 +/- 0.026 at 0-0.7 ms (flat surface, before the keyhole opens), 0.652 +/- 0.063
at 1.5-2.0 ms; keyhole open from 0.85 ms; X-ray depth 80 +/- 24 um at 0.92-1.48 ms and
116 +/- 25 um at 1.5-2.0 ms (benchmarks/literature/ti64/nist_mds2525_xray.py, the deepest bright
pixel below the original surface; a lower bound by a few um).

For each window: the run's mean and standard deviation of the absorbed fraction and the keyhole
depth over its diagnostics rows. The verdicts, fixed before the run: absorption within the
measurement's standard deviation (late window; the flat window is not a test, since --props
measured takes A0 = 0.323 from it), depth within +/- 20 % of the measured mean (the rule of the
scan cases). Onset: the first time the depth reaches r0 / 2 and the first time the absorbed
fraction crosses halfway from 0.323 to 0.652, against the measured 0.85 ms.

    python tools/lbm/nist_spot_check.py tools/lbm/keyhole_runs/NSPOT_dx2.5um_sTx_vapAlloy_measured_kn0.5_f32.json
    python tools/lbm/nist_spot_check.py RUN.json --out tools/lbm/keyhole_runs/nist_spot_check.json
"""
import argparse
import json
import sys

import numpy as np


def window(t, y, lo, hi):
    """Mean, sd and count of y over lo <= t <= hi (finite values)."""
    m = (t >= lo) & (t <= hi) & np.isfinite(y)
    if not m.any():
        return dict(mean=None, sd=None, n=0)
    return dict(mean=float(np.mean(y[m])), sd=float(np.std(y[m])), n=int(m.sum()))


def first_time(t, ok):
    i = np.nonzero(ok)[0]
    return float(t[i[0]]) if i.size else None


def check(run):
    log = [r for r in run["log"] if r.get("laser_on")]
    if not log:
        raise ValueError("no laser-on rows in the run")
    w = run["measured_windows"]
    t = np.array([r["t"] for r in log]) * 1e3                        # ms
    depth = np.array([r.get("depth", np.nan) for r in log]) * 1e6    # um
    ab = np.array([r.get("ray_absorbed", np.nan) for r in log])
    out = dict(case=run.get("case"), t_end_ms=float(t[-1]), finished=bool(run.get("finished")))
    fa = w["flat_absorptance"]
    out["flat"] = dict(measured=dict(eta=fa["eta"], sd=fa["sd"]), absorbed=window(t, ab, *fa["t_ms"]),
                       depth_um=window(t, depth, *fa["t_ms"]), t_ms=fa["t_ms"])
    for k in ("early", "late"):
        m = w[k]
        r = dict(t_ms=m["t_ms"], measured=dict(depth_um=m["depth_um"], sd=m["sd"]),
                 depth_um=window(t, depth, *m["t_ms"]), absorbed=window(t, ab, *m["t_ms"]))
        d = r["depth_um"]["mean"]
        if d is not None:
            r["depth_error"] = d / m["depth_um"] - 1.0
            r["depth_pass"] = abs(r["depth_error"]) <= 0.20
        if "eta" in m:
            r["measured"].update(eta=m["eta"], eta_sd=m["eta_sd"])
            a = r["absorbed"]["mean"]
            if a is not None:
                r["absorbed_error"] = a - m["eta"]
                r["absorbed_pass"] = abs(r["absorbed_error"]) <= m["eta_sd"]
        out[k] = r
    # descriptive, not a verdict: the late window as the X-ray camera saw it, one frame every 20 us
    # (measured: 25 frames, depth 33-151 um), against the run's fluctuation
    lo, hi = w["late"]["t_ms"]
    frames = np.arange(lo, hi + 1e-9, 0.020)
    m = (t >= lo) & (t <= hi) & np.isfinite(depth)
    if m.sum() > 1:
        d20 = np.interp(frames, t[m], depth[m])
        out["late"]["camera"] = dict(frames=int(frames.size), depth_min_um=float(d20.min()),
                                     depth_max_um=float(d20.max()), depth_mean_um=float(d20.mean()),
                                     depth_sd_um=float(d20.std()),
                                     share_below_33um=float(np.mean(depth[m] < 33.0)),
                                     measured_range_um=[33.0, 151.0])
    half = 0.5 * (fa["eta"] + w["late"]["eta"])
    out["onset_ms"] = dict(measured=w["keyhole_onset_ms"],
                           depth_half_r0=first_time(t, depth >= 0.5 * run["r0"] * 1e6),
                           absorbed_halfway=first_time(t, ab >= half), halfway=half)
    if t[-1] < w["late"]["t_ms"][1] - 0.01:
        out["note"] = f"the run reaches {t[-1]:.2f} ms of the 2.0 ms dwell: the late window is incomplete"
    return out


def fmt(x, f="{:.3g}"):
    return "-" if x is None else f.format(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    run = json.load(open(a.run))
    if "measured_windows" not in run:
        sys.exit(f"{a.run}: not a stationary-spot run (no measured_windows)")
    r = check(run)
    print(f"{r['case']}: laser on to {r['t_end_ms']:.3f} ms, finished {r['finished']}")
    f = r["flat"]
    print(f"  0-0.7 ms   absorbed {fmt(f['absorbed']['mean'])} +/- {fmt(f['absorbed']['sd'])} "
          f"(measured {f['measured']['eta']} +/- {f['measured']['sd']}; A0 taken from it: not a test), "
          f"depth {fmt(f['depth_um']['mean'], '{:.1f}')} um")
    for k in ("early", "late"):
        x = r[k]
        line = (f"  {x['t_ms'][0]:.2f}-{x['t_ms'][1]:.2f} ms depth {fmt(x['depth_um']['mean'], '{:.1f}')} +/- "
                f"{fmt(x['depth_um']['sd'], '{:.1f}')} um (measured {x['measured']['depth_um']:g} +/- "
                f"{x['measured']['sd']:g}; error {fmt(x.get('depth_error'), '{:+.0%}')}, "
                f"pass {x.get('depth_pass')})  absorbed {fmt(x['absorbed']['mean'])} +/- {fmt(x['absorbed']['sd'])}")
        if "eta" in x["measured"]:
            line += (f" (measured {x['measured']['eta']} +/- {x['measured']['eta_sd']}; "
                     f"error {fmt(x.get('absorbed_error'), '{:+.3f}')}, pass {x.get('absorbed_pass')})")
        print(line)
    c = r["late"].get("camera")
    if c:
        print(f"  1.50-2.00 ms sampled every 20 us like the camera ({c['frames']} frames): depth "
              f"{c['depth_min_um']:.0f}-{c['depth_max_um']:.0f} um (measured 33-151), mean {c['depth_mean_um']:.1f} "
              f"+/- {c['depth_sd_um']:.1f}; below 33 um {c['share_below_33um']:.0%} of the time")
    o = r["onset_ms"]
    print(f"  keyhole onset: depth r0/2 at {fmt(o['depth_half_r0'])} ms, absorbed {o['halfway']:.3f} at "
          f"{fmt(o['absorbed_halfway'])} ms (measured {o['measured']} ms)")
    if "note" in r:
        print("  note:", r["note"])
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
