"""How much of a validation keyhole's vapour could push another wall (v1.1 diagnosis, step 2g).

On the centreline sections (x-z) that keyhole_ti64.py saves every microsecond, over the
second half of the track: from each wall point below the original surface within three beam
radii of the axis, a jet along the outward normal of the once-smoothed fill, weighted by the
recoil 0.54 p_sat at the section's cell temperature (points under 1 kPa skipped). The share of
that recoil whose jet meets metal again (after more than 1.5 cells) is the share the vapour
jets of tpmsfem.process.keyhole.VapourJets could put on another wall in this plane; the rest
leaves the keyhole. The side walls, which face each other across the track, are not in this
plane. A slot 8 cells wide and 25 deep gives 0.53 (its side walls 1, its bottom 0).

    python tools/lbm/keyhole_jets_reach.py tools/lbm/keyhole_runs/T2_dx2.5um_sTx_f32.json [...]
"""
import json
import os
import sys

import numpy as np
from scipy.ndimage import map_coordinates

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "zenodo"))
from stored import stored  # noqa: E402

T_BOIL_K, L_V, M_MOL = 3560.0, 9.255e6, 0.048          # Gan et al. Ti-6Al-4V, as the runs use


def recoil(T):
    Tk = np.maximum(T + 273.15, 300.0)
    return 0.54 * 101325.0 * np.exp(np.minimum(L_V * M_MOL / 8.314462618 * (1 / T_BOIL_K - 1 / Tk), 50.0))


def smooth(a):
    for ax in range(2):
        n = a.shape[ax]
        lo = np.take(a, np.r_[0, np.arange(n - 1)], axis=ax)
        hi = np.take(a, np.r_[np.arange(1, n), n - 1], axis=ax)
        a = 0.25 * (lo + 2 * a + hi)
    return a


def reach(f, T, ib, ks, half):
    """Recoil-weighted share of jets from the wall points of section ``f`` (fill, x-z) within
    ``half`` cells of column ``ib`` and below height ``ks`` that meet metal again."""
    gx, gz = np.gradient(f)
    tot = hit = 0.0
    for a in range(1, f.shape[0] - 1):
        if abs(a + 0.5 - ib) > half:
            continue
        for b in range(1, f.shape[1] - 1):
            if not (0.15 < f[a, b] < 0.85) or b + 0.5 > ks:
                continue
            g = np.hypot(gx[a, b], gz[a, b])
            F = recoil(T[a, b])
            if g < 1e-6 or F < 1e3:
                continue
            ux, uz = -gx[a, b] / g, -gz[a, b] / g          # out of the metal
            tot += F
            px, pz, left = float(a), float(b), False
            for _ in range(4 * sum(f.shape)):
                px += 0.5 * ux
                pz += 0.5 * uz
                if px < 0 or px > f.shape[0] - 1 or pz < 0 or pz > f.shape[1] - 1:
                    break
                v = map_coordinates(f, [[px], [pz]], order=1)[0]
                if not left:
                    left = v < 0.5
                elif v >= 0.5:
                    if np.hypot(px - a, pz - b) > 1.5:
                        hit += F
                    break
    return hit / tot if tot > 0 else float("nan")


def run(path):
    d = json.load(open(path))
    z = np.load(stored(path.replace(".json", "_sections.npz")))
    dx, zs, r0 = d["dx"], d["z_surface"], d["r0"]
    log = d["log"]
    tl = np.array([r["t"] for r in log])
    xl = np.array([np.nan if r.get("x_l") is None else r["x_l"] for r in log])
    x0, x1 = np.nanmin(xl), np.nanmax(xl)
    rows = []
    for s, t in enumerate(z["t"]):
        i = int(np.argmin(abs(tl - t)))
        if not np.isfinite(xl[i]) or xl[i] < x0 + 0.5 * (x1 - x0):
            continue
        f = smooth(np.nan_to_num(z["fill"][s].astype(float)))
        T = np.nan_to_num(z["T"][s].astype(float), nan=25.0)
        rows.append((float(t), log[i]["depth"], reach(f, T, xl[i] / dx, zs / dx, 3 * r0 / dx)))
    r = np.array(rows)
    out = dict(run=path.split("/")[-1], sections=len(r), depth_um=1e6 * float(r[:, 1].mean()),
               reach_mean=float(np.nanmean(r[:, 2])), reach_min=float(np.nanmin(r[:, 2])),
               reach_max=float(np.nanmax(r[:, 2])))
    print(f"{out['run']}: {out['sections']} sections, depth {out['depth_um']:.1f} um, share of the recoil whose "
          f"jet reaches another wall {out['reach_mean']:.2f} ({out['reach_min']:.2f}-{out['reach_max']:.2f})")
    return out


if __name__ == "__main__":
    res = [run(p) for p in sys.argv[1:]]
    json.dump(res, open("tools/lbm/keyhole_runs/jets_reach.json", "w"), indent=1)
