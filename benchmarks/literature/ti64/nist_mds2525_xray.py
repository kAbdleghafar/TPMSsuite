"""Keyhole depth versus time from the X-ray frames in NIST's AM Bench 2022 Ti-6Al-4V record
(mds2-2525; Simonds et al., doi:10.18434/mds2-2525).

The record's "processed" archives (scan: 186 frames, Frame_075-260; spot: 151 frames,
Frame_080-230) are MATLAB figures: the X-ray image in a top panel with axes in um, the absorptance
trace below. This script reads the image inside the top panel's box and measures the keyhole:

1. Scale. From the tick labels of each figure (constants below; the scan figure 0.598 px/um in
   x and 0.600 px/um in y, the spot figure 1.412 and 1.410 px/um).
2. Surface. A line fitted (robustly, 5 passes of 3-sigma rejection) to the darkest pixel of each
   column of a temporal median image: over frames with the laser on for the scan (the moving
   keyhole drops out of the median), over frames after solidification for the spot (its keyhole
   does not move, so it would stay in a median of laser-on frames).
3. Keyhole. The vapour is bright in these images. Pixels brighter than the frame's median by THR
   grey levels (default 30), below the line, closed (2 px) and opened (1 px). Of the connected
   regions, those that reach within 25 um of the line (open to the surface); the deepest one.
4. Depth. Its maximum distance from the line, perpendicular to it, in um. Frames are 20 us apart
   (the scan's keyhole tip moves at 0.71 m/s through them, the nominal speed 0.7 m/s).

    python -I benchmarks/literature/ti64/nist_mds2525_xray.py scan DIR [THR] > z200_depth.csv
    python -I benchmarks/literature/ti64/nist_mds2525_xray.py spot DIR [THR] > spot_depth.csv

DIR holds the extracted Frame_NNN.png files. The archives (40-210 MB) are not kept in the repo.
Results are in properties.json ("keyhole_xray_nist_mds2525") and README.md. This is simple
thresholding: it finds the bright core of the keyhole and can miss a faint tip, so the depths
are a lower bound with an uncertainty of a few um (the result moves < 2 um for THR 25-40).
"""
import glob
import os
import re
import sys

import numpy as np

FRAME_US = 20.0
# per figure: the box inside the top panel (rows r0:r1, cols c0:c1 of the PNG), the axis scale
# (px per um) and the PNG column / row of x = 0 and y = 0, and the frames for the surface median
FIGURES = {
    "scan": dict(box=(86, 316, 186, 1281), sx=(1261 - 304) / 1600.0, x0=184.4, sy=0.6, y0=85.0,
                 line_frames=(120, 260)),
    "spot": dict(box=(116, 876, 404, 1063), sx=(967.1 - 402.4) / 400.0, x0=402.4,
                 sy=(819.0 - 114.2) / 500.0, y0=114.2, line_frames=(200, 231)),
}


def frames(d):
    out = {}
    for f in glob.glob(os.path.join(d, "Frame_*.png")):
        m = re.search(r"Frame_(\d+)\.png$", f)
        if m:
            out[int(m.group(1))] = f
    return dict(sorted(out.items()))


def gray(path, box):
    from PIL import Image
    r0, r1, c0, c1 = box
    return np.asarray(Image.open(path).convert("L"), float)[r0:r1, c0:c1]


def surface_line(images):
    """row = a col + b fitted to the darkest pixel per column of the temporal median."""
    g = np.median(np.array(images), axis=0)
    rows = np.argmin(g, axis=0).astype(float)
    cols = np.arange(g.shape[1], dtype=float)
    ok = np.ones_like(rows, bool)
    for _ in range(5):
        a, b = np.polyfit(cols[ok], rows[ok], 1)
        res = rows - (a * cols + b)
        ok = np.abs(res) < 3 * max(np.std(res[ok]), 0.5)
    return a, b, float(ok.mean())


def keyhole_depth(g, a, b, fig, thr=30.0, touch_um=25.0, min_px=15):
    """(depth um, x of the deepest point um) of the keyhole in one frame, or (nan, nan)."""
    from scipy import ndimage as ndi
    sx, sy = fig["sx"], fig["sy"]
    cos = np.cos(np.arctan(a * sx / sy))
    rr, cc = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    m = ndi.binary_closing(g > np.median(g) + thr, iterations=2) & (rr > a * cc + b + 2)
    m = ndi.binary_opening(m, iterations=1)
    lab, k = ndi.label(m)
    best = (np.nan, np.nan)
    for i in range(1, k + 1):
        r, c = np.nonzero(lab == i)
        if r.size < min_px:
            continue
        d = r - (a * c + b)                                   # rows below the line
        if d.min() / sy > touch_um:
            continue
        depth = d.max() / sy * cos
        if not depth <= best[0]:
            best = (depth, (c[np.argmax(d)] + fig["box"][2] - fig["x0"]) / sx)
    return best


def measure(case, d, thr=30.0):
    """Rows (frame, depth um, x_tip um) over all frames, and the surface line."""
    fig = FIGURES[case]
    fr = frames(d)
    lo, hi = fig["line_frames"]
    a, b, frac = surface_line([gray(fr[n], fig["box"]) for n in fr if lo <= n < hi][::3])
    rows = [(n, *keyhole_depth(gray(p, fig["box"]), a, b, fig, thr)) for n, p in fr.items()]
    slope = float(np.degrees(np.arctan(a * fig["sx"] / fig["sy"])))
    return np.array(rows), dict(a=a, b=b, fraction_fitted=frac, slope_deg=slope)


def main(argv):
    case, d = argv[0], argv[1]
    thr = float(argv[2]) if len(argv) > 2 else 30.0
    rows, line = measure(case, d, thr)
    print(f"# {case}: surface line row = {line['a']:.5f} col + {line['b']:.2f} (box px), "
          f"slope {line['slope_deg']:.2f} deg, {line['fraction_fitted']:.2f} of columns; THR {thr:g}")
    print("frame,depth_um,x_tip_um")
    for n, dep, x in rows:
        print(f"{int(n)},{dep:.2f},{x:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
