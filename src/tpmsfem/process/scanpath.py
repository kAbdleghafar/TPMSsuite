"""LPBF scan paths for one layer of an implicit part (e.g. a TPMS lattice slice).

The part is a signed-distance-like field ``f(x, y, z)`` (negative inside), as
:class:`tpmsfem.geometry.Field`. At build height ``z`` the layer is ``f(x, y, z) < 0``:
- contours follow the slice boundary, offset inward by ``contour_offset``
  (``f = -contour_offset``);
- hatch vectors fill the region further inside (``f < -hatch_offset``), on parallel lines
  ``hatch`` apart at ``angle_deg`` to x, alternating in direction;
- the laser jumps between vectors with the power off.

Units follow the melt-pool model: mm, mm/s, W.
"""
from __future__ import annotations

import numpy as np

from .meltpool import ScanVector


def slice_mask(field, z, x, y):
    """Solid cells of the layer at height ``z`` on the grid ``x`` x ``y`` (indexing ij)."""
    X, Y = np.meshgrid(x, y, indexing="ij")
    return np.asarray(field(X, Y, np.full_like(X, z))) < 0.0


def _polyline_vectors(pts, speed, power, seg):
    """Resample a polyline to segments of about ``seg`` and return scan vectors."""
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if d[-1] < seg:
        return []
    s = np.linspace(0.0, d[-1], max(int(np.ceil(d[-1] / seg)), 1) + 1)
    px, py = np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])
    return [ScanVector(px[i], py[i], px[i + 1], py[i + 1], speed, power) for i in range(len(s) - 1)]


def _trace_skeleton(sk):
    """Pixel polylines of a one-pixel-wide skeleton, split at its junctions: a list of (n, 2) index
    arrays. An 8-connected step is taken only where no 4-connected pixel already joins the two."""
    pts = [tuple(p) for p in np.argwhere(sk)]
    on = set(pts)
    nb = {}
    for (i, j) in pts:
        n4 = [q for q in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if q in on]
        nd = [(i + a, j + b) for a in (-1, 1) for b in (-1, 1)
              if (i + a, j + b) in on and (i + a, j) not in on and (i, j + b) not in on]
        nb[(i, j)] = n4 + nd
    seen, lines = set(), []

    def walk(p, q):
        line = [p, q]
        seen.add(frozenset((p, q)))
        while len(nb[line[-1]]) == 2:
            nxt = [r for r in nb[line[-1]] if frozenset((line[-1], r)) not in seen]
            if not nxt:
                break
            seen.add(frozenset((line[-1], nxt[0])))
            line.append(nxt[0])
        return np.array(line)

    for closed in (False, True):                          # open lines from their ends, then rings
        for p in pts:
            if closed or len(nb[p]) != 2:
                for q in nb[p]:
                    if frozenset((p, q)) not in seen:
                        lines.append(walk(p, q))
    return lines


def _smooth(p, sigma=3.0):
    """Smooth a pixel polyline along its length; its ends (or its closure) stay."""
    from scipy.ndimage import gaussian_filter1d

    if len(p) < 4:
        return p
    if np.allclose(p[0], p[-1]):
        q = gaussian_filter1d(p[:-1], sigma, axis=0, mode="wrap")
        return np.r_[q, q[:1]]
    # odd reflection about the ends keeps them in place
    m = min(len(p) - 1, int(4 * sigma))
    e = np.r_[2 * p[0] - p[m:0:-1], p, 2 * p[-1] - p[-2:-m - 2:-1]]
    return gaussian_filter1d(e, sigma, axis=0)[m:m + len(p)]


def _runs(keep):
    """(start, stop) of the runs of True."""
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(keep, int), 0]))
    return list(zip(e[::2], e[1::2]))


def melt_width_lines(field, z, bounds, melt_width, h=0.0025, min_gap=None):
    """Outline tracks whose melt ends at the edge of the slice ``f(x, y, z) < 0``.

    Each track melts ``melt_width``, so the outline runs half of that inside the edge, measured in
    the slice plane. Where the slice is too narrow for two such lines ``min_gap`` apart (default
    ``melt_width / 4``), one track follows its centre line. The field is also evaluated
    around ``bounds``, so that cut faces do not count as edges, and the lines are clipped to them.

    Returns ``(outlines, centre_lines, depth)``: two lists of (n, 2) point arrays, and a function
    ``depth(x, y)`` giving the in-plane distance to the edge (0 outside the slice)."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
    from skimage.measure import find_contours
    from skimage.morphology import skeletonize

    x0, x1, y0, y1 = bounds
    off = 0.5 * melt_width
    gap = 0.25 * melt_width if min_gap is None else min_gap
    pad = int(np.ceil(2.0 * melt_width / h))
    xs = x0 + h * np.arange(-pad, int(round((x1 - x0) / h)) + pad + 1)
    ys = y0 + h * np.arange(-pad, int(round((y1 - y0) / h)) + pad + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    inside = np.asarray(field(X, Y, np.full_like(X, z)), float) < 0.0
    if not inside.any():
        return [], [], lambda x, y: np.zeros(np.broadcast(x, y).shape)
    # distances are to the nearest pixel outside: half a step more than to the edge
    D = np.maximum(distance_transform_edt(inside) - 0.5, 0.0) * h
    Ds = gaussian_filter(D, 1.0)
    core = D >= off + 0.5 * gap                           # two lines fit around here
    wide = distance_transform_edt(~core) * h <= 0.5 * gap + 3.0 * h

    def cut(p, keep):
        p = np.asarray(p, float)
        q = np.c_[xs[0] + p[:, 0] * h, ys[0] + p[:, 1] * h]
        k = keep & (q[:, 0] >= x0) & (q[:, 0] <= x1) & (q[:, 1] >= y0) & (q[:, 1] <= y1)
        return [q[a:b] for a, b in _runs(k) if b - a > 1]

    at = lambda a, p: a[tuple(np.clip(np.rint(p).astype(int), 0, np.array(a.shape) - 1).T)]
    outlines, centres = [], []
    if core.any():
        for c in find_contours(Ds, off):
            outlines += cut(c, at(wide, c))
    for p in _trace_skeleton(skeletonize(inside)):
        ends = [(p == e).all(1).sum() for e in (p[0], p[-1])]
        d = at(D, p)
        length = np.hypot(*np.diff(p, axis=0).T).sum() * h
        # a branch into a corner or a bump is no wall: it is no longer than the slice is deep
        if min(ends) == 1 and length <= 1.5 * d.max():
            continue
        centres += cut(_smooth(p.astype(float)), ~at(wide, p))

    def depth(x, y):
        x, y = np.broadcast_arrays(x, y)
        c = np.stack([(x.ravel() - xs[0]) / h, (y.ravel() - ys[0]) / h])
        return map_coordinates(D, c, order=1, mode="constant", cval=0.0).reshape(x.shape)

    return outlines, centres, depth


def slice_scan_path(field, z, bounds, *, hatch=0.08, speed=1000.0, power=None, angle_deg=0.0, contour=True,
                    contour_offset=0.04, hatch_offset=None, contour_speed=None, contour_power=None,
                    jump_speed=5000.0, h=0.0025, min_vector=0.01, melt_width=None,
                    z_comp=0.0):
    """Scan vectors (contours, then hatching) for the layer ``f(x, y, z) < 0`` inside
    ``bounds = (x0, x1, y0, y1)``. ``hatch_offset`` (default ``contour_offset + hatch / 2``)
    keeps the hatch inside the contour; ``h`` is the sampling step; vectors shorter than
    ``min_vector`` are dropped. Returns the list of :class:`ScanVector` including jumps
    (``power = 0``) and a dict of statistics.

    The offsets are values of the field, which is a distance only for some parts, and then in
    space, not in the slice. ``melt_width`` replaces both by lines whose melt ends at the edge
    (:func:`melt_width_lines`): outline tracks half a melt width inside, centre lines where the
    slice is too narrow for two, and hatches from half a hatch inside the outline.

    ``z_comp`` leaves out the lowest ``z_comp`` of every overhang, which the melt of the layers
    above reaches from above: a point is scanned if the part is also solid ``z_comp`` below it."""
    if z_comp:
        part = field
        field = lambda x, y, z: np.maximum(np.asarray(part(x, y, z)), np.asarray(part(x, y, z - z_comp)))
    x0, x1, y0, y1 = bounds
    hatch_offset = contour_offset + 0.5 * hatch if hatch_offset is None else hatch_offset
    vecs, n_cont, n_hatch, L_cont, L_hatch = [], 0, 0, 0.0, 0.0
    depth = None
    if melt_width:
        outl, cent, depth = melt_width_lines(field, z, bounds, melt_width, h)
        for pts in outl + cent:
            v = _polyline_vectors(pts, contour_speed or speed, contour_power, seg=4 * h)
            vecs.extend(v)
            n_cont += bool(v)
            L_cont += sum(np.hypot(a.x1 - a.x0, a.y1 - a.y0) for a in v)
    elif contour:
        try:
            from skimage.measure import find_contours
        except ImportError as e:
            raise ImportError("contour=True needs scikit-image: pip install scikit-image") from e

        xs = np.arange(x0, x1 + 0.5 * h, h)
        ys = np.arange(y0, y1 + 0.5 * h, h)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        F = np.asarray(field(X, Y, np.full_like(X, z)), float)
        for c in find_contours(F, -contour_offset):
            pts = np.c_[x0 + c[:, 0] * h, y0 + c[:, 1] * h]
            v = _polyline_vectors(pts, contour_speed or speed, contour_power, seg=4 * h)
            if v:
                vecs.extend(v)
                n_cont += 1
                L_cont += sum(np.hypot(a.x1 - a.x0, a.y1 - a.y0) for a in v)
    # hatching in a frame rotated by angle_deg
    th = np.radians(angle_deg)
    c_, s_ = np.cos(th), np.sin(th)
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
    u = corners @ np.array([c_, s_])                      # along the hatch lines
    w = corners @ np.array([-s_, c_])                     # across them
    us = np.arange(u.min(), u.max() + 0.5 * h, h)
    k = 0
    for wl in np.arange(w.min() + 0.5 * hatch, w.max(), hatch):
        px, py = c_ * us - s_ * wl, s_ * us + c_ * wl
        inside = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
        if depth is not None:
            m = inside & (depth(px, py) > 0.5 * (melt_width + hatch))
        else:
            f = np.where(inside, np.asarray(field(px, py, np.full_like(px, z)), float), 1.0)
            m = f < -hatch_offset
        edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        segs = [(a, b - 1) for a, b in zip(edges[::2], edges[1::2]) if (b - 1 - a) * h >= min_vector]
        if k % 2:
            segs = [(b, a) for a, b in segs[::-1]]
        for a, b in segs:
            vecs.append(ScanVector(px[a], py[a], px[b], py[b], speed, power))
            n_hatch += 1
            L_hatch += abs(us[b] - us[a])
        if segs:
            k += 1
    # jumps with the laser off
    path = []
    for v in vecs:
        if path and np.hypot(v.x0 - path[-1].x1, v.y0 - path[-1].y1) > 1e-9:
            path.append(ScanVector(path[-1].x1, path[-1].y1, v.x0, v.y0, jump_speed, 0.0))
        path.append(v)
    stats = dict(contours=n_cont, contour_length_mm=float(L_cont), hatch_vectors=n_hatch,
                 hatch_length_mm=float(L_hatch),
                 scan_time_s=float(sum(np.hypot(v.x1 - v.x0, v.y1 - v.y0) / v.speed for v in path)))
    return path, stats


# ---------------------------------------------------------------- timed trajectories
def trajectory(xy, t0, t1, dt_seg, power=None):
    """Scan vectors along a timed trajectory: ``xy(t)`` -> (x, y) and ``power(t)`` -> W (None:
    the laser's power), sampled every ``dt_seg``. Each vector covers one interval at its mean
    speed; a (nearly) stationary interval keeps its duration with a tiny length. Any
    consistent length and time units (mm and s for ``MeltPoolModel``, m and s for the
    free-surface model)."""
    ts = np.arange(t0, t1 + 0.5 * dt_seg, dt_seg)
    vecs = []
    for a, b in zip(ts[:-1], ts[1:]):
        (xa, ya), (xb, yb) = xy(a), xy(b)
        L = float(np.hypot(xb - xa, yb - ya))
        if L < 1e-12:
            xb, L = xa + 1e-12, 1e-12
        P = None if power is None else float(power(0.5 * (a + b)))
        vecs.append(ScanVector(float(xa), float(ya), float(xb), float(yb), L / (b - a), P))
    return vecs


def ramp_down(x0, y0, x1, y1, speed, power, ramp, end_power=0.0, n=10):
    """A straight vector at constant ``power`` whose last ``ramp`` (length) ramps the power
    linearly down to ``end_power`` in ``n`` steps, at constant speed: the end-of-track
    ramp-down that lets a keyhole close slowly instead of collapsing."""
    L = float(np.hypot(x1 - x0, y1 - y0))
    ramp = min(ramp, L)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    xs = x0 + ux * (L - ramp)
    ys = y0 + uy * (L - ramp)
    vecs = [ScanVector(x0, y0, xs, ys, speed, power)] if L - ramp > 0 else []
    for k in range(n):
        a, b = k / n * ramp, (k + 1) / n * ramp
        P = power + (end_power - power) * (k + 0.5) / n
        vecs.append(ScanVector(xs + ux * a, ys + uy * a, xs + ux * b, ys + uy * b, speed, P))
    return vecs


def turn_point(x_turn, y0, speed, hatch, accel, *, approach, depart=None, shift_time=None, dt_seg=None,
               power=None):
    """A galvanometer turn point (Martin et al., Nat. Commun. 10 (2019) 1987): the beam runs along
    +x at ``speed``, decelerates at ``accel`` to reverse at ``x_turn`` (time 0), shifts by
    ``hatch`` in y over +-``shift_time`` around the reversal (smooth cosine step), and
    accelerates back along -x. ``approach`` / ``depart``: times at full speed before and after
    the deceleration and acceleration phases. ``power(t, v)``: power as a function of time
    (0 at the reversal) and beam speed (None: the laser's power, i.e. constant).

    Returns (vectors, t_start) with t_start < 0 the time of the first vector."""
    T = speed / accel                                     # deceleration (and acceleration) time
    depart = approach if depart is None else depart
    shift_time = T / 3.0 if shift_time is None else shift_time
    dt_seg = T / 100.0 if dt_seg is None else dt_seg
    xr = x_turn - 0.5 * speed * T                         # where the deceleration starts / acceleration ends

    def xy(t):
        if t < -T:
            x = xr + speed * (t + T)
        elif t <= T:
            x = x_turn - 0.5 * accel * t * t
        else:
            x = xr - speed * (t - T)
        tt = np.clip(t, -shift_time, shift_time)
        y = y0 + 0.5 * hatch * (1.0 - np.cos(np.pi * (tt + shift_time) / (2.0 * shift_time)))
        return x, y

    def v_of(t):
        h = 1e-3 * dt_seg
        (xa, ya), (xb, yb) = xy(t - h), xy(t + h)
        return np.hypot(xb - xa, yb - ya) / (2 * h)

    pw = None if power is None else (lambda t: power(t, v_of(t)))
    t0, t1 = -T - approach, T + depart
    return trajectory(xy, t0, t1, dt_seg, pw), t0


def rotated_raster(bounds, hatch, speed, *, angle_deg: float = 0.0, layer: int = 0, rotation_deg: float = 67.0,
                   power=None, jump_speed=None, bidirectional: bool = True, min_length: float = 1e-12):
    """Parallel hatch vectors clipped to ``bounds = (x0, x1, y0, y1)`` rotated by
    ``angle_deg + layer * rotation_deg`` (e.g. 67 deg or 90 deg interlayer LPBF rotation).
    Works in any consistent length/speed units (m and m/s for ``FreeSurfaceMeltPool``,
    mm and mm/s for ``MeltPoolModel``). Inserts laser-off jumps when ``jump_speed`` is given."""
    x0, x1, y0, y1 = (float(v) for v in bounds)
    th = np.radians(float(angle_deg) + int(layer) * float(rotation_deg))
    c, s = float(np.cos(th)), float(np.sin(th))
    # hatch direction u = (c, s), transverse direction w = (-s, c)
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64)
    ws = corners @ np.array([-s, c])
    w_min, w_max = float(ws.min()), float(ws.max())
    # clip each line (x, y) = u*(c, s) + w*(-s, c) against the box [x0, x1] x [y0, y1]
    vecs = []
    k = 0
    w_cur = w_min + 0.5 * float(hatch)
    while w_cur < w_max:
        u_lo, u_hi = -np.inf, np.inf
        # x = c*u - s*w in [x0, x1]
        if abs(c) > 1e-12:
            a, b = (x0 + s * w_cur) / c, (x1 + s * w_cur) / c
            u_lo = max(u_lo, min(a, b))
            u_hi = min(u_hi, max(a, b))
        elif not (x0 <= -s * w_cur <= x1):
            w_cur += float(hatch)
            continue
        # y = s*u + c*w in [y0, y1]
        if abs(s) > 1e-12:
            a, b = (y0 - c * w_cur) / s, (y1 - c * w_cur) / s
            u_lo = max(u_lo, min(a, b))
            u_hi = min(u_hi, max(a, b))
        elif not (y0 <= c * w_cur <= y1):
            w_cur += float(hatch)
            continue
        if u_hi - u_lo > min_length:
            ua, ub = (u_hi, u_lo) if (bidirectional and (k % 2 == 1)) else (u_lo, u_hi)
            xa, ya = c * ua - s * w_cur, s * ua + c * w_cur
            xb, yb = c * ub - s * w_cur, s * ub + c * w_cur
            vecs.append(ScanVector(float(xa), float(ya), float(xb), float(yb), float(speed), power))
            k += 1
        w_cur += float(hatch)
    if jump_speed is None or len(vecs) <= 1:
        return vecs
    out = []
    for v in vecs:
        if out and float(np.hypot(v.x0 - out[-1].x1, v.y0 - out[-1].y1)) > 1e-12:
            out.append(ScanVector(out[-1].x1, out[-1].y1, v.x0, v.y0, float(jump_speed), 0.0))
        out.append(v)
    return out

