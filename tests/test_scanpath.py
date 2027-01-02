"""Layer scan paths for implicit parts and the geometry-aware melt-pool substrate."""
import numpy as np
import pytest

import tpmsfem as tf
from tpmsfem.backend import asnumpy
from tpmsfem.fem.materials import ThermalProperties
from tpmsfem.geometry.fields import Field, box
from tpmsfem.process import Laser, MeltPoolModel
from tpmsfem.process.scanpath import melt_width_lines, slice_mask, slice_scan_path


def test_box_slice_hatch_and_contour():
    part = box((0.0, 0.0, -1.0), (1.0, 0.5, 1.0))
    path, st = slice_scan_path(part, 0.0, (-0.2, 1.2, -0.2, 0.7), hatch=0.1, speed=1000.0, contour_offset=0.04)
    lit = [v for v in path if v.power != 0.0]
    assert st["contours"] == 1
    # contour offset 0.04 inward: perimeter of the 0.92 x 0.42 rectangle (rounded corners allowed)
    assert st["contour_length_mm"] == pytest.approx(2 * (0.92 + 0.42), rel=0.03)
    # hatch inside f < -(0.04 + 0.05): lines 0.1 apart across y in [0.09, 0.41], each 0.82 long
    hatch = [v for v in lit if abs(v.y1 - v.y0) < 1e-12 and abs(v.x1 - v.x0) > 0.5]
    assert len(hatch) == st["hatch_vectors"] in (3, 4)
    for v in hatch:
        assert min(v.x0, v.x1) >= 0.09 - 0.003 and max(v.x0, v.x1) <= 0.91 + 0.003
        assert 0.09 - 1e-9 <= v.y0 <= 0.41 + 1e-9
    assert hatch[0].x1 > hatch[0].x0 and hatch[1].x1 < hatch[1].x0          # alternating
    # every lit vector lies inside the part
    for v in lit:
        for s in (0.0, 0.5, 1.0):
            x, y = v.x0 + s * (v.x1 - v.x0), v.y0 + s * (v.y1 - v.y0)
            assert part(np.array(x), np.array(y), np.array(0.0)) < 0.0
    # consecutive lit vectors are joined by jumps with the laser off
    for a, b in zip(path[:-1], path[1:]):
        assert np.hypot(b.x0 - a.x1, b.y0 - a.y1) < 1e-9


def test_rotated_hatch_direction():
    part = box((0.0, 0.0, -1.0), (1.0, 1.0, 1.0))
    path, _ = slice_scan_path(part, 0.0, (-0.1, 1.1, -0.1, 1.1), hatch=0.1, contour=False, angle_deg=90.0)
    lit = [v for v in path if v.power != 0.0]
    assert all(abs(v.x1 - v.x0) < 1e-9 for v in lit)                       # along y


def _reach(lines, depth):
    return [depth(*np.asarray(p).T) for p in lines]


def test_melt_width_outline_and_centre_line():
    """The melt ends at the edge of the slice: two lines where they fit, one where they do not."""
    w, b = 0.07, (0.0, 1.0, 0.0, 1.0)
    wall = lambda t, slope=0.0: Field(lambda x, y, z: np.abs(x - 0.5 - slope * z) - 0.5 * t)
    for t, n_out, n_mid in ((0.05, 0, 1), (0.08, 0, 1), (0.10, 2, 0), (0.30, 2, 0)):
        out, mid, depth = melt_width_lines(wall(t), 0.0, b, w)
        assert (len(out), len(mid)) == (n_out, n_mid), t
        for p in mid:
            assert np.allclose(p[:, 0], 0.5, atol=0.003) and np.ptp(p[:, 1]) > 0.97   # up to the cut faces
        for d in _reach(out, depth):
            assert np.allclose(d, 0.5 * w, atol=0.003)
        assert depth(0.5, 0.5) == pytest.approx(0.5 * t, abs=0.003) and depth(0.9, 0.5) == 0.0
    # the offset is measured in the slice, not along the normal of an inclined wall
    lean = Field(lambda x, y, z: (np.abs(x - 0.5 - np.asarray(z)) - 0.1) / np.sqrt(2.0))
    out, _, _ = melt_width_lines(lean, 0.0, b, w)
    assert np.allclose(sorted(p[:, 0].mean() for p in out), [0.435, 0.565], atol=0.003)
    assert melt_width_lines(wall(-1.0), 0.0, b, w)[:2] == ([], [])


def test_melt_width_covers_rings_and_gyroid_slices():
    ring = Field(lambda x, y, z: np.abs(np.hypot(x - 0.5, y - 0.5) - 0.3) - 0.04)
    out, mid, _ = melt_width_lines(ring, 0.0, (0.0, 1.0, 0.0, 1.0), 0.07)
    assert not out and sum(np.hypot(*np.diff(p, axis=0).T).sum() for p in mid) == pytest.approx(0.6 * np.pi, rel=0.02)

    from scipy.ndimage import distance_transform_edt
    from tpmsfem.geometry import TPMS

    g = TPMS("gyroid", cell_size=1.0, kind="sheet", density=0.3)
    h, w = 0.005, 0.07
    x = (np.arange(200) + 0.5) * h
    for z in (0.025, 0.375, 0.575):
        path, st = slice_scan_path(g, z, (0.0, 1.0, 0.0, 1.0), hatch=0.07, speed=1500.0, melt_width=w)
        far = np.ones((200, 200), bool)
        for v in path:
            if v.power != 0.0:
                n = max(int(np.hypot(v.x1 - v.x0, v.y1 - v.y0) / (0.5 * h)), 1) + 1
                i, j = (np.clip((np.linspace(a, b, n) / h).astype(int), 0, 199)
                        for a, b in ((v.x0, v.x1), (v.y0, v.y1)))
                far[i, j] = False
        melted = distance_transform_edt(far) * h <= 0.5 * w
        design = slice_mask(g, z, x, x)
        assert (melted & design).sum() > 0.95 * design.sum()
        assert (melted & ~design).sum() < 0.05 * design.sum()
        for a, b in zip(path[:-1], path[1:]):
            assert np.hypot(b.x0 - a.x1, b.y0 - a.y1) < 1e-9


def test_z_comp_skips_the_underside_only():
    """The lowest z_comp of an overhang is not scanned; upright walls and top faces are."""
    table = Field(lambda x, y, z: np.maximum(np.abs(x - 0.5) - 0.3, 0.2 - np.asarray(z)))   # solid above z = 0.2
    kw = dict(bounds=(0.0, 1.0, 0.0, 1.0), hatch=0.07, melt_width=0.07)
    lit = lambda z, c: slice_scan_path(table, z, z_comp=c, **kw)[1]["contour_length_mm"]
    assert lit(0.21, 0.0) > 1.9 and lit(0.21, 0.03) == 0.0 and lit(0.24, 0.03) == lit(0.24, 0.0)
    lean = Field(lambda x, y, z: np.abs(x - 0.5 - np.asarray(z)) - 0.12)
    xs = lambda c: sorted({round(float(v.x0), 2) for v in slice_scan_path(lean, 0.0, z_comp=c, **kw)[0] if v.power != 0.0})
    # the wall leans to +x: its underside is the +x edge, which moves in by z_comp
    a, b = xs(0.0), xs(0.03)
    assert abs(b[0] - a[0]) < 0.006 and a[-1] - b[-1] == pytest.approx(0.03, abs=0.011)


def test_slice_mask_and_part_substrate():
    th = ThermalProperties.from_si([0.0, 3000.0], [20.0, 20.0], [500.0, 500.0], 8000.0, 2.5e5, 1250.0, 1340.0)
    mat = tf.Material("m", 200_000.0, 0.3, thermal=th)
    wall = box((0.2, -1.0, -1.0), (0.4, 1.0, 1.0))                          # a 0.2 mm wall along y
    md = MeltPoolModel(mat, 0.01, length=0.6, width=0.4, depth=0.1, powder=0.03, symmetric_y=False)
    frac = md.set_part_geometry(wall)
    assert frac == pytest.approx(0.2 / 0.6, abs=0.02)
    pm = asnumpy(md.powder_mask)
    assert pm[:, :, md.nz_sub:].all()                                     # new powder layer
    # thermal check on the bare wall top (no powder layer): the substrate geometry alone
    md = MeltPoolModel(mat, 0.01, length=0.6, width=0.4, depth=0.1, symmetric_y=False)
    md.set_part_geometry(wall)
    pm = asnumpy(md.powder_mask)
    i_in = int(np.argmin(np.abs(md.x - 0.3)))
    i_out = int(np.argmin(np.abs(md.x - 0.1)))
    assert not pm[i_in, :, :md.nz_sub].any() and pm[i_out, :, :md.nz_sub].all()
    m = slice_mask(wall, 0.0, md.x, md.y)
    assert m[i_in].all() and not m[i_out].any()
    # heat stays in the wall: a track along the wall heats the powder beside it much less
    md.set_temperature(80.0)
    assert float(asnumpy(md.T).mean()) == pytest.approx(80.0)
    from tpmsfem.process import ScanVector
    res = md.run(Laser(150.0, 0.4, 0.04), [ScanVector(0.3, -0.15, 0.3, 0.15, 800.0)], t_extra=5e-5)
    k = md.nz_sub - 2
    j = int(np.argmin(np.abs(md.y)))
    assert res.T_peak[i_in, j, k] > res.T_liquidus
    assert res.T_peak[i_out, j, k] < 0.5 * res.T_peak[i_in, j, k]
    # a plate instead of the wall loses more heat sideways: the wall gets hotter
    plate = MeltPoolModel(mat, 0.01, length=0.6, width=0.4, depth=0.1, symmetric_y=False)
    rp = plate.run(Laser(150.0, 0.4, 0.04), [ScanVector(0.3, -0.15, 0.3, 0.15, 800.0)], t_extra=5e-5)
    assert res.T_peak[i_in, j, k - 3] > rp.T_peak[i_in, j, k - 3]
    assert abs(res.energy_balance) < 1e-6


def test_gyroid_sheet_thickness():
    """Thin sheets: volume fraction = wall thickness x surface area per volume (3.0915 / L for
    the gyroid), on a 3-D grid."""
    from tpmsfem.geometry.tpms import sheet_with_thickness

    n, L = 160, 4.0
    g = (np.arange(n) + 0.5) * L / n
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    for t in (0.1, 0.2):
        frac = (sheet_with_thickness("gyroid", L, t)(X, Y, Z) < 0).mean()
        assert frac == pytest.approx(t * 3.0915 / L, rel=0.03)
    graded = sheet_with_thickness("gyroid", L, lambda x, y, z: 0.2 + 0.4 * x / L)
    lo = (graded(X[: n // 8], Y[: n // 8], Z[: n // 8]) < 0).mean()
    hi = (graded(X[-n // 8:], Y[-n // 8:], Z[-n // 8:]) < 0).mean()
    assert hi > 2.0 * lo
