"""One ParaView scene with every TPMSsuite module, from the part to the cells.

    pvpython tools/paraview/combined_scene.py FOLDER [--png scene.png] [--size 2400,1500]
    xvfb-run -a pvpython tools/paraview/combined_scene.py FOLDER --png scene.png    # without a display

FOLDER holds files written by tpmsfem.io.paraview (e.g. tools/paraview/demo_exports.py). The
results span four orders of magnitude, so the scene is built in three rows, in mm:

  part scale (true size)   the TPMS part cut at the layer being printed, with that layer's
                           scan path and the melt pool on it, both at true size; next to it the
                           lattice under load, the heat model, the thermo-mechanical build
  track scale (x ~10)      the melt pool and the grains grown in it, magnified
  micro scale (x ~10-1000) powder, the keyhole run, the grain cellular automaton, the phase
                           field and the EBSD map, magnified (flat maps stand upright)

Every object carries a label: what it shows, its real size and its magnification. Grey lines
lead from the melt pool on the part to its magnified view, and from there to the micro scale.
Each object is coloured as in tools/paraview/tpmssuite_view.py (colour bars are left out:
open a file on its own there to read its values).
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tpmssuite_view as V  # noqa: E402
from paraview.simple import (Clip, Contour, CreateView, Glyph, Line, OpenDataFile, Render, SaveScreenshot,  # noqa: E402
                             SetActiveView, Show, Text, Transform, a3DText)

V.SHOW_BARS = False
V.SCENE = True
UNIT_MM = {1e-3: 1.0, 1e-6: 1e-3, 1.0: 1e3}
PLACED = []          # bounds of every placed object (for the camera)


def _bounds(src):
    d = V._data(src)
    return d, list(d.GetBounds())


def place(src, mag, at, rotate_x=False, unit_m=1e-3):
    """Scale ``src`` (lengths in ``unit_m``) by ``mag`` to mm, optionally stand a flat map up
    (rotate about x), and put the minimum corner of its bounds at ``at``."""
    s = UNIT_MM.get(unit_m, 1.0) * mag
    tr = Transform(Input=src)
    tr.Transform = "Transform"
    # only the geometry: by default the filter also transforms every 3-component array, which
    # would scale and rotate the RGB orientation colours (and displacements) with the object
    V._try(tr, "TransformAllInputVectors", 0)
    tr.Transform.Scale = [s, s, s]
    if rotate_x:
        tr.Transform.Rotate = [90.0, 0.0, 0.0]
    _, b = _bounds(tr)
    tr.Transform.Translate = [at[0] - b[0], at[1] - b[2], at[2] - b[4]]
    d, b = _bounds(tr)
    PLACED.append(b)
    return tr, d, b


def label(view, text, pos, height=0.32):
    t = a3DText(Text=text)
    tr = Transform(Input=t)
    tr.Transform = "Transform"
    tr.Transform.Scale = [height, height, height]
    tr.Transform.Rotate = [90.0, 0.0, 0.0]                  # in the x-z plane, facing -y
    tr.Transform.Translate = list(pos)
    s = Show(tr, view)
    V._plain(s, [0.1, 0.1, 0.1])
    return tr


def connector(view, p0, p1):
    ln = Line(Point1=list(p0), Point2=list(p1))
    s = Show(ln, view)
    V._plain(s, [0.55, 0.55, 0.55])
    s.LineWidth = 1.5


def size_text(b, unit_m, mag):
    ext = max(b[1] - b[0], b[3] - b[2], b[5] - b[4]) / mag          # mm
    if ext >= 1.0:
        size = f"{ext:.0f} mm" if ext >= 10 else f"{ext:.1f} mm"
    elif ext >= 1e-3:
        size = f"{ext * 1e3:.0f} um"
    else:
        size = f"{ext * 1e6:.0f} nm"
    return size + ("" if abs(mag - 1.0) < 1e-9 else f", x{mag:.0f}")


def find(folder):
    """The files of the folder by module (the first of each; grains: the track one and the CA one)."""
    found = {}
    for p in sorted(glob.glob(os.path.join(folder, "*"))):
        if not p.endswith((".vti", ".vtu", ".pvd")):
            continue
        src = OpenDataFile(p)
        times = list(getattr(src, "TimestepValues", []) or [])
        d = V._data(src, times[-1] if times else None)
        name = V.NAMES.get(int(V._field(d, "tpms_module", 0) or 0))
        if name is None:
            continue
        if name == "grains":
            b = d.GetBounds()
            name = "grains_track" if max(b[1] - b[0], b[3] - b[2]) > 200.0 else "grains_ca"
        found.setdefault(name, (p, src, d, times[-1] if times else None))
    return found


def build(folder, size=(2400, 1500)):
    view = CreateView("RenderView")
    SetActiveView(view)
    view.ViewSize = list(size)
    V._try(view, "UseColorPaletteForBackground", 0)
    view.Background = [1.0, 1.0, 1.0]
    V._try(view, "BackgroundColorMode", "Single Color")
    view.OrientationAxesVisibility = 0
    F = find(folder)
    if not F:
        raise SystemExit(f"no tpmsfem.io.paraview files in {folder}")
    if any(t is not None for (_, _, _, t) in F.values()):
        view.ViewTime = max(t for (_, _, _, t) in F.values() if t is not None)
    unit = {k: V._field(v[2], "length_unit_m", 1e-3) for k, v in F.items()}
    gap = 4.5
    anchors = {}

    # ---- row 1: part scale, true size (z = 0)
    x = 0.0
    z_layer = None
    if "scanpath" in F:
        z_layer = F["scanpath"][2].GetBounds()[4]
    if "geometry" in F:
        p, src, d, _ = F["geometry"]
        tr, dd, b = place(src, 1.0, (x, 0.0, 0.0), unit_m=unit["geometry"])
        surf = Contour(Input=tr, ContourBy=["POINTS", "value"], Isosurfaces=[V._field(d, "level", 0.0)])
        shown = surf
        if z_layer is not None:                         # the part as built so far: below the layer
            shown = Clip(Input=surf)
            shown.ClipType = "Plane"
            shown.ClipType.Origin = [0.0, 0.0, z_layer - d.GetBounds()[4] + b[4]]     # the layer, placed
            shown.ClipType.Normal = [0.0, 0.0, 1.0]
            V._try(shown, "Invert", 1)
        s = Show(shown, view)
        V._plain(s, [0.74, 0.76, 0.80])
        label(view, "Gyroid part, built up to\nthe layer being scanned\n" + size_text(b, 1e-3, 1.0), (b[0], b[2], b[5] + 0.9))
        if "scanpath" in F:                             # the layer's scan path at true size
            _, ssrc, sd, _ = F["scanpath"]
            sp, sdd, sb = place(ssrc, 1.0, (b[0] + sd.GetBounds()[0] - d.GetBounds()[0], b[2] + sd.GetBounds()[2]
                                            - d.GetBounds()[2], b[4] + z_layer - d.GetBounds()[4]),
                                unit_m=unit["scanpath"])
            V.view_scanpath(sp, view, sdd)
            for rep_ in view.Representations:          # thinner tubes on the part
                inp = getattr(rep_, "Input", None)
                if inp is not None and hasattr(inp, "Radius"):
                    inp.Radius = 0.012
            if "meltpool" in F:                         # the melt pool on the layer, at true size
                _, msrc, md, _ = F["meltpool"]
                mb0 = md.GetBounds()
                L = mb0[1] - mb0[0]
                cx, cy = 0.5 * (sb[0] + sb[1]), 0.5 * (sb[2] + sb[3])
                mp, mdd, mb = place(msrc, 1.0, (cx - 0.5 * L, cy, sb[4] - (mb0[5] - mb0[4])), unit_m=unit["meltpool"])
                V.view_meltpool(mp, view, mdd)
                anchors["meltpool_true"] = (0.5 * (mb[0] + mb[1]), mb[2], mb[5])
        x = b[1] + gap
    for key, title, fn in (("fem", "Lattice in compression: von Mises", V.view_fem),
                           ("heat", "Heat: temperature", V.view_heat),
                           ("thermomech", "Build: von Mises, distortion", V.view_thermomech)):
        if key in F:
            _, src, d, t = F[key]
            tr, dd, b = place(src, 1.0, (x, 0.0, 0.0), unit_m=unit[key])
            fn(tr, view, dd)
            label(view, title.replace(": ", ":\n", 1) + "\n" + size_text(b, 1e-3, 1.0), (b[0], b[2], b[5] + 0.9))
            x = b[1] + gap
    row1_top = 11.0

    # ---- row 2: track scale
    x = 0.0
    z2 = row1_top + 3.0
    for key, title, mag, fn in (("meltpool", "Melt pool: peak temperature", 10.0, V.view_meltpool),
                                ("grains_track", "Grains in the track (IPF)", 10.0, V.view_grains)):
        if key in F:
            _, src, d, _ = F[key]
            tr, dd, b = place(src, mag, (x, 0.0, z2), unit_m=unit[key])
            fn(tr, view, dd)
            label(view, title + "\n" + size_text(b, 1e-3, mag), (b[0], b[2], b[5] + 0.9))
            if key == "meltpool":
                anchors["meltpool_zoom"] = (0.5 * (b[0] + b[1]), b[2], b[4])
                anchors["meltpool_zoom_top"] = (0.5 * (b[0] + b[1]), b[2], b[5])
            x = b[1] + gap
    row2_top = z2 + 6.0

    # ---- row 3: micro scale
    x = 0.0
    z3 = row2_top + 3.0
    micro = (("powder", "Powder layer (diameter)", 10.0, V.view_powder, False),
             ("keyhole", "Keyhole run: peak temperature", 10.0, V.view_keyhole, False),
             ("freesurface", "Melt flow: peak temperature", 10.0, V.view_keyhole, False),
             ("grains_ca", "Grain CA (IPF)", 100.0, V.view_grains, False),
             ("phasefield", "Phase field: Nb segregation", 3000.0, V.view_phasefield, True),
             ("phasefield3d", "Phase field 3-D: solid surface", 3000.0, V.view_phasefield3d, False),
             ("ebsd", "EBSD map (IPF)", 60.0, V.view_ebsd, True))
    for key, title, mag, fn, upright in micro:
        if key not in F:
            continue
        _, src, d, _ = F[key]
        u = unit[key]
        # a round magnification that makes the object about 6 mm across
        b0 = d.GetBounds()
        ext_mm = max(b0[1] - b0[0], b0[3] - b0[2], b0[5] - b0[4]) * UNIT_MM.get(u, 1.0)
        mag = min((1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000),
                  key=lambda m: abs(m * ext_mm - 6.0))
        if key == "powder":
            # the spheres first, in the file's units: their size comes from the diameter array,
            # which a transform would not rescale
            g = Glyph(Input=src, GlyphType="Sphere")
            g.ScaleArray = ["POINTS", "diameter"]
            g.ScaleFactor = 1.0
            V._try(g, "GlyphMode", "All Points")
            tr, dd, b = place(g, mag, (x, 0.0, z3), unit_m=u)
            s = Show(tr, view)
            V._colour(s, view, "POINTS", "diameter", "Cool to Warm", title="diameter [um]")
        else:
            tr, dd, b = place(src, mag, (x, 0.0, z3), rotate_x=upright, unit_m=u)
            fn(tr, view, dd)
        if upright:                                     # flat maps: lit evenly from both sides
            for rep_ in view.Representations:
                if getattr(rep_, "Input", None) is not None and rep_.Input == tr:
                    V._try(rep_, "Ambient", 1.0)
                    V._try(rep_, "Diffuse", 0.0)
        label(view, title + "\n" + size_text(b, 1e-3, mag), (b[0], b[2], b[5] + 0.9))
        anchors.setdefault("micro", []).append((0.5 * (b[0] + b[1]), b[2], b[4]))
        x = b[1] + gap

    # ---- connectors and titles
    if "meltpool_true" in anchors and "meltpool_zoom" in anchors:
        connector(view, anchors["meltpool_true"], anchors["meltpool_zoom"])
    if "meltpool_zoom_top" in anchors:
        for p in anchors.get("micro", [])[:4]:
            connector(view, anchors["meltpool_zoom_top"], p)
    for z, text in ((-1.6, "PART SCALE (true size, mm)"), (z2 - 1.4, "TRACK SCALE (magnified)"),
                    (z3 - 1.4, "MICRO SCALE (magnified)")):
        label(view, text, (-1.0, 0.0, z), height=0.55)
    head = Text(Text="TPMSsuite: every module in one scene, from the part to the cells")
    hs = Show(head, view)
    V._try(hs, "Color", [0, 0, 0])
    V._try(hs, "FontSize", 22)
    V._try(hs, "WindowLocation", "Upper Center", "UpperCenter")
    # frame the placed objects (and their labels above them): look from the front, a little
    # from the right and above, at a distance that fits the whole box in the view
    import math
    Render(view)                     # the first render resets the camera: set ours after it
    lo = [min(b[2 * a] for b in PLACED) for a in range(3)]
    hi = [max(b[2 * a + 1] for b in PLACED) for a in range(3)]
    hi[2] += 1.8                     # the labels above the objects
    lo[2] -= 2.4                     # the row titles below them
    lo[0] -= 1.5
    c = [0.5 * (lo[a] + hi[a]) for a in range(3)]
    w, h = hi[0] - lo[0], hi[2] - lo[2]
    aspect = size[0] / float(size[1])
    half = 0.5 * max(h, w / aspect) * 1.22             # margin for the perspective
    dist = half / math.tan(math.radians(15.0))              # 30 degree view angle
    d = [0.18, -1.0, 0.16]
    n = math.sqrt(sum(v * v for v in d))
    view.CameraFocalPoint = c
    view.CameraPosition = [c[a] + dist * d[a] / n for a in range(3)]
    view.CameraViewUp = [0.0, 0.0, 1.0]
    view.CameraViewAngle = 30.0
    Render(view)
    return view


def main(argv):
    def opt(name, default=None):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default
    png = opt("--png")
    size = tuple(int(v) for v in opt("--size", "2400,1500").split(","))
    folder = [a for a in argv if not a.startswith("--")]
    if not folder:
        raise SystemExit(__doc__)
    view = build(folder[0], size)
    if png:
        SaveScreenshot(png, view, ImageResolution=list(size))
        print("wrote", png)
    elif not hasattr(sys, "ps1"):
        from paraview.simple import Interact
        Interact(view)


if __name__ == "__main__":
    main(sys.argv[1:])
