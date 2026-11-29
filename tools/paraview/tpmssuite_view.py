"""TPMSsuite viewer for ParaView: opens any file written by tpmsfem.io.paraview (or by
tools/lbm/keyhole_to_vtk.py), recognises its module from the field data ``tpms_module``, and
sets up a ready-made view for it.

    pvpython tools/paraview/tpmssuite_view.py FILE_OR_FOLDER [...]              # interactive windows
    pvpython tools/paraview/tpmssuite_view.py FOLDER --png-dir shots/          # one PNG per file
    xvfb-run -a pvpython tools/paraview/tpmssuite_view.py ...                  # on a machine without a display

In the ParaView GUI: View > Python Shell > Run Script (set PATHS below first). Options:
--size W,H (image size), --time T (time step of a series, default: the last).

Views by module:
  geometry       the surface (contour of the implicit function at its level), grey
  fem            deformed shape (displacement exaggerated to 10 % of the part), von Mises
  heat           temperature (a series: the time from --time, default the last step)
  thermomech     deformed shape coloured by von Mises; the temperature is in ``T``
  meltpool       the plate coloured by peak temperature (the half-symmetric model's y = 0 face is
                 the track's cross-section), the fusion boundary (T_peak = liquidus) in blue
  scanpath       the vectors as tubes coloured by start time
  powder         the particles as spheres coloured by diameter
  keyhole        3-D end state: the metal surface (fill = 0.5) coloured by peak temperature
  phasefield     the 2-D cells coloured by solute (c / c_inf), the interface phi = 0 in black
  phasefield3d   the solid surface (phi = 0) coloured by the first solute
  grains         the solid cells in inverse-pole-figure colours (along z)
  ebsd           the map in inverse-pole-figure colours
  mesh           the mesh with its edges, coloured by material
  surface        a triangle surface coloured by its first per-facet value (e.g. roughness Sa)
  freesurface    as keyhole: the metal surface (fill = 0.5) coloured by peak temperature
"""
import glob
import os
import sys

from paraview.simple import (ColorBy, Contour, GetActiveViewOrCreate, GetColorTransferFunction,
                             ExtractSurface, GetScalarBar, Glyph, OpenDataFile, Render, ResetCamera, SaveScreenshot,
                             SetActiveView, Show, Text, Threshold, Tube, WarpByVector, servermanager)

PATHS = []           # for the GUI: e.g. [r"C:\runs\paraview_demo"]
SHOW_BARS = True     # colour bars per object (the combined scene turns them off)
SCENE = False        # True inside the combined scene: no 2-D interaction mode
NAMES = {1: "geometry", 2: "fem", 3: "heat", 4: "thermomech", 5: "inherent_strain", 6: "meltpool", 7: "scanpath",
         8: "powder", 9: "keyhole", 10: "phasefield", 11: "phasefield3d", 12: "grains", 13: "ebsd", 14: "mesh",
         15: "surface", 16: "freesurface"}
UNIT = {1e-3: "mm", 1e-6: "um", 1.0: "m"}


def _try(obj, prop, *values):
    for v in values:
        try:
            setattr(obj, prop, v)
            return True
        except (AttributeError, ValueError, TypeError):
            pass
    return False


def _data(src, t=None):
    src.UpdatePipeline(t) if t is not None else src.UpdatePipeline()
    d = servermanager.Fetch(src)
    if d is not None and d.IsA("vtkMultiBlockDataSet"):
        d = d.GetBlock(0)
    return d


def _field(d, name, default=None):
    a = d.GetFieldData().GetArray(name) if d is not None else None
    return a.GetValue(0) if a is not None and a.GetNumberOfTuples() else default


def _colour(disp, view, assoc, name, preset, rng=None, title=None, component=None):
    ColorBy(disp, (assoc, name) if component is None else (assoc, name, component))
    lut = GetColorTransferFunction(name)
    lut.ApplyPreset(preset, True)
    if rng is not None:
        lut.RescaleTransferFunction(*rng)
        _try(lut, "AutomaticRescaleRangeMode", "Never")
    else:
        disp.RescaleTransferFunctionToDataRange(True, False)
    bar = GetScalarBar(lut, view)
    bar.Title = title or name
    bar.ComponentTitle = ""
    for p in ("TitleColor", "LabelColor"):
        _try(bar, p, [0.0, 0.0, 0.0])
    disp.SetScalarBarVisibility(view, SHOW_BARS)
    return lut


def _plain(disp, rgb):
    """One colour, no colour map (ColorBy(disp, None) fails on some sources in ParaView 5.11)."""
    try:
        ColorBy(disp, None)
    except (RuntimeError, ValueError):
        disp.ColorArrayName = ["POINTS", ""]
    disp.DiffuseColor = list(rgb)
    disp.AmbientColor = list(rgb)


def _rgb(disp, name):
    """Colour by an RGB uint8 array directly (no colour map)."""
    ColorBy(disp, ("POINTS", name))
    disp.MapScalars = 0
    disp.SetScalarBarVisibility(GetActiveViewOrCreate("RenderView"), False)


def _bounds(d):
    b = d.GetBounds()
    return b, max(b[1] - b[0], b[3] - b[2], b[5] - b[4])


# ---------------------------------------------------------------- presets
def view_geometry(src, view, d):
    level = _field(d, "level", 0.0)
    surf = Contour(Input=src, ContourBy=["POINTS", "value"], Isosurfaces=[level])
    s = Show(surf, view)
    _plain(s, [0.72, 0.74, 0.78])
    return "TPMS geometry (implicit surface)"


def _warped(src, view, d, colour="vonMises"):
    b, L = _bounds(d)
    U = d.GetPointData().GetArray("U")
    umax = max(U.GetRange(-1)[1], 1e-30) if U is not None else 0.0
    shown = src
    if U is not None and umax > 0:
        shown = WarpByVector(Input=src, Vectors=["POINTS", "U"])
        shown.ScaleFactor = 0.1 * L / umax
    s = Show(shown, view)
    _colour(s, view, "POINTS", colour, "Cool to Warm", title=f"{colour} [MPa]" if colour == "vonMises" else colour)
    return s, (0.1 * L / umax if umax else 0)


def view_fem(src, view, d):
    _, scale = _warped(src, view, d)
    return f"FEM: von Mises stress, displacement x{scale:.0f}"


def view_heat(src, view, d):
    s = Show(src, view)
    _colour(s, view, "POINTS", "T", "Inferno (matplotlib)", title="T [C]")
    return f"Heat: temperature at t = {_field(d, 'time', 0.0):.3g} s"


def view_thermomech(src, view, d):
    _, scale = _warped(src, view, d)
    return f"Build: von Mises stress, distortion x{scale:.0f}"


def view_meltpool(src, view, d):
    # the model's half y >= 0 (when half-symmetric): its y = 0 face is the track's cross-section
    s = Show(src, view)
    _try(s, "Representation", "Surface")                    # 3-D image data show as an outline by default
    Tl = _field(d, "T_liquidus", 1350.0)
    T = d.GetPointData().GetArray("T_peak").GetRange()
    _colour(s, view, "POINTS", "T_peak", "Inferno (matplotlib)", rng=(T[0], max(1.6 * Tl, T[0] + 1.0)),
            title="T_peak [C]")
    edge = Show(Contour(Input=src, ContourBy=["POINTS", "T_peak"], Isosurfaces=[Tl]), view)
    _plain(edge, [0.2, 0.8, 1.0])
    _try(edge, "Representation", "Wireframe")
    edge.Opacity = 0.35
    return f"Melt pool: peak temperature; fusion boundary (T_peak = {Tl:.0f} C) in blue"


def view_scanpath(src, view, d):
    b, L = _bounds(d)
    tube = Tube(Input=ExtractSurface(Input=src))          # Tube needs polygonal data
    tube.Radius = 0.006 * L
    _try(tube, "NumberofSides", 12)
    s = Show(tube, view)
    _colour(s, view, "CELLS", "t_start", "Viridis (matplotlib)", title="start [s]")
    return "Scan path"


def view_powder(src, view, d):
    g = Glyph(Input=src, GlyphType="Sphere")
    g.ScaleArray = ["POINTS", "diameter"]
    g.ScaleFactor = 1.0
    _try(g, "GlyphMode", "All Points")
    _try(g.GlyphType, "ThetaResolution", 16)
    _try(g.GlyphType, "PhiResolution", 16)
    s = Show(g, view)
    _colour(s, view, "POINTS", "diameter", "Cool to Warm", title="diameter [um]")
    return "Powder layer"


def view_keyhole(src, view, d):
    pd = d.GetPointData()
    if pd.GetArray("T_peak") is not None:                    # 3-D end state
        surf = Contour(Input=src, ContourBy=["POINTS", "fill"], Isosurfaces=[0.5])
        _try(surf, "ComputeScalars", 1)
        s = Show(surf, view)
        _colour(s, view, "POINTS", "T_peak", "Inferno (matplotlib)", title="T_peak [C]")
        return "Keyhole: end state, metal surface by peak temperature"
    s = Show(src, view)                                      # a section or a 3-D snapshot
    _try(s, "Representation", "Surface")
    _colour(s, view, "POINTS", "T" if pd.GetArray("T") is not None else "fill",
            "Cool to Warm", title="T [C]" if pd.GetArray("T") is not None else "fill")
    return "Keyhole"


def view_phasefield(src, view, d):
    s = Show(src, view)
    _colour(s, view, "POINTS", "c", "Viridis (matplotlib)", title="c / c_inf")
    line = Show(Contour(Input=src, ContourBy=["POINTS", "phi"], Isosurfaces=[0.0]), view)
    _plain(line, [0, 0, 0])
    line.LineWidth = 1.5
    if not SCENE:
        view.InteractionMode = "2D"
    return "Phase field: solute and the solid-liquid interface"


def view_phasefield3d(src, view, d):
    pd = d.GetPointData()
    names = [pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays()) if pd.GetArrayName(i) != "phi"]
    surf = Contour(Input=src, ContourBy=["POINTS", "phi"], Isosurfaces=[0.0])
    _try(surf, "ComputeScalars", 1)
    s = Show(surf, view)
    if names:
        _colour(s, view, "POINTS", names[0], "Viridis (matplotlib)", title=f"{names[0]} [wt%]")
    return "Phase field 3-D: the solid surface"


def view_grains(src, view, d):
    solid = Threshold(Input=src, Scalars=["POINTS", "grain"])
    if not _try(solid, "LowerThreshold", -0.5) or not _try(solid, "UpperThreshold", 1e9):
        _try(solid, "ThresholdRange", [-0.5, 1e9])
    _try(solid, "ThresholdMethod", "Between")
    s = Show(solid, view)
    _rgb(s, "ipf_rgb")
    return "Grains: inverse-pole-figure colours along z"


def view_ebsd(src, view, d):
    s = Show(src, view)
    _rgb(s, "ipf_rgb")
    if not SCENE:
        view.InteractionMode = "2D"
    return "EBSD: inverse-pole-figure colours"


def view_mesh(src, view, d):
    s = Show(src, view)
    if d.GetCellData().GetArray("material") is not None:
        _colour(s, view, "CELLS", "material", "Cool to Warm", title="material")
    else:
        _plain(s, [0.72, 0.74, 0.78])
    _try(s, "Representation", "Surface With Edges")
    return "Mesh"


def view_surface(src, view, d):
    s = Show(src, view)
    cd = d.GetCellData()
    names = [cd.GetArrayName(i) for i in range(cd.GetNumberOfArrays())]
    if names:
        _colour(s, view, "CELLS", names[0], "Viridis (matplotlib)", title=names[0])
        return f"Surface coloured by {names[0]}"
    _plain(s, [0.72, 0.74, 0.78])
    return "Surface"


PRESETS = dict(geometry=view_geometry, fem=view_fem, inherent_strain=view_fem, heat=view_heat,
               thermomech=view_thermomech, meltpool=view_meltpool, scanpath=view_scanpath, powder=view_powder,
               keyhole=view_keyhole, phasefield=view_phasefield, phasefield3d=view_phasefield3d,
               grains=view_grains, ebsd=view_ebsd, mesh=view_mesh, surface=view_surface, freesurface=view_keyhole)


def show_file(path, view=None, time=None, size=(1000, 760)):
    """Open ``path`` in ``view`` (a new render view by default) with its module's preset.
    Returns (view, module name, title)."""
    from paraview.simple import CreateView
    view = view or CreateView("RenderView")
    SetActiveView(view)
    view.ViewSize = list(size)
    view.OrientationAxesVisibility = 1
    _try(view, "UseColorPaletteForBackground", 0)
    view.Background = [1.0, 1.0, 1.0]
    _try(view, "BackgroundColorMode", "Single Color")
    src = OpenDataFile(path)
    times = list(getattr(src, "TimestepValues", []) or [])
    t = (time if time is not None else times[-1]) if times else None
    if t is not None:
        view.ViewTime = t
    d = _data(src, t)
    code = int(_field(d, "tpms_module", 0) or 0)
    name = NAMES.get(code, "unknown")
    title = PRESETS[name](src, view, d) if name in PRESETS else os.path.basename(path)
    unit = UNIT.get(_field(d, "length_unit_m", None), "?")
    label = Text(Text=f"{title}\n{os.path.basename(path)}  (lengths in {unit})")
    lab = Show(label, view)
    _try(lab, "Color", [0, 0, 0])
    _try(lab, "FontSize", 13)
    _try(lab, "WindowLocation", "Upper Left Corner", "UpperLeftCorner")
    if view.InteractionMode != "2D":
        view.CameraPosition = [1.0, -1.4, 0.9]
        view.CameraFocalPoint = [0.0, 0.0, 0.0]
        view.CameraViewUp = [0.0, 0.0, 1.0]
    ResetCamera(view)
    Render(view)
    return view, name, title


def _inputs(args):
    files = []
    for a in args:
        if os.path.isdir(a):
            files += sorted(p for p in glob.glob(os.path.join(a, "*")) if p.endswith((".vti", ".vtu", ".pvd")))
        else:
            files.append(a)
    return files


def main(argv):
    def opt(name, default=None):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default
    png_dir = opt("--png-dir")
    size = tuple(int(v) for v in opt("--size", "1000,760").split(","))
    time = opt("--time")
    files = _inputs([a for a in argv if not a.startswith("--")] or PATHS)
    if not files:
        raise SystemExit(__doc__)
    views = []
    for f in files:
        view, name, title = show_file(f, time=float(time) if time else None, size=size)
        print(f"{os.path.basename(f)}: {name}: {title}")
        if png_dir:
            os.makedirs(png_dir, exist_ok=True)
            out = os.path.join(png_dir, os.path.splitext(os.path.basename(f))[0] + ".png")
            SaveScreenshot(out, view, ImageResolution=list(size))
        views.append(view)
    if not png_dir and len(sys.argv) > 1 and not hasattr(sys, "ps1"):
        from paraview.simple import Interact
        for v in views:
            Interact(v)
    return views


if __name__ == "__main__":
    main(sys.argv[1:])
