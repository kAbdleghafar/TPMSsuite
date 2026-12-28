"""ParaView images of fields on a lattice with its exact, smooth surface.

The input is an ImageData file (.vti) with the implicit function ``value`` (solid where it is
negative) and one or more scalar fields, all on the same points, as written by
``benchmarks/literature/femncocr_gyroid_hcp_asbuilt.py vtk``. The solid is cut out of the grid at
value = 0, so the voxels of the analysis mesh do not show.

    pvbatch tools/paraview/lattice_field_view.py FILE.vti FIELD:MIN:MAX:PRESET:OUT.png [...] [--size W,H]
    xvfb-run -a pvbatch ...                                   # on a machine without a display

PRESET is a ParaView colour map without its " (matplotlib)" suffix, e.g. Viridis or Magma, or ``rgb`` for
a field that holds the colours themselves (three uint8 components, e.g. grain orientations). The images
have no colour bar: the range is the one given. Tested with ParaView 5.11.
"""
import sys

from paraview.simple import (Clip, ColorBy, Connectivity, CreateView, ExtractSurface, GenerateSurfaceNormals,
                             GetColorTransferFunction, OpenDataFile, Render, ResetCamera, SaveScreenshot, Show)

SIZE = [900, 1500]


def main(argv):
    size = list(SIZE)
    if "--size" in argv:
        k = argv.index("--size")
        size = [int(v) for v in argv[k + 1].split(",")]
        argv = argv[:k] + argv[k + 2:]
    src = OpenDataFile(argv[0])
    solid = Clip(Input=src, ClipType="Scalar", Scalars=["POINTS", "value"], Value=0.0, Invert=1)
    part = Connectivity(Input=solid, ExtractionMode="Extract Largest Region")      # no loose corner pieces
    surf = GenerateSurfaceNormals(Input=ExtractSurface(Input=part), FeatureAngle=40.0)
    view = CreateView("RenderView")
    view.ViewSize = size
    view.OrientationAxesVisibility = 0
    view.UseColorPaletteForBackground = 0
    view.Background = [1.0, 1.0, 1.0]
    view.CameraParallelProjection = 1
    disp = Show(surf, view)
    disp.Interpolation = "Gouraud"
    disp.Specular = 0.0
    disp.Ambient, disp.Diffuse = 0.4, 0.7                  # light shading: the colours stay readable
    view.CameraPosition, view.CameraFocalPoint, view.CameraViewUp = [-16.0, -24.0, 12.0], [0.0, 0.0, 0.0], [0, 0, 1]
    ResetCamera(view)                                 # keeps the direction, fits the part
    view.CameraParallelScale *= 0.6                       # the default leaves a wide margin
    for item in argv[1:]:
        name, lo, hi, preset, png = item.split(":", 4)
        ColorBy(disp, ("POINTS", name))
        disp.MapScalars = 0 if preset == "rgb" else 1
        if preset == "rgb":
            disp.SetScalarBarVisibility(view, False)
            Render(view)
            SaveScreenshot(png, view, ImageResolution=size)
            print("wrote", png, flush=True)
            continue
        lut = GetColorTransferFunction(name)
        lut.ApplyPreset(f"{preset} (matplotlib)", True)
        lut.RescaleTransferFunction(float(lo), float(hi))
        disp.SetScalarBarVisibility(view, False)
        Render(view)
        SaveScreenshot(png, view, ImageResolution=size)
        print("wrote", png, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
