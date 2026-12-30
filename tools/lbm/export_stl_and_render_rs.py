"""Export the 5 um depowdered as-built Gyroid to a watertight binary STL and render
pure-white ParaView 3-D visuals of the STL + as-built J2 residual stresses.

Run with:
    xvfb-run -a pvpython tools/lbm/export_stl_and_render_rs.py --data <dir> --out <artifact_dir>
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import vtk
from vtk.util import numpy_support
import paraview.simple as pvs


def export_watertight_stl(solid_mask: np.ndarray, dx_mm: float, stl_path: str, smooth_iters: int = 10) -> dict:
    """Convert 3-D boolean voxel mask (nx, ny, nz) to a closed binary STL via vtkFlyingEdges3D."""
    t0 = time.perf_counter()
    # Pad by 1 voxel on all 6 faces so exterior boundaries are closed & watertight
    pad = np.pad(solid_mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    nx, ny, nz = pad.shape

    img = vtk.vtkImageData()
    img.SetDimensions(nx, ny, nz)
    img.SetSpacing(dx_mm, dx_mm, dx_mm)
    img.SetOrigin(-dx_mm, -dx_mm, -dx_mm)
    # VTK expects Fortran (x-fastest) memory ordering
    flat = np.ascontiguousarray(pad.ravel(order="F"))
    arr = numpy_support.numpy_to_vtk(flat, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    arr.SetName("solid")
    img.GetPointData().SetScalars(arr)

    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, 0.5)
    fe.ComputeNormalsOff()
    fe.Update()
    poly = fe.GetOutput()

    if smooth_iters > 0:
        sm = vtk.vtkWindowedSincPolyDataFilter()
        sm.SetInputData(poly)
        sm.SetNumberOfIterations(int(smooth_iters))
        sm.SetPassBand(0.1)
        sm.FeatureEdgeSmoothingOff()
        sm.BoundarySmoothingOff()
        sm.NonManifoldSmoothingOn()
        sm.NormalizeCoordinatesOn()
        sm.Update()
        poly = sm.GetOutput()

    # Ensure consistent outward normals
    norm = vtk.vtkPolyDataNormals()
    norm.SetInputData(poly)
    norm.ConsistencyOn()
    norm.SplittingOff()
    norm.AutoOrientNormalsOn()
    norm.Update()
    poly = norm.GetOutput()

    writer = vtk.vtkSTLWriter()
    writer.SetFileName(stl_path)
    writer.SetInputData(poly)
    writer.SetFileTypeToBinary()
    writer.Write()

    mass = vtk.vtkMassProperties()
    mass.SetInputData(poly)
    mass.Update()
    bounds = poly.GetBounds()

    stats = dict(
        stl_path=stl_path,
        file_size_mb=os.path.getsize(stl_path) / (1024.0 * 1024.0),
        n_triangles=int(poly.GetNumberOfCells()),
        n_vertices=int(poly.GetNumberOfPoints()),
        bounds_mm=[float(b) for b in bounds],
        volume_mm3=float(mass.GetVolume()),
        surface_area_mm2=float(mass.GetSurfaceArea()),
        seconds=time.perf_counter() - t0,
    )
    print(
        f"STL exported: {stl_path} ({stats['file_size_mb']:.1f} MB, "
        f"{stats['n_triangles']:,} tris, {stats['n_vertices']:,} verts, "
        f"V={stats['volume_mm3']:.3f} mm^3, A={stats['surface_area_mm2']:.2f} mm^2, {stats['seconds']:.1f}s)",
        flush=True,
    )
    return stats


def _write_rs_vti(rs_npz: dict, vti_path: str):
    """Write cell-centered residual stress fields to a VTK XML ImageData (.vti) file."""
    solid = rs_npz["solid_mask"].astype(bool)
    h_mm = float(rs_npz["h_fem_mm"])
    nx, ny, nz = solid.shape

    img = vtk.vtkImageData()
    img.SetDimensions(nx + 1, ny + 1, nz + 1)
    img.SetSpacing(h_mm, h_mm, h_mm)
    img.SetOrigin(0.0, 0.0, 0.0)

    def _add_cell_arr(name, data, fill_val=0.0, dtype=np.float32):
        arr_np = np.where(np.isfinite(data), data, fill_val).astype(dtype)
        flat = np.ascontiguousarray(arr_np.ravel(order="F"))
        va = numpy_support.numpy_to_vtk(flat, deep=True)
        va.SetName(name)
        img.GetCellData().AddArray(va)

    _add_cell_arr("solid", solid.astype(np.uint8), fill_val=0, dtype=np.uint8)
    _add_cell_arr("sigma_vm", rs_npz["sigma_vm"], fill_val=0.0)
    _add_cell_arr("sigma_xx", rs_npz["sigma_xx"], fill_val=0.0)
    _add_cell_arr("sigma_yy", rs_npz["sigma_yy"], fill_val=0.0)
    _add_cell_arr("sigma_zz", rs_npz["sigma_zz"], fill_val=0.0)
    _add_cell_arr("sigma_h", rs_npz["sigma_h"], fill_val=0.0)
    _add_cell_arr("disp_mag_um", rs_npz["disp_mag_um"], fill_val=0.0)

    w = vtk.vtkXMLImageDataWriter()
    w.SetFileName(vti_path)
    w.SetInputData(img)
    w.SetDataModeToBinary()
    w.Write()
    return nx * h_mm, ny * h_mm, nz * h_mm


def _setup_white_view(width=1400, height=1100):
    pvs.Disconnect()
    pvs.Connect()
    view = pvs.CreateRenderView()
    view.ViewSize = [width, height]
    view.UseColorPaletteForBackground = 0
    view.Background = [1.0, 1.0, 1.0]
    view.OrientationAxesVisibility = 1
    view.OrientationAxesLabelColor = [0.12, 0.12, 0.12]
    view.OrientationAxesOutlineColor = [0.35, 0.35, 0.35]
    view.UseLight = 1
    view.KeyLightIntensity = 0.85
    view.FillLightKFRatio = 2.5
    view.BackLightKBRatio = 3.0
    return view


def _add_title(view, text_str: str, pos=(0.025, 0.945), font_size=18):
    t = pvs.Text()
    t.Text = text_str
    d = pvs.Show(t, view)
    d.Color = [0.10, 0.12, 0.16]
    d.FontFamily = "Arial"
    d.FontSize = font_size
    d.Bold = 1
    d.WindowLocation = "Any Location"
    d.Position = list(pos)
    return t, d


def _add_subtitle(view, text_str: str, pos=(0.025, 0.905), font_size=13):
    t = pvs.Text()
    t.Text = text_str
    d = pvs.Show(t, view)
    d.Color = [0.32, 0.36, 0.42]
    d.FontFamily = "Arial"
    d.FontSize = font_size
    d.Bold = 0
    d.WindowLocation = "Any Location"
    d.Position = list(pos)
    return t, d


def _set_iso_camera(view, cx=1.0, cy=1.0, cz=1.0, dist=4.9, elev_deg=26.0, azim_deg=38.0):
    el = np.deg2rad(elev_deg)
    az = np.deg2rad(azim_deg)
    view.CameraFocalPoint = [cx, cy, cz - 0.05]
    view.CameraPosition = [
        cx + dist * np.cos(el) * np.cos(az),
        cy + dist * np.cos(el) * np.sin(az),
        cz + dist * np.sin(el),
    ]
    view.CameraViewUp = [0.0, 0.0, 1.0]
    view.CameraViewAngle = 30.0


def render_stl_preview(stl_path: str, out_png: str, stats: dict):
    view = _setup_white_view(1400, 1100)
    src = pvs.STLReader(FileNames=[stl_path])
    disp = pvs.Show(src, view)
    disp.Representation = "Surface"
    disp.DiffuseColor = [0.56, 0.60, 0.65]
    disp.Ambient = 0.16
    disp.Diffuse = 0.80
    disp.Specular = 0.35
    disp.SpecularPower = 28.0
    disp.Interpolation = "PBR" if hasattr(disp, "Interpolation") else "Gouraud"
    try:
        disp.Metallic = 0.35
        disp.Roughness = 0.42
    except Exception:
        pass

    _add_title(view, "As-Built Ti-6Al-4V Gyroid 2x2x2 (5 um Voxel Binary STL)")
    _add_subtitle(
        view,
        f"2.0 x 2.0 x 2.0 mm | {stats['n_triangles']:,} triangles | "
        f"V = {stats['volume_mm3']:.3f} mm^3 (rho = {stats['volume_mm3']/8.0*100:.1f}%) | "
        f"d50 = 28 um powder bed",
    )
    _set_iso_camera(view, dist=5.1, elev_deg=25.0, azim_deg=38.0)
    pvs.Render(view)
    pvs.SaveScreenshot(out_png, view, ImageResolution=[1400, 1100])
    print(f"Saved STL preview: {out_png}", flush=True)


def render_rs_views(vti_path: str, out_dir: str, rs_summ: dict):
    # 1. Von Mises Residual Stress (3-D full exterior)
    view = _setup_white_view(1400, 1100)
    src = pvs.XMLImageDataReader(FileName=[vti_path])
    thr = pvs.Threshold(Input=src)
    thr.Scalars = ["CELLS", "solid"]
    thr.LowerThreshold = 0.5
    thr.UpperThreshold = 1.5
    surf = pvs.ExtractSurface(Input=thr)

    disp = pvs.Show(surf, view)
    disp.Representation = "Surface"
    pvs.ColorBy(disp, ("CELLS", "sigma_vm"))
    lut = pvs.GetColorTransferFunction("sigma_vm")
    lut.ApplyPreset("Plasma (matplotlib)", True)
    lut.RescaleTransferFunction(0.0, 950.0)
    bar = pvs.GetScalarBar(lut, view)
    bar.Title = "Residual von Mises (MPa)"
    bar.ComponentTitle = ""
    bar.TitleColor = [0.10, 0.12, 0.16]
    bar.LabelColor = [0.10, 0.12, 0.16]
    bar.TitleFontSize = 14
    bar.LabelFontSize = 12
    bar.ScalarBarThickness = 18
    bar.ScalarBarLength = 0.55
    bar.Position = [0.84, 0.18]
    disp.SetScalarBarVisibility(view, True)

    _add_title(view, "As-Built Residual Stress: von Mises (Baseplate-Clamped, z = 0)")
    _add_subtitle(
        view,
        f"5 um print | h_FEM = {rs_summ['h_um']:.0f} um ({rs_summ['n_elements']:,} hex8) | "
        f"max = {rs_summ['max_vm_MPa']:.0f} MPa | P95 = {rs_summ['p95_vm_MPa']:.0f} MPa | "
        f"med = {rs_summ['fz_median_vm_MPa']:.0f} MPa",
    )
    _set_iso_camera(view, dist=5.2, elev_deg=25.0, azim_deg=38.0)
    pvs.Render(view)
    out_vm = os.path.join(out_dir, "gyroid_5um_rs_vm_3d.png")
    pvs.SaveScreenshot(out_vm, view, ImageResolution=[1400, 1100])
    print(f"Saved {out_vm}", flush=True)

    # 2. In-Plane Residual Stress sigma_xx (diverging tensile/compressive)
    pvs.ColorBy(disp, ("CELLS", "sigma_xx"))
    lut_xx = pvs.GetColorTransferFunction("sigma_xx")
    lut_xx.ApplyPreset("Cool to Warm", True)
    lut_xx.RescaleTransferFunction(-500.0, 500.0)
    bar_xx = pvs.GetScalarBar(lut_xx, view)
    bar_xx.Title = "Residual sigma_xx (MPa)"
    bar_xx.ComponentTitle = ""
    bar_xx.TitleColor = [0.10, 0.12, 0.16]
    bar_xx.LabelColor = [0.10, 0.12, 0.16]
    bar_xx.TitleFontSize = 14
    bar_xx.LabelFontSize = 12
    bar_xx.ScalarBarThickness = 18
    bar_xx.ScalarBarLength = 0.55
    bar_xx.Position = [0.84, 0.18]
    disp.SetScalarBarVisibility(view, True)
    # Hide old vm bar
    pvs.GetScalarBar(lut, view).Visibility = 0

    # Update title/subtitle
    view_xx = _setup_white_view(1400, 1100)
    src2 = pvs.XMLImageDataReader(FileName=[vti_path])
    thr2 = pvs.Threshold(Input=src2)
    thr2.Scalars = ["CELLS", "solid"]
    thr2.LowerThreshold = 0.5
    thr2.UpperThreshold = 1.5
    surf2 = pvs.ExtractSurface(Input=thr2)
    disp2 = pvs.Show(surf2, view_xx)
    disp2.Representation = "Surface"
    pvs.ColorBy(disp2, ("CELLS", "sigma_xx"))
    lut2 = pvs.GetColorTransferFunction("sigma_xx")
    lut2.ApplyPreset("Cool to Warm", True)
    lut2.RescaleTransferFunction(-500.0, 500.0)
    b2 = pvs.GetScalarBar(lut2, view_xx)
    b2.Title = "Residual sigma_xx (MPa)"
    b2.ComponentTitle = ""
    b2.TitleColor = [0.10, 0.12, 0.16]
    b2.LabelColor = [0.10, 0.12, 0.16]
    b2.TitleFontSize = 14
    b2.LabelFontSize = 12
    b2.ScalarBarThickness = 18
    b2.ScalarBarLength = 0.55
    b2.Position = [0.84, 0.18]
    disp2.SetScalarBarVisibility(view_xx, True)
    _add_title(view_xx, "As-Built In-Plane Residual Stress: sigma_xx (Tensile Red / Comp. Blue)")
    _add_subtitle(
        view_xx,
        f"Range [{rs_summ['sxx_p05_MPa']:.0f}, +{rs_summ['sxx_p95_MPa']:.0f}] MPa (P5-P95) | "
        f"Tensile volume fraction = {rs_summ['tensile_frac_sxx']*100:.1f}% | "
        f"Max distortion = {rs_summ['max_disp_um']:.1f} um",
    )
    _set_iso_camera(view_xx, dist=5.2, elev_deg=25.0, azim_deg=38.0)
    pvs.Render(view_xx)
    out_xx = os.path.join(out_dir, "gyroid_5um_rs_sxx_3d.png")
    pvs.SaveScreenshot(out_xx, view_xx, ImageResolution=[1400, 1100])
    print(f"Saved {out_xx}", flush=True)

    # 3. Cutaway Half-Section (y <= 1.0 mm) showing interior von Mises + baseplate gradient
    view_cut = _setup_white_view(1400, 1100)
    src3 = pvs.XMLImageDataReader(FileName=[vti_path])
    thr3 = pvs.Threshold(Input=src3)
    thr3.Scalars = ["CELLS", "solid"]
    thr3.LowerThreshold = 0.5
    thr3.UpperThreshold = 1.5
    clip = pvs.Clip(Input=thr3)
    clip.ClipType = "Plane"
    clip.ClipType.Origin = [1.0, 1.0, 1.0]
    clip.ClipType.Normal = [0.0, 1.0, 0.0]
    clip.Invert = 1
    disp3 = pvs.Show(clip, view_cut)
    disp3.Representation = "Surface"
    pvs.ColorBy(disp3, ("CELLS", "sigma_vm"))
    lut3 = pvs.GetColorTransferFunction("sigma_vm")
    lut3.ApplyPreset("Plasma (matplotlib)", True)
    lut3.RescaleTransferFunction(0.0, 950.0)
    b3 = pvs.GetScalarBar(lut3, view_cut)
    b3.Title = "Residual von Mises (MPa)"
    b3.ComponentTitle = ""
    b3.TitleColor = [0.10, 0.12, 0.16]
    b3.LabelColor = [0.10, 0.12, 0.16]
    b3.TitleFontSize = 14
    b3.LabelFontSize = 12
    b3.ScalarBarThickness = 18
    b3.ScalarBarLength = 0.55
    b3.Position = [0.84, 0.18]
    disp3.SetScalarBarVisibility(view_cut, True)
    _add_title(view_cut, "Interior Residual Stress Cutaway (y <= 1.0 mm) & Baseplate Gradient")
    scf_str = f"{rs_summ['pore_scf']:.2f}x" if rs_summ.get("pore_scf") else "n/a"
    _add_subtitle(
        view_cut,
        f"Baseplate-clamped Ti-6Al-4V (T_relax = 800 C) | "
        f"Internal LOF pores = {rs_summ['n_pores']:,} | Pore SCF = {scf_str}",
    )
    _set_iso_camera(view_cut, cx=1.0, cy=0.65, cz=1.0, dist=4.7, elev_deg=18.0, azim_deg=65.0)
    pvs.Render(view_cut)
    out_cut = os.path.join(out_dir, "gyroid_5um_rs_cutaway_3d.png")
    pvs.SaveScreenshot(out_cut, view_cut, ImageResolution=[1400, 1100])
    print(f"Saved {out_cut}", flush=True)


def decimate_stl_inplace(stl_path: str, target_reduction: float = 0.90) -> dict:
    """Quadric-decimate a dense voxel-extracted STL into a CAD/slicer-ready binary STL."""
    t0 = time.perf_counter()
    r = vtk.vtkSTLReader()
    r.SetFileName(stl_path)
    r.Update()
    poly = r.GetOutput()

    dec = vtk.vtkQuadricDecimation()
    dec.SetInputData(poly)
    dec.SetTargetReduction(float(target_reduction))
    dec.VolumePreservationOn()
    dec.Update()
    out_poly = dec.GetOutput()

    norm = vtk.vtkPolyDataNormals()
    norm.SetInputData(out_poly)
    norm.ConsistencyOn()
    norm.SplittingOff()
    norm.AutoOrientNormalsOn()
    norm.Update()
    out_poly = norm.GetOutput()

    w = vtk.vtkSTLWriter()
    w.SetFileName(stl_path)
    w.SetInputData(out_poly)
    w.SetFileTypeToBinary()
    w.Write()

    mass = vtk.vtkMassProperties()
    mass.SetInputData(out_poly)
    mass.Update()
    bounds = out_poly.GetBounds()

    stats = dict(
        stl_path=stl_path,
        file_size_mb=os.path.getsize(stl_path) / (1024.0 * 1024.0),
        n_triangles=int(out_poly.GetNumberOfCells()),
        n_vertices=int(out_poly.GetNumberOfPoints()),
        bounds_mm=[float(b) for b in bounds],
        volume_mm3=float(mass.GetVolume()),
        surface_area_mm2=float(mass.GetSurfaceArea()),
        decimation_reduction=float(target_reduction),
        seconds=time.perf_counter() - t0,
    )
    print(
        f"STL decimated: {stl_path} ({stats['file_size_mb']:.1f} MB, "
        f"{stats['n_triangles']:,} tris, {stats['n_vertices']:,} verts, "
        f"V={stats['volume_mm3']:.3f} mm^3, A={stats['surface_area_mm2']:.2f} mm^2, {stats['seconds']:.1f}s)",
        flush=True,
    )
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Directory containing gyroid_printed.npz & gyroid_residual_stress.npz")
    ap.add_argument("--out", required=True, help="Artifact output directory")
    ap.add_argument("--smooth-iters", type=int, default=10)
    ap.add_argument("--skip-stl", action="store_true", help="Reuse existing STL file instead of re-extracting")
    ap.add_argument("--rs-only-render", action="store_true", help="Only render residual stress views")
    ap.add_argument("--decimate", type=float, default=0.0, help="Optional quadric decimation reduction (e.g. 0.90)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    stl_path = os.path.join(args.out, "gyroid_2x2x2_asbuilt_5um.stl")
    stats_path = os.path.join(args.data, "stl_stats.json")

    if not args.rs_only_render:
        if not args.skip_stl or not os.path.exists(stl_path):
            p_npz = np.load(os.path.join(args.data, "gyroid_printed.npz"))
            dx_mm = float(p_npz["dx_um"]) * 1e-3
            solid_printed = p_npz["solid_printed"].astype(bool)
            stl_stats = export_watertight_stl(solid_printed, dx_mm, stl_path, smooth_iters=args.smooth_iters)
        else:
            with open(stats_path) as fh:
                stl_stats = json.load(fh)

        if args.decimate > 0.0:
            stl_stats = decimate_stl_inplace(stl_path, target_reduction=args.decimate)
        with open(stats_path, "w") as fh:
            json.dump(stl_stats, fh, indent=2)

        render_stl_preview(stl_path, os.path.join(args.out, "gyroid_5um_stl_preview.png"), stl_stats)

    rs_npz_path = os.path.join(args.data, "gyroid_residual_stress.npz")
    rs_json_path = os.path.join(args.data, "gyroid_rs_summary.json")
    if os.path.exists(rs_npz_path) and os.path.exists(rs_json_path):
        rs_npz = np.load(rs_npz_path)
        with open(rs_json_path) as fh:
            rs_summ = json.load(fh)["residual_stress"]
        vti_path = os.path.join(args.data, "gyroid_5um_rs.vti")
        _write_rs_vti(rs_npz, vti_path)
        render_rs_views(vti_path, args.out, rs_summ)


if __name__ == "__main__":
    main()
