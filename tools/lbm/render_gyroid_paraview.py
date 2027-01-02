"""Pure-white ParaView (pvpython) 3-D movie & still renderer for the 40-layer dx=10 um
2x2x2 Gyroid sheet LPBF print + J2 elastoplastic compression stress reveal.

Run headless with:
    xvfb-run -a pvpython tools/lbm/render_gyroid_paraview.py <data_dir> <out_dir>
"""
from __future__ import annotations

import glob
import json
import math
import os
import subprocess
import sys

import numpy as np
import vtk
from vtk.util import numpy_support
from paraview.simple import (
    ColorBy, Contour, Cylinder, GenerateSurfaceNormals, GetActiveViewOrCreate,
    GetColorTransferFunction, GetScalarBar, Hide, Outline, Render, SaveScreenshot,
    Show, Text, XMLImageDataReader, Box, Delete,
)


def _try(obj, prop, *vals):
    for v in vals:
        try:
            setattr(obj, prop, v)
            return True
        except Exception:
            pass
    return False


def write_vti(path: str, arrays: dict, spacing_mm: float, origin_mm=(0.0, 0.0, 0.0)):
    """Write a 3-D Fortran-ordered VTK XML ImageData (.vti) file with point data arrays."""
    first = next(iter(arrays.values()))
    nx, ny, nz = first.shape
    img = vtk.vtkImageData()
    img.SetDimensions(nx, ny, nz)
    img.SetSpacing(spacing_mm, spacing_mm, spacing_mm)
    img.SetOrigin(*origin_mm)
    pd = img.GetPointData()
    for name, arr in arrays.items():
        a = np.ascontiguousarray(arr.transpose(2, 1, 0)).ravel()
        va = numpy_support.numpy_to_vtk(a, deep=True)
        va.SetName(name)
        pd.AddArray(va)
    writer = vtk.vtkXMLImageDataWriter()
    writer.SetFileName(path)
    writer.SetInputData(img)
    writer.SetDataModeToBinary()
    writer.Write()


def make_temp_lut():
    """Metallic cool titanium gray at ambient -> warm orange/gold/white at melt pool."""
    lut = GetColorTransferFunction("T_C")
    # Control points: (T_C, R, G, B)
    pts = [
        25.0,   0.52, 0.56, 0.62,   # cool metallic titanium slate
        250.0,  0.48, 0.52, 0.60,   # warm solid
        700.0,  0.66, 0.34, 0.24,   # dull red HAZ
        1250.0, 0.88, 0.38, 0.08,   # bright orange
        1655.0, 0.98, 0.72, 0.10,   # liquidus gold
        2400.0, 1.00, 0.95, 0.55,   # hot melt pool
        3200.0, 1.00, 1.00, 0.95,   # peak keyhole white-yellow
    ]
    lut.RGBPoints = pts
    lut.ColorSpace = "RGB"
    lut.RescaleTransferFunction(25.0, 3200.0)
    _try(lut, "AutomaticRescaleRangeMode", "Never")
    return lut


def main():
    if len(sys.argv) < 3:
        print("Usage: pvpython render_gyroid_paraview.py <data_dir> <out_dir>")
        sys.exit(1)
    data_dir = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    png_dir = os.path.join(out_dir, "pv_frames")
    os.makedirs(png_dir, exist_ok=True)

    with open(os.path.join(data_dir, "gyroid_results.json")) as fh:
        meta = json.load(fh)
    P = np.load(os.path.join(data_dir, "gyroid_printed_10um.npz"))
    M = np.load(os.path.join(data_dir, "gyroid_mech_fields.npz"))

    build_state = P["build_state"]        # (200, 200, 200) int8
    build_Tpeak = P["build_Tpeak"]        # (200, 200, 200) float16
    solid_printed = P["solid_printed"]    # (200, 200, 200) bool
    T_sinter = float(meta["process"].get("T_sinter", 1350.0))
    dx_mm = float(meta["geometry"]["dx_um"]) * 1e-3
    nz_layer = int(round(meta["geometry"]["layer_um"] / meta["geometry"]["dx_um"]))
    n_layers = int(meta["geometry"]["n_layers"])

    # Downsample 2x to 100x100x100 for ultra-clean smooth Marching Cubes + fast rendering (still 20 um, 5 cells/wall!)
    # Wait: keep full 200x200x200 for the final static inspect PNG and 100x100x100 (padded by 1 zero cell on all 6 faces
    # so marching cubes closes the outer boundary faces cleanly!) for the 120-frame movie.
    def _pad_and_smooth(mask_bool, T_arr, ds=2):
        nx, ny, nz = mask_bool.shape
        if ds > 1:
            a, b, c = nx // ds, ny // ds, nz // ds
            f = mask_bool[:a*ds, :b*ds, :c*ds].reshape(a, ds, b, ds, c, ds).mean(axis=(1, 3, 5)).astype(np.float32)
            t = T_arr[:a*ds, :b*ds, :c*ds].reshape(a, ds, b, ds, c, ds).max(axis=(1, 3, 5)).astype(np.float32)
        else:
            f = mask_bool.astype(np.float32)
            t = T_arr.astype(np.float32)
        # pad with 1 cell of 0 on all 6 faces so Contour(0.5) generates closed outer walls
        fp = np.pad(f, 1, mode="constant", constant_values=0.0)
        tp = np.pad(t, 1, mode="edge")
        return fp, tp

    # Extract frames tar if needed
    fdir = os.path.join(data_dir, "frames")
    if not os.path.isdir(fdir):
        tar_p = os.path.join(data_dir, "gyroid_frames.tar.gz")
        if os.path.exists(tar_p):
            subprocess.run(["tar", "-xzf", tar_p, "-C", data_dir], check=True)
    frame_files = sorted(glob.glob(os.path.join(fdir, "L*_f*.npz")))
    print(f"Found {len(frame_files)} printing frames", flush=True)

    # Setup pure-white ParaView RenderView
    view = GetActiveViewOrCreate("RenderView")
    view.ViewSize = [1280, 720]
    _try(view, "UseColorPaletteForBackground", 0)
    view.Background = [1.0, 1.0, 1.0]
    _try(view, "BackgroundColorMode", "Single Color")
    view.OrientationAxesVisibility = 1
    _try(view, "OrientationAxesLabelColor", [0.15, 0.15, 0.15])
    _try(view, "OrientationAxesOutlineColor", [0.2, 0.2, 0.2])

    # Thin metallic build plate pedestal under z = 0
    plate = Box()
    plate.XLength = 2.16
    plate.YLength = 2.16
    plate.ZLength = 0.08
    plate.Center = [1.0, 1.0, -0.045]
    dp = Show(plate, view)
    dp.DiffuseColor = [0.78, 0.80, 0.83]
    dp.Specular = 0.25
    dp.Opacity = 1.0

    # Clean wireframe outline of 2.0 x 2.0 x 2.0 mm powder-bed build volume
    bbox = Box()
    bbox.XLength = 2.0
    bbox.YLength = 2.0
    bbox.ZLength = 2.0
    bbox.Center = [1.0, 1.0, 1.0]
    outl = Outline(Input=bbox)
    do = Show(outl, view)
    do.DiffuseColor = [0.65, 0.68, 0.72]
    do.LineWidth = 1.2

    # Laser beam indicator cylinder (updated per frame)
    beam = Cylinder()
    beam.Radius = 0.025
    beam.Height = 1.6
    beam.Resolution = 24
    db = Show(beam, view)
    db.DiffuseColor = [0.95, 0.22, 0.08]
    db.Ambient = 0.7
    db.Opacity = 0.75
    _try(db, "Orientation", [90.0, 0.0, 0.0])  # cylinder default axis is Y -> rotate 90 deg around X to align with Z

    # Title / status annotation (pure dark charcoal text on white background)
    txt = Text()
    txt.Text = ""
    dt_disp = Show(txt, view)
    dt_disp.Color = [0.10, 0.12, 0.16]
    dt_disp.FontSize = 16
    dt_disp.Bold = 1
    dt_disp.WindowLocation = "Upper Left Corner"

    # Helper for oblique camera at given azimuth [deg], elevation [deg], radius
    def set_cam(az_deg, el_deg=26.0, radius=4.6, focal=(1.0, 1.0, 0.92)):
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        cx = focal[0] + radius * math.cos(el) * math.cos(az)
        cy = focal[1] + radius * math.cos(el) * math.sin(az)
        cz = focal[2] + radius * math.sin(el)
        view.CameraPosition = [cx, cy, cz]
        view.CameraFocalPoint = list(focal)
        view.CameraViewUp = [0.0, 0.0, 1.0]
        view.CameraViewAngle = 30.0

    lut_T = make_temp_lut()
    sb_T = GetScalarBar(lut_T, view)
    sb_T.Title = "Temperature [°C]"
    sb_T.ComponentTitle = ""
    sb_T.TitleColor = [0.10, 0.12, 0.16]
    sb_T.LabelColor = [0.15, 0.17, 0.20]
    sb_T.TitleFontSize = 14
    sb_T.LabelFontSize = 12
    sb_T.ScalarBarLength = 0.42
    sb_T.WindowLocation = "Upper Right Corner"
    sb_T.Visibility = 1

    vti_tmp = os.path.join(out_dir, "_cur_frame.vti")
    fused_all = (build_state == 2) | ((build_state >= 1) & (build_Tpeak >= T_sinter))
    frame_idx = 0
    ds = 2
    h_ds = dx_mm * ds
    origin_ds = (-h_ds, -h_ds, -h_ds)

    reader = None
    cont = None
    norms = None
    disp_g = None

    def _update_gyroid_mesh(vti_path, scalar_name, lut_obj, solid_color=None):
        nonlocal reader, cont, norms, disp_g
        if reader is not None:
            Hide(norms, view)
            Delete(norms); Delete(cont); Delete(reader)
        reader = XMLImageDataReader(FileName=[vti_path])
        cont = Contour(Input=reader)
        cont.ContourBy = ["POINTS", "solid"]
        cont.Isosurfaces = [0.45]
        cont.ComputeScalars = 1
        norms = GenerateSurfaceNormals(Input=cont)
        _try(norms, "Splitting", 0)
        disp_g = Show(norms, view)
        disp_g.Specular = 0.28
        disp_g.SpecularPower = 24.0
        disp_g.Ambient = 0.12
        disp_g.Diffuse = 0.88
        if solid_color is not None:
            ColorBy(disp_g, None)
            disp_g.DiffuseColor = list(solid_color)
        else:
            ColorBy(disp_g, ("POINTS", scalar_name))
            disp_g.LookupTable = lut_obj
            disp_g.SetScalarBarVisibility(view, True)

    # ------------------------------------------------------------------ Part 1: Layer-by-layer printing
    n_print_frames = len(frame_files)
    for idx_f, fp in enumerate(frame_files):
        D = np.load(fp)
        L = int(D["layer"])
        z_mm = float(D["z_mm"])
        xl_mm = float(D["xl_mm"])
        yl_mm = float(D["yl_mm"])
        layer_st = D["layer_state"]          # (200, 200, 5)
        slab_T = D["slab_T"].astype(np.float32)  # (200, 200, 9) -> [k0 - 4 : k0 + 5]
        k0 = L * nz_layer
        k1 = k0 + nz_layer

        cur_solid = np.zeros_like(fused_all, dtype=bool)
        if k0 > 0:
            cur_solid[:, :, :k0] = fused_all[:, :, :k0]
        cur_solid[:, :, k0:k1] = (layer_st == 2)

        cur_T = np.full(fused_all.shape, 80.0, dtype=np.float32)
        t_k0 = max(0, k0 - 4)
        src_off = t_k0 - (k0 - 4)
        cur_T[:, :, t_k0:k1] = slab_T[:, :, src_off:src_off + (k1 - t_k0)]

        sf, tf = _pad_and_smooth(cur_solid, cur_T, ds=ds)
        write_vti(vti_tmp, {"solid": sf, "T_C": tf}, spacing_mm=h_ds, origin_mm=origin_ds)
        _update_gyroid_mesh(vti_tmp, "T_C", lut_T)

        if np.isfinite(xl_mm) and np.isfinite(yl_mm):
            beam.Center = [xl_mm, yl_mm, z_mm + 0.80]
            Show(beam, view)
        else:
            Hide(beam, view)

        az = 35.0 + 45.0 * (idx_f / max(n_print_frames - 1, 1))
        set_cam(az, el_deg=27.0, radius=4.7, focal=(1.0, 1.0, 0.85))
        txt.Text = (f"TPMSsuite LPBF | 2x2x2 Gyroid Sheet (2.0 mm, dx = 10 um)\n"
                    f"Layer {L + 1:02d}/{n_layers}   z = {z_mm:.2f} mm   (67 deg rotation)")
        Render(view)
        out_png = os.path.join(png_dir, f"frame_{frame_idx:04d}.png")
        SaveScreenshot(out_png, view, ImageResolution=[1280, 720])
        if idx_f == n_print_frames // 2:
            SaveScreenshot(os.path.join(out_dir, "gyroid_pv_printing_mid.png"), view, ImageResolution=[1280, 720])
        frame_idx += 1

    # ------------------------------------------------------------------ Part 2: Finished depowdered 3-D inspect
    Hide(beam, view)
    sb_T.Visibility = 0
    sf_full, _ = _pad_and_smooth(solid_printed, np.zeros_like(solid_printed, dtype=np.float32), ds=2)
    write_vti(vti_tmp, {"solid": sf_full}, spacing_mm=h_ds, origin_mm=origin_ds)
    _update_gyroid_mesh(vti_tmp, "solid", lut_T, solid_color=[0.56, 0.60, 0.66])
    rho_ab = meta["geometry"]["printed_rho"] * 100.0
    iou_v = meta["geometry"].get("aligned", meta["geometry"])["iou"] * 100.0
    n_spin = 24
    for s_i in range(n_spin):
        az = 80.0 + 110.0 * (s_i / max(n_spin - 1, 1))
        set_cam(az, el_deg=25.0, radius=4.35, focal=(1.0, 1.0, 0.98))
        txt.Text = (f"Depowdered As-Built 2x2x2 Gyroid Sheet (dx = 10 um)\n"
                    f"Relative Density: {rho_ab:.1f}%   |   CAD Overlap (IoU): {iou_v:.1f}%")
        Render(view)
        SaveScreenshot(os.path.join(png_dir, f"frame_{frame_idx:04d}.png"), view, ImageResolution=[1280, 720])
        if s_i == 4:
            SaveScreenshot(os.path.join(out_dir, "gyroid_pv_asbuilt_3d.png"), view, ImageResolution=[1280, 720])
        frame_idx += 1

    # ------------------------------------------------------------------ Part 3: J2 Compression Stress Finale
    ab_solid = M["ab_solid"].astype(bool)
    ab_vm = np.nan_to_num(M["ab_rs_vm"].astype(np.float32), nan=0.0)
    h_fem = float(M["h_fem_mm"])
    sf_m = np.pad(ab_solid.astype(np.float32), 1, mode="constant", constant_values=0.0)
    vm_m = np.pad(ab_vm, 1, mode="edge")
    write_vti(vti_tmp, {"solid": sf_m, "sigma_vm": vm_m}, spacing_mm=h_fem, origin_mm=(-h_fem, -h_fem, -h_fem))

    lut_S = GetColorTransferFunction("sigma_vm")
    lut_S.ApplyPreset("Cool to Warm", True)
    lut_S.RescaleTransferFunction(0.0, 1100.0)
    _try(lut_S, "AutomaticRescaleRangeMode", "Never")
    _update_gyroid_mesh(vti_tmp, "sigma_vm", lut_S)
    sb_S = GetScalarBar(lut_S, view)
    sb_S.Title = "von Mises Stress [MPa]"
    sb_S.ComponentTitle = ""
    sb_S.TitleColor = [0.10, 0.12, 0.16]
    sb_S.LabelColor = [0.15, 0.17, 0.20]
    sb_S.TitleFontSize = 14
    sb_S.LabelFontSize = 12
    sb_S.ScalarBarLength = 0.42
    sb_S.WindowLocation = "Upper Right Corner"
    sb_S.Visibility = 1

    mech_ab = meta["mechanical"]["as_built_with_rs"]
    mech_cad = meta["mechanical"]["cad"]
    n_mech = 24
    for m_i in range(n_mech):
        az = 190.0 + 90.0 * (m_i / max(n_mech - 1, 1))
        set_cam(az, el_deg=25.0, radius=4.35, focal=(1.0, 1.0, 0.98))
        txt.Text = (f"J2 Elastoplastic Compression (eps = 3.0%, with Residual Stress)\n"
                    f"As-Built E = {mech_ab['E_eff_MPa']/1e3:.2f} GPa  (CAD: {mech_cad['E_eff_MPa']/1e3:.2f} GPa)  |  "
                    f"Peak = {mech_ab['sigma_peak_MPa']:.0f} MPa")
        Render(view)
        SaveScreenshot(os.path.join(png_dir, f"frame_{frame_idx:04d}.png"), view, ImageResolution=[1280, 720])
        if m_i == 6:
            SaveScreenshot(os.path.join(out_dir, "gyroid_pv_stress_3d.png"), view, ImageResolution=[1280, 720])
        frame_idx += 1

    # Encode crisp H.264 MP4 movie via ffmpeg
    mp4_path = os.path.join(out_dir, "gyroid_2x2x2_printing_paraview.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", "10",
        "-i", os.path.join(png_dir, "frame_%04d.png"),
        "-vf", "format=yuv420p",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium",
        mp4_path,
    ], check=True)
    if os.path.exists(vti_tmp):
        os.remove(vti_tmp)
    print(f"RENDERED {frame_idx} frames -> {mp4_path}", flush=True)


if __name__ == "__main__":
    main()
