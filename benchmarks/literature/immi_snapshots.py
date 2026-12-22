"""Output snapshots for Figs. 2-6 of the TPMSsuite v1.1 paper (immi_figures.py): one field from each validated
case, at the validated settings, stored in benchmarks/literature/results/immi_snapshots/.

    cell    Fig. 2b  P sheet cell, rho* = 0.2, 60 voxels per side, IN718, uniaxial macro strain along z:
                     von Mises stress over the mean axial stress, averaged to the nodes          (~10 s)
    bridge  Fig. 3d  AM-Bench 2018 bridge, as-built sigma_xx (after removal from the build plate, before
                     the leg cut), taken from the thermo-mechanical run nist_ambench2018_tm.py --tag base
                     (step 3 of reproduce_v1.sh; about 80 min on 4 cores if it is not there yet)
    tracks  Fig. 4d  AM-Bench 2018-02 cases A-C at the calibrated settings: peak temperature in the
                     cross-section 0.75 of the way along the track                               (~8 min)
    pores   Fig. 6b  porosity-map tracks (IN625, 30 um powder layer) at three points of the map: peak
                     temperature in the cross-section 0.7 of the way along the track             (~2 min)
    render           pyvista images of the cell (Fig. 2b) and of the bridge (Fig. 3d), drawn offscreen
                     (pip install pyvista; on a headless Linux machine also the OSMesa library)

Each part re-checks itself against the stored validation results. Fig. 5c needs no snapshot here: it
reads the flow-solver sections of tracks T2 and T6 in tools/lbm/keyhole_runs/.

    python benchmarks/literature/immi_snapshots.py [cell bridge tracks pores render] [--force]
                                                   [--bridge-from=PATH]   (another tm run file than base.npz)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

SNAP = os.path.join(HERE, "results", "immi_snapshots")
CELL, BRIDGE, TRACKS, PORES = (os.path.join(SNAP, f"{k}.npz") for k in ("cell", "bridge", "tracks", "pores"))
CELL_PNG, BRIDGE_PNG = os.path.join(SNAP, "cell.png"), os.path.join(SNAP, "bridge.png")
CELL_CLIM = (0.0, 10.0)                  # von Mises / mean axial stress
BRIDGE_CLIM = (-600.0, 600.0)            # MPa
BRIDGE_PLATE_SHOWN = 4.0                 # mm of the plate strip drawn under the part
CONTOUR_X = 31.0                         # mm, the contour-method cut


def node_average(occ, val):
    """Values at the nodes of a voxel grid: the mean over the occupied cells around each node; nodes with no
    occupied cell take the value of the nearest one (so interpolation up to the surface stays inside the data)."""
    from scipy import ndimage

    n = np.array(occ.shape)
    acc, cnt = np.zeros(n + 1), np.zeros(n + 1)
    for a in (0, 1):
        for b in (0, 1):
            for e in (0, 1):
                sl = (slice(a, a + n[0]), slice(b, b + n[1]), slice(e, e + n[2]))
                acc[sl] += val * occ
                cnt[sl] += occ
    have = cnt > 0
    node = np.where(have, acc / np.maximum(cnt, 1), 0.0)
    _, ind = ndimage.distance_transform_edt(~have, return_indices=True)
    return node[tuple(ind)]


def cell():
    import ahmed_barsoum_2022 as AB
    import tpmsfem as tf
    from tpmsfem.fem.constitutive import von_mises
    from tpmsfem.fem.homogenize import homogenize
    from tpmsfem.mesh import voxelize

    n, L = 60, AB.L
    h = L / n
    mesh = voxelize(AB.lattice("P-S", 0.20), (0, 0, 0), (L, L, L), h, periodic=(True,) * 3)
    md = tf.SolidModel(mesh, AB.IN718)
    r = homogenize(md, components=(2,))                  # leaves the model in the zz load case
    sbar = float(r.C[0, 0]) * 1e-3                       # mean axial stress under the 1e-3 macro strain
    k = np.asarray(von_mises(np.asarray(md.stress()))).mean(axis=1) / sbar
    idx = np.rint(mesh.points / h).astype(int) % n       # periodic node grid, node j at j h
    acc, cnt = np.zeros((n, n, n)), np.zeros((n, n, n))
    for c in range(8):
        i = idx[mesh.cells[:, c]]
        np.add.at(acc, tuple(i.T), k)
        np.add.at(cnt, tuple(i.T), 1)
    from scipy import ndimage

    have = cnt > 0
    nod = np.where(have, acc / np.maximum(cnt, 1), 0.0)
    _, ind = ndimage.distance_transform_edt(~have, return_indices=True)
    nod = nod[tuple(ind)]
    np.savez_compressed(CELL, nodal=nod.astype(np.float32), n=n, L=L, vf=r.volume_fraction,
                        k_p50=np.median(k), k_p99=np.percentile(k, 99))
    print(f"cell: voxel fraction {r.volume_fraction:.4f}, von Mises / mean axial stress p50 {np.median(k):.2f}, "
          f"p99 {np.percentile(k, 99):.2f}", flush=True)


def bridge(src=None):
    import nist_ambench2018 as AB

    src = src or os.path.join(AB.OUT, "tm", "base.npz")
    if not os.path.exists(src):
        sys.exit(f"bridge: {src} not found; run  python {HERE}/nist_ambench2018_tm.py --tag base  first")
    d = np.load(src)
    an = json.load(open(os.path.join(HERE, "results", "ambench2018", "tm", "analysis_base.json")))
    if not np.allclose(d["deflection"], an["deflection"], atol=5e-4):
        sys.exit(f"bridge: {src} does not reproduce the stored deflections")
    c, h = d["centroids"], float(d["h"])
    lo = c.min(0) - 0.5 * h
    np.savez_compressed(BRIDGE, lo=lo, h=h, idx=np.rint((c - lo) / h - 0.5).astype(np.int16),
                        sxx=d["stress"][:, 0].astype(np.float32), material=d["material"].astype(np.int8),
                        deflection=d["deflection"])
    print(f"bridge: {len(c)} cells, ridge-1 deflection {d['deflection'][0]:.3f} mm (stored "
          f"{an['deflection'][0]:.3f} mm)", flush=True)


def tracks():
    import nist_ambench2018_tracks as T
    from tpmsfem.process import Evaporation, Laser, MeltPoolModel, ScanVector
    from tpmsfem.process.meltpool import fusion_zone

    store = json.load(open(os.path.join(HERE, "results", "ambench2018_tracks.json")))
    cal = store["calibration"]
    out = {}
    for case in T.CASES:
        c, track = T.CASES[case], 1.5
        x0, x1 = 0.15, 0.15 + track
        md = MeltPoolModel(T.MAT, cal["h"], length=x1 + 0.25, width=0.3, depth=0.2, T0=25.0,
                           liquid_k_factor=(1.0, 1.0, cal["f_z"]), emissivity=0.4, evaporation=Evaporation())
        res = md.run(Laser(c["P"], cal["A"], T.W_BEAM, depth=cal["delta"]), [ScanVector(x0, 0.0, x1, 0.0, c["v"])],
                     t_extra=0.3e-3)
        xs = x0 + 0.75 * track                           # the section fusion_zone measures in run_case
        w, dep = fusion_zone(res, xs)
        ref = store[T.key_of(case, cal["A"], cal["f_z"], cal["h"], cal.get("delta", 0.0))]
        if abs(1e3 * w - ref["width"]) > 0.05 or abs(1e3 * dep - ref["depth"]) > 0.05:
            sys.exit(f"tracks: case {case} gives {1e3 * w:.2f} / {1e3 * dep:.2f} um, stored "
                     f"{ref['width']:.2f} / {ref['depth']:.2f} um")
        out[case + "_T"] = res.T_peak[int(np.argmin(np.abs(res.x - xs)))].astype(np.float32)
        print(f"tracks: case {case} width {1e3 * w:.1f} um, depth {1e3 * dep:.1f} um (as stored)", flush=True)
    np.savez_compressed(TRACKS, y=res.y, z=res.z, T_sol=res.T_solidus, **out)


PORE_POINTS = ((100.0, 1500.0), (200.0, 1000.0), (250.0, 500.0))    # W, mm/s: lack of fusion, dense, keyhole


def pores():
    import porosity_maps as M
    from tpmsfem.process import Laser, MeltPoolModel, ScanVector
    from tpmsfem.process.meltpool import fusion_zone

    store = json.load(open(M.STORE))
    mat, A, delta, evap = M.material("IN625")
    layer, h, radius = M.LOCATELLI["layer"], 0.005, 0.030
    out = {}
    for P, v in PORE_POINTS:                             # as porosity_maps.track
        x0, x1 = 0.10, 0.90
        md = MeltPoolModel(mat, h, length=1.05, width=0.16, depth=0.20, powder=layer, T0=M.LOCATELLI["T0"],
                           emissivity=0.4, evaporation=evap, loss_limit=None)   # as porosity_maps.track
        res = md.run(Laser(P, A, radius, depth=delta), [ScanVector(x0, 0.0, x1, 0.0, v)], t_extra=2e-4)
        xs = x0 + 0.7 * (x1 - x0)
        w, d = fusion_zone(res, xs)
        ref = store[f"IN625|r=30|L={layer * 1e3:.0f}|T0={M.LOCATELLI['T0']:.0f}|P={P}|v={v:.0f}"]
        dp = 1e3 * (d if d is not None else -layer)
        if abs(1e3 * (w or 0.0) - ref["width_um"]) > 0.05 or abs(dp - ref["depth_into_plate_um"]) > 0.05:
            sys.exit(f"pores: {P:.0f} W {v:.0f} mm/s does not reproduce the stored track")
        tag = f"P{P:.0f}_v{v:.0f}"
        out[tag + "_T"] = res.T_peak[int(np.argmin(np.abs(res.x - xs)))].astype(np.float32)
        out[tag + "_wd"] = np.array([w or 0.0, d if d is not None else -layer])
        print(f"pores: {P:.0f} W, {v:.0f} mm/s: width {ref['width_um']:.1f} um, depth into the plate "
              f"{dp:.1f} um (as stored)", flush=True)
    np.savez_compressed(PORES, y=res.y, z=res.z, T_sol=res.T_solidus, layer=layer,
                        hatch=M.LOCATELLI["hatch"], **out)


def render():
    """Offscreen pyvista images: the cell's level-set surface coloured by the nodal field, and NIST's bridge
    geometry (with the plate strip's top) coloured by the node-averaged sigma_xx, both interpolated linearly."""
    import ahmed_barsoum_2022 as AB
    import nist_ambench2018 as NB
    import pyvista as pv
    from scipy import ndimage

    pv.OFF_SCREEN = True
    d = np.load(CELL)
    nod, n, L = d["nodal"], int(d["n"]), float(d["L"])
    m = 161
    g = pv.ImageData(dimensions=(m, m, m), spacing=(L / (m - 1),) * 3, origin=(0, 0, 0))
    g.point_data["phi"] = AB.lattice("P-S", 0.20)(*g.points.T)
    s = g.contour([0.0], scalars="phi")
    s.point_data["k"] = ndimage.map_coordinates(nod, (s.points / (L / n)).T, order=1, mode="grid-wrap")
    p = pv.Plotter(off_screen=True, window_size=(1400, 1400))
    p.set_background("white")
    p.add_mesh(s, scalars="k", cmap="viridis", clim=CELL_CLIM, show_scalar_bar=False, smooth_shading=True,
               specular=0.2)
    p.camera_position = "iso"
    p.camera.elevation = -8
    p.camera.zoom(1.3)
    p.enable_anti_aliasing("ssaa")
    p.screenshot(CELL_PNG)
    p.close()

    b = np.load(BRIDGE)
    lo, h, idx = b["lo"], float(b["h"]), b["idx"].astype(int)
    pad = idx.max(0) + 1
    occ, val = np.zeros(pad), np.zeros(pad)
    occ[tuple(idx.T)] = 1.0
    val[tuple(idx.T)] = b["sxx"]
    node = node_average(occ, val)                        # node j at lo + j h

    def coloured(mesh, edge=0.25):
        mm = mesh.triangulate().clean().subdivide_adaptive(max_edge_len=edge, max_tri_area=0.5 * edge ** 2)
        mm.point_data["sxx"] = ndimage.map_coordinates(node, ((mm.points - lo) / h).T, order=1, mode="nearest")
        return mm

    part = b["material"] == 1
    plate = ~part
    pc = lo + (idx[plate] + 0.5) * h
    pmin, pmax = pc.min(0) - 0.5 * h, pc.max(0) + 0.5 * h
    meshes = (coloured(pv.read(NB.fetch()["part.stl"])),
              coloured(pv.Box(bounds=(pmin[0], pmax[0], pmin[1], pmax[1], -BRIDGE_PLATE_SHOWN, 0.0))))
    p = pv.Plotter(off_screen=True, window_size=(3200, 1467))
    p.set_background("white")
    for mm in meshes:
        p.add_mesh(mm, scalars="sxx", cmap="RdBu_r", clim=BRIDGE_CLIM, show_scalar_bar=False,
                   interpolate_before_map=True, ambient=0.55, diffuse=0.5, specular=0.0)
    qc = lo + (idx[part] + 0.5) * h
    y0, y1, zt = qc[:, 1].min() - 0.5 * h, qc[:, 1].max() + 0.5 * h, qc[:, 2].max() + 0.5 * h
    pts = np.array([[CONTOUR_X, y0 - 0.05, -BRIDGE_PLATE_SHOWN], [CONTOUR_X, y0 - 0.05, zt + 0.05],
                    [CONTOUR_X, y1 + 0.05, zt + 0.05]])
    p.add_lines(np.array([pts[0], pts[1], pts[1], pts[2]]), color="black", width=5)
    p.camera_position = [(-30.0, -100.0, 45.0), (37.5, 2.0, 3.0), (0, 0, 1)]
    p.camera.zoom(1.75)
    p.enable_anti_aliasing("ssaa")
    p.screenshot(BRIDGE_PNG)
    p.close()
    print(f"render: {os.path.relpath(CELL_PNG, ROOT)}, {os.path.relpath(BRIDGE_PNG, ROOT)}", flush=True)


if __name__ == "__main__":
    os.makedirs(SNAP, exist_ok=True)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    src = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--bridge-from=")), None)
    done = {"cell": CELL, "bridge": BRIDGE, "tracks": TRACKS, "pores": PORES, "render": BRIDGE_PNG}
    for k in args or ["cell", "bridge", "tracks", "pores", "render"]:
        if os.path.exists(done[k]) and not force:
            print(f"{k}: stored ({os.path.relpath(done[k], ROOT)}); --force to recompute")
            continue
        {"cell": cell, "bridge": lambda: bridge(src), "tracks": tracks, "pores": pores, "render": render}[k]()
