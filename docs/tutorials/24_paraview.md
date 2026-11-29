# Tutorial 24: ParaView, one export for every module

**Goal.** Write the results of any TPMSsuite module to ParaView files in one consistent way,
and open them with ready-made views. About 20 seconds.

**You will learn**
* the conventions every export follows (file types, units, array names, tags);
* the module adapters of `tpmsfem.io.paraview`, and time series;
* the viewer `tools/paraview/tpmssuite_view.py`, the demo of all modules, and one scene with
  all of them (`tools/paraview/combined_scene.py`).

![every module in ParaView](../img/paraview_gallery.png)

## The conventions

* **Files.** Regular grids (melt pool, phase field, grains, EBSD, geometry fields) are
  ImageData `.vti`, one point per cell centre, so Contour, Threshold and Slice work directly.
  Meshes (FEM, heat, residual stress), scan paths and powder particles are UnstructuredGrid
  `.vtu`. Time series are ParaView collections `.pvd`.
* **Lengths.** Part-scale modules (lattice mechanics, heat, residual stress, melt pool, scan
  paths) in **mm**; micro-scale modules (powder, keyhole, phase field, grains, EBSD) in **µm**.
* **Tags.** Every file carries, as field data, `tpms_module` (which module wrote it) and
  `length_unit_m` (1e-3 or 1e-6). The viewer reads them; your own ParaView scripts can too.
* **Arrays.** `T`, `T_peak` [°C]; `U` [mm]; `S` (xx, yy, zz, xy, yz, xz) and `vonMises`
  [MPa]; `G` [K/m], `R` [m/s], `cooling_rate` [K/s]; compositions in wt% under the element
  symbol; `grain` ids and `ipf_rgb` (inverse-pole-figure colour along z, 3 × uint8).
* **Encoding.** Compressed and base64-encoded inline by default: read by every ParaView,
  including builds that cannot read raw binary data (Ubuntu 24.04's ParaView 5.11).

## Step 1: geometry and a lattice under load

```python
import numpy as np
import tpmsfem as tf
from tpmsfem.fem.materials import TI6AL4V_LPBF
from tpmsfem.geometry import TPMS, lattice_cube
from tpmsfem.io import paraview as PV
from tpmsfem.mesh import voxelize

gyr = TPMS("gyroid", cell_size=4.0, kind="sheet", density=0.3)
print(PV.export_field(gyr, (0, 0, 0), (8, 8, 8), 0.2, "out/gyroid.vti"))

mesh = voxelize(lattice_cube(gyr, 4.0, plate=0.5), (0, 0, 0), (4, 4, 4), 0.4)
md = tf.SolidModel(mesh, TI6AL4V_LPBF.elastic())
z = mesh.points[:, 2]
top = np.flatnonzero(z > 4 - 1e-9)
md.fix(np.flatnonzero(z < 1e-9))
md.fix(top, (0, 1), 0.0)
md.fix(top, (2,), -0.004)
md.solve()
print(PV.export_model(md, "out/compression.vtu"))
```

Output (from the test run):

```text
out/gyroid.vti
out/compression.vtu
```

`export_field` samples any geometry `Field` (TPMS, implants, unions and intersections): the
array `value` is the implicit function (contour it at 0 for the surface) and `solid` marks the
inside. `export_model` writes a solved `SolidModel`: displacement, stresses, von Mises,
reactions, principal stresses and the plastic strain if any. Pass per-element results of the
post-processors (stacking-fault capacity, HCP fraction, fatigue life) as `extra_cell`.

## Step 2: a time series (heat)

```python
from tpmsfem.fem.materials import Material, ThermalProperties
from tpmsfem.geometry import box
from tpmsfem.thermal import HeatModel, geometric_steps

th = ThermalProperties.from_si(T=[20.0, 1600.0], k_W_mK=[7.0, 30.0], cp_J_kgK=[530.0, 750.0],
                               rho_kg_m3=4430.0, latent_J_kg=2.9e5, T_solidus=1604.0, T_liquidus=1660.0)
ti = Material("Ti64", E=110e3, nu=0.32, thermal=th)
hmesh = voxelize(box((0, 0, 0), (4, 4, 4)) & gyr, (0, 0, 0), (4, 4, 4), 0.4)
hm = HeatModel(hmesh, ti, T_initial=600.0)
hm.fix(np.flatnonzero(hmesh.points[:, 2] < 1e-9), 20.0)
series = PV.Series("out/cooling.pvd")
series.add(0.0, PV.export_heat(hm, series.file("heat", 0, "vtu")))
for i, dt in enumerate(geometric_steps(10.0, 0.2, 6), start=1):
    hm.step(dt)
    series.add(hm.time, PV.export_heat(hm, series.file("heat", i, "vtu")))
print(len(series.entries), "time steps in", series.path)
```

Output (from the test run):

```text
7 time steps in out/cooling.pvd
```

Open the `.pvd`: ParaView shows the time steps on its time bar. The same pattern works for
any module: write each state with `series.file(...)` names, then `series.add(time, file)`.
For a layer-by-layer build, `export_thermomech(tm, path)` writes the stresses, the
distortion and the temperature together.

## Step 3: process and microstructure

```python
from tpmsfem.process import ScanVector, raster
from tpmsfem.process import ebsd as E
from tpmsfem.process.powder import rain_powder

print(PV.export_scan_path(raster(0.0, 1.0, 0.0, 0.6, hatch=0.08, speed=800.0), "out/scan.vtu"))
bed = rain_powder((0.0, 200e-6, 0.0, 100e-6), 0.0, 40e-6, seed=1)
print(PV.export_powder(bed, "out/powder.vtu"), f"({len(bed)} particles)")

eul = np.zeros((40, 60, 3))
eul[:, 30:, 0] = np.radians(35.0)
m = E.EBSDMap(phase=np.ones((40, 60), int), euler=eul, step=(1.0, 1.0), extra={})
g = m.orientations()
labels = E.segment_grains(g, np.ones((40, 60), bool), 10.0, 10)
print(PV.export_ebsd(m, "out/ebsd.vti", labels=labels), f"({labels.max() + 1} grains)")
```

Output (from the test run):

```text
out/scan.vtu
out/powder.vtu (40 particles)
out/ebsd.vti (2 grains)
```

The other adapters follow the same pattern:

| module | function | writes |
|---|---|---|
| melt pool | `export_meltpool(res, path)` | `T`, `T_peak`, `melted`, `t_melt`, `t_solid`, `cooling_rate`, `G`, `R`, `growth_dir` |
| grains | `export_grains(ca_result, path)` or `export_grains(grain_result, path, meltpool=res)` | `grain`, `ipf_rgb`, `melted` |
| phase field | `export_phasefield(result, path)` (2-D or 3-D) | `phi`, `c` or every element in wt% |
| thermo-mechanical build | `export_thermomech(tm, path)` | the FEM fields and `T` |
| free-surface flow, keyhole end state | `export_freesurface(result, path)` | `fill`, `flag`, `T`, `T_peak` |
| meshes, surfaces | `export_mesh(mesh, path)`, `export_surface(verts, faces, path, cell_data=)` | cell data, per-facet values |
| keyhole runs | `tools/lbm/keyhole_to_vtk.py RUN.json` | sections, 3-D snapshots, end state |

## Step 4: the viewer

<!-- not run -->
```bash
pvpython tools/paraview/tpmssuite_view.py out/                       # every file, each in its own window
pvpython tools/paraview/tpmssuite_view.py out/ --png-dir shots/      # one picture per file
xvfb-run -a pvpython tools/paraview/tpmssuite_view.py out/ --png-dir shots/   # without a display
```

The viewer reads `tpms_module` and sets up the view: the TPMS surface; the deformed lattice
coloured by von Mises; the temperature; the melt pool's peak temperature with the fusion
boundary; scan paths as tubes; powder as spheres; phase-field solute with the interface;
grains and EBSD maps in inverse-pole-figure colours; a keyhole run's metal surface by peak
temperature. In the ParaView GUI: View > Python Shell > Run Script, with `PATHS` set at the
top of the script.

## Step 5: every module at once

<!-- not run -->
```bash
python tools/paraview/demo_exports.py paraview_demo/          # small runs of all modules, ~30 s
pvpython tools/paraview/tpmssuite_view.py paraview_demo/ --png-dir paraview_demo/shots
```

This writes the twelve files of the gallery at the top: geometry, FEM, heat (series),
thermo-mechanical build, melt pool, scan path, grains in the track, powder, 2-D phase field,
grain cellular automaton, EBSD and a keyhole run's end state.

## Step 6: one scene, from the part to the cells

![every module in one scene](../img/paraview_scene.png)

<!-- not run -->
```bash
pvpython tools/paraview/combined_scene.py paraview_demo/ --png scene.png
```

The combined scene puts every file of a folder in one view. The results span four orders of
magnitude (an 8 mm part, 1 um cells), so it is built in three rows:

* **part scale, true size (mm):** the TPMS part cut at the layer being printed, with that
  layer's scan path and the melt pool on it at true size, then the lattice under load, the
  heat model and the thermo-mechanical build;
* **track scale, magnified:** the melt pool and the grains grown in it;
* **micro scale, magnified:** powder, the keyhole run, the grain cellular automaton, the phase
  field and the EBSD map (flat maps stand upright).

Every object is labelled with its real size and its magnification, and grey lines lead from
the melt pool on the part to its magnified view and on to the micro scale. Without the
`--png` option it opens an interactive window to turn and zoom.

## Checks and limits

* `tests/test_paraview.py` decodes the files without VTK and checks the arrays, the grid
  and the tags.
* The adapters export what a module returns; for a quantity a module does not store (for
  example the melt pool at intermediate times), keep the snapshots the module offers.
* The keyhole movies (3-D snapshots cut along the track) have their own script,
  `tools/lbm/paraview_keyhole_3d.py` (tutorial 21).
