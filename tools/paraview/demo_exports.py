"""Small runs of every TPMSsuite module, exported for ParaView with tpmsfem.io.paraview: a test
of the exporters and the input of the gallery (tools/paraview/tpmssuite_view.py).

    python tools/paraview/demo_exports.py [OUT_DIR]        # default: paraview_demo/

Everything is coarse and quick (a few minutes on a laptop); the files are what a full run of the
same module writes. Written (OUT_DIR):

  01_geometry_gyroid.vti        TPMS field (contour value = 0)
  02_fem_compression.vtu        gyroid lattice under 0.1 % compression
  03_heat.pvd                   transient cooling of a gyroid block (series)
  04_thermomech.vtu             layer-by-layer build: temperature, stress, distortion
  05_meltpool.vti               single track on IN625: T_peak, G, R, cooling rate
  06_scanpath.vtu               scan path of the gyroid's layer at z = 4 mm (contours + hatches)
  07_grains_meltpool.vti        grains grown in the track (epitaxy + competitive growth)
  08_powder.vtu                 a powder layer (glyph spheres)
  09_phasefield_2d.vti          cells growing in the track's conditions (Nb segregation)
  10_grains_ca.vti              3-D grain cellular automaton along a track
  11_ebsd.vti                   an EBSD map with grains and KAM
  12_keyhole_final.vti          a keyhole run's end state (if tools/lbm/keyhole_runs has one)
"""
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import tpmsfem as tf  # noqa: E402
from tpmsfem.io import paraview as PV  # noqa: E402


def step(name):
    print(f"{name} ...", end=" ", flush=True)
    return time.time()


def done(t0, path):
    print(f"{time.time() - t0:.1f} s -> {os.path.basename(path)}", flush=True)


def main(out):
    os.makedirs(out, exist_ok=True)
    from tpmsfem.fem.materials import TI6AL4V_LPBF, Material, TemperatureTable, ThermalProperties
    from tpmsfem.geometry import TPMS, box, lattice_cube
    from tpmsfem.mesh import voxelize

    # 1. geometry
    t0 = step("geometry")
    gyr = TPMS("gyroid", cell_size=4.0, kind="sheet", density=0.3)
    done(t0, PV.export_field(gyr, (0, 0, 0), (8, 8, 8), 0.1, os.path.join(out, "01_geometry_gyroid.vti")))

    # 2. FEM: compression of a gyroid lattice
    t0 = step("fem")
    size, h = 4.0, 0.2
    mesh = voxelize(lattice_cube(TPMS("gyroid", cell_size=4.0, kind="sheet", density=0.35), size, plate=0.5),
                    (0, 0, 0), (size,) * 3, h)
    md = tf.SolidModel(mesh, TI6AL4V_LPBF.elastic())
    z = mesh.points[:, 2]
    top = np.flatnonzero(z > size - 1e-9)
    md.fix(np.flatnonzero(z < 1e-9))
    md.fix(top, (0, 1), 0.0)
    md.fix(top, (2,), -1e-3 * size)
    md.solve(solver="auto")
    done(t0, PV.export_model(md, os.path.join(out, "02_fem_compression.vtu")))

    # 3. heat: a gyroid block cooling, as a series
    t0 = step("heat")
    from tpmsfem.thermal import HeatModel, geometric_steps
    th = ThermalProperties.from_si(T=[20.0, 1600.0], k_W_mK=[7.0, 30.0], cp_J_kgK=[530.0, 750.0],
                                   rho_kg_m3=4430.0, latent_J_kg=2.9e5, T_solidus=1604.0, T_liquidus=1660.0)
    ti = Material("Ti64", E=110e3, nu=0.32, thermal=th)
    hmesh = voxelize(box((0, 0, 0), (4, 4, 4)) & TPMS("gyroid", cell_size=4.0, density=0.3), (0, 0, 0), (4, 4, 4), 0.25)
    hm = HeatModel(hmesh, ti, T_initial=600.0)
    hm.fix(np.flatnonzero(hmesh.points[:, 2] < 1e-9), 20.0)
    hm.set_surface_losses(h=0.01, emissivity=0.3, T_amb=20.0)
    series = PV.Series(os.path.join(out, "03_heat.pvd"))
    series.add(0.0, PV.export_heat(hm, series.file("heat", 0, "vtu")))
    for i, dt in enumerate(geometric_steps(20.0, 0.2, 12), start=1):
        hm.step(dt)
        series.add(hm.time, PV.export_heat(hm, series.file("heat", i, "vtu")))
    done(t0, series.path)

    # 4. thermo-mechanical build
    t0 = step("thermomech")
    from tpmsfem.residual.thermomech import ThermoMechanicalAM
    temp = TemperatureTable(T=[20.0, 800.0, 1600.0], E=[110e3, 70e3, 10e3], alpha=[8.6e-6, 10e-6, 11e-6],
                            T_ref=20.0, T_cap=1604.0)
    mat = Material("Ti64", E=110e3, nu=0.32, yield_stress=900.0, hardening=1000.0, temperature=temp, thermal=th)
    tmesh = voxelize(box((0, 0, 0), (3, 3, 2)), (0, 0, 0), (3, 3, 2), 0.25)
    smd = tf.SolidModel(tmesh, mat, T_initial=100.0)
    shm = HeatModel(tmesh, mat, T_initial=100.0)
    shm.set_surface_losses(h=0.01, emissivity=0.3, T_amb=100.0)
    tm = ThermoMechanicalAM(smd, shm, layer_height=0.5, T_deposit=1650.0, layer_time=2.0, n_steps=3, T_plate=100.0)
    tm.build(verbose=False)
    done(t0, PV.export_thermomech(tm, os.path.join(out, "04_thermomech.vtu")))

    # 5-7. melt pool, scan path, grains grown in the track
    t0 = step("meltpool")
    from tpmsfem.process import Evaporation, Laser, MeltPoolModel, ScanVector
    from tpmsfem.process import solidification as S
    th625 = ThermalProperties.from_si([20.0, 1290.0, 1350.0, 3000.0], [9.8, 26.0, 30.0, 30.0],
                                      [410.0, 650.0, 720.0, 720.0], 8440.0, 2.9e5, 1290.0, 1350.0)
    in625 = Material("IN625", E=208e3, nu=0.28, thermal=th625)
    mp = MeltPoolModel(in625, h=0.01, length=0.6, width=0.15, depth=0.08, T0=25.0, emissivity=0.4,
                       evaporation=Evaporation())
    res = mp.run(Laser(180.0, 0.35, 0.05, depth=0.015), [ScanVector(0.1, 0.0, 0.5, 0.0, speed=800.0)], t_extra=2e-4)
    done(t0, PV.export_meltpool(res, os.path.join(out, "05_meltpool.vti")))
    t0 = step("scanpath")
    from tpmsfem.process.scanpath import slice_scan_path
    path, _ = slice_scan_path(gyr, z=4.0, bounds=(0.0, 8.0, 0.0, 8.0), hatch=0.08, speed=800.0)
    done(t0, PV.export_scan_path(path, os.path.join(out, "06_scanpath.vtu"), z=4.0))    # the gyroid's layer at z = 4 mm
    t0 = step("grains in the track")
    gr = S.grow_grains(res, substrate_grain_size=0.03, seed=0)
    done(t0, PV.export_grains(gr, os.path.join(out, "07_grains_meltpool.vti"), meltpool=res))

    # 8. powder
    t0 = step("powder")
    from tpmsfem.process.powder import rain_powder
    bed = rain_powder((0.0, 400e-6, 0.0, 200e-6), 0.0, 40e-6, seed=1)
    done(t0, PV.export_powder(bed, os.path.join(out, "08_powder.vtu")))

    # 9. phase field (2-D)
    t0 = step("phase field")
    from tpmsfem.process import phasefield as PF
    fast = PF.IN625_NB.at_velocity(0.05, V_D=1.0)
    pf = PF.DirectionalPF(fast, G=1e7, V=0.05, width_m=1.2e-6, height_m=0.6e-6, W0_m=10e-9, seed=0)
    r = pf.run(1.0e-6 / 0.05, adapt_dt=True)
    done(t0, PV.export_phasefield(r, os.path.join(out, "09_phasefield_2d.vti")))

    # 10. grain CA along a track
    t0 = step("grain CA")
    from tpmsfem.process import grain_ca as CA
    sec = CA.TrackSection.from_meltpool(res, x_section=0.4, speed=800.0, x_start=0.1)
    kin = CA.TipKinetics.kgt(c0=4.0, k=0.48, m=-10.5, D=3e-9, gibbs_thomson=3.65e-7)
    grid = CA.CAGrid(origin=(0.0, -70e-6, -45e-6), shape=(40, 140, 45), dx=1e-6)
    grain, rot = CA.voronoi_substrate(grid, 8e-6, np.random.default_rng(0))
    ca = CA.GrainCA(grid, grain, rot, kin)
    ev = CA.track_events(grid, sec, [CA.Track(start=(-0.6e-3, 0.0), end=(0.4e-3, 0.0), z_top=0.0, t0=0.0)])
    done(t0, PV.export_grains(ca.run(ev).result(), os.path.join(out, "10_grains_ca.vti")))

    # 11. EBSD (synthetic map, as tutorial 22)
    t0 = step("ebsd")
    from tpmsfem.process import ebsd as E
    ny, nx = 60, 80
    y, x = np.mgrid[0:ny, 0:nx]
    eul = np.zeros((ny, nx, 3))
    eul[..., 0] = np.where(x < 40, 0.0, np.radians(30.0))
    eul[..., 1] = np.where(y < 30, 0.0, np.radians(25.0))
    eul[..., 2] = np.where((x >= 40) & (y >= 30), np.radians(40.0) * x / nx, 0.0)
    eul += np.random.default_rng(0).normal(0.0, np.radians(0.1), eul.shape)
    m = E.EBSDMap(phase=np.ones((ny, nx), int), euler=eul, step=(1.0, 1.0), extra={})
    g = m.orientations()
    valid = np.ones((ny, nx), bool)
    done(t0, PV.export_ebsd(m, os.path.join(out, "11_ebsd.vti"), labels=E.segment_grains(g, valid, 10.0, 10),
                            kam=E.kam(g, valid, 5.0)))

    # 12. keyhole (from an existing run, through its own exporter)
    run = os.path.join(ROOT, "tools", "lbm", "keyhole_runs", "T3_dx3.33um.json")
    if os.path.exists(run):
        t0 = step("keyhole")
        tmp = os.path.join(out, "_keyhole")
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "lbm", "keyhole_to_vtk.py"), run, "--parts", "final",
                        "--out", tmp, "--base64"], check=True, capture_output=True)
        shutil.move(os.path.join(tmp, "T3_dx3.33um_final.vti"), os.path.join(out, "12_keyhole_final.vti"))
        shutil.rmtree(tmp, ignore_errors=True)
        done(t0, os.path.join(out, "12_keyhole_final.vti"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paraview_demo")
