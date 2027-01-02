"""Level 1b from the as-built state: does the residual stress of the LPBF build change where and
how much HCP forms when the Fe50Mn30Co10Cr10 gyroid column is compressed?

1. Build. The thermo-mechanical build of cantor_gyroid_residual.py (4 x 4 x 8 mm graded gyroid on
   a 1 mm plate, 0.1 mm voxels, 0.4 mm lumps, cooling to 20 C, release onto a 3-2-1 support), with
   Fe50Mn30Co10Cr10 strength. No strength above room temperature was found for this alloy: yield
   and stiffness follow the temperature dependence of CoCrFeMnNi (cantor_material), scaled to 487.6
   MPa and 200 GPa. Expansion and thermal properties are those of CoCrFeMnNi.
2. Hand-over. The residual stress after release starts a fresh room-temperature model on the same
   mesh. The build's plastic strain is not carried over: the measured flow curve and the 0.94 % HCP
   belong to as-built material and already contain what the build did. HCP comes from the strain
   of the compression only.
3. Compression. As in Level 1b (femncocr_gyroid_hcp_1b.py: coupled, measured flow curve, kinetics
   through both points), plate bottom held, lattice top moved down.
4. Cases. Residual stress x 1, x 0.5 (a partial stress relief, or a build model that is too
   strong) and x 0 (stress-free reference on the same mesh and supports).

    python benchmarks/literature/femncocr_gyroid_hcp_asbuilt.py build         # ~2 h, resumable
    python benchmarks/literature/femncocr_gyroid_hcp_asbuilt.py run 1.0 1     # stress factor, n
    python benchmarks/literature/femncocr_gyroid_hcp_asbuilt.py vtk asbuilt.vti      # fields for ParaView
    python benchmarks/literature/femncocr_gyroid_hcp_asbuilt.py render asbuilt.vti   # ParaView images (pvbatch)
    python benchmarks/literature/femncocr_gyroid_hcp_asbuilt.py figure
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cantor_gyroid_residual as CR  # noqa: E402
import cantor_gyroid_solidification as CG  # noqa: E402
import cantor_material as CM  # noqa: E402
import femncocr_gyroid_hcp_1b as L1  # noqa: E402

import tpmsfem as tf  # noqa: E402
from tpmsfem.fem import constitutive as C  # noqa: E402
from tpmsfem.fem.materials import FlowTable, Material, TemperatureTable  # noqa: E402
from tpmsfem.fem.transformation import TransformingSolid  # noqa: E402
from tpmsfem.post import hcp_kinetics as HK  # noqa: E402

RES = L1.RES
FIG = L1.FIG.replace("hcp_1b.png", "hcp_asbuilt.png")
CKPT_DIR = os.environ.get("ASBUILT_CKPT_DIR", os.path.join(tempfile.gettempdir(), "femncocr_asbuilt_ckpt"))
CKPT_BUILD, STATE = os.path.join(CKPT_DIR, "build.pkl"), os.path.join(CKPT_DIR, "asbuilt_state.npz")
BUILD_STORE = os.path.join(RES, "femncocr_gyroid_build.json")
H_BUILD = 1500.0         # MPa, room-temperature hardening in the build, as in the CoCrFeMnNi build (with nearly none,
#                          the Newton steps do not converge); the stress above the measured as-built yield, where the
#                          flow curve starts, relaxes at the hand-over
STRAINS = [0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.02, 0.03, 0.04, 0.05]


def build_material():
    T = np.array([20.0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1250.0])
    k = CM.KIM2020
    # softening of CoCrFeMnNi to 900 C; above, its assumed 80 and 40 MPa unscaled (with less, Newton fails)
    c = HK.FEMNCOCR_LPBF["yield_MPa"] / k["yield_MPa"][0]
    sy = np.interp(T, np.r_[k["T_C"], 1100.0, 1250.0], np.r_[c * np.array(k["yield_MPa"]), 80.0, 40.0])
    r = sy / sy[0]
    E = L1.E_MPA * CM.youngs_modulus_MPa(T) / CM.youngs_modulus_MPa(20.0)
    alpha = TemperatureTable.mean_from_instantaneous(T, CM.cte_instantaneous(T), 20.0)
    return Material("Fe50Mn30Co10Cr10_build", E=L1.E_MPA, nu=L1.NU,
                    flow=FlowTable([0.0, 0.2], np.c_[sy, sy + 0.2 * H_BUILD * r], T, 0.0),
                    temperature=TemperatureTable(T=T, E=E, alpha=alpha, T_ref=20.0, T_cap=CM.LI2021["solidus_C"]),
                    thermal=CM.thermal_properties(), density=CM.LI2021["density_kg_m3"] * 1e-12)


def _vm(s):
    return np.asarray(C.von_mises(s))


def build():
    os.makedirs(CKPT_DIR, exist_ok=True)
    CR.CKPT = CKPT_BUILD                                     # CR._save writes here
    t0 = time.perf_counter()
    if os.path.exists(CKPT_BUILD):
        k0, tm = pickle.load(open(CKPT_BUILD, "rb"))
        print(f"resuming after lump {k0}", flush=True)
    else:
        from tpmsfem.residual.thermomech import ThermoMechanicalAM
        from tpmsfem.thermal import HeatModel

        mesh = CR.build_mesh()
        mats = {1: build_material(), 2: build_material()}
        md = tf.SolidModel(mesh, mats, T_initial=CG.T_PLATE)
        hm = HeatModel(mesh, mats, T_initial=CG.T_PLATE)
        hm.set_surface_losses(h=1e-5, emissivity=0.4, T_amb=CG.T_PLATE, face_filter=CR._top_faces)
        print(mesh.summary(), flush=True)
        tm = ThermoMechanicalAM(md, hm, layer_height=CR.LUMP, T_deposit=CM.LI2021["liquidus_C"],
                                layer_time=CR.LUMP / CG.LAYER * CR.LAYER_TIME, n_steps=6, first_step=0.05,
                                mech_every=2, T_plate=CG.T_PLATE,
                                substrate=np.flatnonzero(mesh.cell_data["material"] == 2), n_inc=CR.N_INC)
        tm.layer_of_cell = CR.connected_order(mesh, tm.layer_of_cell)
        tm.build(layers=0)
        k0 = 0
    CR._build_from(tm, k0, t0)
    tm.cool_down(T_room=20.0)
    tm.remove_from_plate()
    md, mesh = tm.model, tm.model.mesh
    lat = np.asarray(mesh.cell_data["material"]) == 1
    vm = _vm(md.stress().mean(axis=1))[lat]
    pe = md.plastic_strain()[1].mean(axis=1)[lat]
    np.savez(STATE, stress=md.stress(), plate_nodes=np.asarray(tm.plate_nodes))
    out = dict(vm_p50=float(np.median(vm)), vm_p95=float(np.percentile(vm, 95)), vm_max=float(vm.max()),
               build_peeq_p50=float(np.median(pe)), build_peeq_p95=float(np.percentile(pe, 95)),
               yield_MPa=HK.FEMNCOCR_LPBF["yield_MPa"], hardening_build_MPa=H_BUILD, seconds_last_session=time.perf_counter() - t0)
    json.dump(out, open(BUILD_STORE, "w"), indent=1)
    print("as-built state saved", out, flush=True)


PV_DIR = os.path.join(RES, "femncocr_gyroid_hcp_asbuilt_paraview")
PANELS = (("vonMises_residual_MPa", "(c) residual stress\nbefore loading", "viridis", 500, "von Mises [MPa]", "residual.png"),
          ("HCP_1pct_asbuilt", "(d) HCP at 1 %,\nas-built", "magma", 8, "HCP fraction [%]", "hcp_1pct_asbuilt.png"),
          ("HCP_1pct_stressfree", "(e) HCP at 1 %,\nstress-free", "magma", 8, "HCP fraction [%]", "hcp_1pct_stressfree.png"),
          ("HCP_5pct_asbuilt", "(f) HCP at 5 %,\nas-built", "magma", 25, "HCP fraction [%]", "hcp_5pct_asbuilt.png"))


def store(scale, n):
    return os.path.join(RES, f"femncocr_gyroid_hcp_asbuilt_s{scale:g}_n{n:g}.json")


def run(scale, n, last_strain=1.0, fine=1):
    t0 = time.time()
    d = np.load(STATE)
    mesh = CR.build_mesh()
    md = tf.SolidModel(mesh, {1: L1.material(), 2: L1.material()})
    lat = (np.asarray(mesh.cell_data["material"]) == 1)
    z = mesh.points[:, 2]
    top, plate, H = np.flatnonzero(z > z.max() - 1e-9), d["plate_nodes"], float(z.max())
    if scale:
        md.set_initial_stress(scale * d["stress"])
    md.fix(plate)
    s0 = md.stress().mean(axis=1)
    md.solve(tol=1e-6, name="hand-over")                     # what little is out of balance or above yield relaxes
    s1 = md.stress().mean(axis=1)
    pe0 = md.plastic_strain()[1].mean(axis=1)
    u0 = md.displacement().copy()
    law, factor = HK.femncocr_lpbf_two_point(n, L1.E_MPA), HK.StressStateFactor(L1.DV)
    ts = TransformingSolid(md, law, dV=L1.DV, stress_factor=factor, hardening=L1.H_HCP, cells=np.flatnonzero(lat))
    md.fix(top, (0, 1), u0[top][:, :2])
    out = dict(stress_scale=scale, n=n, vm_start_p50=float(np.median(_vm(s1[lat]))),
               vm_start_p95=float(np.percentile(_vm(s1[lat]), 95)),
               handover_change_p95_MPa=float(np.percentile(_vm(s1 - s0)[lat], 95)),
               handover_peeq_p95=float(np.percentile(pe0[lat], 95)), dV=L1.DV, h_MPa=L1.H_HCP, steps=[])
    print({k: v for k, v in out.items() if k != "steps"}, flush=True)
    last, maps = 0.0, {}
    for eps in STRAINS:
        if eps > last_strain + 1e-9:
            break
        md.fix(top, (2,), u0[top, 2] - eps * H)
        ts.solve(n_inc=fine * max(2, int(np.ceil((eps - last) / L1.STEP - 1e-9))), tol=1e-6)
        last = eps
        sig = md.stress().mean(axis=1)[lat]
        dpe = (md.plastic_strain()[1].mean(axis=1) - pe0)[lat]
        f = ts.fraction().mean(axis=1)[lat]
        q, y = _vm(sig), dpe > 1e-6
        eta = C.trace(sig) / 3 / np.maximum(q, 1e-9)
        new = f - law.f0                                     # and where it sits, by the sign of the mean stress
        row = dict(strain=eps, nominal_stress_MPa=float(abs(md.reactions()[top, 2].sum()) / CG.L_CELL ** 2),
                   yielding=float(y.mean()), peeq_mean=float(dpe.mean()), peeq_p95=float(np.percentile(dpe, 95)),
                   hcp=L1.stats(f), new_hcp_mean=float(new.mean()),
                   new_hcp_in_tension=float(new[eta > 0].sum() / max(new.sum(), 1e-30)))
        out["steps"].append(row)
        if abs(eps - 0.01) < 1e-9 or abs(eps - 0.05) < 1e-9:
            maps[f"hcp_{100 * eps:.0f}"] = f.astype(np.float32)
        print(f"s={scale:g} n={n:g} eps {100 * eps:4.1f} %: {row['nominal_stress_MPa']:6.2f} MPa, yielding {100 * row['yielding']:5.1f} %, "
              f"PEEQ p95 {100 * row['peeq_p95']:.2f} %, HCP mean {100 * f.mean():.2f} p95 {100 * row['hcp']['p95']:.2f} %, "
              f"{time.time() - t0:.0f} s", flush=True)
        if fine == 1:
            out["seconds"] = time.time() - t0
            json.dump(out, open(store(scale, n), "w"), indent=1)
    if fine == 1 and n == 1:
        np.savez_compressed(store(scale, n)[:-5] + ".npz", ijk=mesh.cell_data["ijk"][lat].astype(np.int16),
                            vm_start=_vm(s1[lat]).astype(np.float32), **maps)
    return out


def vtk(path, refine=2):
    """The residual stress, and the HCP fields of the n = 1 cases that are finished, for ParaView: node averages
    on a grid finer than the mesh, next to the gyroid's own implicit function (``value``)."""
    from immi_snapshots import node_average
    from scipy import ndimage

    from tpmsfem.io import paraview as PV

    mesh = CR.build_mesh()
    lat = np.asarray(mesh.cell_data["material"]) == 1
    ijk = mesh.cell_data["ijk"][lat].astype(int)
    ijk = ijk - np.array([int(round(CR.MARGIN / CR.VOX))] * 2 + [int(round(CR.PLATE / CR.VOX))])
    n = np.array([int(round(CG.L_CELL / CR.VOX))] * 2 + [int(round(CR.HEIGHT / CR.VOX))])
    occ = np.zeros(n, bool)
    occ[tuple(ijk.T)] = True
    x = [np.arange(refine * k + 1) * CR.VOX / refine for k in n]
    data = dict(value=np.asarray(CG.gyroid()(*np.meshgrid(*x, indexing="ij"))).astype(np.float32))

    def add(name, v):
        grid = np.zeros(n)
        grid[tuple(ijk.T)] = v
        at = np.meshgrid(*[q / CR.VOX for q in x], indexing="ij")
        data[name] = ndimage.map_coordinates(node_average(occ, grid), at, order=1).astype(np.float32)

    add("vonMises_residual_MPa", _vm(np.load(STATE)["stress"].mean(axis=1)[lat]))
    for s, tag in ((1.0, "asbuilt"), (0.5, "half"), (0.0, "stressfree")):
        f = store(s, 1)[:-5] + ".npz"
        if os.path.exists(f):
            d = np.load(f)
            assert np.array_equal(d["ijk"], mesh.cell_data["ijk"][lat])
            for k in ("hcp_1", "hcp_5"):
                if k in d.files:
                    add(f"HCP_{k[4:]}pct_{tag}", 100 * d[k])
    PV.write_image(path, data, spacing=CR.VOX / refine, field_data=PV.tags("geometry", "mm", level=0.0))
    print("wrote", path, sorted(data))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MUTED, GRID, BLUE, ORANGE, INK = "#52514e", "#e4e3df", "#2a78d6", "#eb6834", "#0b0b0b"
    cases = ((1.0, "as-built", ORANGE), (0.5, "half the residual stress", MUTED), (0.0, "stress-free", BLUE))
    r = {k: json.load(open(store(k, 1)))["steps"] for k, _, _ in cases}
    fig = plt.figure(figsize=(16, 4.6))
    gs = fig.add_gridspec(1, 2, wspace=0.24, left=0.04, right=0.47, top=0.86, bottom=0.13)
    e = [100 * v["strain"] for v in r[1.0]]
    for k, (ylab, title) in enumerate((("nominal compressive stress [MPa]", "(a) response"),
                                       ("HCP fraction [%]", "(b) HCP (solid: 95th percentile, dashed: mean)"))):
        ax = fig.add_subplot(gs[k])
        for s, lab, col in cases:
            if k == 0:
                ax.plot(e, [v["nominal_stress_MPa"] for v in r[s]], "o-", color=col, lw=1.7, ms=3.5, label=lab)
            else:
                ax.plot(e, [100 * v["hcp"]["p95"] for v in r[s]], "-", color=col, lw=1.8, label=lab)
                ax.plot(e, [100 * v["hcp"]["mean"] for v in r[s]], "--", color=col, lw=1.5)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set(xlabel="nominal compressive strain [%]", ylabel=ylab, xlim=(0, 5.1), ylim=(0, None))
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.legend(fontsize=8, frameon=False, loc="lower right" if k == 0 else "upper left")
    for k, (_, title, cmap, vmax, unit, png) in enumerate(PANELS):
        ax = fig.add_axes([0.488 + 0.128 * k, 0.17, 0.12, 0.69])
        ax.imshow(plt.imread(os.path.join(PV_DIR, png)))
        ax.set_axis_off()
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        cax = fig.add_axes([0.498 + 0.128 * k, 0.125, 0.1, 0.025])
        cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, vmax), cmap), cax=cax, orientation="horizontal",
                          extend="max")
        cb.set_label(unit, fontsize=8)
        cb.ax.tick_params(labelsize=7.5)
    fig.savefig(FIG, dpi=200)
    print("wrote", FIG)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "run":
        a = [float(v) for v in sys.argv[2:]]
        run(a[0], a[1], *(a[2:3] or [1.0]), fine=int(a[3]) if len(a) > 3 else 1)
    elif cmd == "vtk":
        vtk(sys.argv[2])
    elif cmd == "render":                                    # needs ParaView (pvbatch) and, without a display, xvfb
        os.makedirs(PV_DIR, exist_ok=True)
        view = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "paraview", "lattice_field_view.py")
        items = [f"{f}:0:{v}:{c.capitalize()}:{os.path.join(PV_DIR, png)}" for f, _, c, v, _, png in PANELS]
        subprocess.run(["xvfb-run", "-a", "pvbatch", view, sys.argv[2], *items], check=True, timeout=600)
    else:
        figure()
