"""Level 2 of the FCC -> HCP question: crystal plasticity in one hinge of the compressed
Fe50Mn30Co10Cr10 gyroid, with the HCP variants grain by grain.

1. Hinge. The interior spot with the most HCP in Level 1b (femncocr_gyroid_hcp_1b.py), averaged
   over 0.3 mm: x, y, z = 2.55, 2.05, 5.05 mm, wall 0.46 mm. A 0.7 mm cube around it is cut out and
   meshed again from the gyroid function with 1/60 mm voxels (6 per Level 1b voxel).
2. Loading. The cut faces follow the displacements of the Level 1b model (n = 1) up to 5 % nominal
   strain; the gyroid surfaces are free (submodelling).
3. Material. tpmsfem.fem.crystal with the constants of femncocr_crystal_calibration.py. Grains:
   Voronoi cells, ``width`` wide and three times as long along the build direction. The source
   study reports 9 um on average (columnar and cellular), which cannot be resolved here;
   the grain CA of the CoCrFeMnNi gyroid gives 28-100 um (area-weighted). So the width is a
   parameter: 50 and 100 um. Random orientations, or <110> within 15 deg of the build direction (the
   source reports a <101> texture without intensities).
4. Reference. The same cut-out with the Level 1b law (``j2``), so that a difference comes from the
   grains and not from the mesh or the boundary.

Averages leave out the 0.1 mm next to the cut faces.

    python benchmarks/literature/femncocr_hinge_crystal.py global              # Level 1b displacements, ~20 min
    python benchmarks/literature/femncocr_hinge_crystal.py run j2              # j2_s: stress-state factor of the grain model
    python benchmarks/literature/femncocr_hinge_crystal.py run w50_s0          # width [um], seed; _f fibre, _c coarse, _h half steps
    python benchmarks/literature/femncocr_hinge_crystal.py summary
    python benchmarks/literature/femncocr_hinge_crystal.py vtk hinge.vti       # fields for ParaView, then: render hinge.vti, figure
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cantor_gyroid_faults as GF  # noqa: E402
import cantor_gyroid_solidification as CG  # noqa: E402
import femncocr_crystal_calibration as CAL  # noqa: E402
import femncocr_gyroid_hcp_1b as L1  # noqa: E402

import tpmsfem as tf  # noqa: E402
from tpmsfem.fem import constitutive as C  # noqa: E402
from tpmsfem.fem.crystal import CrystalSolid  # noqa: E402
from tpmsfem.fem.transformation import TransformingSolid  # noqa: E402
from tpmsfem.mesh import mask_to_mesh  # noqa: E402
from tpmsfem.mesh.voxel import keep_connected  # noqa: E402
from tpmsfem.post import fcc_faults as FF  # noqa: E402
from tpmsfem.post import hcp_kinetics as HK  # noqa: E402

RES = os.path.join(HERE, "results")
GLOBAL = os.path.join(os.environ.get("HINGE_DIR", tempfile.gettempdir()), "femncocr_gyroid_1b_displacements.npz")
CENTRE, SIZE, MARGIN = np.array([2.55, 2.05, 5.05]), 0.7, 0.1             # mm
VOX, ASPECT = 1.0 / 60.0, 3.0
SAVE = (0.01, 0.05)                      # strains whose fields are kept (half precision)


def store(case):
    return os.path.join(RES, f"femncocr_hinge_{case}.json")


def global_run():
    """Level 1b, n = 1, keeping the displacements at every stored strain."""
    mesh = GF.build_mesh()
    md = tf.SolidModel(mesh, L1.material())
    z = mesh.points[:, 2]
    top = np.flatnonzero(z > z.max() - 1e-9)
    md.fix(np.flatnonzero(z < 1e-9))
    md.fix(top, (0, 1), 0.0)
    ts = TransformingSolid(md, HK.femncocr_lpbf_two_point(1.0, L1.E_MPA), dV=L1.DV,
                           stress_factor=HK.StressStateFactor(L1.DV), hardening=L1.H_HCP)
    last, U = 0.0, []
    for e in L1.STRAINS:
        md.fix(top, (2,), -e * z.max())
        ts.solve(n_inc=max(2, int(np.ceil((e - last) / L1.STEP - 1e-9))), tol=1e-6)
        last = e
        U.append(md.displacement().astype(np.float32))
        print(f"{100 * e:.1f} %: HCP mean {100 * ts.fraction().mean():.2f} %", flush=True)
    np.savez(GLOBAL, strain=L1.STRAINS, u=np.array(U), f=ts.fraction().mean(axis=1).astype(np.float32))


def cut_out(vox):
    """Mesh of the cut-out, nodes on its cut faces, mask of the elements away from them."""
    lo = CENTRE - SIZE / 2
    n = int(round(SIZE / vox))
    x = [lo[k] + (np.arange(n) + 0.5) * vox for k in range(3)]
    mask = keep_connected(np.asarray(CG.gyroid()(*np.meshgrid(*x, indexing="ij"))) < 0.0)
    mesh = mask_to_mesh(mask, tuple(lo), vox)
    d = np.minimum(mesh.points - lo, lo + SIZE - mesh.points).min(axis=1)
    c = mesh.points[mesh.cells].mean(axis=1)
    core = np.minimum(c - lo, lo + SIZE - c).min(axis=1) > MARGIN
    return mesh, np.flatnonzero(d < 1e-9), core


def boundary_motion(points):
    """Level 1b displacements at ``points`` for every stored strain (0 first): trilinear inside
    the Level 1b elements, a local linear fit where the coarse mesh does not reach."""
    from scipy.spatial import cKDTree

    d = np.load(GLOBAL)
    g = GF.build_mesh()
    ijk = g.cell_data["ijk"]
    idx = -np.ones(ijk.max(axis=0) + 1, int)
    idx[tuple(ijk.T)] = np.arange(len(ijk))
    tree = cKDTree(g.points)
    N_, V_ = [], []
    for p in points:
        q = p / GF.VOX
        hit = None
        for s in (1e-6, -1e-6):
            k = np.floor(q + s).astype(int)
            if np.all(k >= 0) and np.all(k < idx.shape) and idx[tuple(k)] >= 0:
                hit = idx[tuple(k)]
                break
        if hit is not None:
            nod = g.cells[hit]
            t = np.abs(g.points[nod] / GF.VOX - q)
            w = np.clip(1 - t, 0, 1).prod(axis=1)
            w /= w.sum()
        else:
            nod = np.array(tree.query_ball_point(p, 0.25))
            r = g.points[nod] - p
            a = np.exp(-(r ** 2).sum(1) / 0.1 ** 2)
            B = np.c_[np.ones(len(r)), r]
            w = np.linalg.solve((B * a[:, None]).T @ B, (B * a[:, None]).T)[0]
        N_.append(nod)
        V_.append(w)
    u = d["u"].reshape(len(d["strain"]), -1, 3).astype(float)
    out = np.stack([np.einsum("n,tnk->tk", w, u[:, nod]) for nod, w in zip(N_, V_)], 1)
    return np.r_[0.0, d["strain"]], np.concatenate([np.zeros((1,) + out.shape[1:]), out])


def grains(mesh, width_um, seed, fibre):
    """Voronoi grains of the given width, ASPECT times as long in z: (grain of each cell, rotations,
    function that gives the grain at any points). Grains are numbered on the VOX mesh, so that a
    coarser mesh gets the same polycrystal."""
    from scipy.spatial import cKDTree

    w = width_um * 1e-3
    rng = np.random.default_rng(1000 + seed)
    lo, hi = CENTRE - SIZE / 2 - w * np.array([1, 1, ASPECT]), CENTRE + SIZE / 2 + w * np.array([1, 1, ASPECT])
    n = int(round(np.prod(hi - lo) / (np.pi / 6 * w ** 3 * ASPECT)))
    p = lo + rng.random((n, 3)) * (hi - lo)
    sc = np.array([1, 1, 1 / ASPECT])
    tree = cKDTree(p * sc)
    cell = lambda m: tree.query(m.points[m.cells].mean(axis=1) * sc)[1]
    g = cell(mesh)
    used = np.unique(g if abs(mesh.meta["voxel_size"] - VOX) < 1e-12 else cell(cut_out(VOX)[0]))
    extra = np.setdiff1d(g, used)                              # slivers that only the coarse mesh catches
    number = np.full(n, -1)
    number[np.r_[used, extra]] = np.arange(len(used) + len(extra))
    if fibre:
        pool = FF.random_rotations(400 * len(used), seed=seed + 7)
        z = np.sort(np.abs(pool[:, :, 2]), axis=1)                                   # build direction in crystal axes
        rot = pool[(z[:, 1] + z[:, 2]) / np.sqrt(2) > np.cos(np.radians(15.0))][: len(used)]
    else:
        rot = FF.random_rotations(len(used), seed=seed + 7)
    assert len(rot) == len(used)
    if len(extra):
        rot = np.concatenate([rot, FF.random_rotations(len(extra), seed=seed + 8)])
    return number[g], rot, lambda x: number[tree.query(x * sc)[1]]


def parse(case):
    p = case.split("_")
    return (None, 0, set(p[1:])) if p[0] == "j2" else (float(p[0][1:]), int(p[1][1:]), set(p[2:]))


def run(case, last_strain=0.05):
    t0 = time.time()
    width, seed, opt = parse(case)
    mesh, cut, core = cut_out(VOX * 1.5 if "c" in opt else VOX)
    strain, U = boundary_motion(mesh.points[cut])
    step = 0.0005 if "h" in opt else 0.001
    if width is None:
        md = tf.SolidModel(mesh, L1.material())
        ts = TransformingSolid(md, HK.femncocr_lpbf_two_point(1.0, L1.E_MPA), dV=L1.DV,
                               stress_factor=CAL.stress_state_factor() if "s" in opt else HK.StressStateFactor(L1.DV), hardening=L1.H_HCP)
        g = rot = None
    else:
        g, rot, _ = grains(mesh, width, seed, "f" in opt)
        md = CrystalSolid(mesh, CAL.fitted_law(), rot, g)
    print(f"{case}: {mesh.n_cells} elements, {0 if g is None else len(rot)} grains, {len(cut)} driven nodes", flush=True)
    rows, maps, eps = [], {}, 0.0
    marks = [e for e in strain[1:] if e <= last_strain + 1e-9]
    while eps < marks[-1] - 1e-9:
        h = step * (0.25 if eps < 0.002 - 1e-9 else 1.0 if eps < 0.01 - 1e-9 else 2.0)
        nxt = min(eps + h, next(e for e in marks if e > eps + 1e-9))
        u = np.stack([[np.interp(nxt, strain, U[:, i, k]) for k in range(3)] for i in range(len(cut))])
        md.fix(cut, (0, 1, 2), u)
        if width is None:
            ts.solve(n_inc=1, tol=1e-5)
            f = ts.fraction().mean(axis=1)
        else:
            md.solve(1, dt=RATE * (nxt - eps), tol=1e-4)
            f = md.hcp_fraction().mean(axis=1)
        eps = nxt
        if not any(abs(eps - e) < 1e-9 for e in marks):
            continue
        sig = md.stress().mean(axis=1)
        pe = md.plastic_strain()[1].mean(axis=1)
        q = C.von_mises(sig)
        fc = f[core]
        row = dict(strain=float(eps), hcp_mean=float(fc.mean()), hcp_p5=float(np.percentile(fc, 5)),
                   hcp_p50=float(np.median(fc)), hcp_p95=float(np.percentile(fc, 95)), hcp_max=float(fc.max()),
                   vm_mean=float(q[core].mean()), peeq_mean=float(pe[core].mean()), peeq_p95=float(np.percentile(pe[core], 95)))
        rows.append(row)
        k = f"{100 * eps:g}"
        if any(abs(eps - e) < 1e-9 for e in SAVE):
            maps.update({f"hcp_{k}": f.astype(np.float16), f"peeq_{k}": pe.astype(np.float16)})
            if width is None:
                maps[f"sig_{k}"] = sig.astype(np.float16)
            else:
                maps[f"planes_{k}"] = md.hcp_planes().mean(axis=1).astype(np.float16)
        nk = sum(i.krylov_iterations for _, i in md.history)
        nn = sum(sum(i.newton_iterations) for _, i in md.history)
        print(f"{case} {100 * eps:4.1f} %: HCP mean {100 * row['hcp_mean']:.2f} p5 {100 * row['hcp_p5']:.2f} p95 {100 * row['hcp_p95']:.2f} %, "
              f"von Mises {row['vm_mean']:.0f} MPa, strain {100 * row['peeq_mean']:.2f} %, Newton {nn}, CG {nk}, {time.time() - t0:.0f} s", flush=True)
        json.dump(dict(case=case, voxel=float(mesh.meta["voxel_size"]), n_elements=int(mesh.n_cells),
                       n_grains=0 if g is None else len(rot), step=step, steps=rows, seconds=time.time() - t0),
                  open(store(case), "w"), indent=1)
        extra = {} if g is None else dict(grain=g.astype(np.int32), rot=rot.astype(np.float32))
        np.savez_compressed(store(case)[:-5] + ".npz", ijk=mesh.cell_data["ijk"].astype(np.int16), core=core, **extra, **maps)


def of_cut_out(case):
    """Stored result of a case on the cut-out."""
    d = np.load(store(case)[:-5] + ".npz")
    return {k: d[k].astype(np.float32) if d[k].dtype == np.float16 else d[k] for k in d.files}


def by_grain(case, k="5", min_cells=40):
    """Every grain with at least ``min_cells`` elements away from the cut faces: size, HCP, HCP of the
    Level 1b law in the same elements, Schmid factor of the best {111}<112> system under the Level
    1b stress, and the shares of the four {111} planes in the HCP formed."""
    d, j = of_cut_out(case), of_cut_out("j2_c" if "_c" in case else "j2")
    c, g = d["core"], d["grain"]
    s = j[f"sig_{k}"].astype(float)
    q = C.von_mises(s)
    f0 = HK.FEMNCOCR_LPBF["f0"]
    rows = []
    for i in np.unique(g[c]):
        m = c & (g == i)
        if m.sum() < min_cells:
            continue
        tau = FF.leading_partial_stress(s[m], d["rot"][i])[:, 0]
        p = np.maximum(d[f"planes_{k}"][m].mean(axis=0) - f0 / 4, 0)
        rows.append((m.sum(), d[f"hcp_{k}"][m].mean(), j[f"hcp_{k}"][m].mean(), (tau / q[m]).mean(), *np.sort(p / p.sum())[::-1]))
    return np.array(rows)


CASES = {"w100": ["w100_s0", "w100_s1", "w100_s2"], "w50": ["w50_s0", "w50_s1", "w50_s2"], "w50_f": ["w50_s0_f", "w50_s1_f"]}


def summary():
    """Averages over the grain sets, and what decides how much HCP a grain gets."""
    j = {r["strain"]: r for r in json.load(open(store("j2")))["steps"]}
    out = {}
    for name, cases in CASES.items():
        cases = [c for c in cases if os.path.exists(store(c))]
        if not cases:
            continue
        steps = [{r["strain"]: r for r in json.load(open(store(c)))["steps"]} for c in cases]
        o = out[name] = dict(cases=cases, steps={})
        for e in j:
            if not all(e in s for s in steps):
                continue
            o["steps"][str(e)] = {k: [s[e][k] for s in steps] for k in ("hcp_mean", "hcp_p5", "hcp_p95", "vm_mean", "peeq_mean")}
        for k in ("1", "5"):
            if not all(f"hcp_{k}" in of_cut_out(c) for c in cases):
                continue
            r = np.concatenate([by_grain(c, k) for c in cases])
            w, ratio = r[:, 0], r[:, 1] / r[:, 2]
            corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
            lo, hi = np.percentile(r[:, 3], [25, 75])
            o[f"grains_{k}"] = dict(
                n=len(r), hcp_p5_p50_p95=np.percentile(r[:, 1], [5, 50, 95]).tolist(),
                corr_with_schmid=corr(r[:, 3], r[:, 1]), corr_with_level1b=corr(r[:, 2], r[:, 1]), corr_ratio_schmid=corr(r[:, 3], ratio),
                hcp_low_schmid_quarter=float(np.average(r[r[:, 3] <= lo, 1], weights=w[r[:, 3] <= lo])),
                hcp_high_schmid_quarter=float(np.average(r[r[:, 3] >= hi, 1], weights=w[r[:, 3] >= hi])),
                share_of_first_plane=float(np.average(r[:, 4], weights=w)), share_of_first_two=float(np.average(r[:, 4] + r[:, 5], weights=w)),
                one_plane_grains=float(np.average(r[:, 4] > 0.9, weights=w)))
        print(name, json.dumps(o, indent=1))
    json.dump(out, open(os.path.join(RES, "femncocr_hinge_summary.json"), "w"), indent=1)


PV_DIR = os.path.join(RES, "femncocr_hinge_paraview")
FIG = L1.FIG.replace("gyroid_hcp_1b.png", "hinge_crystal.png")
SHOWN = "w100_s0"
PANELS = (("grains", "(c) grains, colour: crystal\ndirection along the build", "rgb", 1, "", "grains.png"),
          ("HCP_level1b", "(d) HCP at 5 %, Level 1b\n(no grains)", "magma", 50, "HCP fraction [%]", "hcp_level1b.png"),
          ("HCP_crystal", "(e) HCP at 5 %, Level 2\n(100 µm grains)", "magma", 50, "HCP fraction [%]", "hcp_crystal.png"),
          ("first_plane", "(f) share of the leading\n{111} plane in the HCP", "viridis", 100, "share [%]", "first_plane.png"))


def vtk(path, refine=6):
    """The cut-out without its driven rim, for ParaView: node averages on a finer grid with the
    gyroid function (``value``), and the grains in inverse-pole-figure colours."""
    from immi_snapshots import node_average
    from scipy import ndimage

    from tpmsfem.io import paraview as PV
    from tpmsfem.process.solidification import ipf_color

    d, j = of_cut_out(SHOWN), of_cut_out("j2")
    n = int(round(SIZE / VOX))
    ijk = tuple(d["ijk"].astype(int).T)
    occ = np.zeros((n,) * 3, bool)
    occ[ijk] = True
    m = int(round(MARGIN / VOX))
    t = np.arange(refine * (n - 2 * m) + 1) / refine + m                         # node coordinates in voxels
    at = np.meshgrid(t, t, t, indexing="ij")
    lo = CENTRE - SIZE / 2
    data = dict(value=np.asarray(CG.gyroid()(*[lo[k] + at[k] * VOX for k in range(3)])).astype(np.float32))

    def add(name, v):
        g = np.zeros((n,) * 3)
        g[ijk] = v
        data[name] = ndimage.map_coordinates(node_average(occ, g), at, order=1).astype(np.float32)

    p = np.maximum(d["planes_5"] - HK.FEMNCOCR_LPBF["f0"] / 4, 0)
    add("HCP_level1b", 100 * j["hcp_5"])
    add("HCP_crystal", 100 * d["hcp_5"])
    add("first_plane", 100 * p.max(axis=1) / np.maximum(p.sum(axis=1), 1e-9))
    width, seed, opt = parse(SHOWN)
    g, rot, grain_at = grains(cut_out(VOX)[0], width, seed, "f" in opt)
    assert (g == d["grain"]).all()
    data["grains"] = np.round(255 * ipf_color(rot))[grain_at(np.stack([lo[k] + at[k] * VOX for k in range(3)], -1))].astype(np.uint8)
    PV.write_image(path, data, origin=tuple(lo + m * VOX), spacing=VOX / refine, field_data=PV.tags("geometry", "mm", level=0.0))
    print("wrote", path, sorted(data))


def render(path):
    """ParaView images of PANELS (needs pvbatch and, without a display, xvfb)."""
    os.makedirs(PV_DIR, exist_ok=True)
    view = os.path.join(HERE, "..", "..", "tools", "paraview", "lattice_field_view.py")
    items = [f"{f}:0:{v}:{c if c == 'rgb' else c.capitalize()}:{os.path.join(PV_DIR, png)}" for f, _, c, v, _, png in PANELS]
    subprocess.run(["xvfb-run", "-a", "pvbatch", view, path, *items, "--size", "1100,1100", "--scale", "0.9", "--from", "16,-24,12"], check=True, timeout=600)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
    fig = plt.figure(figsize=(16, 4.3))
    gs = fig.add_gridspec(1, 2, wspace=0.24, left=0.04, right=0.42, top=0.86, bottom=0.14)
    axs = [fig.add_subplot(gs[k]) for k in range(2)]
    for ax in axs:
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    read = lambda c: json.load(open(store(c)))["steps"]
    x = lambda r: [0] + [100 * v["strain"] for v in r]
    y = lambda r, k: [100 * HK.FEMNCOCR_LPBF["f0"]] + [100 * v[k] for v in r]
    ax = axs[0]
    for name, col, lab in (("w100", ORANGE, "Level 2, grains 100 µm wide"), ("w50", BLUE, "Level 2, grains 50 µm wide")):
        rs = [read(c) for c in CASES[name]]
        lo, hi = (np.mean([y(r, k) for r in rs], axis=0) for k in ("hcp_p5", "hcp_p95"))
        if name == "w100":
            ax.fill_between(x(rs[0]), lo, hi, color=col, alpha=0.15, lw=0, label="5th to 95th percentile (100 µm)")
        for i, r in enumerate(rs):
            ax.plot(x(r), y(r, "hcp_mean"), color=col, lw=1.4, label=lab if i == 0 else None)
    r = read("j2")
    ax.plot(x(r), y(r, "hcp_mean"), "--", color=INK, lw=1.8, label="Level 1b law (no grains)")
    ax.set(xlabel="nominal compressive strain of the lattice [%]", ylabel="HCP in the hinge [%]", xlim=(0, 5.1), ylim=(0, 55))
    ax.set_title("(a) hinge average, three grain sets each", fontsize=9.5, loc="left", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax = axs[1]
    g = np.concatenate([by_grain(c) for c in CASES["w100"]])
    ax.scatter(g[:, 3], 100 * g[:, 1], s=g[:, 0] / g[:, 0].max() * 90, color=ORANGE, alpha=0.55, lw=0)
    ax.axhline(100 * np.average(g[:, 2], weights=g[:, 0]), color=INK, ls="--", lw=1.4)
    ax.set(xlabel="leading-partial Schmid factor of the grain", ylabel="HCP in the grain at 5 % [%]", ylim=(0, None))
    ax.set_title("(b) each 100 µm grain (dashed: Level 1b)", fontsize=9.5, loc="left", color=INK)
    for k, (_, title, cmap, vmax, unit, png) in enumerate(PANELS):
        ax = fig.add_axes([0.435 + 0.141 * k, 0.21, 0.135, 0.64])
        ax.imshow(plt.imread(os.path.join(PV_DIR, png)))
        ax.set_axis_off()
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        cax = fig.add_axes([0.447 + 0.141 * k, 0.15, 0.11, 0.025])
        if cmap == "rgb":
            cax.set_axis_off()
            for i, (t, c) in enumerate((("<100>", "#ff0000"), ("<110>", "#00c000"), ("<111>", "#0000ff"))):
                cax.text(0.02 + 0.34 * i, 0.2, t, color=c, fontsize=8.5, transform=cax.transAxes)
            continue
        cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, vmax), cmap), cax=cax, orientation="horizontal")
        cb.set_label(unit, fontsize=8)
        cb.ax.tick_params(labelsize=7.5)
    fig.savefig(FIG, dpi=200)
    print("wrote", FIG)


RATE = 2.0           # strain rate of the hinge relative to the nominal one; only sets the (small) overstress


if __name__ == "__main__":
    if sys.argv[1] == "global":
        global_run()
    elif sys.argv[1] == "run":
        run(sys.argv[2], *map(float, sys.argv[3:4]))
    elif sys.argv[1] == "summary":
        summary()
    elif sys.argv[1] in ("vtk", "render"):
        dict(vtk=vtk, render=render)[sys.argv[1]](sys.argv[2])
    elif sys.argv[1] == "figure":
        figure()
