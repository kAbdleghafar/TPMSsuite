"""The kernels of tools/lbm/print_gyroid_powderbed.py, compiled for the CPU (see cuda_on_cpu.py)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

import cuda_on_cpu
from tpmsfem.process.powder import rain_powder, voxelise

pytestmark = pytest.mark.skipif(not cuda_on_cpu.have_compiler(), reason="needs g++")
TOOL = pathlib.Path(__file__).parents[1] / "tools" / "lbm" / "print_gyroid_powderbed.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("print_gyroid_powderbed", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def kernels(tool, tmp_path_factory):
    return cuda_on_cpu.Module(tool._CUDA_SRC, tmp_path_factory.mktemp("k"))


def test_settling_moves_metal_and_heat_without_loss(kernels):
    rng = np.random.default_rng(1)
    st = rng.choice([0, 1, 2], size=(9, 7, 20), p=[0.4, 0.1, 0.5]).astype(np.int8)
    st[:, :, 0] = 2
    T = rng.uniform(20.0, 3000.0, st.shape).astype(np.float32)
    H, Tp = 3.0 * T, T + 5.0
    frozen = (st == 2) & (T < 1605.0)
    s0, H0, T0 = st.copy(), H.copy(), T.copy()
    for _ in range(30):
        kernels.get_function("pb_settle")((9 * 7,), (1,), (st, H, T, Tp, np.float32(1605.0), 19, 9, 7, 20))
    assert np.array_equal(np.sort(H.ravel()), np.sort(H0.ravel()))
    assert np.allclose(H, 3.0 * T) and np.allclose(Tp, T + 5.0)          # a cell moves as a whole
    assert [(st == q).sum() for q in range(3)] == [(s0 == q).sum() for q in range(3)]
    assert np.array_equal(st[frozen], s0[frozen]) and np.array_equal(T[frozen], T0[frozen])
    melt = (st == 2) & (T >= 1605.0)
    assert not (melt[:, :, 1:] & (st[:, :, :-1] == 0)).any()             # no melt left above gas


def test_recoat_fills_open_hollows_only(tool):
    st = np.zeros((3, 1, 10), np.int8)
    st[:, :, :3] = 2
    st[1, 0, 5] = 2                       # roof over an enclosed gap
    st[2, 0, 3:6] = 1                     # powder left from the last layer
    new = tool.recoat_state(st, np.ones((3, 1, 6), bool), 9)              # cells 3..8
    assert new[0, 0].tolist() == [True] * 6
    assert new[1, 0].tolist() == [False] * 3 + [True] * 3
    assert new[2, 0].tolist() == [False] * 3 + [True] * 3


def test_shape_comparison_finds_the_offset(tool):
    z = np.arange(40)
    design = lambda m: np.broadcast_to(((z + m) // 5) % 4 == 0, (3, 3, 40))
    r = tool.compare_with_design(design(6), design(6), design, 10)
    assert r["low_cells"] == 6 and r["aligned"]["iou"] == 1.0 and r["as_scanned"]["iou"] < 0.5


def test_hatched_powder_becomes_dense(tool, kernels):
    """Hatched layers end up nearly dense, and only the powder that was spread becomes metal."""
    th = tool.make_ti64_thermal().thermal
    tt, HH = th.enthalpy_table(T_lo=-25.0, T_hi=8000.0, dT=1.0)
    Hs, t32, kT = (HH * 1e6).astype(np.float32), tt.astype(np.float32), th.conductivity(tt).astype(np.float32)
    f, dx = np.float32, 10e-6
    rc = th.rho * 1e12 * np.interp(tt, th.T, th.cp) * 1e-6
    dt = 0.8 * dx * dx / (6.0 * float((th.conductivity(tt) / rc).max()))
    nx = ny = 30
    ns, nl, nb = 16, 5, 15
    nz, k_top = ns + nl + 2, ns + nl - 1
    H25 = float(np.interp(25.0, tt, HH * 1e6))
    st = np.zeros((nx, ny, nz), np.int8)
    st[:, :, :ns] = 2
    T = np.full(st.shape, 25.0, f)
    H, Tp = np.full(st.shape, H25, f), T.copy()
    bed = rain_powder((0.0, nx * dx, 0.0, ny * dx), floor=0.0, layer=nb * dx, d50=28e-6, d_min=16e-6, d_max=40e-6,
                      seed=3, patience=60)
    bed = voxelise(bed, dx, (nx, ny, nb), sub=2) >= 0.45
    k_calc, k_step, settle = (kernels.get_function(k) for k in ("pb_calc_k", "pb_heat_step", "pb_settle"))
    N, r0, P = st.size, 38e-6, 80.0
    for L in range(4):
        new = tool.recoat_state(st, np.rot90(bed, L), k_top + 1)
        top = np.s_[:, :, k_top + 1 - nb:k_top + 1]
        st[top][new], T[top][new], H[top][new], Tp[top][new] = 1, 25.0, H25, 25.0
        n0 = int((st > 0).sum())
        H2, T2, kc = H.copy(), T.copy(), T.copy()
        for h in range(4):
            c, n = 45e-6 + 70e-6 * h, int(300e-6 / 1.5 / dt)
            for q in range(n + (120 if h == 3 else 10)):
                s = 1.5 * (q + 0.5) * dt
                xl, yl = (s, c) if L % 2 == 0 else (c, s)
                k_calc((N,), (1,), (T, st, kT, f(t32[0]), f(1.0), len(t32), f(0.02), f(0.001), kc, N))
                k_step((N,), (1,), (T, H, kc, st, Hs, t32, len(t32), f(dx), f(dt), f(1605.0), f(H25), f(xl), f(yl),
                                    f(P if q < n else 0.0), f(1.0 / r0 ** 2), f(2.0 / (np.pi * r0 * r0)),
                                    f(1.0 / 28e-6), k_top, f(0.0), f(25.0), *[f(0.0)] * 8, H2, T2, Tp, nx, ny, nz))
                T, T2, H, H2 = T2, T, H2, H
                if q % 4 == 0:
                    settle((nx * ny,), (1,), (st, H, T, Tp, f(1605.0), k_top, nx, ny, nz))
        assert int((st > 0).sum()) == n0
        if L < 3:                                    # lower the slab by a layer
            for a, v in ((st, 0), (T, 25.0), (H, H25), (Tp, 25.0)):
                a[:, :, :ns] = a[:, :, nl:ns + nl].copy()
                a[:, :, ns:] = v
            T[:], H[:] = 25.0, H25
    inner = st[6:-6, 6:-6, ns - 2 * nl:ns]           # two layers down and one layer down
    assert (inner == 2).mean() > 0.9


def test_measured_absorptivity(tool):
    """The law of Ye et al. against readings of their Figure 1 (57 um beam) and its high-energy limit."""
    law = tool.measured_absorptivity
    for P, v, seen in ((300.0, 0.5, 0.68), (200.0, 0.5, 0.65), (150.0, 1.0, 0.65), (200.0, 1.5, 0.50)):
        assert law(P, v, 28.5e-6) == pytest.approx(seen, abs=0.08)
    assert law(210.0, 1.5, 38e-6) == pytest.approx(0.446, abs=0.002)
    assert law(1e4, 0.1, 27e-6) == pytest.approx(0.70)


def test_316l_tracks(tmp_path, tool):
    """316L with the values fitted on Ti-6Al-4V: depth of the two fast 260 W tracks of PMC10890519 within 15 %."""
    spec = importlib.util.spec_from_file_location("calibrate_powderbed", TOOL.with_name("calibrate_powderbed.py"))
    cal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cal)
    with open(cal.DATA_316L) as fh:
        tracks = {t["id"]: t for t in json.load(fh)["tracks"]}
    sim = cal.SingleTrack(tool, cuda_on_cpu.fake_cupy(tmp_path), material="316L", powder=False)
    for i in ("N04", "N05"):
        t = tracks[i]
        assert sim.run(t["P_W"], t["v_m_s"], 50e-6, 55e-6, 0.68, 60e-6)[1] == pytest.approx(t["depth_um"], rel=0.15)
    assert tool.measured_absorptivity(260.0, 1.47, 50e-6, "316L") == pytest.approx(0.28)      # the floor of the law


def test_calibrated_track_widths(tmp_path):
    """Two of the measured tracks that the calibration did not see: width within 25 %, and the old settings far off."""
    spec = importlib.util.spec_from_file_location("calibrate_powderbed", TOOL.with_name("calibrate_powderbed.py"))
    cal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cal)
    sim = cal.SingleTrack(cal.printer(), cuda_on_cpu.fake_cupy(tmp_path))
    rows, fitted = cal.load_tracks()
    assert len(rows) == 28 and len(fitted) == 14
    for r in rows:
        if r["id"] in ("B4", "B8"):
            assert r["id"] not in fitted
            w, d = sim.run(r["P_W"], r["v_mm_s"] * 1e-3, cal.R0_WANG, 55e-6, 0.68, 60e-6)
            old, _ = sim.run(r["P_W"], r["v_mm_s"] * 1e-3, cal.R0_WANG, 0.0, 0.38, 28e-6)
            assert abs(w / r["width_um"] - 1.0) < 0.25 and d > 50.0
            assert old < 0.6 * r["width_um"]


@pytest.mark.parametrize("material, speed, absorbed", (("Ti-6Al-4V", "1.5", "auto"), ("316L", "0.8", "0.68")))
def test_prints_a_small_part_from_start_to_end(tmp_path, monkeypatch, material, speed, absorbed):
    """The whole print stage of the tool, with the calibrated melt size, on a small gyroid."""
    monkeypatch.setitem(sys.modules, "cupy", cuda_on_cpu.fake_cupy(tmp_path))
    spec = importlib.util.spec_from_file_location("print_gyroid_powderbed_run", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(tool, "set_backend", lambda *_: None)
    monkeypatch.setattr(tool, "asnumpy", np.array)
    pool = tool.generate_powder_tile_pool
    monkeypatch.setattr(tool, "generate_powder_tile_pool", lambda *a, **k: pool(*a, **{**k, "n_tiles": 1}))   # faster
    monkeypatch.setattr(sys, "argv", [
        "x", "--cell-size", "0.2", "--repeat", "1", "--density", "0.6", "--extra-layers", "1", "--cool", "3e-5",
        "--depth-below", "1e-4", "--frames-per-layer", "0", "--print-only", "--melt-spread", "55e-6", "--absorptivity", absorbed,
        "--material", material, "--v", speed, "--depth", "60e-6", "--melt-width", "108e-6", "--out", str(tmp_path)])
    tool.main()
    with np.load(tmp_path / "gyroid_printed.npz") as d:
        assert d["solid_printed"].shape == (20, 20, 20) and d["solid_printed"].mean() > 0.2
    meta = json.loads((tmp_path / "print_meta.json").read_text())
    assert meta["process"]["melt_spread_um"] == pytest.approx(55.0)
    assert meta["process"]["absorptivity"] == pytest.approx(0.446 if absorbed == "auto" else float(absorbed), abs=0.002)
    assert meta["process"]["material"] == material
