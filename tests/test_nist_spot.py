"""NIST mds2-2525's stationary spot in the keyhole driver (tools/lbm/keyhole_ti64.py NSPOT) and the
comparison with its measured windows (tools/lbm/nist_spot_check.py)."""
import os
import sys

import numpy as np
import pytest

LBM = os.path.join(os.path.dirname(__file__), "..", "tools", "lbm")
sys.path.insert(0, os.path.abspath(LBM))
import nist_spot_check as NC  # noqa: E402

WINDOWS = dict(flat_absorptance=dict(t_ms=[0.0, 0.7], eta=0.323, sd=0.026), keyhole_onset_ms=0.85,
               early=dict(t_ms=[0.92, 1.48], depth_um=80.0, sd=24.0),
               late=dict(t_ms=[1.5, 2.0], depth_um=116.0, sd=25.0, eta=0.652, eta_sd=0.063))


def synthetic_run(t_open=0.9e-3, depth_late=120e-6, ab_late=0.66, t_end=2.0e-3):
    log = []
    for t in np.arange(1e-6, t_end + 1e-9, 10e-6):
        opened = t >= t_open
        log.append(dict(t=float(t), laser_on=True, depth=depth_late if opened else 5e-6,
                        ray_absorbed=ab_late if opened else 0.323))
    log.append(dict(t=t_end + 10e-6, laser_on=False, depth=50e-6))
    return dict(case="NSPOT", r0=61.25e-6, finished=True, log=log, measured_windows=WINDOWS)


def test_spot_check_windows_and_verdicts():
    r = NC.check(synthetic_run())
    assert r["late"]["depth_um"]["mean"] == pytest.approx(120.0)
    assert r["late"]["depth_error"] == pytest.approx(120.0 / 116.0 - 1.0)
    assert r["late"]["depth_pass"] and r["late"]["absorbed_pass"]
    assert r["flat"]["absorbed"]["mean"] == pytest.approx(0.323)
    assert r["onset_ms"]["depth_half_r0"] == pytest.approx(0.901, abs=0.011)
    assert "note" not in r
    cam = r["late"]["camera"]
    assert cam["frames"] == 26 and cam["depth_min_um"] == pytest.approx(120.0) and cam["share_below_33um"] == 0.0
    bad = NC.check(synthetic_run(depth_late=160e-6, ab_late=0.80))
    assert not bad["late"]["depth_pass"] and not bad["late"]["absorbed_pass"]
    short = NC.check(synthetic_run(t_end=1.0e-3))
    assert short["late"]["depth_um"]["n"] == 0 and "note" in short


def test_nspot_builds_a_stationary_beam():
    pytest.importorskip("numba")
    pytest.importorskip("scipy")
    import argparse
    import keyhole_ti64 as K
    a = dict(case="NSPOT", P=None, v=None, r0=None, scenario=None, dwell=None, ramp=100e-6, accel=1.11e3,
             hatch=50e-6, approach=100e-6, depart=200e-6, seg_time=5e-6, dx=20e-6, dt=None, track=500e-6,
             lead=100e-6, tail=150e-6, half_width=None, plate=None, powder_layer=0.0, powder_k=0.02, seed=1,
             gas=None, k_over_n=0.5, recoil_cap=None, smagorinsky=0.15, surface_T="extrapolated", h_order=1,
             sigma_T=False, no_bubbles=True, jets=0.0, jet_every=10, props="measured", A0=None, vapour="alloy",
             gamma_al=1.0, ray_every=10, bubble_every=10, dtype="float64", backend=None)
    md, path, laser, info = K.build(argparse.Namespace(**a))
    assert info["scenario"] == "spot" and info["v"] == 0.0 and info["Ke"] is None
    assert laser.power == 102.0 and laser.radius == pytest.approx(61.25e-6)
    assert len(path) == 1
    p = path[0]
    assert np.hypot(p.x1 - p.x0, p.y1 - p.y0) / p.speed == pytest.approx(2.0e-3)
    assert p.x0 == pytest.approx(info["x_spot"]) and abs(p.x1 - p.x0) < 1e-8
    lx = 500e-6                                   # square plate centred on the beam
    assert info["shape"][0] == info["shape"][1] == int(round(lx / 20e-6)) + 2
    assert info["x_spot"] == pytest.approx(20e-6 + 0.5 * lx) and info["y"] == pytest.approx(20e-6 + 0.5 * lx)
    assert info["plate"] == pytest.approx(300e-6)
    assert info["measured_depth"] == pytest.approx(116e-6) and info["measured_eta"] == pytest.approx(0.652)
    assert info["measured_windows"]["late"]["eta"] == 0.652


def test_fusion_zone_check_on_a_synthetic_pool():
    import fusion_zone_check as FZ
    dx, nx, ny, nz, npl = 5e-6, 60, 40, 50, 30
    fill = np.zeros((nx, ny, nz), np.float32)
    fill[:, :, 1:npl + 1] = 1.0
    fill[:, :, npl + 1] = 0.4                     # final surface 2 um above the plate (0.4 cell)
    T = np.full_like(fill, 25.0)
    y = (np.arange(ny) + 0.5) * dx
    z_surf = (npl + 1) * dx
    yc = 20 * dx
    for j in range(ny):                           # a half-ellipse melted under the track, 60 um wide, 100 um deep
        if abs(y[j] - yc) <= 30e-6:
            dep = 100e-6 * np.sqrt(1 - ((y[j] - yc) / 30e-6) ** 2)
            k0 = int(np.ceil((z_surf - dep) / dx))
            T[:, j, k0:npl + 2] = 1700.0
    fill[30, 19:22, 44:47] = 1.0                  # a hot spatter drop (one cell thick) in flight above the centreline
    T[30, 19:22, 44:47] = 1700.0
    run = dict(case="CX", dx=dx, r0=20e-6, x_start=50e-6, x_end=250e-6, y=yc, z_surface=z_surf,
               T_liquidus_K=1933.0, measured_fusion_depth=100e-6, measured_fusion_width=60e-6)
    r = FZ.check(run, dict(fill=fill, T_peak=T))
    # depth from the final surface (2 um up) to the bottom face of the lowest melted cell
    assert r["fusion_depth"]["mean_um"] == pytest.approx(102.0, abs=dx * 1e6)
    assert r["fusion_width"]["mean_um"] == pytest.approx(60.0, abs=2 * dx * 1e6)
    assert r["fusion_depth_pass"] and r["steady"]
    assert r["fusion_depth"]["sd_um"] < dx * 1e6 and r["floating_metal_cells"] == 9   # the drop is ignored
    assert r["surface_rise_um"] == pytest.approx(2.0, abs=0.1)
    # below the original plate: the melted cells' floor, within one cell above the 100 um ellipse
    assert 100.0 - dx * 1e6 - 1e-9 <= r["fusion_depth_below_plate_um"] <= 100.0
    assert r["fusion_depth_below_plate_um"] == pytest.approx(r["fusion_depth"]["mean_um"] - r["surface_rise_um"])
    assert r["haz_depth"]["mean_um"] == pytest.approx(r["fusion_depth"]["mean_um"])   # same field here


def test_cook_case_builds():
    pytest.importorskip("numba")
    import argparse
    import keyhole_ti64 as K
    a = dict(case="C10", P=None, v=None, r0=None, scenario=None, dwell=None, ramp=100e-6, accel=1.11e3,
             hatch=50e-6, approach=100e-6, depart=200e-6, seg_time=5e-6, dx=20e-6, dt=None, track=500e-6,
             lead=150e-6, tail=150e-6, half_width=None, plate=None, powder_layer=0.0, powder_k=0.02, seed=1,
             gas=None, k_over_n=0.5, recoil_cap=None, smagorinsky=0.15, surface_T="extrapolated", h_order=1,
             sigma_T=False, no_bubbles=True, jets=0.0, jet_every=10, props="measured", A0=None, vapour="alloy",
             gamma_al=1.0, ray_every=10, bubble_every=10, dtype="float64", backend=None)
    md, path, laser, info = K.build(argparse.Namespace(**a))
    assert (laser.power, info["v"], laser.radius) == (120.0, 0.15, pytest.approx(71e-6))
    assert info["measured_depth"] is None and info["measured_fusion_depth"] == pytest.approx(181.2e-6)
    assert info["x_end"] - info["x_start"] == pytest.approx(500e-6)
    assert info["plate"] == pytest.approx(1.5 * 181.2e-6 + 80e-6)
    assert info["T_liquidus_K"] == 1933.0
