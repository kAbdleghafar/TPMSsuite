"""Helpers of tools/lbm/wall_lbm.py (the flow runs themselves need a GPU)."""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest

TOOL = pathlib.Path(__file__).parents[1] / "tools" / "lbm" / "wall_lbm.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("wall_lbm", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tracks_alternate_and_stay_centred(tool):
    one = tool.track_path(1, 1, 27e-6, 1e-4, 3e-4, 5e-5, 1.5, 15.0)
    assert len(one) == 1 and (one[0].x0, one[0].x1, one[0].y0) == (3e-4, 1e-4, 5e-5)
    two = tool.track_path(0, 2, 27e-6, 1e-4, 3e-4, 5e-5, 1.5, 15.0)
    assert [v.power for v in two] == [None, 0.0, None]
    assert two[0].x1 == two[1].x0 == two[1].x1 == two[2].x0                # the jump is only sideways
    assert np.isclose(two[2].y0 - two[0].y0, 27e-6) and np.isclose(two[0].y0 + two[2].y0, 1e-4)


def test_wall_measure(tool):
    dx, npl, nl = 5e-6, 10, 10
    fill, T, pow_ = np.zeros((60, 40, 80)), np.full((60, 40, 80), 25.0), np.zeros((60, 40, 80), bool)
    fill[:, :, :npl] = 1.0
    T[:, :, :npl] = 2000.0
    fill[5:-5, 13:27, npl:60], T[5:-5, 13:27, npl:60] = 1.0, 2000.0        # 70 um thick, 250 um high
    fill[5:-5, 27, npl:60], T[5:-5, 27, npl:60], pow_[5:-5, 27, npl:60] = 1.0, 1400.0, True   # sintered skin
    fill[20:40, 32:38, 12:30], pow_[20:40, 32:38, 12:30] = 1.0, True       # loose powder
    fill[20:24, 13:15, 60:75], T[20:24, 13:15, 60:75] = 1.0, 2000.0        # a droplet above the wall's edge
    fill[28:30, 19:21, 35:37] = 0.0                                        # a closed pore
    r = tool.measure_wall(fill, T, pow_, dx, npl, nl, 10, 1604.0, 1350.0)
    assert r["height_um"] == pytest.approx(250.0)
    assert r["measured_height_um"] == pytest.approx(150.0)                 # without the first and last layer
    vol = 8 / (40 * 30) * 5.0
    assert r["thickness_metal_um"] == pytest.approx(70.0 - vol)
    assert r["thickness_solid_um"] == pytest.approx(75.0 - vol)
    assert r["pores"] == 1 and r["pore_share"] == pytest.approx(8 / (40 * 30 * 15))
    assert "thickness_solid_um" not in tool.measure_wall(fill[:, :, :25], T[:, :, :25], pow_[:, :, :25], dx, npl, nl, 10,
                                                         1604.0, 1350.0)


def test_316l_properties(tool):
    m = tool.ss316l_material
    d, th = m.property_set("ss316l"), m.thermal_properties()
    # heat from 25 C to the liquid at 1450 C: rho_solid * integral of c_p plus the latent heat, by hand (1e-6: mm units)
    T = np.linspace(298.15, 1723.15, 20001)
    by_hand = 7950.0 * np.trapezoid(415.0 + 0.1838 * T, T) + 6881.0 * 2.6e5
    t = np.linspace(25.0, 1449.99, 20001)
    assert np.trapezoid(np.interp(t, th.T, th.cp) * th.rho, t) + th.latent * th.rho == pytest.approx(by_hand * 1e-6, rel=3e-3)
    assert m.evaporation().p_sat(d["T_boil_K"]) == pytest.approx(101325.0)
    assert d["sigma_T"] and d["sigma_N_m"] + d["dsigma_dT"] * (d["T_boil_K"] - d["T_liquidus_K"]) > 0
