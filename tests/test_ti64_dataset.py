"""The sourced Ti-6Al-4V dataset (benchmarks/literature/ti64/)."""
import os
import sys

import numpy as np
import pytest

LIT = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "literature")
sys.path.insert(0, os.path.abspath(LIT))
import ti64  # noqa: E402

STATUSES = {"verified", "baseline", "secondary", "derived", "unverified"}


def _entries(o):
    if isinstance(o, dict):
        if "status" in o and "source" in o:
            yield o
        for v in o.values():
            yield from _entries(v)
    elif isinstance(o, list):
        for v in o:
            yield from _entries(v)


def test_every_entry_has_a_known_source_and_status():
    d = ti64.load()
    n = 0
    for e in _entries(d):
        assert e["status"] in STATUSES, e
        assert e["source"] in d["sources"], e
        n += 1
    assert n > 40
    for k, s in d["sources"].items():
        assert s["citation"] and s["access"], k


def test_mohr2020_equations_at_the_liquidus():
    Tl = 1933.0
    assert ti64.value("density_liquid", Tl) == pytest.approx(4087.0)
    assert ti64.value("density_solid", Tl) == pytest.approx(4163.0)
    assert ti64.value("surface_tension", Tl) == pytest.approx(1.493)
    # Eq. 18 gives 158 +/- 2 uOhm cm at T_liq, and Wiedemann-Franz 29.8 W/(m K)
    assert ti64.value("resistivity_liquid", Tl) * 1e8 == pytest.approx(158.0, abs=2.0)
    assert ti64.k_liquid_wf(Tl) == pytest.approx(29.8, abs=0.1)
    assert ti64.value("resistivity_solid", Tl) * 1e8 == pytest.approx(162.0, abs=1.0)


@pytest.mark.parametrize("el", ["Ti", "Al", "V"])
def test_mondal_fits_give_one_atmosphere_at_the_boiling_point(el):
    Tb = ti64.value("T_boil", source="mondal2022", element=el)
    assert ti64.p_vap_element(el, Tb) == pytest.approx(ti64.ATM, rel=0.01)


@pytest.mark.parametrize("el", ["Ti", "Al", "V"])
def test_two_vapour_pressure_sources_agree_where_both_hold(el):
    e = ti64.entry("vapour_pressure", "wikipedia_vp", el)
    T = np.linspace(*e["T_range_K"], 5)
    T = T[T >= ti64.entry("vapour_pressure", "mondal2022", el)["T_range_K"][0]]
    r = ti64.p_vap_element(el, T, "wikipedia_vp") / ti64.p_vap_element(el, T, "mondal2022")
    assert np.all(np.abs(np.log10(r)) < 0.3)        # within a factor 2


def test_alloy_vapour_pressure():
    x = ti64.load()["composition"]["mole_fraction"]
    assert sum(x.values()) == pytest.approx(1.0, abs=1e-3)
    T = np.array([3000.0, 3500.0])
    tot, part = ti64.p_vap_alloy(T, parts=True)
    assert np.allclose(tot, part["Ti"] + part["Al"] + part["V"])
    assert np.allclose(part["Ti"], x["Ti"] * ti64.p_vap_element("Ti", T))
    # Al: the volatile one. Ideal mixing puts the alloy at ~3x the solver's pure-Ti curve at 3500 K
    assert np.all(part["Al"] > part["Ti"])
    gan = ti64.value("vapour_pressure_alloy", T, source="gan2021")
    assert 2.0 < tot[1] / gan[1] < 4.0
    assert np.all(ti64.p_vap_alloy(T, gamma_al=0.1) < tot)
    assert np.allclose(ti64.p_vap_alloy(T, gamma_al=lambda t: 1.0 + 0 * t), tot)


def test_redlich_kister_gamma_al():
    g = ti64.redlich_kister_gamma_al(np.array([2073.0, 3500.0]))
    assert 0.1 < g[0] < 0.25 and 0.8 < g[1] < 1.1


def test_effective_clausius_clapeyron_recovers_the_solver_curve():
    f = ti64.effective_clausius_clapeyron(lambda T: ti64.value("vapour_pressure_alloy", T, source="gan2021"))
    assert f["T_boil_K"] == pytest.approx(3560.0)
    assert f["LvM_over_R_K"] == pytest.approx(9.255e6 * 0.048 / ti64.R_GAS)
    a = ti64.effective_clausius_clapeyron(ti64.p_vap_alloy)
    assert 3150.0 < a["T_boil_K"] < 3400.0 and a["max_rel_err"] < 0.05


def test_property_sets_match_the_solver_module():
    import ti64_material as TM
    g = ti64.property_set("gan2021")
    for k, v in TM.GAN2021.items():
        if k != "source":
            assert g[k] == pytest.approx(v), k
    assert TM.property_set("gan2021")["k_liquid"] == g["k_liquid"]
    m = TM.property_set("mohr2020")
    assert (m["rho_liquid"], m["cp_liquid"], m["k_liquid"], m["viscosity_Pa_s"]) == (4087.0, 930.0, 29.8, 4.0e-3)
    assert m["sigma_N_m"] == pytest.approx(1.493) and m["dsigma_dT"] == pytest.approx(-1.9e-4)
    assert m["T_boil_K"] == g["T_boil_K"] and m["eta_min"] == g["eta_min"]
    # the liquid c_p reaches the thermal tables; gan2021 tables unchanged
    th_g, th_m = TM.thermal_properties(), TM.thermal_properties(m)
    assert np.allclose(th_g.cp, TM.thermal_properties(TM.GAN2021).cp)
    assert th_m.cp[-1] / th_g.cp[-1] == pytest.approx(930.0 / 830.0, rel=1e-3)
    assert th_m.k[-1] / th_g.k[-1] == pytest.approx(29.8 / 33.4, rel=1e-3)


def test_alloy_vapour_for_the_solver():
    """The solver's per-element Clausius-Clapeyron curves follow Mondal's fits, and the alloy
    option of ti64_material raises the recoil about 3x at 3500 K."""
    import ti64_material as TM
    ev = TM.evaporation(vapour="alloy")
    T = np.linspace(2500.0, 3800.0, 14)
    assert np.allclose(ev.p_sat(T), ti64.p_vap_alloy(T), rtol=0.10)
    assert ev.T_boil + 273.15 == pytest.approx(ti64.effective_clausius_clapeyron(ti64.p_vap_alloy)["T_boil_K"], abs=15)
    assert ev.p_sat(3500.0) / TM.evaporation().p_sat(3500.0) == pytest.approx(2.9, abs=0.2)
    lo = TM.evaporation(vapour="alloy", gamma_al=0.1)
    assert lo.p_sat(3500.0) < ev.p_sat(3500.0)
    assert [c.name for c in ev.components] == ["Ti", "Al", "V"]


def test_zhang2025_absorptance_table():
    rows = ti64.load()["absorptance_zhang2025"]["rows"]
    assert len(rows) == 25
    meas = sorted((r["P_W"], r["absorptance"]) for r in rows if r["kind"] == "measured")
    assert meas == [(200.0, 0.50), (254.0, 0.642)]          # Zhang et al. Table 2: 0.50, 0.64
    good = [r["absorptance"] for r in rows if "notes" not in r]
    assert len(good) == 24 and 0.4 < min(good) and max(good) <= 0.95


def test_measured_property_set():
    import ti64_material as TM
    m, g = TM.property_set("measured"), TM.property_set("mohr2020")
    assert m["eta_min"] == pytest.approx(0.323)
    assert {k: v for k, v in m.items() if k not in ("eta_min", "source")} == \
        {k: v for k, v in g.items() if k not in ("eta_min", "source")}


def test_nist_xray_depths_and_segmentation():
    rows = [r for r in ti64.load()["keyhole_xray"] if r["source"] == "nist_mds2525"]
    assert {r["case"]: r["depth_um"] for r in rows} == {"scan": 63.5, "stationary spot": 116.0}
    pytest.importorskip("scipy")
    from ti64 import nist_mds2525_xray as X
    # a synthetic frame on the spot figure's scale: tilted surface line, a bright V 80 um deep
    fig = X.FIGURES["spot"]
    g = np.full((400, 600), 128.0)
    a, b = -0.1, 150.0
    rr, cc = np.mgrid[0:400, 0:600]
    g[np.abs(rr - (a * cc + b)) < 2] = 20.0
    depth_px = 80.0 * fig["sy"]
    d = rr - (a * cc + b)
    g[(d > 3) & (d < depth_px) & (np.abs(cc - 300) < 40 * (1 - d / depth_px))] = 220.0
    dep, x = X.keyhole_depth(g, a, b, fig)
    assert dep == pytest.approx(80.0 * np.cos(np.arctan(a * fig["sx"] / fig["sy"])), abs=2.0)
    assert x == pytest.approx((300 + fig["box"][2] - fig["x0"]) / fig["sx"], abs=3.0)
    assert np.isnan(X.keyhole_depth(np.full((400, 600), 128.0), a, b, fig)[0])


def test_cook2023_tracks_and_absorptivity():
    d = ti64.load()
    t = d["tracks_cook2023"]
    assert len(t["rows"]) == 11 and t["r0_um"] == 71.0
    e10 = [r for r in t["rows"] if r["experiment"] == 10][0]
    assert (e10["P_W"], e10["v_m_s"], e10["fusion_depth_um"]) == (120, 0.15, 181.2)
    for r in t["rows"]:                              # HAZ encloses the fusion zone
        assert r["haz_width_um"] > r["fusion_width_um"] and r["haz_depth_um"] > r["fusion_depth_um"]
    a = {e["source"]: e["value"] for e in d["properties"]["absorptivity_flat_1070nm"]}
    assert a["cook2023"] == 0.27 and a["gan2021"] == 0.26
