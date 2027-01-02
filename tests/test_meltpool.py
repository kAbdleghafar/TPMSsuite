"""Melt-pool solver: exact moving-source solution, energy balance, solidification records."""
import numpy as np
import pytest

import tpmsfem as tf
from tpmsfem.fem.materials import ThermalProperties
from tpmsfem.process import Evaporation, Laser, MeltPoolModel, ScanVector
from tpmsfem.process.meltpool import fusion_zone, moving_gaussian_analytic


def _mat(latent=0.0, Ts=1e9, Tl=1e9 + 1):
    th = ThermalProperties.from_si([0.0, 5000.0], [20.0, 20.0], [500.0, 500.0], 8000.0, latent, Ts, Tl)
    return tf.Material("const", 200_000.0, 0.3, thermal=th)


@pytest.mark.slow
def test_moving_gaussian_matches_eagar_tsai():
    """Constant properties, no phase change: quasi-steady field under a moving Gaussian
    source equals the Eagar-Tsai integral (semi-infinite body)."""
    mat = _mat()
    h, v, w, P, A = 0.01, 500.0, 0.1, 100.0, 0.5
    md = MeltPoolModel(mat, h, length=2.4, width=0.6, depth=0.6, emissivity=0.0, h_conv=0.0, T0=20.0)
    laser = Laser(P, A, w)
    res = md.run(laser, [ScanVector(0.3, 0.0, 1.9, 0.0, v)])
    k, rc = 20.0, 8000e-12 * 500e6
    x_beam = 1.9
    for dx, yy, zz in ((0.0, 0.005, -0.005), (-0.1, 0.005, -0.005), (-0.3, 0.005, -0.055), (0.0, 0.105, -0.025)):
        i = int(np.argmin(np.abs(res.x - (x_beam + dx))))
        j = int(np.argmin(np.abs(res.y - yy)))
        kk = int(np.argmin(np.abs(res.z - zz)))
        ref = moving_gaussian_analytic(res.x[i] - x_beam, res.y[j], res.z[kk], A * P * 1e3, v, w, k, rc)
        assert res.T[i, j, kk] - 20.0 == pytest.approx(ref - 20.0, rel=0.03), (dx, yy, zz)
    assert abs(res.energy_balance) < 1e-9


@pytest.mark.slow
def test_latent_heat_energy_balance_and_solidification_records():
    th = ThermalProperties.from_si([20.0, 870.0], [9.9, 22.8], [410.0, 620.0], 8440.0, 2.72e5, 1290.0, 1350.0)
    mat = tf.Material("in625", 200_000.0, 0.3, thermal=th)
    md = MeltPoolModel(mat, 0.005, length=0.8, width=0.2, depth=0.15, emissivity=0.4)
    res = md.run(Laser(180.0, 0.4, 0.085), [ScanVector(0.1, 0.0, 0.6, 0.0, 800.0)], t_extra=2e-4,
                 probes={"c": (0.4, 0.0)})
    assert abs(res.energy_balance) < 1e-9                     # enthalpy gain = absorbed - radiated
    melted = res.n_melt > 0
    assert melted.any()
    w, d = fusion_zone(res, 0.4)
    assert 0.02 < d < w < 0.3
    ok = melted & np.isfinite(res.t_solid)
    assert np.all(res.t_solid[ok] > res.t_melt[ok])
    assert np.all(res.G[ok] > 0) and np.all(res.cooling_rate[ok] > 0)
    assert np.nanmax(res.probes["c"]) > 1290.0


def test_evaporation_flux_at_boiling_point_and_volumetric_source_energy():
    from tpmsfem.process import Evaporation

    e = Evaporation()
    Tk = e.T_boil + 273.15
    mdot = (1 - e.beta_r) * e.p0 * np.sqrt(e.M / (2 * np.pi * 8.314462618 * Tk))
    assert e.flux(e.T_boil) == pytest.approx(mdot * e.L_v * 1e-3, rel=1e-12)   # p_sat = 1 atm at T_boil
    assert e.flux(e.T_boil + 300) > 3 * e.flux(e.T_boil)
    th = ThermalProperties.from_si([20.0, 870.0], [9.9, 22.8], [410.0, 620.0], 8440.0, 2.72e5, 1290.0, 1350.0)
    mat = tf.Material("in625", 2e5, 0.3, thermal=th)
    md = MeltPoolModel(mat, 0.005, length=0.5, width=0.15, depth=0.12, emissivity=0.4, evaporation=e)
    res = md.run(Laser(180.0, 0.3, 0.085, depth=0.02), [ScanVector(0.1, 0.0, 0.4, 0.0, 800.0)])
    assert res.absorbed_energy == pytest.approx(0.3 * 180.0 * 1e3 * 0.3 / 800.0, rel=1e-9)   # A P t [mJ]
    assert abs(res.energy_balance) < 1e-9
    assert res.T_peak.max() < 4000.0                                          # capped by evaporation


def test_alloy_evaporation_sums_its_elements():
    from tpmsfem.process import AlloyEvaporation, Evaporation, Vapour

    e = Evaporation(T_boil=3290.0, L_v=9.3e6, M=0.048)
    one = AlloyEvaporation((Vapour("X", 1.0, 3290.0, 9.3e6 * 0.048, 0.048),))
    T = np.array([2000.0, 3290.0, 4000.0])
    assert np.allclose(one.p_sat(T + 273.15), e.p_sat(T + 273.15), rtol=1e-12)
    assert np.allclose(one.flux(T), e.flux(T), rtol=1e-12)
    assert one.T_boil == pytest.approx(3290.0, abs=1e-6)
    a, b = Vapour("A", 0.9, 3290.0, 4.4e5, 0.048), Vapour("B", 0.1, 2470.0, 2.8e5, 0.027, gamma=0.5)
    two = AlloyEvaporation((a, b))
    pa = AlloyEvaporation((a,)).p_sat(T + 273.15)
    pb = AlloyEvaporation((b,)).p_sat(T + 273.15)
    assert np.allclose(two.p_sat(T + 273.15), pa + pb, rtol=1e-12)
    assert np.allclose(two.flux(T), AlloyEvaporation((a,)).flux(T) + AlloyEvaporation((b,)).flux(T), rtol=1e-12)
    assert pb[1] == pytest.approx(0.1 * 0.5 * Evaporation(T_boil=2470.0, L_v=2.8e5 / 0.027, M=0.027).p_sat(3563.15))
    assert two.T_boil < 3290.0                        # the volatile element lowers the boiling point


def test_intense_beam_with_evaporation_shortens_the_step_and_does_not_oscillate():
    """285 W in a 42.5 um radius (Holla et al. 2026) on 10 um cells: at the diffusion step the
    evaporating surface oscillates; the automatic step keeps it near the balance temperature."""
    th = ThermalProperties.from_si([0.0, 1290.0, 9000.0], [9.8, 29.5, 29.5], [410.0, 766.0, 766.0], 8440.0, 2.8e5,
                                   1290.0, 1350.0)
    mat = tf.Material("m", 2e5, 0.3, thermal=th)
    laser, path = Laser(285.0, 0.54, 0.0425), [ScanVector(0.1, 0.0, 0.25, 0.0, 960.0)]

    def peak(**kw):
        md = MeltPoolModel(mat, 0.01, 0.35, 0.12, 0.1, T_max=20000.0, evaporation=Evaporation(), **kw)
        r = md.run(laser, path)
        return md, r, float(r.T_peak.max())

    md, r, T = peak()
    assert md.loss_number(laser, path) > 2.0                       # the diffusion step is unstable here
    assert md.loss_number(laser, path, dt=r.dt) == pytest.approx(1.0)
    assert abs(r.energy_balance) < 1e-9
    _, _, T_fine = peak(loss_limit=0.1)
    _, _, T_raw = peak(loss_limit=None)
    assert abs(T / T_fine - 1.0) < 0.05
    assert T_raw > 1.3 * T_fine
    # a mild beam (AM-Bench 2018-02 case B) keeps the diffusion step
    mild = Laser(179.2, 0.323, 0.085)
    md2 = MeltPoolModel(mat, 0.005, 0.2, 0.1, 0.05, evaporation=Evaporation())
    assert md2.loss_number(mild) < 0.5


def test_property_table_overflow_warns():
    th = ThermalProperties.from_si([0.0, 1290.0], [9.8, 29.5], [410.0, 766.0], 8440.0, 2.8e5, 1290.0, 1350.0)
    md = MeltPoolModel(tf.Material("m", 2e5, 0.3, thermal=th), 0.01, 0.2, 0.1, 0.06, T_max=2000.0)
    with pytest.warns(RuntimeWarning, match="T_max"):
        md.run(Laser(285.0, 0.54, 0.0425), [ScanVector(0.05, 0.0, 0.1, 0.0, 960.0)])
