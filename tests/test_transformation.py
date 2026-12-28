"""Transformation-coupled plasticity (tpmsfem.fem.transformation) and its kinetics inputs."""
import numpy as np
import pytest

import tpmsfem as tf
from tpmsfem.fem.materials import FlowTable, Material
from tpmsfem.fem.transformation import TransformingSolid
from tpmsfem.mesh import voxelize
from tpmsfem.post import hcp_kinetics as HK


def cube(material, n=2):
    mesh = voxelize(lambda x, y, z: 0 * x - 1.0, (0, 0, 0), (1, 1, 1), 1.0 / n)
    md = tf.SolidModel(mesh, material)
    p = mesh.points
    for c in range(3):
        md.fix(np.flatnonzero(p[:, c] < 1e-9), (c,), 0.0)
    return md, np.flatnonzero(p[:, 2] > 1 - 1e-9)


def alloy():
    c = HK.FEMNCOCR_FLOW
    return Material("a", E=200e3, nu=0.28, flow=FlowTable(c["eps_p"], c["sigma"], tail_slope=1300.0))


def test_two_point_fit_passes_through_both_points():
    for n in (1.0, 2.0):
        law = HK.StrainInducedHCP.fit_points((0.09, 0.18), (0.206, 0.281), 0.0094, n=n)
        assert law.fraction([0.0, 0.09, 0.18]) == pytest.approx([0.0094, 0.206, 0.281], rel=1e-9)
    with pytest.raises(ValueError, match="larger n"):
        HK.StrainInducedHCP.fit_points((0.1, 0.2), (0.05, 0.5), 0.0, n=1.0)
    # Level 1a's law misses the measured 10 % point
    assert HK.femncocr_lpbf("exponential").fraction(0.092) < 0.17
    assert HK.femncocr_lpbf_two_point(1.0).fraction(0.0915) == pytest.approx(0.206, abs=2e-3)


def test_volume_change():
    assert HK.volume_change(0.36, 0.36 / np.sqrt(2), np.sqrt(8 / 3)) == pytest.approx(0.0, abs=1e-12)
    assert HK.volume_change(**HK.FEMNCOCR_LATTICE) == pytest.approx(-0.0087, abs=1e-4)


def test_stress_state_factor():
    s = HK.StressStateFactor(dV=-0.0087)
    t = np.array([1.0, 0, 0, 0, 0, 0])
    assert s(300 * t) == pytest.approx(1.0, abs=1e-6)
    assert 0.85 < s(-300 * t) < 0.92                         # leading partials: less work in compression
    p = np.array([1.0, 1, 1, 0, 0, 0])
    assert s(300 * t - 500 * p) > s(300 * t) > s(300 * t + 500 * p)          # contraction: pressure helps
    # isotropic: the same stress in rotated axes gives the same factor
    Q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    A = Q @ np.diag([500.0, 120.0, -260.0]) @ Q.T
    v = np.array([A[0, 0], A[1, 1], A[2, 2], A[1, 2], A[0, 2], A[0, 1]])
    assert s(v) == pytest.approx(s(np.array([500.0, 120.0, -260.0, 0, 0, 0])), rel=1e-6)


def test_tension_returns_the_measured_curve_and_the_volume_change():
    law, dV = HK.femncocr_lpbf_two_point(1.0), -0.0087
    out = {}
    for dv in (0.0, dV):
        md, top = cube(alloy())
        ts = TransformingSolid(md, law, dV=dv, stress_factor=HK.StressStateFactor(dv), hardening=550.0)
        md.fix(top, (2,), 0.05)
        ts.solve(n_inc=20)
        sig, ep = md.stress()[..., 2].mean(), md.plastic_strain()[1].mean()
        c = HK.FEMNCOCR_FLOW
        assert sig == pytest.approx(np.interp(ep, c["eps_p"], c["sigma"]), rel=1e-4)
        assert ts.fraction().mean() == pytest.approx(law.fraction(ep), rel=1e-4)
        u = md.displacement()
        p = md.mesh.points
        ex = u[p[:, 0] > 1 - 1e-9, 0].mean() + u[p[:, 1] > 1 - 1e-9, 1].mean() + 0.05
        out[dv] = (ex - sig * (1 - 2 * 0.28) / 200e3, ts.fraction().mean())
    assert out[0.0][0] == pytest.approx(0.0, abs=1e-8)
    v, f = out[dV]
    assert v == pytest.approx(dV * (f - law.f0), rel=1e-2)          # volume strain = dV (f - f0)


def test_compression_transforms_less_and_hardens_less():
    law = HK.femncocr_lpbf_two_point(1.0)
    res = {}
    for sign in (1, -1):
        md, top = cube(alloy())
        ts = TransformingSolid(md, law, stress_factor=HK.StressStateFactor(0.0), hardening=550.0)
        md.fix(top, (2,), sign * 0.05)
        ts.solve(n_inc=20)
        res[sign] = ts.fraction().mean(), abs(md.stress()[..., 2].mean())
    assert res[-1][0] < res[1][0]
    # hand calculation of the yield shift, h (f_c - f_t)
    assert res[-1][1] - res[1][1] == pytest.approx(550.0 * (res[-1][0] - res[1][0]), rel=0.05)


def test_constrained_contraction_and_step_convergence():
    """Laterally clamped tension: the volume change now acts on the stresses."""
    law = HK.femncocr_lpbf_two_point(1.0)
    def run(n, dV):
        md, top = cube(alloy())
        p = md.mesh.points
        md.fix(np.flatnonzero(p[:, 0] > 1 - 1e-9), (0,), 0.0)
        md.fix(np.flatnonzero(p[:, 1] > 1 - 1e-9), (1,), 0.0)
        ts = TransformingSolid(md, law, dV=dV, hardening=0.0)
        md.fix(top, (2,), 0.01)
        ts.solve(n_inc=n)
        return md.stress()[..., :3].mean(), ts.fraction().mean()
    p0, _ = run(8, 0.0)
    p8, f8 = run(8, -0.0087)
    p16, _ = run(16, -0.0087)
    K = 200e3 / (3 * (1 - 2 * 0.28))
    assert p8 - p0 == pytest.approx(K * 0.0087 * (f8 - law.f0), rel=2e-2)      # contraction adds tension
    assert p16 == pytest.approx(p8, rel=1e-3)


def test_yield_shift_state_and_errors():
    md, top = cube(alloy())
    md.set_yield_shift(50.0)
    st = md.save_state()
    md.reset_state()
    assert md.yield_shift is None
    md.load_state(st)
    assert float(md.yield_shift.min()) == 50.0
    el, _ = cube(Material("e", E=1e3, nu=0.3))
    with pytest.raises(ValueError):
        TransformingSolid(el, HK.femncocr_lpbf_two_point())
    with pytest.raises(ValueError):
        el.set_yield_shift(1.0)


def test_earlier_plastic_strain_forms_no_hcp():
    law = HK.femncocr_lpbf_two_point(1.0)
    md, top = cube(alloy())
    md.fix(top, (2,), 0.03)
    md.solve(n_inc=4)                                        # "build" strain, before the transformation
    before = md.plastic_strain()[1].mean()
    ts = TransformingSolid(md, law, hardening=550.0)
    assert ts.fraction().mean() == pytest.approx(law.f0)
    md.fix(top, (2,), 0.05)
    ts.solve(n_inc=8)
    ep = md.plastic_strain()[1].mean()
    assert ts.fraction().mean() == pytest.approx(law.fraction(ep - before), rel=1e-4)
    assert abs(md.yield_shift).max() < 1e-6                  # tension: nothing to add to the curve


def test_initial_stress_reproduces_a_residual_state():
    """Bend a clamped bar plastically and unload it; a fresh model given its residual stress stays put."""
    mat = Material("m", E=200e3, nu=0.28, yield_stress=300.0, hardening=2000.0)
    mesh = voxelize(lambda x, y, z: 0 * x - 1.0, (0, 0, 0), (4, 1, 1), 0.25)
    p = mesh.points
    left, tip = np.flatnonzero(p[:, 0] < 1e-9), np.flatnonzero(p[:, 0] > 4 - 1e-9)
    a = tf.SolidModel(mesh, mat)
    a.fix(left)
    a.fix(tip, (2,), 0.15)
    a.solve(n_inc=4, tol=1e-9)
    a.release(tip, (2,))
    a.solve(n_inc=4, tol=1e-9)
    res = a.stress()
    assert np.abs(res).max() > 50.0
    b = tf.SolidModel(mesh, mat)
    b.fix(left)
    b.set_initial_stress(res)
    b.solve(tol=1e-9)
    assert np.abs(b.displacement()).max() < 1e-7 and np.allclose(b.stress(), res, atol=1e-3)
    with pytest.raises(ValueError, match="fresh"):
        b.set_initial_stress(res)
