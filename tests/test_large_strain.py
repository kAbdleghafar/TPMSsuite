"""The explicit large-strain solver (fem/large_strain.py)."""
import numpy as np
import pytest

pytest.importorskip("numba")

from tpmsfem.fem import Material
from tpmsfem.fem.fracture import TI6AL4V_LI2024, Damage, JohnsonCookFracture
from tpmsfem.fem.large_strain import LargeStrainModel, considere, element_frequency, uniaxial_test
from tpmsfem.fem.materials import FlowTable
from tpmsfem.mesh.voxel import mask_to_mesh
from tpmsfem.process.thermomech import uniaxial_compression_test

METAL = Material("m", 110_000.0, 0.3, yield_stress=800.0, hardening=500.0, density=4.4e-9)


def _turn(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _tensor(s):
    return np.array([[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]])


def _deform(path, steps):
    model = LargeStrainModel(mask_to_mesh(np.ones((2, 2, 2), bool), (0, 0, 0), 0.1), METAL)
    for k in range(1, steps + 1):
        model.u[:] = model.mesh.points @ (path(k / steps) - np.eye(3)).T
        model._evaluate(0.0, False)
    return model


def test_stress_follows_the_hardening_curve_and_turns_with_the_part():
    stretch = lambda t: np.diag([np.exp(-0.2 * t), np.exp(-0.2 * t), np.exp(0.4 * t)])      # noqa: E731
    a = _deform(stretch, 400)
    s = _tensor(a.stress()[0, 0])
    eps_p = 0.4 - (s[2, 2] - s[0, 0]) / (3 * METAL.mu)
    assert s[2, 2] - s[0, 0] == pytest.approx(800 + 500 * eps_p, rel=3e-3)
    assert a.plastic_strain()[1][0, 0] == pytest.approx(eps_p, rel=0.01)
    b = _deform(lambda t: _turn(3.0 * t) @ stretch(t), 400)
    assert np.abs(_tensor(b.stress()[0, 0]) - _turn(3.0) @ s @ _turn(3.0).T).max() < 1e-6
    assert np.abs(b._fe.sum(axis=(0, 1))).max() < 1e-9
    rigid = _deform(lambda t: _turn(3.0 * t), 5)
    assert np.abs(rigid.stress()).max() < 1e-7 and rigid.plastic_strain()[1].max() == 0.0


def test_considere_by_hand():
    """Rigid-plastic power law: K e^n peaks at e = n."""
    e = np.r_[0.0, np.geomspace(1e-5, 1.0, 4000)]
    m = Material("p", 1e9, 0.3, yield_stress=1.0, flow=FlowTable(e, 1000.0 * np.maximum(e, 1e-5) ** 0.2))
    load, stretch = considere(m)
    assert load == pytest.approx(1000 * 0.2 ** 0.2 * np.exp(-0.2), rel=1e-4)
    assert stretch == pytest.approx(np.exp(0.2) - 1, rel=5e-3)


def test_pulled_bar_reaches_the_theoretical_load_and_necks():
    """One eighth of a 1 x 1 x 4 mm bar: the peak is that of the hardening curve; then the middle thins and the load falls."""
    r = uniaxial_test(np.ones((3, 3, 12), bool), 1 / 6, TI6AL4V_LI2024, 0.15, symmetric=True, samples=50)
    peak, _ = considere(TI6AL4V_LI2024)
    assert r["stress"].max() == pytest.approx(peak, rel=5e-3)
    assert r["stress"][-1] < 0.7 * peak
    x, z = r["model"].mesh.points[:, 0] + r["model"].u[:, 0], r["model"].mesh.points[:, 2]
    assert x[z < 1e-9].max() < 0.8 * x[np.abs(z - 1.0) < 1e-9].max()          # the neck is in the middle
    late = r["strain"] > 0.01
    assert r["imbalance"][late].max() < 0.02 and r["kinetic_share"][late].max() < 0.02


def test_agrees_with_the_small_strain_solver_when_strains_are_small():
    m = np.zeros((6, 6, 6), bool)
    m[:2, :2], m[4:, 4:], m[:, :, :1], m[:, :, 5:] = True, True, True, True
    old = uniaxial_compression_test(m, 0.1, TI6AL4V_LI2024, strain_steps=[0.002, 0.004], tol=1e-7, solver="direct")
    new = uniaxial_test(m, 0.1, TI6AL4V_LI2024, -0.0045, speed=500.0, samples=45, clamped=False)
    for e, s in zip(old.strains[1:], old.stresses_MPa[1:]):
        assert -np.interp(e, -new["strain"], new["stress"]) == pytest.approx(s, rel=0.02)


def test_time_step_is_below_the_limit_and_damage_class_works():
    model = LargeStrainModel(mask_to_mesh(np.ones((3, 3, 3), bool), (0, 0, 0), 0.1), METAL)
    assert model._dt0 < 2.0 / element_frequency(METAL, METAL.density, 0.1)
    law = JohnsonCookFracture(0.05, 0.0, 0.0, eta_cut=-1.0)
    r = uniaxial_test(np.ones((3, 3, 3), bool), 0.1, METAL, 0.10, law=law, samples=40, clamped=False)
    first = np.flatnonzero(r["cracked_share"] > 0)[0]
    assert r["strain"][first] == pytest.approx(np.exp(0.05 + 800 / 110_000) - 1, abs=0.004)     # plastic + elastic stretch
    assert isinstance(r["damage"], Damage) and r["cracked_share"][-1] > 0.2


def test_extra_mass_keeps_the_step_long_and_hardly_changes_the_load():
    """A squat block between rough ends, pressed by half: its corners fold and would set the time step."""
    block = np.ones((4, 4, 4), bool)
    a = uniaxial_test(block, 0.1, METAL, -0.45, samples=40)
    b = uniaxial_test(block, 0.1, METAL, -0.45, samples=40, slowest=1e9)
    assert b["added_mass"].max() == 0.0 < a["added_mass"].max()
    assert a["model"].steps < 0.9 * b["model"].steps
    assert a["stress"] == pytest.approx(b["stress"], rel=0.01, abs=5.0)
