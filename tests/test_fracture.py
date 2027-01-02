"""Ductile fracture (fem/fracture.py) and the cracking compression test (process/thermomech.py)."""
import numpy as np
import pytest

from tpmsfem.fem import Material
from tpmsfem.fem.fracture import BaoWierzbicki, JohnsonCookFracture, share_to_crack, triaxiality
from tpmsfem.process.thermomech import uniaxial_compression_test


def test_triaxiality():
    sig = np.array([[0, 0, 900.0, 0, 0, 0], [0, 0, -900.0, 0, 0, 0], [0, 0, 0, 500.0, 0, 0], [-5, -5, -5, 0, 0, 0], [0.0] * 6])
    assert triaxiality(sig) == pytest.approx([1 / 3, -1 / 3, 0, 0, 0])


def test_laws():
    law = BaoWierzbicki()
    eta = np.array([-0.5, 0.0, 1 / 3])
    assert law.strain(eta) == pytest.approx([np.inf, 0.3566, 0.07 + 0.001 * np.exp(-3.388 / 3)])
    assert JohnsonCookFracture(0.025, 1.67, -3.0).strain([-0.4, 0.0]) == pytest.approx([np.inf, 1.695])
    assert share_to_crack(np.array([0.5, 0.9]), np.array([0.9, 1.3])) == pytest.approx(0.25)
    assert share_to_crack(np.zeros(2), np.array([0.9, 0.2])) is None


METAL = Material("m", 100_000.0, 0.3, yield_stress=500.0, hardening=1_000.0)


def test_block_cracks_when_its_plastic_strain_is_used_up():
    """A full block in compression has one stress state (eta = -1/3), so the crack strain is known by hand."""
    law = JohnsonCookFracture(0.03, 0.0, 0.0, eta_cut=-1.0)
    steps = np.arange(0.005, 0.0501, 0.005)
    r = uniaxial_compression_test(np.ones((3, 3, 3), bool), 0.1, METAL, strain_steps=steps, fracture=law, solver="direct")
    # total strain = plastic strain + stress / E
    by_hand = 0.03 + (500.0 + 1_000.0 * 0.03) / 100_000.0
    assert r.first_crack_strain == pytest.approx(by_hand, rel=1e-3)
    assert r.severed and r.stresses_MPa[-1] == 0.0 and r.cracked_share[-1] == pytest.approx(1.0)
    assert r.strains[-1] == pytest.approx(0.04) == r.strain_at_cracked_share()
    # without a law the same block just hardens; below the cut-off it never cracks
    free = uniaxial_compression_test(np.ones((3, 3, 3), bool), 0.1, METAL, strain_steps=steps, solver="direct")
    assert free.first_crack_strain is None and "severed" not in free.summary()
    safe = uniaxial_compression_test(np.ones((3, 3, 3), bool), 0.1, METAL, strain_steps=steps, solver="direct",
                                     fracture=JohnsonCookFracture(0.03, 0.0, 0.0, eta_cut=-0.3))
    assert safe.first_crack_strain is None and safe.stresses_MPa == pytest.approx(free.stresses_MPa)


def test_weak_leg_cracks_first_and_the_load_drops():
    """Two legs under a beam, one thinner: it yields first, cracks, and its load is gone; the part still stands."""
    m = np.zeros((9, 3, 9), bool)
    m[:, :, :2] = m[:, :, -2:] = True
    m[:3], m[8:] = True, True
    law = JohnsonCookFracture(0.04, 0.0, 0.0, eta_cut=-1.0)
    steps = np.arange(0.004, 0.0601, 0.004)
    r = uniaxial_compression_test(m, 0.1, METAL, strain_steps=steps, fracture=law, solver="direct")
    first = np.nanargmin(r.crack_strain)
    assert np.unravel_index(first, m.shape)[2] in range(1, 8)
    assert 0.0 < r.first_crack_strain < 0.06
    k = int(np.searchsorted(r.strains, r.first_crack_strain))
    assert r.stresses_MPa[k:].min() < r.stresses_MPa[k - 1]
    assert (r.damage_final[m] >= 1.0).any() and np.isnan(r.damage_final[~m]).all()
    assert np.all(np.diff(r.cracked_share) >= 0.0)


def test_part_with_printing_stress_and_a_broken_off_corner():
    """Printing strain is no damage, and the lateral pins move on when the corner they hold is cut off."""
    m = np.ones((6, 4, 6), bool)
    m[2:5, :, 1:5] = False
    hot = np.full(m.shape, 1500.0)
    law = JohnsonCookFracture(0.02, 0.0, 0.0, eta_cut=-1.0)
    steps = np.arange(0.004, 0.0401, 0.004)
    r = uniaxial_compression_test(m, 0.1, METAL, strain_steps=steps, fracture=law, T_peak_grid=hot, layer_mm=0.2,
                                  solver="direct")
    assert r.with_residual_stress and r.first_crack_strain > 0.01
    assert np.isfinite(r.stresses_MPa).all() and r.cracked_share[-1] > 0.0


def test_softening_takes_the_same_energy_per_crack_area_in_any_voxel_size():
    """One layer of a pulled bar is weaker and breaks; its softening must cost the fracture energy, coarse or fine."""
    pytest.importorskip("numba")
    from tpmsfem.fem.fracture import Damage
    from tpmsfem.fem.large_strain import LargeStrainModel
    from tpmsfem.fem.materials import Material
    from tpmsfem.mesh.voxel import mask_to_mesh
    flat = Material("flat", 110_000.0, 0.3, yield_stress=800.0, hardening=0.0, density=4.43e-9)
    for h in (0.1, 0.025):
        M = LargeStrainModel(mask_to_mesh(np.ones((1, 1, 1), bool), (0, 0, 0), h), flat)
        D = Damage(M, JohnsonCookFracture(0.05, 0.0, 0.0), energy=1.0)
        X, work, old = M.mesh.points, [], np.zeros((8, 3))
        for e in np.linspace(0.0, 0.05 + 3.0 * 2.0 / 800.0 / h, 3001):
            M.u[:] = X * (np.array([np.exp(-e / 2), np.exp(-e / 2), np.exp(e)]) - 1.0)        # constant volume
            M._evaluate(0.0, False)
            D.update()
            work.append((M._fe[0] * (M.u - old)[M.mesh.cells[0]]).sum())
            old = M.u.copy()
        assert D.lost[0] >= 1.0 and abs(work[-1]) < 1e-12
        softening = sum(work) - h ** 3 * (800.0 * 0.05 + 800.0 ** 2 / (6.0 * flat.mu))      # less plastic work before, and elastic energy
        assert softening / h ** 2 == pytest.approx(1.0, rel=0.04)           # N/mm
