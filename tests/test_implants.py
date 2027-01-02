"""Implant geometries and hip load cases."""
import numpy as np
import pytest

from tpmsfem.geometry.implants import AcetabularCup, FemoralStem
from tpmsfem.loadcases import gait_peak_hip_force, head_contact_faces, iso7206_4_stem
from tpmsfem.mesh import voxelize


def _fraction(field, lo, hi, n=60):
    ax = [np.linspace(a, b, n) for a, b in zip(lo, hi)]
    return float((field(*np.meshgrid(*ax, indexing="ij")) < 0).mean())


def test_stem_designs():
    solid, core, coat = (FemoralStem(design=d) for d in ("solid", "lattice_core", "porous_coating"))
    # 45 degrees towards -x from (0, 0, 115), 35 mm long
    assert solid.head_center == pytest.approx([-35 / np.sqrt(2), 0.0, 115 + 35 / np.sqrt(2)])
    lo, hi = solid.bounds()
    v = {k: _fraction(s.field(), lo, hi) for k, s in (("solid", solid), ("core", core), ("coat", coat))}
    assert v["core"] < v["coat"] < v["solid"]                  # the core removes more metal than a thin coating
    # inside the lattice zone the core keeps its solid skin and holds about 35 % metal
    z, r = 80.0, 3.0
    box_ = ((-r, -r, z - 8), (r, r, z + 8))
    assert _fraction(solid.field(), *box_) == 1.0
    assert _fraction(core.field(), *box_) == pytest.approx(0.35, abs=0.06)
    # nothing touches the bounding box
    f = solid.field()
    X, Y = np.meshgrid(np.linspace(lo[0], hi[0], 40), np.linspace(lo[1], hi[1], 40), indexing="ij")
    assert (f(X, Y, np.full_like(X, hi[2])) > 0).all()
    with pytest.raises(ValueError):
        FemoralStem(design="foam").field()


def test_cup_has_a_dense_shell_and_a_porous_layer():
    cup = AcetabularCup()
    f = cup.field()
    rng = np.random.default_rng(0)
    d = rng.normal(size=(20000, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    d[:, 2] = np.abs(d[:, 2])
    d = d[d[:, 2] > 0.2]                                       # above the dense rim

    def inside(r):
        return float((f(*(r * d).T) < 0).mean())

    assert inside(24.0) == 1.0 and inside(22.0) == 0.0 and inside(27.5) == 0.0
    assert inside(26.2) == pytest.approx(0.3, abs=0.06)
    assert f(np.array([26.2]), np.array([0.0]), np.array([1.0]))[0] < 0      # the rim is solid


def test_load_cases():
    stem = FemoralStem(design="solid")
    F, z = iso7206_4_stem(stem.head_center, F=2300.0)
    assert np.linalg.norm(F) == pytest.approx(2300.0) and F[2] < 0
    assert z == pytest.approx(stem.head_center[2] - 80.0)
    F0, _ = iso7206_4_stem(stem.head_center, F=1.0, alpha_deg=0.0, beta_deg=0.0)
    assert F0 == pytest.approx([0.0, 0.0, -1.0])
    G = gait_peak_hip_force(800.0, 2.5)
    assert np.linalg.norm(G) == pytest.approx(2000.0) and G[2] < 0


def test_head_contact_cap():
    from tpmsfem.geometry import sphere

    R = 5.0
    m = voxelize(sphere(radius=R), (-6, -6, -6), (12, 12, 12), 0.5)
    faces, _ = head_contact_faces(m, (0, 0, 0), R, (0.0, 0.0, -1.0), half_angle_deg=30.0)
    c = m.points[faces].mean(axis=1)
    assert len(faces) > 0 and (c[:, 2] > R * np.cos(np.deg2rad(30.0)) * 0.8).all()     # pushed from above
    with pytest.raises(ValueError):
        head_contact_faces(m, (50.0, 0, 0), R, (0.0, 0.0, -1.0))
