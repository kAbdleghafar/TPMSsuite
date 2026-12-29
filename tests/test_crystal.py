"""Crystal plasticity with FCC -> HCP variants (tpmsfem.fem.crystal)."""
import numpy as np
import pytest

pytest.importorskip("numba")

from tpmsfem.fem.crystal import SHEAR, CrystalLaw, CrystalSolid, grain_tensors, hcp_misfit, slip_systems  # noqa: E402
from tpmsfem.mesh import mask_to_mesh  # noqa: E402
from tpmsfem.post import fcc_faults as FF  # noqa: E402
from tpmsfem.post import hcp_kinetics as HK  # noqa: E402

E_N, E_T = hcp_misfit(**HK.FEMNCOCR_LATTICE)
LAW = CrystalLaw(172e3, 108e3, 92e3, s0=160.0, S1=100.0, G1=0.1, h1=100.0, h_slip=300.0, st0=180.0, h_trans=300.0,
                 e_n=E_N, e_t=E_T, m=0.05)
I3 = np.eye(3)


def bar(rot, eps, law=LAW, n=20, g0=0.01, shape=(1, 1, 1), grain=None):
    """Uniaxial strain rate test along z with free sides."""
    mesh = mask_to_mesh(np.ones(shape, bool), (0, 0, 0), 1.0)
    md = CrystalSolid(mesh, law, rot, np.zeros(mesh.n_cells, int) if grain is None else grain, g0=g0)
    x = mesh.points
    md.fix(np.flatnonzero(x[:, 2] < 1e-9), (2,))
    md.fix(np.flatnonzero((x[:, 0] < 1e-9) & (x[:, 1] < 1e-9) & (x[:, 2] < 1e-9)), (0, 1))
    md.fix(np.flatnonzero((x[:, 0] > x[:, 0].max() - 1e-9) & (x[:, 1] < 1e-9) & (x[:, 2] < 1e-9)), (1,))
    md.fix(np.flatnonzero(x[:, 2] > x[:, 2].max() - 1e-9), (2,), eps * shape[2])
    md.solve(n, tol=1e-9)
    return md


def test_slip_systems_and_misfit():
    n, b, p = slip_systems()
    assert len(n) == 12 and np.allclose((n * b).sum(1), 0) and np.array_equal(p, np.repeat(np.arange(4), 3))
    assert len({tuple(np.round(np.r_[a, c], 6)) for a, c in zip(n, b)}) == 12
    dV = (1 + E_N) * (1 + E_T) ** 2 - 1
    assert dV == pytest.approx(HK.volume_change(**HK.FEMNCOCR_LATTICE), rel=1e-12)


def test_cubic_elasticity():
    law = LAW.with_(s0=1e9, st0=1e9)
    s11, s12 = (law.c11 + law.c12) / ((law.c11 - law.c12) * (law.c11 + 2 * law.c12)), \
        -law.c12 / ((law.c11 - law.c12) * (law.c11 + 2 * law.c12))
    E100 = 1 / s11
    E111 = 1 / (s11 - 2 * (s11 - s12 - 0.5 / law.c44) / 3)
    z111 = np.array([1, 1, 1]) / np.sqrt(3)
    x = np.array([1, -1, 0]) / np.sqrt(2)
    R111 = np.stack([x, np.cross(z111, x), z111], 1)                  # crystal = R @ sample, z || [111]
    for R, E in ((I3, E100), (R111, E111)):
        s = bar(R, 1e-3, law, n=1).stress().mean((0, 1))
        assert s[2] == pytest.approx(E * 1e-3, rel=1e-8)
        assert np.abs(np.delete(s, 2)).max() < 1e-6 * s[2]


def test_schmid_yield_and_rate():
    # slip only, no hardening, [001]: eight equal systems, tau = sigma / sqrt(6), axial rate = 8 g / sqrt(6)
    law = LAW.with_(st0=np.inf, S1=0.0, h1=0.0)
    for sign in (1, -1):
        md = bar(I3, sign * 0.02, law, g0=0.01)
        g = 0.02 * np.sqrt(6) / 8
        assert md.stress()[..., 2].mean() == pytest.approx(sign * np.sqrt(6) * 160 * (g / 0.01) ** law.m, rel=1e-5)


def test_transformation_asymmetry_and_strain():
    # [001] transforms in compression (leading-partial Schmid factor 0.47), not in tension (0.24)
    t, c = bar(I3, 0.02), bar(I3, -0.02)
    assert t.hcp_fraction().max() < 1e-4 < 0.01 < c.hcp_fraction().min()
    # inelastic strain = slip + transformation; its trace is the volume change of the HCP formed
    tr = c.plastic_strain()[0][..., :3].sum(-1)
    assert np.allclose(tr, (E_N + 2 * E_T) * c.hcp_fraction(), rtol=0.02)      # (1 - f) lags by one increment
    # one variant plane along [001]: all four planes alike
    p = c.hcp_planes().mean((0, 1))
    assert np.allclose(p, p[0], rtol=1e-6)


def test_transformation_stops_at_full_hcp():
    # soft transformation in [001] compression: without ``sat`` the fraction runs past 1
    soft = LAW.with_(s0=400.0, h_trans=50.0, h_slip=300.0, f0=0.5)
    free, capped = (bar(I3, -0.6, soft.with_(sat=k), n=150).hcp_fraction().max() for k in (0.0, 6.0))
    assert free > 1.02 and 0.8 < capped < 1.0
    a, b = (bar(I3, -0.03, LAW.with_(sat=k), n=20).hcp_fraction().mean() for k in (0.0, 6.0))
    assert b == pytest.approx(a, rel=1e-3)                    # no effect at small fractions


def test_leading_systems_match_the_fault_criterion():
    rot = FF.random_rotations(50, seed=3)
    law = LAW.with_(e_n=0.0, e_t=0.0)
    _, _, P = grain_tensors(rot, law)
    s = np.array([[100.0, -50, 20, 30, -10, 60]])
    w = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    assert np.allclose((P[:, 12:] @ (s[0] * w)).max(1), FF.leading_partial_stress(s, rot)[0], rtol=1e-12)
    assert SHEAR == pytest.approx(0.35355, abs=1e-5)


def test_tangent_is_consistent():
    rng = np.random.default_rng(0)
    md = bar(FF.random_rotations(8, seed=1), 0.01, shape=(2, 2, 2), grain=np.arange(8), n=10)
    u = md.displacement().ravel() + 2e-3 * rng.normal(size=md.ndof)
    v = rng.normal(size=md.ndof)
    md.internal_force(u)
    Kv = md.tangent(v)
    h = 1e-6
    fd = (md.internal_force(u + h * v) - md.internal_force(u - h * v)) / (2 * h)
    assert np.linalg.norm(fd - Kv) < 1e-4 * np.linalg.norm(Kv)


def test_frame_indifference_and_steps():
    # the same crystal turned by 90 deg about z gives the same response; halving the steps changes little
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    R = FF.random_rotations(1, seed=5)[0]
    a, b, c = (bar(r, -0.03, n=n) for r, n in ((R, 20), (R @ Rz, 20), (R, 40)))
    assert b.hcp_fraction().mean() == pytest.approx(a.hcp_fraction().mean(), rel=1e-6)
    assert c.hcp_fraction().mean() == pytest.approx(a.hcp_fraction().mean(), rel=0.02)


def test_save_and_load_state():
    md = bar(I3, -0.01, n=5)
    st = md.save_state()
    f = md.hcp_fraction().copy()
    top = np.flatnonzero(md.mesh.points[:, 2] > 0.5)
    md.fix(top, (2,), -0.02)
    md.solve(5)
    f2 = md.hcp_fraction().copy()
    md.load_state(st)
    assert np.array_equal(md.hcp_fraction(), f)
    md.fix(top, (2,), -0.02)
    md.solve(5)
    assert np.allclose(md.hcp_fraction(), f2, rtol=1e-9)
