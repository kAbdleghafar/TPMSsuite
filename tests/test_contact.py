"""Contact of the large-strain solver: walls that meet, crack faces, plates."""
import numpy as np
import pytest

pytest.importorskip("numba")

from tpmsfem.fem.large_strain import LargeStrainModel, uniaxial_test
from tpmsfem.fem.materials import FlowTable, Material
from tpmsfem.mesh.voxel import mask_to_mesh

EP = np.array([0.0, 0.1, 0.5, 2.0])
METAL = Material("metal", 110_000.0, 0.3, yield_stress=800.0, density=4.43e-9, flow=FlowTable(EP, np.array([800.0, 950.0, 1100.0, 1150.0])))
H = 0.1


def press(mask, to=-0.2, **options):
    return uniaxial_test(mask, H, METAL, to, samples=40, **options)


def at(r, strain):
    return float(np.interp(strain, np.abs(r["strain"]), np.abs(r["stress"])))


def test_two_blocks_meet_and_then_carry_the_load_of_one():
    """Two blocks, 2 voxels apart in a height of 12: nothing until the gap is closed, then a block of height 10."""
    split = np.ones((4, 4, 12), bool)
    split[:, :, 5:7] = False
    a, b = press(split, -0.30, contact=True), press(np.ones((4, 4, 10), bool))
    assert at(a, 0.15) < 1.0
    gap, height = 2.0 / 12.0, 10.0 / 12.0
    for e in (0.05, 0.10):
        assert at(a, gap + e * height) == pytest.approx(at(b, e), rel=0.06)
    assert at(press(split, -0.30), 0.25) < 1.0                 # without contact they pass through each other
    assert a["model"].contact.overlap < 0.1


def test_blocks_that_do_not_line_up():
    """The upper block is shifted by half a voxel and turned by 20 degrees about z: half-covered faces share the load."""
    split = np.ones((6, 6, 9), bool)
    split[:, :, 4:5] = False
    mesh = mask_to_mesh(split, (0.0, 0.0, 0.0), H)
    loads = []
    for shift, turn in ((0.0, 0.0), (0.5, 20.0)):
        M = LargeStrainModel(mesh, METAL, contact=True)
        up = mesh.points[:, 2] > 4.5 * H
        x = mesh.points[up, :2] - 3 * H
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        M.u[up, 0] = c * x[:, 0] - s * x[:, 1] - x[:, 0] + shift * H
        M.u[up, 1] = s * x[:, 0] + c * x[:, 1] - x[:, 1]
        for down in (-0.99, -1.02):                            # from just apart to 2 % of a voxel into the lower one
            M.u[up, 2] = down * H
            M.contact.update()
        f = M.contact.force
        assert np.abs(f.sum(axis=0)).max() < 1e-9 * np.abs(f).sum()
        loads.append(f[up, 2].sum())
    assert loads[0] == pytest.approx(0.5 * (METAL.bulk + 4 / 3 * METAL.mu) * 0.02 * 36 * H * H, rel=1e-6)
    assert loads[1] == pytest.approx(loads[0], rel=0.15)


def test_a_broken_layer_carries_pressure_but_no_tension():
    """All elements of one layer break at the start: pressed, the column is as strong as one without
    that layer, which does not get thinner; pulled, it carries nothing. Pressing adds no motion."""
    whole = np.ones((4, 4, 9), bool)

    def run(to, contact):
        first = []

        def watch(M):
            if not first:
                first.append(M.deactivate(np.flatnonzero(np.abs(M.mesh.points[M.mesh.cells].mean(axis=1)[:, 2] - 0.45) < 0.01)))
        return press(whole, to, contact=contact, watch=watch)

    solid = press(np.ones((4, 4, 8), bool), -0.2)
    pressed, gap = run(-0.15, True), run(-0.06, False)
    for e in (0.05, 0.10):
        assert at(pressed, e) == pytest.approx(at(solid, e * 9 / 8), rel=0.05)
    assert pressed["kinetic_share"][-1] < 1e-3
    assert at(gap, 0.05) < 5.0
    assert at(run(0.05, True), 0.04) < 5.0


def test_a_wall_rests_on_the_plate():
    """A table whose legs are short: pressed, its overhang comes down on the lower plate."""
    table = np.ones((8, 4, 7), bool)
    table[3:, :, 0] = False                                     # only the left part stands on the plate
    a, b = press(table, -0.3, contact=True), press(table, -0.3)
    assert at(a, 0.28) > 1.3 * at(b, 0.28)
    low = np.array([(M.mesh.points[:, 2] + M.u[:, 2]).min() for M in (a["model"], b["model"])])
    assert low[0] > -0.05 * H > low[1]


def test_no_contact_no_change():
    """A solid block under moderate squeeze touches nothing."""
    block = np.ones((4, 4, 6), bool)
    a, b = press(block, -0.1, contact=True), press(block, -0.1)
    assert a["stress"] == pytest.approx(b["stress"], rel=1e-9)


def test_a_broken_corner_does_not_push_without_a_partner():
    """Broken elements in an odd pattern, squeezed: their forces add up to zero."""
    block = np.ones((3, 3, 3), bool)
    M = LargeStrainModel(mask_to_mesh(block, (0.0, 0.0, 0.0), H), METAL, contact=True)
    M.deactivate([0, 1, 4, 13, 22])
    M.deactivate([1], keep=False)
    rng = np.random.default_rng(1)
    M.v[:] = -M.mesh.points * 1e5 + rng.normal(0.0, 1e3, M.v.shape)
    M.u[:] = M.v * 1e-7
    M._evaluate(1e-7, False)
    f = M._fe[M.broken]
    assert np.abs(f).max() > 1.0
    assert np.abs(f.sum(axis=(0, 1))).max() < 1e-9 * np.abs(f).sum()
