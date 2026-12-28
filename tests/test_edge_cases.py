"""Inputs that used to crash with an unrelated error or pass silently."""
import dataclasses
import glob
import json
import os
import pickle
import sys
import tempfile

import numpy as np
import pytest

import tpmsfem as tf
from tpmsfem.geometry import TPMS, box
from tpmsfem.io.paraview import write_image
from tpmsfem.mesh import voxelize
from tpmsfem.process import AlloyEvaporation
from tpmsfem.residual.am import three_two_one
from tpmsfem.thermal.heat import HeatModel, geometric_steps


def test_clear_errors():
    with pytest.raises(ValueError, match="at least one"):
        AlloyEvaporation()
    with pytest.raises(ValueError, match="density or a level"):
        TPMS("gyroid", density=None)
    with pytest.raises(ValueError, match="graded"):
        TPMS("gyroid", density=None, level=lambda x, y, z: 0.3 + 0 * x).nominal_relative_density()
    with pytest.raises(ValueError, match="n >= 1"):
        geometric_steps(10.0, 1.0, 0)
    with pytest.raises(ValueError, match="empty"):
        write_image("never_written.vti", {})


def test_three_two_one_needs_a_plane():
    line = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    with pytest.raises(ValueError, match="one line"):
        three_two_one(line, np.arange(3))
    with pytest.raises(ValueError, match="at least 3"):
        three_two_one(line, np.arange(1))
    sup = three_two_one(np.vstack([line, [1.0, 1.0, 0.0]]), np.arange(4))
    assert len({n for n, _ in sup}) == 3 and sum(len(c) for _, c in sup) == 6


def test_image_array_names_are_escaped(tmp_path):
    import xml.etree.ElementTree as ET

    p = tmp_path / "a.vti"
    write_image(p, {'T <"max"> & x': np.zeros((2, 2, 2))})
    assert ET.parse(p).getroot().find(".//DataArray").get("Name") == 'T <"max"> & x'


def test_heat_step_with_every_node_prescribed():
    th = tf.fem.materials.ThermalProperties.from_si([0.0, 2000.0], [20.0, 20.0], [500.0, 500.0], 8000.0)
    hm = HeatModel(voxelize(box((0, 0, 0), (1, 1, 1)), (0, 0, 0), (1, 1, 1), 0.5), tf.Material("m", 1e5, 0.3, thermal=th))
    hm.fix(np.arange(hm.n_nodes), 300.0)
    hm.step(0.1)
    assert np.allclose(hm.T, 300.0) and hm.time == pytest.approx(0.1)


def test_multigrid_coarse_solve_without_pyamg(monkeypatch):
    from tpmsfem.fem.multigrid import VoxelMultigrid

    def tip(direct_max, no_amg):
        monkeypatch.setattr(VoxelMultigrid, "coarse_direct_max", direct_max)
        if no_amg:
            monkeypatch.setitem(sys.modules, "pyamg", None)                  # import pyamg -> ImportError
        m = voxelize(box((0, 0, 0), (4, 4, 4)), (0, 0, 0), (4, 4, 4), 0.25)
        md = tf.SolidModel(m, tf.Material("ti", 110_000.0, 0.3))
        z = m.points[:, 2]
        md.fix(np.flatnonzero(z < 1e-9))
        md.fix(np.flatnonzero(z > 4 - 1e-9), (2,), -0.01)
        md.solve(solver="gmg")
        return md.displacement()

    ref = tip(80_000, False)
    assert np.allclose(tip(0, True), ref, atol=1e-8 * np.abs(ref).max() + 1e-9)


def test_gmsh_meshing_leaves_no_temporary_files(tmp_path, monkeypatch):
    pytest.importorskip("gmsh")
    from tpmsfem.bench.analytical import gmsh_sphere_shell_octant

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    gmsh_sphere_shell_octant(1.0, 2.0, size=1.0)
    assert os.listdir(tmp_path) == []


def test_checkpoint_reader_refuses_code():
    import io

    from tpmsfem.process.freesurface import LBMResult, _PlainUnpickler

    plain = dict(meta=dict(t=1.5, n=np.float64(2.0)), bubbles=dict(ids=np.arange(6).reshape(2, 3), content={1: 2.5}))
    for proto in (2, 4, 5):
        m = _PlainUnpickler(io.BytesIO(pickle.dumps(plain, protocol=proto))).load()
        assert m["meta"] == plain["meta"] and m["bubbles"]["content"] == {1: 2.5}
        assert (m["bubbles"]["ids"] == plain["bubbles"]["ids"]).all()

    class Evil:
        def __reduce__(self):
            return os.getenv, ("HOME",)

    with pytest.raises(pickle.UnpicklingError):
        _PlainUnpickler(io.BytesIO(pickle.dumps(Evil()))).load()
    assert "snapshots" in {f.name for f in dataclasses.fields(LBMResult)}


def test_result_store_survives_an_interrupted_write(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(os.path.join(os.path.dirname(__file__), "..", "benchmarks", "literature"))
    from common import ResultStore

    p = str(tmp_path / "s.json")
    ResultStore(p).put("a", 1)
    with pytest.raises(TypeError):
        ResultStore(p).put("b", object())                                    # fails half-way through the file
    assert json.load(open(p)) == {"a": 1}
    other = ResultStore(p)
    ResultStore(p).put("c", 3)
    other.put("d", 4)
    assert json.load(open(p)) == {"a": 1, "c": 3, "d": 4}
    assert glob.glob(p) == [p]
