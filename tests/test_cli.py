"""Command line, the comparison tool behind ``tpmsfem compare``, and the lazy choice of backend."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import tpmsfem as tf
from tpmsfem import cli
from tpmsfem.bench import compare as CMP
from tpmsfem.geometry import box
from tpmsfem.mesh import voxelize


def _bar():
    m = voxelize(box((0, 0, 0), (2, 1, 1)), (0, 0, 0), (2, 1, 1), 0.5)
    md = tf.SolidModel(m, tf.Material("ti", 110_000.0, 0.3))
    x = m.points[:, 0]
    md.fix(np.flatnonzero(x < 1e-9))
    md.fix(np.flatnonzero(x > 2 - 1e-9), (0,), 0.01)
    md.solve()
    return md


def _abaqus_csv(md, prefix, scale=1.0):
    """The layout of tools/abaqus_odb_export.py; Abaqus orders shear 12, 13, 23."""
    U, S = md.displacement() * scale, md.stress() * scale
    n = np.arange(len(U)) + 1
    np.savetxt(prefix + "_U.csv", np.c_[n, U], delimiter=",", header="node,u1,u2,u3")
    ne, nq = S.shape[:2]
    e, q = np.repeat(np.arange(ne) + 1, nq), np.tile(np.arange(nq) + 1, ne)
    np.savetxt(prefix + "_S.csv", np.c_[e, q, S.reshape(-1, 6)[:, [0, 1, 2, 5, 4, 3]]], delimiter=",", header="e,ip,s")


def test_info_version_and_help(capsys):
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert tf.__version__ in out and "numba" in out
    for args, text in ((["--version"], tf.__version__), (["compare", "--help"], "--abaqus")):
        with pytest.raises(SystemExit) as e:
            cli.main(args)
        assert e.value.code == 0 and text in capsys.readouterr().out


def test_voxelize_writes_a_mesh(tmp_path):
    out = tmp_path / "g.vtu"
    assert cli.main(["voxelize", str(out), "--cell", "2", "--size", "2", "--h", "0.05"]) == 0
    from tpmsfem.mesh.mesh import read_mesh

    assert read_mesh(str(out), "hex8").n_cells / 40 ** 3 == pytest.approx(0.3, abs=0.02)


def test_compare_against_an_abaqus_export(tmp_path, capsys):
    md = _bar()
    ours, ref, js = str(tmp_path / "ours.npz"), str(tmp_path / "ref"), str(tmp_path / "out.json")
    CMP.save_ours(md, ours)
    _abaqus_csv(md, ref)
    assert cli.main(["compare", "--json", js, ours, "--abaqus", ref]) == 0  # options first, as argparse allows
    same = json.load(open(js))
    assert same["U_rel_l2"] < 1e-12 and same["S_rel_l2"] < 1e-12
    _abaqus_csv(md, ref, scale=1.1)
    cli.main(["compare", ours, "--abaqus", ref, "--json", js])
    assert json.load(open(js))["U_rel_l2"] == pytest.approx(0.1 / 1.1, rel=1e-6)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli.main(["compare", ours])                                         # no reference given


def test_import_does_not_start_the_backend():
    code = ("import tpmsfem, tpmsfem.process, tpmsfem.fem, tpmsfem.residual, tpmsfem.thermal, tpmsfem.post\n"
            "from tpmsfem import backend as B\n"
            "assert B._state['name'] is None\n"
            "assert B.get_xp().__name__ == 'numpy' and B.backend_name() == 'numpy'\n")
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "TPMSFEM_BACKEND": "numpy"})
