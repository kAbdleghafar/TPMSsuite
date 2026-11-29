"""tpmsfem.io.paraview: the files round-trip (decoded here without VTK), carry the module and
length-unit tags, and the module adapters write what they document."""
import base64
import re
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import pytest

from tpmsfem.io import paraview as PV

_DT = {"Float32": np.float32, "Float64": np.float64, "Int8": np.int8, "UInt8": np.uint8, "Int32": np.int32,
       "Int64": np.int64, "UInt16": np.uint16}


def _decode(el, compressed):
    """A format="binary" DataArray (header and blocks base64-encoded, UInt64 headers)."""
    text = el.text.strip()
    dt = _DT[el.get("type")]
    if not compressed:
        raw = base64.b64decode(text)
        return np.frombuffer(raw[8:], dt)
    # header: [n blocks, block size, last size, compressed sizes...]; base64 of the header first
    n = np.frombuffer(base64.b64decode(text[:16])[:8], np.uint64)[0]
    hlen = 8 * (3 + int(n))
    h64 = 4 * ((hlen + 2) // 3)
    head = np.frombuffer(base64.b64decode(text[:h64])[:hlen], np.uint64)
    body = base64.b64decode(text[h64:])
    out, pos = [], 0
    for size in head[3:]:
        out.append(zlib.decompress(body[pos:pos + int(size)]))
        pos += int(size)
    return np.frombuffer(b"".join(out), dt)


def _read_vti(path):
    root = ET.parse(path).getroot()
    comp = root.get("compressor") is not None
    img = root.find("ImageData")
    ext = [int(v) for v in img.get("WholeExtent").split()]
    shape = (ext[1] + 1, ext[3] + 1, ext[5] + 1)
    fd = {a.get("Name"): _decode(a, comp)[0] for a in img.find("FieldData")} if img.find("FieldData") is not None else {}
    arrays = {}
    for a in img.find("Piece").find("PointData"):
        v = _decode(a, comp)
        c = int(a.get("NumberOfComponents"))
        v = v.reshape(shape[2], shape[1], shape[0], c).transpose(2, 1, 0, 3)
        arrays[a.get("Name")] = v[..., 0] if c == 1 else v
    return shape, [float(v) for v in img.get("Origin").split()], fd, arrays


def test_image_roundtrip_volume_and_flat(tmp_path):
    rng = np.random.default_rng(0)
    T = rng.random((5, 4, 3)).astype(np.float32)
    vec = rng.random((5, 4, 3, 3))
    rgb = rng.integers(0, 255, (5, 4, 3, 3), dtype=np.uint8)
    p = PV.write_image(tmp_path / "v.vti", dict(T=T, u=vec, rgb=rgb, mask=T > 0.5), (1.0, 2.0, 3.0), 0.5,
                       PV.tags("meltpool", "mm", T_liquidus=1350.0))
    shape, origin, fd, a = _read_vti(p)
    assert shape == (5, 4, 3) and origin == [1.0, 2.0, 3.0]
    assert np.array_equal(a["T"], T) and np.allclose(a["u"], vec.astype(np.float32)) and np.array_equal(a["rgb"], rgb)
    assert np.array_equal(a["mask"], (T > 0.5).astype(np.uint8))
    assert fd["tpms_module"] == PV.MODULES["meltpool"] and fd["length_unit_m"] == 1e-3 and fd["T_liquidus"] == 1350.0
    # a flat image: (nx, ny) scalars and (nx, ny, 3) colours
    phase = rng.integers(0, 3, (6, 4)).astype(np.int32)
    col = rng.integers(0, 255, (6, 4, 3), dtype=np.uint8)
    shape, _, _, a = _read_vti(PV.write_image(tmp_path / "f.vti", dict(phase=phase, rgb=col), spacing=(1.0, 2.0, 1.0)))
    assert shape == (6, 4, 1)
    assert np.array_equal(a["phase"][:, :, 0], phase) and np.array_equal(a["rgb"][:, :, 0], col)
    with pytest.raises(ValueError):
        PV.write_image(tmp_path / "bad.vti", dict(a=np.zeros((3, 3, 3)), b=np.zeros((2, 3, 3))))


def test_unstructured_carries_tags_and_series(tmp_path):
    from tpmsfem.process.meltpool import ScanVector
    p = PV.export_scan_path([ScanVector(0, 0, 1, 0, 800.0), ScanVector(1, 0.1, 0, 0.1, 800.0, power=0.0)],
                            tmp_path / "path.vtu")
    text = open(p).read()
    m = re.search(r'Name="tpms_module"[^>]*>([^<]+)<', text)
    assert m and float(m.group(1)) == PV.MODULES["scanpath"]
    import meshio
    mesh = meshio.read(p)
    assert mesh.cells[0].type == "line" and len(mesh.cells[0].data) == 2
    assert np.allclose(mesh.cell_data["t_start"][0], [0.0, 1.0 / 800.0])
    s = PV.Series(str(tmp_path / "run.pvd"))
    for i, t in enumerate((0.0, 0.5)):
        s.add(t, PV.write_image(s.file("step", i, "vti"), dict(T=np.full((2, 2, 2), t))))
    pvd = open(s.path).read()
    assert pvd.count("<DataSet") == 2 and 'file="run_files/step_00001.vti"' in pvd


def test_adapters_geometry_ebsd_powder(tmp_path):
    from tpmsfem.geometry import TPMS
    from tpmsfem.process import ebsd as E
    from tpmsfem.process.powder import PowderBed
    shape, _, fd, a = _read_vti(PV.export_field(TPMS("gyroid", cell_size=1.0, density=0.3), (0, 0, 0), (1, 1, 1), 0.1,
                                                tmp_path / "g.vti"))
    assert shape == (11, 11, 11) and fd["tpms_module"] == PV.MODULES["geometry"]
    assert 0.1 < a["solid"].mean() < 0.9
    eul = np.zeros((4, 5, 3))
    eul[:, 3:, 0] = np.radians(40.0)
    m = E.EBSDMap(phase=np.ones((4, 5), int), euler=eul, step=(2.0, 2.0), extra={})
    shape, origin, fd, a = _read_vti(PV.export_ebsd(m, tmp_path / "e.vti", labels=np.zeros((4, 5), int)))
    assert shape == (5, 4, 1) and origin[:2] == [1.0, 1.0] and fd["length_unit_m"] == 1e-6
    assert np.array_equal(a["ipf_rgb"][0, 0, 0], [255, 0, 0])            # [001] along z: red
    bed = PowderBed(centres=np.array([[1e-5, 2e-5, 3e-5]]), radii=np.array([1.5e-5]), floor=0.0, layer=4e-5,
                    extent=(0, 1e-4, 0, 1e-4))
    import meshio
    pm = meshio.read(PV.export_powder(bed, tmp_path / "p.vtu"))
    assert np.allclose(pm.points, [[10.0, 20.0, 30.0]]) and np.allclose(pm.point_data["diameter"], [30.0])


def test_adapters_mesh_surface_freesurface(tmp_path):
    import meshio
    from tpmsfem.geometry import box
    from tpmsfem.mesh import voxelize
    from tpmsfem.process.freesurface import LBMResult
    mesh = voxelize(box((0, 0, 0), (1, 1, 1)), (0, 0, 0), (1, 1, 1), 0.5)
    m = meshio.read(PV.export_mesh(mesh, tmp_path / "m.vtu"))
    assert len(m.cells[0].data) == 8 and "material" in m.cell_data
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    s = meshio.read(PV.export_surface(v, [[0, 1, 2]], tmp_path / "s.vtu", cell_data=dict(Sa=np.array([7.5]))))
    assert s.cells[0].type == "triangle" and np.allclose(s.cell_data["Sa"][0], [7.5])
    flag = np.zeros((4, 3, 5), np.int8)
    flag[:, :, :2] = 2
    flag[:, :, 2] = 1
    res = LBMResult(dx=5e-6, dt=1e-8, T=np.full(flag.shape, 1500.0), T_peak=np.full(flag.shape, 2000.0), flag=flag,
                    fill=(flag > 0).astype(float), surface=np.zeros((4, 3)), u_max=0.0, mass_error=0.0,
                    energy_balance=0.0, absorbed=0.0, steps=0, seconds=0.0, mlups=0.0)
    shape, origin, fd, a = _read_vti(PV.export_freesurface(res, tmp_path / "f.vti"))
    assert shape == (4, 3, 5) and origin == [2.5, 2.5, 2.5] and fd["tpms_module"] == PV.MODULES["freesurface"]
    assert np.isnan(a["T"][:, :, 4]).all() and np.all(a["T"][:, :, 0] == 1500.0)
