"""ParaView export for every TPMSsuite module, with one set of conventions.

Every file this module writes is a VTK XML file ParaView opens directly:

* regular grids (melt pool, phase field, grains, EBSD, TPMS geometry fields) as ImageData
  (``.vti``), one point per cell centre, so Contour, Threshold and Slice work without
  Cell Data to Point Data;
* meshes (FEM, heat, residual stress) and triangle surfaces (STL-like, with values per facet,
  e.g. roughness) as UnstructuredGrid (``.vtu``) with point and cell data;
* scan paths (lines) and powder particles (points with a radius) as ``.vtu``;
* time series as a ParaView collection (``.pvd``) through :class:`Series`.

Conventions:

* **Lengths.** Part-scale modules (lattice mechanics, heat, residual stress, melt pool, scan
  paths) in **mm**; micro-scale modules (powder, keyhole, phase field, grains, EBSD) in **um**.
  Every file says which in its field data: ``length_unit_m`` (1e-3 or 1e-6).
* **Module.** Field data ``tpms_module`` holds a code from :data:`MODULES`, so one viewer
  (``tools/paraview/tpmssuite_view.py``) can recognise any file and set up its view.
* **Names and units of the arrays.** Temperatures ``T``, ``T_peak`` [degC]; displacement ``U``
  [mm]; stress ``S`` (6 components xx, yy, zz, xy, yz, xz) and ``vonMises`` [MPa]; ``G``
  [K/m], ``R`` [m/s], ``cooling_rate`` [K/s]; compositions in wt% under the element symbol;
  orientations as ``ipf_rgb`` (inverse-pole-figure colour along z, 3 x uint8) and ``grain``.
* **Encoding.** Image data are zlib-compressed and, by default, base64-encoded inline: about a
  third larger than raw bytes, but read by every ParaView version, including builds whose VTK
  (before 9.3) uses the system expat 2.6 or newer, which cannot read raw appended data over
  4 kB (Ubuntu 24.04's ParaView 5.11). ``base64=False`` writes raw appended bytes.

Functions: :func:`write_image`, :func:`write_unstructured`, :class:`Series`, and the module
adapters :func:`export_field`, :func:`export_mesh`, :func:`export_surface`, :func:`export_model`,
:func:`export_heat`, :func:`export_freesurface`,
:func:`export_thermomech`, :func:`export_meltpool`, :func:`export_scan_path`,
:func:`export_powder`, :func:`export_phasefield`, :func:`export_grains`, :func:`export_ebsd`.
The keyhole runs have their own exporter (``tools/lbm/keyhole_to_vtk.py``), with the same tags.
"""
from __future__ import annotations

import base64 as _b64
import os
import zlib
from typing import Optional
from xml.sax.saxutils import quoteattr

import numpy as np

MODULES = {"geometry": 1, "fem": 2, "heat": 3, "thermomech": 4, "inherent_strain": 5, "meltpool": 6,
           "scanpath": 7, "powder": 8, "keyhole": 9, "phasefield": 10, "phasefield3d": 11, "grains": 12,
           "ebsd": 13, "mesh": 14, "surface": 15, "freesurface": 16}
LENGTH_M = {"m": 1.0, "mm": 1e-3, "um": 1e-6}
_VTK_TYPES = {np.dtype(np.float32): "Float32", np.dtype(np.float64): "Float64", np.dtype(np.int8): "Int8",
              np.dtype(np.uint8): "UInt8", np.dtype(np.int32): "Int32", np.dtype(np.int64): "Int64",
              np.dtype(np.uint16): "UInt16"}


def tags(module: str, unit: str, **extra) -> dict:
    """The field data every export carries: module code, length unit [m], and ``extra``."""
    fd = dict(tpms_module=float(MODULES[module]), length_unit_m=LENGTH_M[unit])
    fd.update({k: float(v) for k, v in extra.items() if v is not None and np.isscalar(v)})
    return fd


# ---------------------------------------------------------------- ImageData
def _zlib_block(raw, level=6, block=1 << 20):
    parts = [zlib.compress(raw[i:i + block], level) for i in range(0, len(raw), block)] or [zlib.compress(b"")]
    last = len(raw) - block * (len(parts) - 1)
    head = np.array([len(parts), block, last if last != block else 0] + [len(c) for c in parts], dtype=np.uint64)
    return head.tobytes() + b"".join(parts)


def write_image(path, point_data: dict, origin=(0.0, 0.0, 0.0), spacing=1.0, field_data: Optional[dict] = None,
                *, compress: bool = True, base64: bool = True):
    """VTK XML ImageData with point data: one point per cell centre (``origin`` is the centre
    of the first cell). Arrays are (nx, ny, nz) scalars or (nx, ny, nz, c) with c components
    (vectors, RGB); 2-D arrays (nx, ny) and (nx, ny, c) give a flat image in the x-y plane.
    ``spacing``: a number or (dx, dy, dz)."""
    if not point_data:
        raise ValueError("point_data is empty: give at least one array")
    arrays = {}
    for k, v in point_data.items():
        v = np.asarray(v)
        if v.dtype == bool:
            v = v.astype(np.uint8)
        if v.dtype not in _VTK_TYPES:
            v = v.astype(np.float32 if np.issubdtype(v.dtype, np.floating) else np.int32)
        arrays[k] = v
    # the grid: the first array, a scalar: (nx, ny) for a flat image, (nx, ny, nz) for a volume
    ref = next(iter(arrays.values()))
    flat = ref.ndim == 2
    shape = ref.shape + (1,) if flat else ref.shape[:3]
    nx, ny, nz = shape
    sp = (float(spacing),) * 3 if np.isscalar(spacing) else tuple(float(s) for s in spacing)
    blocks, offset, xml = [], 0, []

    def add(name, a, ncomp):
        nonlocal offset
        a = np.ascontiguousarray(a)
        raw = a.tobytes()
        b = _zlib_block(raw) if compress else np.uint64(len(raw)).tobytes() + raw
        head = (f'<DataArray type="{_VTK_TYPES[a.dtype]}" Name={quoteattr(str(name))} NumberOfComponents="{ncomp}" '
                f'NumberOfTuples="{a.size // ncomp}"')
        if base64:
            if compress:
                nh = 8 * (3 + int(np.frombuffer(b[:8], np.uint64)[0]))
                text = _b64.b64encode(b[:nh]) + _b64.b64encode(b[nh:])
            else:
                text = _b64.b64encode(b)
            xml.append(f'{head} format="binary">' + text.decode() + "</DataArray>")
        else:
            blocks.append(b)
            xml.append(f'{head} format="appended" offset="{offset}"/>')
            offset += len(b)

    fxml = ""
    if field_data:
        for k, v in field_data.items():
            add(k, np.atleast_1d(np.asarray(v, dtype=np.float64)), 1)
        fxml = "<FieldData>" + "".join(xml) + "</FieldData>"
        xml.clear()
    for k, v in arrays.items():
        if flat and v.shape == shape[:2]:                                     # scalar, flat image
            add(k, v.T.ravel(), 1)
        elif flat and v.ndim == 3 and v.shape[:2] == shape[:2]:               # (nx, ny, c), flat image
            add(k, v.transpose(1, 0, 2).reshape(-1, v.shape[2]), v.shape[2])
        elif not flat and v.shape == shape:                                   # scalar, volume
            add(k, v.transpose(2, 1, 0).ravel(), 1)
        elif not flat and v.ndim == 4 and v.shape[:3] == shape:               # (nx, ny, nz, c), volume
            add(k, v.transpose(2, 1, 0, 3).reshape(-1, v.shape[3]), v.shape[3])
        else:
            raise ValueError(f"array {k} has shape {v.shape}, the grid (from the first array) is {shape}")
    ext = f"0 {nx - 1} 0 {ny - 1} 0 {nz - 1}"
    head = (f'<?xml version="1.0"?>\n<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" '
            f'header_type="UInt64"{" compressor=" + chr(34) + "vtkZLibDataCompressor" + chr(34) if compress else ""}>\n'
            f'<ImageData WholeExtent="{ext}" Origin="{origin[0]} {origin[1]} {origin[2]}" '
            f'Spacing="{sp[0]} {sp[1]} {sp[2]}">\n{fxml}\n<Piece Extent="{ext}">\n'
            f'<PointData Scalars={quoteattr(str(next(iter(arrays))))}>{"".join(xml)}</PointData>\n</Piece>\n</ImageData>\n')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(head.encode())
        if base64:
            f.write(b"</VTKFile>\n")
            return path
        f.write(b'<AppendedData encoding="raw">\n_')
        for b in blocks:
            f.write(b)
        f.write(b"\n</AppendedData>\n</VTKFile>\n")
    return path


# ---------------------------------------------------------------- UnstructuredGrid (meshio)
def write_unstructured(path, points, cells, point_data=None, cell_data=None, field_data=None):
    """``cells``: list of (meshio cell type, connectivity), e.g. [("hexahedron", conn)];
    ``cell_data``: name -> one array over all cells (split over the blocks here)."""
    import meshio
    cd = {}
    if cell_data:
        sizes = np.cumsum([len(c) for _, c in cells])[:-1]
        for k, v in cell_data.items():
            cd[k] = np.split(np.asarray(v), sizes)
    m = meshio.Mesh(np.asarray(points, float), [(t, np.asarray(c)) for t, c in cells],
                    point_data={k: np.asarray(v) for k, v in (point_data or {}).items()}, cell_data=cd)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    m.write(path, file_format="vtu")
    if field_data:
        # meshio does not write field data to .vtu: add it as ASCII arrays right after the
        # UnstructuredGrid tag (the file is XML text; its binary arrays are base64)
        fd = "<FieldData>" + "".join(
            f'<DataArray type="Float64" Name="{k}" NumberOfTuples="{np.size(v)}" format="ascii">'
            + " ".join(repr(float(x)) for x in np.atleast_1d(v)) + "</DataArray>"
            for k, v in field_data.items()) + "</FieldData>"
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        i = text.index("<UnstructuredGrid>") + len("<UnstructuredGrid>")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text[:i] + "\n" + fd + text[i:])
    return path


# ---------------------------------------------------------------- time series
class Series:
    """A ParaView collection (``.pvd``): ``s = Series("run/heat.pvd")``, then for each time
    ``s.add(t, written_file)``; the .pvd is rewritten after every add (paths relative to it)."""

    def __init__(self, pvd_path):
        self.path = pvd_path
        self.entries = []

    def file(self, stem, index, ext):
        """A file name inside the series folder ``<pvd name>_files/``."""
        d = os.path.splitext(self.path)[0] + "_files"
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{stem}_{index:05d}.{ext}")

    def add(self, time, written):
        rel = os.path.relpath(written, os.path.dirname(os.path.abspath(self.path)))
        self.entries.append(f'<DataSet timestep="{time:.9g}" part="0" file="{rel}"/>')
        with open(self.path, "w") as f:
            f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n'
                    + "\n".join(self.entries) + "\n</Collection>\n</VTKFile>\n")
        return self.path


# ---------------------------------------------------------------- module adapters
def export_field(field, lo, hi, h, path, *, level: float = 0.0, unit: str = "mm", **kw):
    """A geometry :class:`~tpmsfem.geometry.Field` (TPMS, implant, any union/intersection)
    sampled on a grid from ``lo`` to ``hi`` with spacing ``h``: ``value`` (the implicit
    function) and ``solid`` (value <= level). Contour ``value`` at ``level`` for the surface."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.maximum(np.round((hi - lo) / h).astype(int) + 1, 2)
    ax = [lo[a] + np.arange(n[a]) * h for a in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    v = np.asarray(field(X, Y, Z), np.float32)
    return write_image(path, dict(value=v, solid=(v <= level)), tuple(lo), h,
                       tags("geometry", unit, level=level), **kw)


def export_mesh(mesh, path, *, point_data=None, cell_data=None, unit: str = "mm"):
    """A :class:`~tpmsfem.mesh.Mesh` without results (voxel or tet), with its cell data
    (``material``, ...) and any ``point_data`` / ``cell_data`` given."""
    cd = {**{k: np.asarray(v) for k, v in mesh.cell_data.items()}, **(cell_data or {})}
    return write_unstructured(path, mesh.points, _mesh_cells(mesh), point_data, cd, tags("mesh", unit))


def export_surface(verts, faces, path, *, point_data=None, cell_data=None, unit: str = "mm"):
    """A triangle surface (``implicit_to_surface``) with values per vertex or per facet, e.g.
    the roughness ``Sa`` and the build angle ``theta`` of every facet."""
    return write_unstructured(path, verts, [("triangle", np.asarray(faces))], point_data, cell_data,
                              tags("surface", unit))


def _model_fields(model):
    from ..post import results as R
    r = R.result_fields(model)
    pd = dict(U=r["U"], S=r["S_nodal"], vonMises=r["vonMises_nodal"], RF=r["RF"])
    cd = dict(S=r["S_elem"], vonMises=r["vonMises_elem"], S_principal=r["S_principal_elem"],
              active=np.asarray(r["active"]).astype(np.uint8))
    if "PEEQ_elem" in r:
        cd["PEEQ"] = r["PEEQ_elem"]
    return pd, cd


def _mesh_cells(mesh):
    from ..mesh.mesh import CELL_INFO
    return [(CELL_INFO[mesh.cell_type]["meshio"], mesh.cells)]


def export_model(model, path, *, extra_point=None, extra_cell=None, module: str = "fem", time=None):
    """A solved :class:`~tpmsfem.SolidModel` (mm, MPa): ``U``, ``S``, ``vonMises``, ``RF``
    (points), ``S``, ``vonMises``, ``S_principal``, ``active``, ``PEEQ`` (cells), the mesh's own
    cell data (material, ...) and ``extra_*`` (e.g. stacking-fault or HCP fields per element)."""
    pd, cd = _model_fields(model)
    mesh = model.mesh
    cd = {**{k: np.asarray(v) for k, v in mesh.cell_data.items()}, **cd, **(extra_cell or {})}
    pd.update(extra_point or {})
    return write_unstructured(path, mesh.points, _mesh_cells(mesh), pd, cd, tags(module, "mm", time=time))


def export_heat(heat, path, *, extra_point=None, extra_cell=None):
    """A :class:`~tpmsfem.thermal.HeatModel` (mm): ``T`` [degC] on the nodes, ``active`` and
    the mesh's cell data on the cells; its time in the field data. For a transient, call it
    after each step with ``Series.file`` names and add the files to a :class:`Series`."""
    mesh = heat.mesh
    pd = dict(T=np.asarray(heat.T), **(extra_point or {}))
    cd = {**{k: np.asarray(v) for k, v in mesh.cell_data.items()},
          "active": np.asarray(heat.active).astype(np.uint8), **(extra_cell or {})}
    return write_unstructured(path, mesh.points, _mesh_cells(mesh), pd, cd, tags("heat", "mm", time=heat.time))


def export_thermomech(tm, path, *, extra_point=None, extra_cell=None):
    """A :class:`~tpmsfem.residual.thermomech.ThermoMechanicalAM` build (mm): the mechanical
    fields of :func:`export_model` and the temperature ``T`` [degC] of its heat model."""
    return export_model(tm.model, path, module="thermomech", time=getattr(tm.heat, "time", None),
                        extra_point={"T": np.asarray(tm.heat.T), **(extra_point or {})}, extra_cell=extra_cell)


def export_freesurface(res, path, **kw):
    """The end state of a free-surface flow run (:class:`~tpmsfem.process.freesurface.LBMResult`,
    also keyhole runs) in um: ``fill`` (metal fill level; contour 0.5 for the surface), ``flag``
    (0 gas, 1 interface, 2 liquid, 3 wall), ``T`` and ``T_peak`` [degC] (NaN in empty gas)."""
    metal = np.asarray(res.flag) == 1
    metal |= np.asarray(res.flag) == 2
    dx = res.dx * 1e6
    pd = dict(fill=np.asarray(res.fill, np.float32), flag=np.asarray(res.flag).astype(np.int8),
              T=np.where(metal, res.T, np.nan).astype(np.float32),
              T_peak=np.where(np.asarray(res.T_peak) > -1e8, res.T_peak, np.nan).astype(np.float32))
    return write_image(path, pd, (0.5 * dx,) * 3, dx, tags("freesurface", "um"), **kw)


def export_meltpool(res, path, *, extra=None, **kw):
    """A :class:`~tpmsfem.process.meltpool.MeltPoolResult` (mm): ``T``, ``T_peak`` [degC],
    ``melted`` (reached the liquidus), ``n_melt``, ``t_melt``, ``t_solid`` [s],
    ``cooling_rate`` [K/s], ``G`` [K/m], ``R`` [m/s], ``growth_dir`` (unit vector). With
    ``symmetric_y`` the model holds the half y >= 0 only (mirror it with Reflect in ParaView)."""
    G = np.where(np.isfinite(res.G), res.G * 1e3, np.nan)            # K/mm -> K/m
    R = np.where(np.isfinite(res.R), res.R * 1e-3, np.nan)           # mm/s -> m/s
    pd = dict(T=res.T, T_peak=res.T_peak, melted=(res.n_melt > 0), n_melt=res.n_melt.astype(np.int32),
              t_melt=res.t_melt, t_solid=res.t_solid, cooling_rate=res.cooling_rate, G=G, R=R,
              growth_dir=res.grad_dir.astype(np.float32))
    pd.update(extra or {})
    origin = (float(res.x[0]), float(res.y[0]), float(res.z[0]))
    fd = tags("meltpool", "mm", T_solidus=res.T_solidus, T_liquidus=res.T_liquidus,
              symmetric_y=float(bool(res.symmetric_y)))
    return write_image(path, pd, origin, float(res.h), fd, **kw)


def export_scan_path(vectors, path, *, z: float = 0.0, unit: str = "mm", t0: float = 0.0):
    """Scan vectors (:class:`~tpmsfem.process.ScanVector`, positions in ``unit``, speed in
    ``unit``/s) as line segments at height ``z``: cell data ``speed``, ``power`` (NaN: the laser's
    nominal power; 0: jump), ``t_start`` [s] and ``order``."""
    pts, conn, sp, pw, ts = [], [], [], [], []
    t = t0
    for v in vectors:
        a = len(pts)
        pts += [(v.x0, v.y0, z), (v.x1, v.y1, z)]
        conn.append((a, a + 1))
        sp.append(v.speed)
        pw.append(np.nan if v.power is None else v.power)
        ts.append(t)
        t += float(np.hypot(v.x1 - v.x0, v.y1 - v.y0)) / v.speed
    return write_unstructured(path, np.array(pts), [("line", np.array(conn))], None,
                              dict(speed=np.array(sp), power=np.array(pw), t_start=np.array(ts),
                                   order=np.arange(len(conn))), tags("scanpath", unit))


def export_powder(bed, path, *, unit: str = "um"):
    """A :class:`~tpmsfem.process.powder.PowderBed` (metres) as points with ``radius`` and
    ``diameter`` [unit]: in ParaView, Glyph > Sphere scaled by ``diameter``."""
    s = 1.0 / LENGTH_M[unit]
    c = np.asarray(bed.centres) * s
    n = len(c)
    return write_unstructured(path, c, [("vertex", np.arange(n).reshape(-1, 1))],
                              dict(radius=np.asarray(bed.radii) * s, diameter=2 * np.asarray(bed.radii) * s),
                              None, tags("powder", unit, floor=bed.floor * s, layer=bed.layer * s))


def export_phasefield(res, path, *, grown: bool = True, **kw):
    """A phase-field result (um). 2-D :class:`~tpmsfem.process.phasefield.PFResult`: a flat
    image, x across and the growth direction up (the VTK y axis): ``phi`` (1 solid, -1 liquid)
    and ``c`` (c / c_inf); with ``grown`` the solidified rows below the window are included.
    3-D :class:`~tpmsfem.process.phasefield3d.PF3DResult`: ``phi`` and the composition of
    every element [wt%], the balance element included, z up."""
    dx = res.dx_m * 1e6
    if hasattr(res, "comp"):                                         # 3-D, arrays (nz, ny, nx)
        if grown:
            pd = {"phi": res.grown_phi()}
            pd.update({e: res.grown(e) for e in res.names + [res.balance]})
        else:
            pd = {"phi": res.phi, **res.comp}
            pd[res.balance] = 100.0 - sum(res.comp.values())
        pd = {k: np.asarray(v, np.float32).transpose(2, 1, 0) for k, v in pd.items()}
        return write_image(path, pd, (0.5 * dx,) * 3, dx, tags("phasefield3d", "um", time=res.t_s), **kw)
    phi, c = np.asarray(res.phi, np.float32), np.asarray(res.c, np.float32)       # (nz, nx)
    if grown and res.solid_c is not None and len(res.solid_c):
        sc = np.asarray(res.solid_c, np.float32)
        c = np.concatenate([sc, c], axis=0)
        phi = np.concatenate([np.ones_like(sc), phi], axis=0)
    return write_image(path, dict(phi=phi.T, c=c.T), (0.5 * dx, 0.5 * dx, 0.0), dx,
                       tags("phasefield", "um", time=res.t_s), **kw)


def _ipf_rgb(rotations, ids, axis=(0.0, 0.0, 1.0)):
    from ..process.solidification import ipf_color
    col = (ipf_color(np.asarray(rotations), axis) * 255).round().astype(np.uint8)
    out = np.zeros(ids.shape + (3,), np.uint8)
    ok = ids >= 0
    out[ok] = col[ids[ok]]
    return out


def export_grains(res, path, *, meltpool=None, axis=(0.0, 0.0, 1.0), **kw):
    """Grains (um): ``grain`` (id, -1 none), ``ipf_rgb`` (inverse-pole-figure colour of the
    sample ``axis``, uint8: colour directly, Map Scalars off), ``melted``. From a
    :class:`~tpmsfem.process.grain_ca.CAResult` (its grid in metres), or from a
    :class:`~tpmsfem.process.solidification.GrainResult` with the ``meltpool`` result it was
    grown on (mm grid)."""
    ids = np.asarray(res.grain).astype(np.int32)
    if hasattr(res, "grid"):
        rot, g = res.orientations, res.grid
        origin, dx = tuple(o * 1e6 for o in g.origin), g.dx * 1e6
        pd = dict(grain=ids, ipf_rgb=_ipf_rgb(rot, ids, axis), melted=np.asarray(res.melted))
        if getattr(res, "nucleated", None) is not None:
            nuc = np.asarray(res.nucleated)
            pd["nucleated"] = np.where(ids >= 0, nuc[np.maximum(ids, 0)], False)
    else:
        if meltpool is None:
            raise ValueError("a GrainResult needs the meltpool result it was grown on")
        rot = res.rotations
        origin = tuple(float(a[0]) * 1e3 for a in (meltpool.x, meltpool.y, meltpool.z))
        dx = float(meltpool.h) * 1e3
        pd = dict(grain=ids, ipf_rgb=_ipf_rgb(rot, ids, axis), melted=np.asarray(res.melted))
    return write_image(path, pd, origin, dx, tags("grains", "um"), **kw)


def export_ebsd(m, path, *, labels=None, kam=None, axis=(0.0, 0.0, 1.0), **kw):
    """An :class:`~tpmsfem.process.ebsd.EBSDMap` (um) as a flat image: ``phase``, ``euler``
    (3 components, rad), ``ipf_rgb`` of the sample ``axis`` (uint8), and optionally ``grain``
    (from :func:`~tpmsfem.process.ebsd.segment_grains`) and ``kam`` [deg]."""
    from ..process.solidification import ipf_color
    g = m.orientations()                                              # (ny, nx, 3, 3)
    rgb = (ipf_color(g, axis) * 255).round().astype(np.uint8)
    rgb[m.phase == 0] = 0
    pd = dict(phase=m.phase.T.astype(np.int32), euler=np.asarray(m.euler, np.float32).transpose(1, 0, 2),
              ipf_rgb=rgb.transpose(1, 0, 2))
    if labels is not None:
        pd["grain"] = np.asarray(labels).T.astype(np.int32)
    if kam is not None:
        pd["kam"] = np.asarray(kam, np.float32).T
    sx, sy = m.step
    return write_image(path, pd, (0.5 * sx, 0.5 * sy, 0.0), (sx, sy, 1.0), tags("ebsd", "um"), **kw)
