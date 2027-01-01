"""Residual stress and compression of printed voxel geometry (melt-pool run -> FEM).

Converts the solidified 3-D metal geometry and peak melt-pool thermal history from a
:class:`tpmsfem.process.freesurface.FreeSurfaceMeltPool` run (:class:`LBMResult`) directly
into a conforming voxel finite-element mesh (:func:`tpmsfem.mesh.voxel.mask_to_mesh`) and
solves for the as-built residual stress field, distortion, and subsurface pore
stress-concentration factor (SCF) using :class:`tpmsfem.fem.SolidModel`.

Method
------
* Metal voxels (``fill >= fill_threshold``, no wall, no unmelted powder) are optionally
  coarsened by an integer factor and reduced to the largest connected body. Powder that never
  melted carries no load: it is left out when the result says where it is (``LBMResult.powder``).
* **One step** (default, a melt track on a plate): the voxels that melted shrink by
  ``-alpha_cte * (min(T_peak, T_relax) - T0)``, the rest is the cold plate that holds them.
* **Layer by layer** (``layer_mm``, a printed part): super-layers are added stress-free and
  shrink one after the other on what is already there (:class:`tpmsfem.residual.am.AMProcess`).
  A part in which every voxel melted has no cold metal to pull against, so shrinking it in one
  step gives stress only where it is clamped; the layers are what stresses it.
* The bottom face is clamped; ``release=True`` cuts the part off afterwards.
* The strain is a thermal-contraction estimate, not calibrated against a measurement.

Pores
-----
``pore_scf`` compares two solutions: the peak von Mises stress in the voxels around a pore, over
the mean stress the same place carries when the pore is filled with metal. The largest value over
the pores of at least ``pore_min_voxels`` is reported. Voxel pores have stepped walls, so it is
an estimate that depends on the voxel size. ``pore_peak_over_median`` (peak near the pores over
the median of the fusion zone) needs no second solution, but is not a stress concentration: it is
above 1 without any pore, because the stress varies through the part.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage

from ..fem.fracture import Damage, share_to_crack
from ..fem.model import SolidModel, StepInfo
from ..mesh.mesh import Mesh
from ..mesh.voxel import keep_connected, mask_to_mesh

WALL = 3


@dataclass
class ResidualStressResult:
    """Thermo-mechanical residual stress, distortion, and pore SCF from an LBM melt-pool run."""
    h_mm: float
    coarsen: int
    mesh: Mesh
    solid_mask: np.ndarray              # (nx, ny, nz) bool, connected solid voxels in FEM mesh
    melted_mask: np.ndarray             # (nx, ny, nz) bool, resolidified fusion zone in FEM mesh
    pore_mask: np.ndarray               # (nx, ny, nz) bool, enclosed subsurface pores
    sigma_vm: np.ndarray                # (nx, ny, nz) float64 [MPa], NaN outside solid
    sigma_xx: np.ndarray                # (nx, ny, nz) float64 [MPa], NaN outside solid
    sigma_yy: np.ndarray                # (nx, ny, nz) float64 [MPa], NaN outside solid
    sigma_zz: np.ndarray                # (nx, ny, nz) float64 [MPa], NaN outside solid
    sigma_h: np.ndarray                 # (nx, ny, nz) float64 [MPa], hydrostatic stress
    displacement_mm: np.ndarray         # (n_nodes, 3) float64 [mm]
    max_vm_MPa: float
    p95_vm_MPa: float
    fz_median_vm_MPa: float
    fz_mean_sxx_MPa: float
    sub_mean_sxx_MPa: float
    max_disp_um: float
    n_pores: int
    pore_voxels: int
    pore_max_vm_MPa: Optional[float]
    pore_scf: Optional[float]           # peak near a pore / stress there with the pore filled
    step_info: StepInfo
    pore_peak_over_median: Optional[float] = None    # not a stress concentration (see the module text)
    layer_mm: Optional[float] = None    # super-layer height (None: one step)
    released: bool = False              # cut off the plate

    def summary(self) -> dict:
        return dict(
            h_um=self.h_mm * 1e3,
            coarsen=self.coarsen,
            n_elements=int(self.mesh.n_cells),
            n_nodes=int(self.mesh.n_points),
            melted_elements=int(self.melted_mask.sum()),
            max_vm_MPa=self.max_vm_MPa,
            p95_vm_MPa=self.p95_vm_MPa,
            fz_median_vm_MPa=self.fz_median_vm_MPa,
            fz_mean_sxx_MPa=self.fz_mean_sxx_MPa,
            sub_mean_sxx_MPa=self.sub_mean_sxx_MPa,
            max_disp_um=self.max_disp_um,
            n_pores=self.n_pores,
            pore_voxels=self.pore_voxels,
            pore_max_vm_MPa=self.pore_max_vm_MPa,
            pore_scf=self.pore_scf,
            pore_peak_over_median=self.pore_peak_over_median,
            layer_mm=self.layer_mm,
            released=self.released,
            converged=bool(self.step_info.converged),
            seconds=float(self.step_info.seconds),
        )


def _coarsen_fields(fill: np.ndarray, T_peak: np.ndarray, flag: np.ndarray, coarsen: int):
    """Strip outer LBM WALL frame and optionally block-coarsen (fill -> mean, T_peak -> max)."""
    interior = flag != WALL
    # trim outer 1-cell boundary wall frame when present on all 6 faces
    if (fill.shape[0] > 2 and fill.shape[1] > 2 and fill.shape[2] > 2
            and not interior[0].any() and not interior[-1].any()
            and not interior[:, 0].any() and not interior[:, -1].any()
            and not interior[:, :, 0].any() and not interior[:, :, -1].any()):
        fill = fill[1:-1, 1:-1, 1:-1]
        T_peak = T_peak[1:-1, 1:-1, 1:-1]
        interior = interior[1:-1, 1:-1, 1:-1]
    fill_i = np.where(interior, np.clip(fill, 0.0, 1.0), 0.0)
    Tp_i = np.where(interior & (fill_i > 0.0), T_peak, -1e9)
    c = int(coarsen)
    if c <= 1:
        return fill_i, Tp_i
    nx, ny, nz = (s // c for s in fill_i.shape)
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError(f"coarsen={c} too large for interior shape {fill_i.shape}")
    f_blk = fill_i[:nx * c, :ny * c, :nz * c].reshape(nx, c, ny, c, nz, c).mean(axis=(1, 3, 5))
    t_blk = Tp_i[:nx * c, :ny * c, :nz * c].reshape(nx, c, ny, c, nz, c).max(axis=(1, 3, 5))
    return f_blk, t_blk


def _detect_buried_pores(solid: np.ndarray):
    """Return (pore_mask, n_pores) for enclosed void pockets disconnected from the exterior."""
    void = ~solid
    lab, n_comp = ndimage.label(void, structure=ndimage.generate_binary_structure(3, 1))
    if n_comp == 0:
        return np.zeros_like(solid, dtype=bool), 0
    # any void component touching any of the 6 outer faces of the domain is open exterior gas
    border_labels = set()
    for sl in (
        lab[0, :, :], lab[-1, :, :],
        lab[:, 0, :], lab[:, -1, :],
        lab[:, :, 0], lab[:, :, -1],
    ):
        vals = np.unique(sl)
        border_labels.update(int(v) for v in vals if v > 0)
    buried_ids = [cid for cid in range(1, n_comp + 1) if cid not in border_labels]
    if not buried_ids:
        return np.zeros_like(solid, dtype=bool), 0
    pore_mask = np.isin(lab, buried_ids)
    return pore_mask, len(buried_ids)


def _von_mises(sig: np.ndarray) -> np.ndarray:
    """Von Mises equivalent stress from Voigt stress array (..., 6) [xx, yy, zz, yz, xz, xy]."""
    sxx, syy, szz = sig[..., 0], sig[..., 1], sig[..., 2]
    syz, sxz, sxy = sig[..., 3], sig[..., 4], sig[..., 5]
    return np.sqrt(np.maximum(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (syz ** 2 + sxz ** 2 + sxy ** 2),
        0.0,
    ))


def _build_order(solid: np.ndarray, n_per_layer: int) -> np.ndarray:
    """Super-layer in which each solid voxel joins the build (-1: never, or no metal). Voxels that
    hang free when their layer is built (the first voxels of an overhang) join with the layer that
    connects them to the plate: before that nothing holds them."""
    nz = solid.shape[2]
    order = np.full(solid.shape, -1, np.int32)
    n_layers = int(np.ceil(nz / n_per_layer))
    z0 = int(np.flatnonzero(solid.any(axis=(0, 1)))[0])
    for q in range(n_layers):
        top = min((q + 1) * n_per_layer, nz)
        if top <= z0:
            continue
        lab, _ = ndimage.label(solid[:, :, :top])
        base = np.unique(lab[:, :, z0])
        held = np.isin(lab, base[base > 0])
        cur = order[:, :, :top]
        cur[held & (cur < 0)] = q
    return order


def _build_layers(model, mesh, solid, eps6, layer_mm, h_mm, n_inc, solver, tol, verbose=False):
    """Build ``mesh`` layer by layer with the shrinkage ``eps6`` (ne, 6) and return the process."""
    from ..residual.am import AMProcess
    per = max(1, int(round(float(layer_mm) / h_mm)))
    ijk = mesh.cell_data["ijk"]
    order = _build_order(solid, per)[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    if (order < 0).any():
        raise ValueError("part of the metal is not connected to the build plate")
    am = AMProcess(model, layer_height=per * h_mm, inherent_strain=eps6, n_inc=n_inc, solver=solver, tol=tol)
    am.layer_of_cell = order.astype(np.int64)
    am.n_layers = int(order.max()) + 1
    am.build(verbose=verbose)
    return am


def _contraction(T_peak, alpha_cte, T_relax, T0):
    """Isotropic thermal contraction (n, 6) of voxels that cool from min(T_peak, T_relax) to T0."""
    e = np.zeros((len(T_peak), 6))
    e[:, :3] = (-float(alpha_cte) * np.maximum(np.minimum(T_peak, float(T_relax)) - float(T0), 0.0))[:, None]
    return e


def solve_residual_stress(
    lbm_res,
    material,
    *,
    alpha_cte: float = 9.5e-6,
    T_relax: float = 800.0,
    T0: float = 25.0,
    T_melt: Optional[float] = None,
    fill_threshold: float = 0.5,
    coarsen: int = 1,
    solver: str = "auto",
    n_inc: int = 1,
    tol: float = 1e-6,
    verbose: bool = False,
    layer_mm: Optional[float] = None,
    release: bool = False,
    pore_reference: bool = True,
    pore_min_voxels: int = 8,
) -> ResidualStressResult:
    """Compute as-built thermo-mechanical residual stress, distortion, and subsurface pore
    stress-concentration factor directly from a :class:`FreeSurfaceMeltPool` :class:`LBMResult`.

    Parameters
    ----------
    lbm_res : LBMResult
        Output of :meth:`FreeSurfaceMeltPool.run` (provides ``dx`` [m], ``fill``, ``flag``, ``T_peak``).
    material : tpmsfem.fem.materials.Material
        Elastic or J2 elastoplastic material (``E`` in MPa, e.g. 110e3 MPa for Ti-6Al-4V).
    alpha_cte : float
        Coefficient of thermal expansion [1/K] (Ti-6Al-4V: ~9.5e-6 /K).
    T_relax : float
        Stress-relaxation / lock-in temperature [degC] below which thermal contraction builds
        elastic/elastoplastic residual stress (Ti-6Al-4V: ~700-900 degC).
    T0 : float
        Ambient / baseplate temperature [degC].
    T_melt : float, optional
        Melting threshold [degC] identifying the resolidified fusion zone (default:
        ``material.thermal.T_solidus`` if available, else 1600 degC).
    fill_threshold : float
        Fill-level cutoff for solid metal voxels (default 0.5).
    coarsen : int
        Integer block-coarsening factor (>= 1) to reduce voxel count for large LBM domains.
    solver : str
        Linear solver for :class:`SolidModel` (``"auto"``, ``"gmg"``, ``"pcg"``, ``"direct"``).
    n_inc : int
        Number of load increments (increase to e.g. 4-5 for J2 plasticity).
    tol : float
        Newton-Raphson relative residual tolerance.
    layer_mm : float, optional
        Build in super-layers of this height [mm]. Use it for a printed part; leave it out for a
        melt track on a cold plate, which shrinks in one step.
    release : bool
        Cut the part off the plate after the build (statically determinate support).
    pore_reference : bool
        Solve again with the enclosed pores filled, for ``pore_scf`` (doubles the time; without
        it ``pore_scf`` is None).
    pore_min_voxels : int
        Smallest pore whose stress concentration is evaluated.
    """
    if T_melt is None:
        th = getattr(material, "thermal", None)
        T_melt = float(th.T_solidus) if (th is not None and getattr(th, "T_solidus", None) is not None) else 1600.0
    else:
        T_melt = float(T_melt)

    fill = np.asarray(lbm_res.fill, dtype=np.float64)
    powder = getattr(lbm_res, "powder", None)
    if powder is not None:                                    # never melted: carries no load
        fill = np.where(np.asarray(powder, bool), 0.0, fill)
    fill_g, Tp_g = _coarsen_fields(fill, np.asarray(lbm_res.T_peak, dtype=np.float64),
                                   np.asarray(lbm_res.flag, dtype=np.int8), coarsen=coarsen)
    solid = fill_g >= float(fill_threshold)
    solid = keep_connected(solid, keep="largest")
    if not np.any(solid):
        raise ValueError("no connected solid metal voxels found in lbm_res")
    h_mm = float(lbm_res.dx) * 1e3 * int(coarsen)

    def _solve(mask, Tp):
        mesh = mask_to_mesh(mask, lo=(0.0, 0.0, 0.0), h=h_mm)
        ijk = mesh.cell_data["ijk"]
        Te = Tp[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        model = SolidModel(mesh, material)
        if layer_mm is not None:
            t0 = time.perf_counter()
            eps6 = _contraction(Te, alpha_cte, T_relax, T0)
            am = _build_layers(model, mesh, mask, eps6, layer_mm, h_mm, n_inc, solver, tol, verbose)
            if release:
                am.remove_from_plate(verbose=verbose)
            info = StepInfo(True, len(am.records), [k for r in am.records for k in r.newton],
                            krylov_iterations=sum(r.krylov for r in am.records),
                            seconds=time.perf_counter() - t0, solver="layers")
            return mesh, model, Te, info
        z_min = float(mesh.points[:, 2].min())
        bot = np.flatnonzero(mesh.points[:, 2] <= z_min + 0.1 * h_mm)
        model.fix(bot, comps=(0, 1, 2), value=0.0)
        m_idx = np.flatnonzero(Te >= T_melt)
        if len(m_idx):
            model.set_eigenstrain(m_idx, _contraction(Te[m_idx], alpha_cte, T_relax, T0), scale=1.0)
        info = model.solve(n_inc=n_inc, tol=tol, solver=solver, verbose=verbose, name="residual_stress")
        if release:
            from ..residual.am import three_two_one
            model.release(bot)
            for node, comps in three_two_one(mesh.points, bot):
                model.fix([node], comps, 0.0)
            model.solve(solver=solver, tol=tol, name="removal")
        return mesh, model, Te, info

    mesh, model, Tp_elem, step_info = _solve(solid, Tp_g)
    ijk = mesh.cell_data["ijk"]
    melted_elem = Tp_elem >= T_melt

    disp = model.displacement()
    sig_e = model.stress().mean(axis=1)                       # (ne, 6) [MPa]
    vm_e = _von_mises(sig_e)
    sh_e = (sig_e[:, 0] + sig_e[:, 1] + sig_e[:, 2]) / 3.0

    sh = solid.shape
    sigma_vm = np.full(sh, np.nan, dtype=np.float64)
    sigma_xx = np.full(sh, np.nan, dtype=np.float64)
    sigma_yy = np.full(sh, np.nan, dtype=np.float64)
    sigma_zz = np.full(sh, np.nan, dtype=np.float64)
    sigma_h = np.full(sh, np.nan, dtype=np.float64)
    ii, jj, kk = ijk[:, 0], ijk[:, 1], ijk[:, 2]
    sigma_vm[ii, jj, kk] = vm_e
    sigma_xx[ii, jj, kk] = sig_e[:, 0]
    sigma_yy[ii, jj, kk] = sig_e[:, 1]
    sigma_zz[ii, jj, kk] = sig_e[:, 2]
    sigma_h[ii, jj, kk] = sh_e

    melted_mask = np.zeros(sh, dtype=bool)
    melted_mask[ii[melted_elem], jj[melted_elem], kk[melted_elem]] = True

    max_vm = float(vm_e.max()) if vm_e.size else 0.0
    p95_vm = float(np.percentile(vm_e, 95)) if vm_e.size else 0.0
    fz_med_vm = float(np.median(vm_e[melted_elem])) if np.any(melted_elem) else float(np.median(vm_e))
    fz_mean_sxx = float(sig_e[melted_elem, 0].mean()) if np.any(melted_elem) else 0.0
    sub_elem = ~melted_elem
    sub_mean_sxx = float(sig_e[sub_elem, 0].mean()) if np.any(sub_elem) else 0.0
    max_disp_um = float(np.linalg.norm(disp, axis=1).max()) * 1e3 if disp.size else 0.0

    pore_mask, n_pores = _detect_buried_pores(solid)
    pore_voxels = int(pore_mask.sum())
    pore_max_vm = pore_scf = pore_ratio = None
    if pore_voxels > 0:
        st26 = ndimage.generate_binary_structure(3, 2)
        shell = ndimage.binary_dilation(pore_mask, structure=st26) & solid
        pore_max_vm = float(np.nanmax(sigma_vm[shell]))
        if fz_med_vm > 1e-6:
            pore_ratio = float(pore_max_vm / fz_med_vm)
        if pore_reference:
            pore_scf = _pore_concentration(solid, pore_mask, sigma_vm, Tp_g, _solve, int(pore_min_voxels))

    return ResidualStressResult(
        h_mm=h_mm,
        coarsen=int(coarsen),
        mesh=mesh,
        solid_mask=solid,
        melted_mask=melted_mask,
        pore_mask=pore_mask,
        sigma_vm=sigma_vm,
        sigma_xx=sigma_xx,
        sigma_yy=sigma_yy,
        sigma_zz=sigma_zz,
        sigma_h=sigma_h,
        displacement_mm=disp,
        max_vm_MPa=max_vm,
        p95_vm_MPa=p95_vm,
        fz_median_vm_MPa=fz_med_vm,
        fz_mean_sxx_MPa=fz_mean_sxx,
        sub_mean_sxx_MPa=sub_mean_sxx,
        max_disp_um=max_disp_um,
        n_pores=n_pores,
        pore_voxels=pore_voxels,
        pore_max_vm_MPa=pore_max_vm,
        pore_scf=pore_scf,
        step_info=step_info,
        pore_peak_over_median=pore_ratio,
        layer_mm=None if layer_mm is None else float(layer_mm),
        released=bool(release),
    )


def _pore_concentration(solid, pore_mask, sigma_vm, Tp, solve, min_voxels):
    """Largest ratio, over the pores of at least ``min_voxels``, of the peak von Mises stress
    next to the pore to the mean stress in its place when all pores are filled (None if no pore
    is large enough)."""
    lab, n = ndimage.label(pore_mask)
    ids = np.arange(1, n + 1)
    size = ndimage.sum(pore_mask, lab, ids)
    ids = ids[size >= min_voxels]
    if ids.size == 0:
        return None
    # the metal that fills a pore has the thermal history of the metal around it
    near = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    Tf = np.where(pore_mask, Tp[tuple(near)], Tp)
    mesh, model, _, _ = solve(solid | pore_mask, Tf)
    ijk = mesh.cell_data["ijk"]
    ref = np.zeros(solid.shape)
    ref[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = _von_mises(model.stress().mean(axis=1))
    st26 = ndimage.generate_binary_structure(3, 2)
    around = np.where(solid, ndimage.grey_dilation(lab, footprint=st26), 0)
    peak = np.atleast_1d(ndimage.maximum(np.nan_to_num(sigma_vm), around, ids))
    nominal = np.atleast_1d(ndimage.mean(ref, lab, ids))
    ok = nominal > 1e-6 * max(float(ref.max()), 1e-30)
    return float((peak[ok] / nominal[ok]).max()) if ok.any() else None


def depowder_mask(
    fill: np.ndarray,
    T_peak: np.ndarray,
    *,
    T_solidus: float = 1605.0,
    T_sinter: Optional[float] = None,
    fill_threshold: float = 0.5,
    z_start: int = 0,
    z_end: Optional[int] = None,
) -> np.ndarray:
    """Extract the connected, fused as-built solid voxel mask after LPBF printing ("depowdering").

    Retains melted-and-resolidified metal (``fill >= fill_threshold`` and ``T_peak >= T_solidus``)
    and optionally partially-sintered surface satellite particles (``T_peak >= T_sinter``) that
    are face-connected to the main printed body, removing loose unmelted powder in channels and
    detached spatter droplets via :func:`keep_connected`. Optional ``z_start`` / ``z_end`` crop
    the build plate before mechanical testing."""
    f = np.asarray(fill, dtype=np.float64)[:, :, z_start:z_end]
    tp = np.asarray(T_peak, dtype=np.float64)[:, :, z_start:z_end]
    thresh = float(T_solidus) if T_sinter is None else min(float(T_solidus), float(T_sinter))
    fused = (f >= float(fill_threshold)) & (tp >= thresh)
    if not np.any(fused):
        raise ValueError("depowder_mask found no fused solid voxels above threshold")
    return keep_connected(fused, keep="largest")


@dataclass
class CompressionTestResult:
    """Macroscopic and local results of a displacement-controlled uniaxial compression test."""
    h_mm: float
    mesh: Mesh
    solid_mask: np.ndarray
    pore_mask: np.ndarray
    relative_density: float
    pore_fraction: float
    n_pores: int
    strains: np.ndarray                 # (n_steps + 1,) starting at 0.0
    stresses_MPa: np.ndarray            # (n_steps + 1,) engineering stress [MPa]
    E_eff_MPa: float                    # initial linear elastic modulus [MPa]
    sigma_02_MPa: Optional[float]       # 0.2% offset yield strength [MPa] (None if never yielded)
    sigma_peak_MPa: float               # peak engineering stress over curve [MPa]
    sigma_vm_final: np.ndarray          # (nx, ny, nz) von Mises stress [MPa], NaN outside solid
    eps_p_final: Optional[np.ndarray]   # (nx, ny, nz) equiv. plastic strain, NaN outside solid
    displacement_mm: np.ndarray         # (n_nodes, 3) [mm]
    with_residual_stress: bool
    seconds: float
    residual_vm_median_MPa: float = 0.0  # median von Mises stress before loading [MPa]
    first_crack_strain: Optional[float] = None   # overall strain at which the first voxel cracks (None: no crack)
    cracked_share: Optional[np.ndarray] = None   # (n_steps + 1,) share of the metal that is cracked or cut off
    crack_strain: Optional[np.ndarray] = None    # (nx, ny, nz) overall strain at which a voxel cracked, NaN elsewhere
    damage_final: Optional[np.ndarray] = None    # (nx, ny, nz) damage sum, 1 = cracked, NaN outside solid
    severed: bool = False                        # cracks cut the part in two: no load path left

    def strain_at_cracked_share(self, share: float = 5e-4) -> Optional[float]:
        """Overall strain by which this share of the metal has cracked, by default 0.05 % (None: never).

        It depends less on the voxel grid than ``first_crack_strain``, which is decided by a single voxel."""
        if self.cracked_share is None:
            return None
        hit = np.flatnonzero(self.cracked_share >= share)
        return float(self.strains[hit[0]]) if len(hit) else None

    def summary(self) -> dict:
        return dict(
            h_um=self.h_mm * 1e3,
            n_elements=int(self.mesh.n_cells),
            n_nodes=int(self.mesh.n_points),
            relative_density=self.relative_density,
            pore_fraction=self.pore_fraction,
            n_pores=self.n_pores,
            E_eff_MPa=self.E_eff_MPa,
            sigma_02_MPa=self.sigma_02_MPa,
            sigma_peak_MPa=self.sigma_peak_MPa,
            with_residual_stress=self.with_residual_stress,
            residual_vm_median_MPa=self.residual_vm_median_MPa,
            max_strain=float(self.strains[-1]),
            **({} if self.damage_final is None else dict(
                first_crack_strain=self.first_crack_strain, strain_0p05pct_cracked=self.strain_at_cracked_share(),
                cracked_share=float(self.cracked_share[-1]),
                severed=self.severed, strain_at_peak=float(self.strains[int(np.argmax(self.stresses_MPa))]))),
            seconds=self.seconds,
        )


def _offset_yield(strains: np.ndarray, stresses: np.ndarray, E_eff: float, offset: float = 0.002) -> Optional[float]:
    """0.2% offset yield stress via linear interpolation of stress(eps) - E_eff * (eps - offset) = 0."""
    if E_eff <= 0.0 or len(strains) < 2:
        return None
    diff = stresses - E_eff * (strains - offset)
    # skip eps = 0 where diff > 0; look for first sign change from > 0 to <= 0 after eps > offset
    for i in range(1, len(strains)):
        if diff[i - 1] >= 0.0 and diff[i] <= 0.0 and strains[i] > offset:
            denom = diff[i - 1] - diff[i]
            t = diff[i - 1] / denom if denom > 1e-15 else 0.0
            eps_y = strains[i - 1] + t * (strains[i] - strains[i - 1])
            return float(E_eff * (eps_y - offset))
    return None


def uniaxial_compression_test(
    solid_mask: np.ndarray,
    h_mm: float,
    material,
    *,
    strain_steps=(0.002, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030),
    T_peak_grid: Optional[np.ndarray] = None,
    layer_mm: float = 0.2,
    alpha_cte: float = 9.5e-6,
    T_relax: float = 800.0,
    T0: float = 25.0,
    solver: str = "gmg",
    tol: float = 1e-5,
    verbose: bool = False,
    fracture=None,
) -> CompressionTestResult:
    """Run a displacement-controlled uniaxial compression test along z on a 3-D voxel mask
    (e.g. an as-built LPBF Gyroid or nominal CAD Gyroid) using :class:`SolidModel` (elastic
    or J2 elastoplastic, CPU or GPU).

    Applies frictionless platen BCs on z_min (uz = 0 + minimal 3-DOF lateral pin to prevent
    rigid-body drift without artificial Poisson confinement) and steps prescribed compressive
    displacement ``uz = -eps * H`` on z_max.

    With ``T_peak_grid`` the part starts with its printing stress: it is built on a rigid plate
    in super-layers of ``layer_mm``, each shrinking from ``T_relax`` to ``T0``, cut off the
    plate, and compressed from that state. The platens then follow the distorted end faces, so
    they add no load of their own at zero strain.

    With ``fracture`` (a law of :mod:`tpmsfem.fem.fracture`) voxels whose damage reaches 1 crack: they are taken out, and
    the load is found again at the same strain until no further voxel cracks. Pieces that are cut off go too. Shape
    changes stay small in this solver and walls never touch, so the curve means something for the first few per cent of
    strain only. Plastic strain from printing does not count as damage."""
    t_start = time.perf_counter()

    solid = keep_connected(np.asarray(solid_mask, dtype=bool), keep="largest")
    if not np.any(solid):
        raise ValueError("solid_mask has no connected solid voxels")
    mesh = mask_to_mesh(solid, lo=(0.0, 0.0, 0.0), h=float(h_mm))
    pts = mesh.points
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
    H = z_max - z_min
    if H <= 0.0:
        raise ValueError("solid_mask has zero height")
    A_bbox = float((pts[:, 0].max() - pts[:, 0].min()) * (pts[:, 1].max() - pts[:, 1].min()))

    bot_nodes = np.flatnonzero(pts[:, 2] <= z_min + 0.1 * h_mm)
    top_nodes = np.flatnonzero(pts[:, 2] >= z_max - 0.1 * h_mm)
    if len(bot_nodes) < 3 or len(top_nodes) < 3:
        raise ValueError("insufficient bottom or top platen contact nodes for compression test")

    # minimal lateral pin on bottom face (removes rigid-body tx, ty, rz without Poisson clamping)
    bp = pts[bot_nodes]
    p0_i = int(np.argmin(bp[:, 0] + bp[:, 1]))
    p0 = bot_nodes[p0_i]
    # pick a second bottom node maximally separated in x from p0 to lock yaw (rz)
    dx_b = np.abs(bp[:, 0] - bp[p0_i, 0])
    p1_i = int(np.argmax(dx_b))
    p1 = bot_nodes[p1_i]

    model = SolidModel(mesh, material)
    has_rs = T_peak_grid is not None
    sig_rs = 0.0
    if has_rs:
        ijk = mesh.cell_data["ijk"]
        Tp_e = np.asarray(T_peak_grid, dtype=np.float64)[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        am = _build_layers(model, mesh, solid, _contraction(Tp_e, alpha_cte, T_relax, T0), layer_mm, h_mm,
                           2 if model.plastic else 1, solver, tol, verbose)
        am.remove_from_plate(verbose=verbose)
        sig_rs = float(np.median(_von_mises(model.stress().mean(axis=1))))
        model.release(am.plate_nodes)
    u0 = model.displacement()
    model.fix(bot_nodes, comps=(2,), value=u0[bot_nodes, 2])
    model.fix([p0], comps=(0, 1), value=u0[p0, :2] if has_rs else 0.0)
    if p1 != p0:
        model.fix([p1], comps=(1,), value=float(u0[p1, 1]))
    uz_top_ref = u0[top_nodes, 2].copy()

    strains = [0.0]
    stresses = [0.0]
    ijk = mesh.cell_data["ijk"]
    ii, jj, kk = ijk[:, 0], ijk[:, 1], ijk[:, 2]
    damage = Damage(model, fracture) if fracture is not None else None
    first_crack, severed, lost, crack_at = None, False, [0.0], np.full(mesh.n_cells, np.nan)
    for k_s, eps in enumerate(strain_steps):
        eps = float(eps)
        model.fix(top_nodes, comps=(2,), value=uz_top_ref - eps * H)
        model.solve(n_inc=1, tol=tol, solver=solver, verbose=verbose, name=f"comp_{eps:.4f}")
        while damage is not None:
            before = damage.update()
            if first_crack is None:
                share = share_to_crack(before, damage.D)
                if share is not None:
                    first_crack = strains[-1] + share * (eps - strains[-1])
            out = damage.cracked()
            if not len(out):
                break
            crack_at[out] = eps
            model.deactivate(out)
            # only what still joins both platens carries load
            left = np.zeros(solid.shape, bool)
            act = model.active_host
            left[ii[act], jj[act], kk[act]] = True
            lab, _ = ndimage.label(left)
            lab_e = lab[ii, jj, kk]
            through = np.intersect1d(lab_e[act & (kk == kk.min())], lab_e[act & (kk == kk.max())])
            if not len(through):
                severed = True
                break
            keep = through[np.argmax(np.bincount(lab_e[act])[through])]
            model.deactivate(np.flatnonzero(act & (lab_e != keep)))
            on = np.zeros(mesh.n_points, bool)
            on[np.unique(mesh.cells[model.active_host])] = True
            if not (on[p0] and on[p1]):                       # a pinned corner broke off: pin two others where they are
                model.release([p0, p1], comps=(0, 1))
                b = bot_nodes[on[bot_nodes]]
                p0 = b[int(np.argmin(pts[b, 0] + pts[b, 1]))]
                p1 = b[int(np.argmax(np.abs(pts[b, 0] - pts[p0, 0])))]
                u_now = model.displacement()
                model.fix([p0], comps=(0, 1), value=u_now[p0, :2])
                if p1 != p0:
                    model.fix([p1], comps=(1,), value=float(u_now[p1, 1]))
            model.solve(n_inc=1, tol=tol, solver=solver, verbose=verbose, name=f"crack_{eps:.4f}")
        if damage is not None:
            lost.append(float(1.0 - model.active_host.mean()))
        if severed:
            strains.append(eps)
            stresses.append(0.0)
            break
        react = model.reactions()
        # compressive reaction force on top platen is negative Fz -> positive compressive stress
        F_comp = -float(react[top_nodes, 2].sum())
        strains.append(eps)
        stresses.append(F_comp / A_bbox)

    strains_arr = np.asarray(strains, dtype=np.float64)
    stresses_arr = np.asarray(stresses, dtype=np.float64)
    E_eff = float(stresses_arr[1] / strains_arr[1]) if len(strains_arr) > 1 and strains_arr[1] > 0 else 0.0
    sig_02 = _offset_yield(strains_arr, stresses_arr, E_eff, offset=0.002)
    sig_peak = float(stresses_arr.max())

    sig_e = model.stress().mean(axis=1)
    vm_e = _von_mises(sig_e)
    sh = solid.shape
    vm_grid = np.full(sh, np.nan, dtype=np.float64)
    vm_grid[ii, jj, kk] = vm_e

    ep_grid = None
    if model.plastic:
        _, alpha_p = model.plastic_strain()
        if alpha_p is not None:
            ep_grid = np.full(sh, np.nan, dtype=np.float64)
            ep_grid[ii, jj, kk] = alpha_p.mean(axis=1)

    def on_grid(values):
        g = np.full(sh, np.nan, dtype=np.float64)
        g[ii, jj, kk] = values
        return g

    pore_mask, n_pores = _detect_buried_pores(solid)
    n_solid = int(solid.sum())
    n_pore_vox = int(pore_mask.sum())
    pore_frac = float(n_pore_vox / max(n_solid + n_pore_vox, 1))
    rel_dens = float(n_solid / float(solid.size))

    return CompressionTestResult(
        h_mm=float(h_mm),
        mesh=mesh,
        solid_mask=solid,
        pore_mask=pore_mask,
        relative_density=rel_dens,
        pore_fraction=pore_frac,
        n_pores=n_pores,
        strains=strains_arr,
        stresses_MPa=stresses_arr,
        E_eff_MPa=E_eff,
        sigma_02_MPa=sig_02,
        sigma_peak_MPa=sig_peak,
        sigma_vm_final=vm_grid,
        eps_p_final=ep_grid,
        displacement_mm=model.displacement(),
        with_residual_stress=has_rs,
        seconds=time.perf_counter() - t_start,
        residual_vm_median_MPa=sig_rs,
        **({} if damage is None else dict(
            first_crack_strain=first_crack, cracked_share=np.asarray(lost), severed=severed,
            crack_strain=on_grid(crack_at), damage_final=on_grid(np.minimum(damage.D, 1.0)))),
    )
