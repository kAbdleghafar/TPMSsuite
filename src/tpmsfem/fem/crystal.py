"""Crystal plasticity with the FCC -> HCP transformation, grain by grain (Level 2).

:class:`CrystalSolid` is a :class:`~tpmsfem.fem.model.SolidModel` in which every element belongs to a
grain with its own crystal orientation. Voxel meshes, all elements active, small strains; per integration point

    sigma = C : (eps - eps_in),     C cubic, rotated into the grain,
    d eps_in = (1 - f) [ sum_a d gamma_a P_a + sum_b d gamma_b (P_b + E / g) ],

* a: the 12 {111}<110> slip systems, both senses, d gamma_a = g0 |tau_a / s|^(1/m) sign(tau_a) dt;
* b: the 12 {111}<112> systems of the leading Shockley partial, one sense only (the sense that
  makes HCP out of FCC stacking), d gamma_b = g0 <tau_b / s_t>^(1/m) dt. On a plane that has
  transformed by the volume fraction df the crystal has sheared by g df, g = 1/sqrt(8), so
  d f_b = (1 - f) d gamma_b / g;
* E: the lattice misfit of HCP on its plane, e_n normal to it and e_t in it (from the lattice
  parameters; for Fe50Mn30Co10Cr10 a 1 % contraction, nearly all of it normal to the plane);
* tau_b = sigma : (P_b + E / g) is the work of the transformation per unit of shear, so pressure
  helps a contracting transformation. No non-Schmid terms otherwise.

Resistances (:class:`CrystalLaw`), with G the accumulated slip and f_q the HCP on plane q:

    s_p   = s0  + S(G) + h_slip  sum_{q != p} f_q      slip on plane p,
    s_t   = st0 + S(G) + h_trans f                     transformation,
    S(G)  = S1 (1 - exp(-G / G1)) + h1 G.

HCP plates block glide that crosses them, which is what makes the alloy harden. Every further plate
is harder to form, on its own plane too: without that, single grains transform completely and the
fraction accelerates with strain, while the measured one levels off. This is the usual
pseudo-slip description of twinning (Kalidindi, J. Mech. Phys. Solids 46 (1998) 267) applied to HCP.
The factor 1 - f barely limits f, because the rate sensitivity is low: use ``sat`` above about 50 % HCP.
The transformed volume keeps deforming with the FCC systems, the lattice does not rotate.

Integration. Backward Euler in the stress at fixed resistances: the minimum of a convex potential,
found by Newton's method with a line search, with its exact (symmetric) tangent. The resistances and
1 - f are extrapolated to the end of the increment from the last one. Repeat with half the
increment to check. The time scale only sets the overstress: ``g0`` is the slip rate at tau = s, and
:meth:`CrystalSolid.solve` runs one unit of pseudo-time per call unless ``dt`` is given. With 1/m = 20, a
strain rate off by a factor of 2 shifts the stress by 3.5 %.

The kernel is compiled with numba (``pip install numba``); NumPy backend and float64 only.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..post.fcc_faults import _N111, twin_systems
from . import constitutive as C
from .materials import Material
from .model import SolidModel

SHEAR = 1.0 / np.sqrt(8.0)          # FCC -> HCP: a/6<112> on every second {111} plane
SQ2 = np.sqrt(2.0)
_W = np.array([1, 1, 1, SQ2, SQ2, SQ2])                 # tensor components -> Mandel
_IJ = np.array([[0, 0], [1, 1], [2, 2], [1, 2], [0, 2], [0, 1]])


@dataclass(frozen=True)
class CrystalLaw:
    """Constants of the module docstring: MPa, except G1, m and the strains e_n, e_t."""
    c11: float
    c12: float
    c44: float
    s0: float
    S1: float = 0.0
    G1: float = 1.0
    h1: float = 0.0
    h_slip: float = 0.0
    st0: float = np.inf                 # inf: no transformation
    h_trans: float = 0.0
    e_n: float = 0.0
    e_t: float = 0.0
    m: float = 0.05
    f0: float = 0.0                     # HCP present at the start, spread evenly over the four planes
    sat: float = 0.0                    # > 0: h_trans f becomes h_trans f / (1 - f^sat), which stops at f = 1

    def with_(self, **kw) -> "CrystalLaw":
        return replace(self, **kw)

    def isotropic(self):
        """Voigt-Reuss-Hill bulk and shear modulus [MPa] of a random polycrystal."""
        d = self.c11 - self.c12
        gv, gr = (d + 3 * self.c44) / 5, 5 * d * self.c44 / (4 * self.c44 + 3 * d)
        return (self.c11 + 2 * self.c12) / 3, 0.5 * (gv + gr)


def hcp_misfit(a_fcc: float, a_hcp: float, c_over_a: float):
    """(e_n, e_t): strains of HCP on the {111} plane it forms on, normal to it and in it."""
    return a_hcp * c_over_a / 2 * np.sqrt(3.0) / a_fcc - 1.0, a_hcp * SQ2 / a_fcc - 1.0


def slip_systems():
    """The 12 {111}<110> systems: unit normals, directions (12, 3) and the plane index 0-3."""
    n, b, p = [], [], []
    for k, v in enumerate(_N111):
        for d in ([0, 1, -1], [1, 0, -1], [1, -1, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]):
            if abs(v @ np.array(d)) < 1e-12:
                n.append(v / np.sqrt(3.0))
                b.append(np.array(d) / SQ2)
                p.append(k)
    return np.array(n), np.array(b), np.array(p)


def _mandel(T):
    """Symmetric part of (..., 3, 3) as a 6-vector whose dot product is the double contraction."""
    S = 0.5 * (T + np.swapaxes(T, -1, -2))
    v = S[..., _IJ[:, 0], _IJ[:, 1]]
    v[..., 3:] *= SQ2
    return v


def grain_tensors(rot, law: CrystalLaw):
    """Per orientation (rows of ``rot``: crystal axes in the sample frame): stiffness, compliance
    (M, 6, 6) and the 24 system tensors (M, 24, 6), Mandel notation, sample frame. Systems 0-11
    slip, 12-23 transformation (three per plane, planes in the order of :func:`slip_systems`)."""
    R = np.asarray(rot, float).reshape(-1, 3, 3)
    ns, bs, _ = slip_systems()
    nt, tt = twin_systems()
    I = np.eye(3)
    nn = nt[:, :, None] * nt[:, None, :]
    E = law.e_n * nn + law.e_t * (I - nn)
    Pc = np.concatenate([bs[:, :, None] * ns[:, None, :], tt[:, :, None] * nt[:, None, :] + E / SHEAR])
    P = _mandel(np.einsum("mki,skl,mlj->msij", R, Pc, R))
    d = np.einsum("mki,mkj->mkij", R, R)                       # the three cube axes as projectors
    D = _mandel(d)
    one = np.array([1.0, 1, 1, 0, 0, 0])
    J, K = np.outer(one, one), np.eye(6)
    A = np.einsum("mka,mkb->mab", D, D)
    Cs = law.c12 * J + 2 * law.c44 * K + (law.c11 - law.c12 - 2 * law.c44) * A
    return Cs, np.linalg.inv(Cs), P


_KERNEL = None


def _kernel():
    """The compiled material update (built at the first use)."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    try:
        from numba import njit, prange
    except ImportError as e:
        raise ImportError("CrystalSolid needs numba: pip install numba") from e

    @njit(cache=True)
    def chol(A, L):
        for i in range(6):
            for j in range(i + 1):
                s = A[i, j]
                for k in range(j):
                    s -= L[i, k] * L[j, k]
                L[i, j] = np.sqrt(s) if i == j else s / L[j, j]

    @njit(cache=True)
    def chol_solve(L, b, x):
        for i in range(6):
            s = b[i]
            for k in range(i):
                s -= L[i, k] * x[k]
            x[i] = s / L[i, i]
        for i in range(5, -1, -1):
            s = x[i]
            for k in range(i + 1, 6):
                s -= L[k, i] * x[k]
            x[i] = s / L[i, i]

    @njit(cache=True, fastmath={"contract", "reassoc", "arcp"})
    def rates(sig, P, res, c, n, dg, small):
        """Fills dg and returns the dissipation potential sum c s / (n+1) |tau/s|^(n+1)."""
        w = 0.0
        for a in range(24):
            t = 0.0
            for i in range(6):
                t += P[a, i] * sig[i]
            x = t / res[a]
            if a >= 12 and x < 0.0:
                x = 0.0
            y = abs(x)
            g = c * y ** (n - 1.0) * x if y > small else 0.0
            dg[a] = g
            w += g * t                                       # not x * res: res may be infinite
        return w / (n + 1.0)

    @njit(parallel=True, cache=True)
    def update(grain, eps, ein, old, res, one_f, Cs, Si, P, g0dt, n, tol, sig, dgam, Dt, bad):
        """eps, ein (N, 6) Mandel: total strain, inelastic strain at the start; old: the stress then.
        res (N, 24): resistances. Out: sig, dgam (N, 24) shear per unit FCC volume, Dt tangent."""
        small = 10.0 ** (-13.0 / n)                  # shear stresses that move nothing: skip the power
        for q in prange(grain.shape[0]):
            gr = grain[q]
            S, C_, Pg, r = Si[gr], Cs[gr], P[gr], res[q]
            c = g0dt * one_f[q]
            e, st, s, sn, ds = np.empty(6), np.empty(6), np.empty(6), np.empty(6), np.empty(6)
            rr, A, L, dg = np.empty(6), np.empty((6, 6)), np.zeros((6, 6)), np.empty(24)
            for i in range(6):
                e[i] = eps[q, i] - ein[q, i]
            for i in range(6):
                st[i] = 0.0
                for j in range(6):
                    st[i] += C_[i, j] * e[j]
            # start: the trial stress shrunk to the largest shear stress the systems can carry easily
            top = 0.0
            for a in range(24):
                t = 0.0
                for i in range(6):
                    t += Pg[a, i] * st[i]
                top = max(top, (abs(t) if a < 12 else t) / r[a])
            fac = 1.0 if top <= 1.0 else 1.0 / top
            for i in range(6):
                s[i] = fac * st[i]
            w = rates(s, Pg, r, c, n, dg, small)
            for i in range(6):
                for j in range(6):
                    w += 0.5 * (s[i] - st[i]) * S[i, j] * (s[j] - st[j])
            if top > 1.0:                            # while it flows, the last stress is usually closer
                for i in range(6):
                    sn[i] = old[q, i]
                wn = rates(sn, Pg, r, c, n, dg, small)
                for i in range(6):
                    for j in range(6):
                        wn += 0.5 * (sn[i] - st[i]) * S[i, j] * (sn[j] - st[j])
                if wn < w:
                    w = wn
                    for i in range(6):
                        s[i] = sn[i]
                else:
                    rates(s, Pg, r, c, n, dg, small)
            done = False
            for it in range(60):
                err = 0.0
                for i in range(6):
                    v = 0.0
                    for j in range(6):
                        v += S[i, j] * (s[j] - st[j])
                    for a in range(24):
                        v += dg[a] * Pg[a, i]
                    rr[i] = -v
                    err = max(err, abs(v))
                for i in range(6):
                    for j in range(6):
                        A[i, j] = S[i, j]
                for a in range(24):
                    if dg[a] != 0.0:
                        t = 0.0
                        for i in range(6):
                            t += Pg[a, i] * s[i]
                        k = n * dg[a] / t
                        for i in range(6):
                            for j in range(i + 1):
                                A[i, j] += k * Pg[a, i] * Pg[a, j]
                for i in range(6):
                    for j in range(i):
                        A[j, i] = A[i, j]
                if err < tol:
                    done = True
                    break
                chol(A, L)
                chol_solve(L, rr, ds)
                slope = 0.0
                for i in range(6):
                    slope -= rr[i] * ds[i]
                step = 1.0
                for ls in range(30):
                    for i in range(6):
                        sn[i] = s[i] + step * ds[i]
                    wn = rates(sn, Pg, r, c, n, dg, small)
                    for i in range(6):
                        for j in range(6):
                            wn += 0.5 * (sn[i] - st[i]) * S[i, j] * (sn[j] - st[j])
                    if wn <= w + 1e-4 * step * slope + 1e-12 * abs(w):
                        break
                    step *= 0.5
                w = wn
                for i in range(6):
                    s[i] = sn[i]
            bad[q] = not done
            for i in range(6):
                sig[q, i] = s[i]
            for a in range(24):
                dgam[q, a] = dg[a] / one_f[q]
            # tangent = inverse of A, column by column
            chol(A, L)
            for j in range(6):
                for i in range(6):
                    rr[i] = 1.0 if i == j else 0.0
                chol_solve(L, rr, ds)
                for i in range(6):
                    Dt[q, i, j] = ds[i]

    @njit(parallel=True, cache=True)
    def stiffness(D, B, w, Ke):
        """Ke (ne, 24, 24) = sum_q w_q B_q^T D_q B_q; D (ne, nq, 6, 6), B (nq, 6, 24)."""
        for e in prange(D.shape[0]):
            K = np.zeros((24, 24))
            DB = np.empty((6, 24))
            for q in range(D.shape[1]):
                for i in range(6):
                    for b in range(24):
                        DB[i, b] = 0.0
                    for j in range(6):
                        d = w[q] * D[e, q, i, j]
                        for b in range(24):
                            DB[i, b] += d * B[q, j, b]
                for i in range(6):
                    for a in range(24):
                        x = B[q, i, a]
                        for b in range(24):
                            K[a, b] += x * DB[i, b]
            Ke[e] = K

    @njit(cache=True, fastmath={"contract", "reassoc"})
    def product(Ke, index, dofs, v, out):
        """out += K v, element by element with the matrices Ke[index]."""
        ve = np.empty(24, np.float32)
        for e in range(dofs.shape[0]):
            K = Ke[index[e]]
            for a in range(24):
                ve[a] = v[dofs[e, a]]
            for a in range(24):
                x = np.float32(0.0)
                for b in range(24):
                    x += K[a, b] * ve[b]
                out[dofs[e, a]] += x

    _KERNEL = update, stiffness, product
    return _KERNEL


class CrystalSolid(SolidModel):
    """``rot`` (n_grains, 3, 3): orientations, rows = crystal axes in the sample frame.
    ``grain`` (n_elements,): the grain of every element. The loads, supports, solvers and results
    are those of :class:`SolidModel`; ``plastic_strain()`` returns the inelastic strain (slip and
    transformation) and its accumulated von Mises equivalent."""

    def __init__(self, mesh, law: CrystalLaw, rot, grain, g0: float = 1.0, **kw):
        self.law = law
        K, G = law.isotropic()
        E, nu = 9 * K * G / (3 * K + G), (3 * K - 2 * G) / (6 * K + 2 * G)
        # an isotropic material with the polycrystal's moduli serves as the preconditioner
        iso = Material("crystal", E=E, nu=nu, yield_stress=1e9)
        super().__init__(mesh, iso, **kw)
        if self.xp is not np or self.dtype != np.float64:
            raise ValueError("CrystalSolid runs on the NumPy backend in float64")
        if not self.shared:
            raise ValueError("CrystalSolid needs a voxel mesh")
        grain = np.asarray(grain)
        if grain.shape != (self.ne,):
            raise ValueError("grain: one index per element")
        self.grain = grain.astype(np.int64)
        self.rot = np.asarray(rot, float).reshape(-1, 3, 3)
        if self.grain.min() < 0 or self.grain.max() >= len(self.rot):
            raise ValueError("grain index outside rot")
        self.Cs, self.Si, self.P = grain_tensors(self.rot, law)
        self.g0, self.dt = float(g0), 1.0
        self._gq = np.repeat(self.grain, self.nq)
        N = (self.ne, self.nq)
        self.slip = np.zeros(N)                              # accumulated slip G
        self.f = np.full(N + (12,), law.f0 / 12.0)           # HCP fraction per transformation system
        self._rate = np.zeros(N + (13,))                     # dG/dt and df/dt of the last increment
        self._dgam = np.zeros(N + (24,))
        self._sig0 = np.zeros(N + (6,))                      # stress at the start of the increment
        self.D = np.broadcast_to(self.Cs[self.grain][:, None], N + (6, 6)).copy()
        # strain matrix of the voxel (with B-bar), Mandel: eps_q = B_q u_e, the same for every element
        self._B = (self._elem_strain(np.eye(24), slice(0, 24)) * _W).transpose(1, 2, 0).copy()     # (nq, 6, 24)
        self._Ke = np.empty((self.ne, 24, 24), np.float32)   # tangent stiffness of every element, see tangent
        self._Ke_old = True
        self._Ke_el = np.empty((len(self.rot), 24, 24), np.float32)
        _kernel()[1](np.repeat(self.Cs[:, None], self.nq, axis=1), self._B, self.wq, self._Ke_el)
        self._every = np.arange(self.ne)
        self.mean_strain = None                              # see set_mean_strain
        self._frac = 1.0                                     # share of dt in the present increment

    # ---------------------------------------------------------------- resistances
    def _resistances(self, sl, dt):
        """(resistances, 1 - f) at the end of an increment, extrapolated from the last one."""
        l = self.law
        G = self.slip[sl] + self._rate[sl][..., 0] * dt
        f = self.f[sl] + self._rate[sl][..., 1:] * dt
        fp = f.reshape(f.shape[:-1] + (4, 3)).sum(-1)
        tot = fp.sum(-1)
        S = l.S1 * -np.expm1(-G / l.G1) + l.h1 * G
        other = tot[..., None] - fp
        res = np.empty(G.shape + (24,))
        res[..., :12] = np.repeat(l.s0 + S[..., None] + l.h_slip * other, 3, axis=-1)
        block = l.h_trans * tot
        if l.sat:
            block = block / np.maximum(1.0 - np.clip(tot, 0.0, 1.0) ** l.sat, 0.01)
        res[..., 12:] = (l.st0 + S + block)[..., None]
        return res, np.clip(1.0 - tot, 1e-3, 1.0)

    # ---------------------------------------------------------------- SolidModel hooks
    def internal_force(self, u):
        f, fabs = np.zeros(self.ndof), np.zeros(self.ndof)
        dt, B, nq = self.dt * self._frac, self._B.reshape(-1, 24), self.nq
        self._bad, self._Ke_old = 0, True
        for sl in self._chunks():
            eps = (u[self.dofs[sl]] @ B.T).reshape(-1, nq, 6) / _W
            if self.eps_ref is not None:
                eps = eps - self.eps_ref[sl]
            if self._has_eig:
                eps = eps - self._eig(sl)
            if self.mean_strain is not None:
                eps = eps + self.mean_strain
            N = eps.shape[0] * nq
            res, one_f = self._resistances(sl, dt)
            sig, dg, bad = np.empty((N, 6)), np.empty((N, 24)), np.zeros(N, bool)
            _kernel()[0](self._gq[sl.start * nq:sl.start * nq + N], (eps * _W).reshape(N, 6),
                         (self.eps_p[sl] * _W).reshape(N, 6), (self._sig0[sl] * _W).reshape(N, 6), res.reshape(N, 24),
                         one_f.reshape(N), self.Cs, self.Si, self.P, self.g0 * dt, 1.0 / self.law.m, 1e-10,
                         sig, dg, self.D[sl].reshape(N, 6, 6), bad)
            self._bad += int(bad.sum())
            sig = sig.reshape(-1, nq, 6)
            # inelastic strain from the additive split (exact at the converged stress)
            self.eps_p_t[sl] = eps - np.matmul(sig, self.Si[self.grain[sl]]) / _W
            de = self.eps_p_t[sl] - self.eps_p[sl]
            self.alpha_t[sl] = self.alpha[sl] + np.sqrt(2.0 / 3.0 * C.ddot(de, de))
            self._dgam[sl] = dg.reshape(-1, nq, 24)
            self.sig[sl] = sig / _W
            fe = (sig * self.wq[:, None]).reshape(-1, nq * 6) @ B
            f += np.bincount(self.dofs[sl].ravel(), fe.ravel(), self.ndof)
            fabs += np.bincount(self.dofs[sl].ravel(), np.abs(fe).ravel(), self.ndof)
        self._force_scale = float(np.linalg.norm(fabs))
        return f

    def tangent(self, v):
        """K v with one stored matrix per element: the elastic one of its grain for the predictor of
        the Newton solver, else the consistent tangent of the last :meth:`internal_force`. Single
        precision: it only directs the iterations, the residual is in double precision."""
        _, stiffness, product = _kernel()
        f = np.zeros(self.ndof)
        v = np.ascontiguousarray(v, dtype=float)
        if self.theta is self._theta_el:
            product(self._Ke_el, self.grain, self.dofs, v, f)
        else:
            if self._Ke_old:
                stiffness(self.D, self._B, self.wq, self._Ke)
                self._Ke_old = False
            product(self._Ke, self._every, self.dofs, v, f)
        return f

    def _commit(self):
        if self._bad:
            raise RuntimeError(f"the material update did not converge at {self._bad} integration points")
        dt = self.dt * self._frac
        fcc = np.clip(1.0 - self.f.sum(-1), 0.0, 1.0)[..., None]
        dG = np.abs(self._dgam).sum(-1)
        df = np.maximum(self._dgam[..., 12:], 0.0) * fcc / SHEAR
        self.slip += dG
        self.f += df
        self._rate[..., 0], self._rate[..., 1:] = dG / dt, df / dt
        self._sig0[...] = self.sig
        super()._commit()

    def set_mean_strain(self, eps6):
        """Target of a uniform strain added to that of the displacements ([xx, yy, zz, yz, xz, xy],
        tensor shears), ramped by :meth:`solve`: on a periodic mesh, the macroscopic strain."""
        if self.mean_strain is None:
            self.mean_strain = np.zeros(6)
        self._mean_target = np.asarray(eps6, float)

    def solve(self, n_inc: int = 1, dt: float = 1.0, **kw):
        """As :meth:`SolidModel.solve`, over the pseudo-time ``dt`` (slip rate ``g0`` at tau = s). The
        increments are separate steps, so a cut-back halves the time with the load."""
        targets = (self.u_bc_target.copy(), self.f_ext_target.copy(), self.eig_target.copy())
        u0, f0, e0 = self.u.copy(), self.f_ext_applied.copy(), self.eig_applied.copy()
        m0 = None if self.mean_strain is None else self.mean_strain.copy()
        infos, t, h, cuts = [], 0.0, 1.0 / n_inc, 0
        self.dt = float(dt)
        kw["max_cutbacks"] = 0                               # cut-backs happen here, with the time
        while t < 1.0 - 1e-12:
            h = min(h, 1.0 - t)
            s = t + h
            for a, b, c in zip((self.u_bc_target, self.f_ext_target, self.eig_target), (u0, f0, e0), targets):
                a[...] = b + s * (c - b)
            if m0 is not None:
                self.mean_strain = m0 + s * (self._mean_target - m0)
            self._frac = h
            keep = self.u.copy()
            try:
                infos.append(super().solve(n_inc=1, **kw))
            except RuntimeError:
                self.u = keep
                cuts += 1
                if cuts > 8:
                    raise
                h *= 0.5
                continue
            t = s
        self.cutbacks = cuts
        return infos

    def save_state(self):
        return dict(base=super().save_state(), slip=self.slip.copy(), f=self.f.copy(), rate=self._rate.copy())

    def load_state(self, state):
        super().load_state(state["base"])
        self._sig0[...] = self.sig
        self.slip[...], self.f[...], self._rate[...] = state["slip"], state["f"], state["rate"]

    # ---------------------------------------------------------------- results
    def hcp_fraction(self):
        """Total HCP fraction, (n_elements, n_qp)."""
        return self.f.sum(-1)

    def hcp_planes(self):
        """HCP fraction on each of the four {111} planes, (n_elements, n_qp, 4)."""
        return self.f.reshape(self.f.shape[:-1] + (4, 3)).sum(-1)
