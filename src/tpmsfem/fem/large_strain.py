"""Large shape changes: an explicit finite-element solver for voxel meshes.

:class:`~tpmsfem.fem.model.SolidModel` assumes small shape changes and is the one to use for stiffness, yield and residual stress.
This solver follows a part far beyond that: bars that neck, walls that fold, pieces that break off. It shares the mesh, the
hardening tables and the fracture laws with ``SolidModel``, but no mechanics code.

Method
------
* **Total Lagrangian**: every element is a cube at the start, so one set of shape-function gradients serves all of them.
  Forces come from the first Piola-Kirchhoff stress, 2 x 2 x 2 points per element, no hourglass control.
* **Metal**: multiplicative split ``F = Fe Fp``, neo-Hookean in the volume-preserving part, J2 flow with radial return
  (Simo & Hughes, Computational Inelasticity, ch. 9). The stored state is ``Cp^-1``, which a rotation leaves unchanged.
  The hardening table gives the Cauchy flow stress over the logarithmic plastic strain.
* **Volume**: one pressure per element from its mean volume change, ``U = K/2 (ln J)^2``, so plastic flow does not lock.
* **Time**: central differences with a lumped mass. The step follows from the largest eigenvalue of one element and from
  how far elements are squeezed. Nothing has to converge, so breaking parts cannot stall the run.

Loads are applied faster than in a test, so inertia must be shown to be small: compare the two ends of the part, look at the
kinetic energy, and repeat a run at a quarter of the speed. No contact yet: walls pass through each other.

Units: mm, t, s, N, MPa. Needs numba (``pip install tpmsfem[fast]``).
"""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from typing import Optional

import numpy as np

from .contact import Contact
from .elements import HEX_NAT
from .materials import Material

G = 1.0 / np.sqrt(3.0)


def reference_gradients(h: float) -> np.ndarray:
    """Shape-function gradients of a cube of edge ``h`` at its 8 points, (point, node, axis)."""
    xi = HEX_NAT * G
    t = 1.0 + xi[:, None, :] * HEX_NAT[None, :, :]
    g = np.empty((8, 8, 3))
    for d in range(3):
        a, b = (d + 1) % 3, (d + 2) % 3
        g[..., d] = 0.125 * HEX_NAT[None, :, d] * t[..., a] * t[..., b] * 2.0 / h
    return g


def element_frequency(material: Material, rho: float, h: float) -> float:
    """Largest eigenfrequency of a free elastic cube with a lumped mass [rad/s]; no mesh of such cubes has a higher one."""
    g = reference_gradients(h)
    w, mu, K = h ** 3 / 8.0, material.mu, material.bulk
    k = np.zeros((24, 24))
    for q in range(8):
        b = np.zeros((6, 24))
        for a in range(8):
            x, y, z = g[q, a]
            b[:, 3 * a:3 * a + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
        c = np.diag([2 * mu] * 3 + [mu] * 3)
        c[:3, :3] -= 2.0 * mu / 3.0
        k += w * b.T @ c @ b
    vol = g.mean(axis=0).ravel()                 # one mean volume change per element
    k += K * h ** 3 * np.outer(vol, vol)
    return float(np.sqrt(np.linalg.eigvalsh(k)[-1] / (rho * h ** 3 / 8.0)))


@lru_cache(maxsize=1)
def _kernels():
    try:
        import numba as nb
    except ImportError as err:                   # pragma: no cover
        raise ImportError("the large-strain solver needs numba: pip install tpmsfem[fast]") from err

    @nb.njit(cache=True, fastmath=False, inline="always")
    def flow(a, ep, sy, tail):
        """Flow stress and slope at plastic strain ``a``, and the plastic strain where this slope ends."""
        n = len(ep)
        if a >= ep[n - 1]:
            return sy[n - 1] + tail * (a - ep[n - 1]), tail, np.inf
        i = 0
        while a >= ep[i + 1]:
            i += 1
        s = (sy[i + 1] - sy[i]) / (ep[i + 1] - ep[i])
        return sy[i] + s * (a - ep[i]), s, ep[i + 1]

    @nb.njit(cache=True, parallel=True)
    def forces(u, v, dt, cells, alive, g, w, mu, K, visc, ep, sy, tail, Cpi, alpha, lnJ, fe, sig, keep_sig, worst, intact):
        """Nodal forces of every element; updates the plastic state. Returns the largest squared gradient ratio and the
        number of elements turned inside out."""
        ne = len(cells)
        worst[:] = 1.0
        bad = np.zeros(ne, np.int64)
        r23 = np.sqrt(2.0 / 3.0)
        gt = np.ascontiguousarray(g.transpose(0, 2, 1))
        for e in nb.prange(ne):
            if not alive[e]:
                continue
            U = np.empty((3, 8))
            for a in range(8):
                n = cells[e, a]
                U[0, a], U[1, a], U[2, a] = u[n, 0], u[n, 1], u[n, 2]
            F = np.empty((8, 3, 3))
            H = np.empty((8, 3, 3))              # F^-T
            Jq = np.empty(8)
            Jm = 0.0
            for q in range(8):
                for i in range(3):
                    for j in range(3):
                        F[q, i, j] = (1.0 if i == j else 0.0) + (
                            U[i, 0] * gt[q, j, 0] + U[i, 1] * gt[q, j, 1] + U[i, 2] * gt[q, j, 2] + U[i, 3] * gt[q, j, 3]
                            + U[i, 4] * gt[q, j, 4] + U[i, 5] * gt[q, j, 5] + U[i, 6] * gt[q, j, 6] + U[i, 7] * gt[q, j, 7])
                f = F[q]
                c00 = f[1, 1] * f[2, 2] - f[1, 2] * f[2, 1]
                c01 = f[1, 2] * f[2, 0] - f[1, 0] * f[2, 2]
                c02 = f[1, 0] * f[2, 1] - f[1, 1] * f[2, 0]
                J = f[0, 0] * c00 + f[0, 1] * c01 + f[0, 2] * c02
                if not J > 1e-3:
                    bad[e] = 1
                    break
                H[q, 0, 0] = c00 / J
                H[q, 0, 1] = c01 / J
                H[q, 0, 2] = c02 / J
                H[q, 1, 0] = (f[0, 2] * f[2, 1] - f[0, 1] * f[2, 2]) / J
                H[q, 1, 1] = (f[0, 0] * f[2, 2] - f[0, 2] * f[2, 0]) / J
                H[q, 1, 2] = (f[0, 1] * f[2, 0] - f[0, 0] * f[2, 1]) / J
                H[q, 2, 0] = (f[0, 1] * f[1, 2] - f[0, 2] * f[1, 1]) / J
                H[q, 2, 1] = (f[0, 2] * f[1, 0] - f[0, 0] * f[1, 2]) / J
                H[q, 2, 2] = (f[0, 0] * f[1, 1] - f[0, 1] * f[1, 0]) / J
                Jq[q] = J
                Jm += 0.125 * J
            if bad[e]:
                worst[e] = np.inf
                continue
            l = np.log(Jm)
            p = K * l / Jm + (visc * (l - lnJ[e]) / dt if dt > 0 else 0.0)        # Cauchy pressure (+ tension), bulk viscosity
            lnJ[e] = l
            for a in range(8):
                for i in range(3):
                    fe[e, a, i] = 0.0
            m2 = 0.0
            b = np.empty((3, 3))
            A = np.empty((3, 3))
            for q in range(8):
                f, hq, J = F[q], H[q], Jq[q]
                c = 1.0 / np.cbrt(J) ** 2
                C0, C1, C2, C3, C4, C5 = (Cpi[e, q, 0], Cpi[e, q, 1], Cpi[e, q, 2], Cpi[e, q, 3], Cpi[e, q, 4], Cpi[e, q, 5])
                for i in range(3):               # A = F Cp^-1,  b = J^-2/3 A F^T
                    A[i, 0] = f[i, 0] * C0 + f[i, 1] * C3 + f[i, 2] * C5
                    A[i, 1] = f[i, 0] * C3 + f[i, 1] * C1 + f[i, 2] * C4
                    A[i, 2] = f[i, 0] * C5 + f[i, 1] * C4 + f[i, 2] * C2
                for i in range(3):
                    for j in range(i + 1):
                        b[i, j] = c * (A[i, 0] * f[j, 0] + A[i, 1] * f[j, 1] + A[i, 2] * f[j, 2])
                        b[j, i] = b[i, j]
                t = (b[0, 0] + b[1, 1] + b[2, 2]) / 3.0
                s00, s11, s22 = mu * (b[0, 0] - t), mu * (b[1, 1] - t), mu * (b[2, 2] - t)
                s01, s12, s02 = mu * b[0, 1], mu * b[1, 2], mu * b[0, 2]
                norm = np.sqrt(s00 ** 2 + s11 ** 2 + s22 ** 2 + 2.0 * (s01 ** 2 + s12 ** 2 + s02 ** 2))
                al = alpha[e, q]
                y, slope, end = flow(al, ep, sy, tail)
                if norm > r23 * y * J:           # Kirchhoff stress against J x Cauchy flow stress
                    mb = mu * t
                    a1 = al
                    while True:                  # exact return on a curve of straight pieces
                        # norm - sqrt(6) mb (x - al) = sqrt(2/3) J (y + slope (x - a1))
                        x = a1 + (norm - np.sqrt(6.0) * mb * (a1 - al) - r23 * J * y) / (np.sqrt(6.0) * mb + r23 * J * slope)
                        if x <= end:
                            break
                        a1 = end
                        y, slope, end = flow(a1, ep, sy, tail)
                    k = r23 * J * (y + slope * (x - a1)) / norm
                    s00, s11, s22, s01, s12, s02 = k * s00, k * s11, k * s22, k * s01, k * s12, k * s02
                    alpha[e, q] = x
                    # elastic strain left: deviator from the stress, trace such that det = 1 (plastic flow keeps the volume)
                    d00, d11, d22, d01, d12, d02 = s00 / mu, s11 / mu, s22 / mu, s01 / mu, s12 / mu, s02 / mu
                    J2 = 0.5 * (d00 ** 2 + d11 ** 2 + d22 ** 2) + d01 ** 2 + d12 ** 2 + d02 ** 2
                    J3 = (d00 * (d11 * d22 - d12 ** 2) - d01 * (d01 * d22 - d12 * d02) + d02 * (d01 * d12 - d11 * d02))
                    for _ in range(4):
                        t -= (t ** 3 - J2 * t + J3 - 1.0) / (3.0 * t * t - J2)
                    b00, b11, b22 = d00 + t, d11 + t, d22 + t
                    # Cp^-1 = J^2/3 F^-1 b F^-T,  hq = F^-T
                    for i in range(3):
                        A[0, i] = b00 * hq[0, i] + d01 * hq[1, i] + d02 * hq[2, i]
                        A[1, i] = d01 * hq[0, i] + b11 * hq[1, i] + d12 * hq[2, i]
                        A[2, i] = d02 * hq[0, i] + d12 * hq[1, i] + b22 * hq[2, i]
                    ic = 1.0 / c
                    Cpi[e, q, 0] = ic * (hq[0, 0] * A[0, 0] + hq[1, 0] * A[1, 0] + hq[2, 0] * A[2, 0])
                    Cpi[e, q, 1] = ic * (hq[0, 1] * A[0, 1] + hq[1, 1] * A[1, 1] + hq[2, 1] * A[2, 1])
                    Cpi[e, q, 2] = ic * (hq[0, 2] * A[0, 2] + hq[1, 2] * A[1, 2] + hq[2, 2] * A[2, 2])
                    Cpi[e, q, 3] = ic * (hq[0, 0] * A[0, 1] + hq[1, 0] * A[1, 1] + hq[2, 0] * A[2, 1])
                    Cpi[e, q, 4] = ic * (hq[0, 1] * A[0, 2] + hq[1, 1] * A[1, 2] + hq[2, 1] * A[2, 2])
                    Cpi[e, q, 5] = ic * (hq[0, 0] * A[0, 2] + hq[1, 0] * A[1, 2] + hq[2, 0] * A[2, 2])
                if keep_sig:
                    sig[e, q, 0], sig[e, q, 1], sig[e, q, 2] = s00 / J + p, s11 / J + p, s22 / J + p
                    sig[e, q, 3], sig[e, q, 4], sig[e, q, 5] = s01 / J, s12 / J, s02 / J
                left = intact[e]                 # share of its strength after damage; pressure is not reduced
                if left < 1.0:
                    s00, s11, s22, s01, s12, s02 = left * s00, left * s11, left * s22, left * s01, left * s12, left * s02
                pj = (p * left if p > 0.0 else p) * J
                s00 += pj
                s11 += pj
                s22 += pj
                for j in range(3):               # P = tau F^-T, force = P grad N dV
                    A[0, j] = s00 * hq[0, j] + s01 * hq[1, j] + s02 * hq[2, j]
                    A[1, j] = s01 * hq[0, j] + s11 * hq[1, j] + s12 * hq[2, j]
                    A[2, j] = s02 * hq[0, j] + s12 * hq[1, j] + s22 * hq[2, j]
                for a in range(8):
                    for i in range(3):
                        fe[e, a, i] += w * (A[i, 0] * g[q, a, 0] + A[i, 1] * g[q, a, 1] + A[i, 2] * g[q, a, 2])
                # largest row sum of F^-1 F^-T: how much steeper gradients are than in the cube
                for i in range(3):
                    r = 0.0
                    for j in range(3):
                        r += abs(hq[0, i] * hq[0, j] + hq[1, i] * hq[1, j] + hq[2, i] * hq[2, j])
                    m2 = max(m2, r)
            worst[e] = m2
        return worst.max(), bad.sum()

    @nb.njit(cache=True, parallel=True)
    def move(u, v, dt_u, dt_v, minv, fe, n2e, fixed, target, top, axis, extra):
        """One step: nodal forces (``extra``: outer ones, may be empty), accelerations, velocities, displacements. Returns the pull on the two end faces, the
        kinetic energy and the work of the internal forces over the step."""
        nn = len(u)
        r0 = r1 = ke = wi = 0.0
        for n in nb.prange(nn):
            mi = minv[n]
            if mi == 0.0:
                continue
            f0 = f1 = f2 = 0.0
            for k in range(8):
                j = n2e[n, k]
                if j < 0:
                    break
                f0 += fe[j // 8, j % 8, 0]
                f1 += fe[j // 8, j % 8, 1]
                f2 += fe[j // 8, j % 8, 2]
            if len(extra):
                f0 -= extra[n, 0]
                f1 -= extra[n, 1]
                f2 -= extra[n, 2]
            fn = (f0, f1, f2)
            if top[n] == 1:
                r0 -= fn[axis]
            elif top[n] == 2:
                r1 += fn[axis]
            for i in range(3):
                old = v[n, i]
                new = target[n, i] if fixed[n, i] else old - dt_v * minv[n] * fn[i]
                v[n, i] = new
                u[n, i] += dt_u * new
                ke += 0.125 * (old + new) ** 2 / mi
                wi += 0.5 * (old + new) * fn[i] * dt_v
        return r0, r1, ke, wi

    return SimpleNamespace(forces=forces, move=move)


class LargeStrainModel:
    """A voxel mesh of one metal that may change shape by any amount.

    ``plastic_strain()``, ``stress()``, ``ne``, ``plastic``, ``active_host`` and ``deactivate()`` are those of ``SolidModel``, so that
    :class:`~tpmsfem.fem.fracture.Damage` works with either.

    Explicit steps are as short as the most distorted element demands. Elements that demand less than ``1 / slowest`` of the first
    step get extra mass instead (``added_mass``: share of the part's mass; inertia is small anyway, and the share should be too).
    ``contact``: crack faces, walls and end planes press on each other, see :mod:`~tpmsfem.fem.contact`; a broken element is dropped
    when it is smeared out so far that it is ``smeared`` times as stiff as a cube.
    An element thinner than about ``thinnest`` of its first size is taken out, because it would slow down the whole run; ``crushed``
    counts them. With contact, elements hit so hard that they turn inside out are taken out too (``inverted``), up to 1 % of all."""

    def __init__(self, mesh, material: Material, *, bulk_viscosity: float = 0.06, safety: float = 0.9, thinnest: float = 0.15,
                 slowest: float = 1.6, contact: bool = False, smeared: float = 16.0):
        if not mesh.is_voxel or any(mesh.meta.get("periodic", ())):
            raise ValueError("the large-strain solver takes voxel meshes without periodic faces")
        if material.density <= 0:
            raise ValueError("an explicit solver needs the density [t/mm^3]")
        self.mesh, self.material = mesh, material
        self.h = float(mesh.meta["voxel_size"])
        self.ne, self.nn = mesh.n_cells, mesh.n_points
        self.plastic = material.is_plastic
        tab = material.flow_table()
        self._tab = tab.eps_p.astype(float), tab.sigma[0].astype(float), float(tab.tail_slope)
        self._g, self._w = reference_gradients(self.h), self.h ** 3 / 8.0
        self._cells = mesh.cells.astype(np.int64)
        self.u = np.zeros((self.nn, 3))
        self.v = np.zeros((self.nn, 3))
        self._Cpi = np.zeros((self.ne, 8, 6))
        self._Cpi[:, :, :3] = 1.0
        self._alpha = np.zeros((self.ne, 8))
        self._lnJ = np.zeros(self.ne)
        self._fe = np.zeros((self.ne, 8, 3))
        self._steep = np.ones(self.ne)               # squared gradient ratio of every element
        self._sig = np.zeros((self.ne, 8, 6))
        self.active_host = np.ones(self.ne, bool)
        self.intact = np.ones(self.ne)                    # strength left, set by a damage law; stress() gives that of the metal between cracks
        self.fixed = np.zeros((self.nn, 3), bool)
        self.velocity = np.zeros((self.nn, 3))
        self.ends = np.zeros(self.nn, np.int64)           # 1 and 2: the faces whose pull is recorded
        # node -> (element, corner), filled from the left
        flat = self._cells.ravel()
        order = np.argsort(flat, kind="stable")
        first = np.searchsorted(flat[order], np.arange(self.nn))
        self._n2e = np.full((self.nn, 8), -1, np.int64)
        self._n2e[flat[order], np.arange(len(flat)) - first[flat[order]]] = order
        c_d = np.sqrt((material.bulk + 4.0 * material.mu / 3.0) / material.density)
        self._visc = bulk_viscosity * material.density * c_d * self.h
        # the viscosity lowers the stable step: sqrt(1 + b^2) - b
        self._dt0 = safety * 2.0 / element_frequency(material, material.density, self.h) * (
            np.sqrt(1.0 + bulk_viscosity ** 2) - bulk_viscosity)
        self._squeeze, self._dt_old = 1.0, 0.0
        self.thinnest, self.crushed, self.inverted = thinnest, 0, 0
        self.slowest, self._heavier = slowest, np.ones(self.ne)
        self.time, self.steps, self.kinetic, self.internal_work = 0.0, 0, 0.0, 0.0
        self.axis = 2
        self.broken = np.zeros(self.ne, bool)             # broken, but still carrying pressure
        self.smeared = smeared
        self._set_mass()
        self.contact = Contact(self) if contact else None

    def _set_mass(self):
        act = self.active_host | self.broken
        m = np.bincount(self._cells[act].ravel(), np.repeat(self._heavier[act], 8), self.nn) * self.material.density * self._w
        self.added_mass = float(self._heavier[act].mean() - 1.0) if act.any() else 0.0
        self._minv = np.divide(1.0, m, out=np.zeros_like(m), where=m > 0)

    # interface shared with SolidModel ---------------------------------------
    def plastic_strain(self):
        """(None, equivalent plastic strain (ne, 8))."""
        return None, self._alpha

    def stress(self):
        """Cauchy stress (ne, 8, 6): xx, yy, zz, xy, yz, zx."""
        self._evaluate(0.0, True)
        return self._sig

    def deactivate(self, elements, keep: bool = True):
        """Break elements. With contact they go on carrying pressure, unless ``keep`` is False."""
        elements = np.asarray(elements, np.int64)
        self.broken[elements] = keep and self.contact is not None
        self.active_host[elements] = False
        self._fe[~(self.active_host | self.broken)] = 0.0
        self._sig[~self.active_host] = 0.0
        self._set_mass()
        if self.contact is not None:
            self.contact.renew()

    # time stepping ------------------------------------------------------------
    def _evaluate(self, dt, keep):
        ep, sy, tail = self._tab
        m2, bad = _kernels().forces(self.u, self.v, dt, self._cells, self.active_host, self._g, self._w, self.material.mu,
                                    self.material.bulk, self._visc, ep, sy, tail, self._Cpi, self._alpha, self._lnJ, self._fe,
                                    self._sig, keep, self._steep, self.intact)
        self.inverted += int(bad)
        if bad and (self.contact is None or self.inverted > 0.01 * self.ne):
            raise FloatingPointError(f"{bad} elements turned inside out at t = {self.time:.3e} s")
        if self.contact is not None:
            m2 = max(m2, self.contact.pressures(dt))
        self._squeeze = float(np.sqrt(m2))

    def _limit_step(self):
        """Extra mass for the few elements that would set the time step; returns how much shorter than the first it must be."""
        flat = (self.active_host & (self._steep > self.thinnest ** -2)) | (self.broken & (self._steep > self.smeared)) \
            if self._squeeze > min(1.0 / self.thinnest, np.sqrt(self.smeared)) else None
        if flat is not None and flat.any():               # crushed or sheared flat
            self.crushed += int((flat & self.active_host).sum())
            self.deactivate(np.flatnonzero(flat), keep=False)
            self._squeeze = float(np.sqrt(self._steep[self.active_host | self.broken].max(initial=1.0)))
        if self._squeeze <= self.slowest:
            return self._squeeze
        need = np.where(self.active_host | self.broken, self._steep / self.slowest ** 2, 0.0)
        if (need > self._heavier).any():
            self._heavier = np.where(need > self._heavier, 1.1 * need, self._heavier)     # 10 % ahead, so not at every step
            self._set_mass()
        return self.slowest

    def run(self, duration: float, speed=lambda t: 1.0, axis: int = 2):
        """Advance by ``duration`` [s]; prescribed nodes move with ``velocity * speed(t)``. Returns time averages of the pull on
        the two end faces (positive in tension)."""
        kern, nothing = _kernels(), np.zeros((0, 3))
        self.axis = axis
        end, pull, span = self.time + duration, np.zeros(2), 0.0
        while self.time < end * (1.0 - 1e-12):
            dt = min(self._dt0 / self._limit_step(), end - self.time)
            if end - self.time < 2.0 * dt:                # no sliver of a step at the end
                dt = 0.5 * (end - self.time) if end - self.time > dt else end - self.time
            dt_v = 0.5 * (self._dt_old + dt)
            r0, r1, self.kinetic, wi = kern.move(
                self.u, self.v, dt, dt_v, self._minv, self._fe, self._n2e, self.fixed, self.velocity * speed(self.time + 0.5 * dt),
                self.ends, axis, nothing if self.contact is None else self.contact.force)
            self.internal_work += wi
            if self.contact is not None:
                r0, r1 = r0 - self.contact.push[0], r1 - self.contact.push[1]
            pull += np.array([r0, r1]) * dt_v
            span += dt_v
            self._evaluate(dt, False)
            self.time += dt
            self._dt_old = dt
            self.steps += 1
            if self.contact is not None:
                self.contact.update()
        return pull / span


def considere(material: Material, upto: float = 0.6):
    """Load maximum of a uniform bar in tension, from the hardening curve alone: (largest load per initial area, stretch there).

    The bar keeps its shape until the load peaks, so ``load / A0 = sigma exp(-eps_p - 2 nu sigma / E)``; where that is largest,
    thinning outruns hardening and a neck starts (Considere)."""
    ep = np.linspace(0.0, upto, 600_001)
    s = material.flow_table()(ep)
    nominal = s * np.exp(-ep - 2.0 * material.nu * s / material.E)
    i = int(nominal.argmax())
    return float(nominal[i]), float(np.exp(ep[i] + s[i] / material.E) - 1.0)


def uniaxial_test(solid, h: float, material: Material, to: float, *, speed: float = 5000.0, samples: int = 100, symmetric: bool = False,
                  clamped: bool = True, area: Optional[float] = None, law=None, energy: Optional[float] = None, damage_every: int = 50, watch=None, verbose: bool = False, **options) -> dict:
    """Pull (``to > 0``) or press (``to < 0``) a voxel part along z to the overall strain ``to``.

    ``speed`` is that of the moving end [mm/s], reached smoothly over the first 0.5 % of strain. ``clamped``: the ends cannot slide
    sideways. ``symmetric``: the mask is one eighth of the part, with mirror planes at x = 0, y = 0 and z = 0; the strain is then
    that of the whole part. ``law``: a fracture law; elements whose damage reaches 1 are taken out; with a fracture ``energy`` [N/mm] they soften first, see :class:`~tpmsfem.fem.fracture.Damage`. ``watch(model)`` is called at every sample.

    Returned per sample: ``strain``; ``stress``, load per ``area`` [mm^2], by default the section of the mask's box; ``imbalance``, difference between the two ends over the peak load; ``kinetic_share`` of the internal work;
    ``cracked_share`` of the elements; ``added_mass``, see the model. Without ``contact=True`` the load is too low once walls meet."""
    from ..mesh.voxel import mask_to_mesh
    from .fracture import Damage

    solid = np.asarray(solid, bool)
    mesh = mask_to_mesh(solid, (0.0, 0.0, 0.0), h)
    model = LargeStrainModel(mesh, material, **options)
    X = mesh.points
    H = solid.shape[2] * h
    area = solid.shape[0] * solid.shape[1] * h * h if area is None else area
    bottom, top = X[:, 2] < 0.5 * h, X[:, 2] > H - 0.5 * h
    if not (bottom.any() and top.any()):
        raise ValueError("the part must touch both end faces")
    model.fixed[bottom | top, 2] = True
    model.velocity[top, 2] = np.sign(to) * speed
    if symmetric:
        model.fixed[X[:, 0] < 0.5 * h, 0] = True
        model.fixed[X[:, 1] < 0.5 * h, 1] = True
    if clamped:
        for d in (0, 1):
            model.fixed[top | (bottom & (not symmetric)), d] = True
    model.ends[bottom], model.ends[top] = 1, 2
    ramp = 0.005 * H / speed                                       # s

    def factor(t):
        x = min(t / ramp, 1.0)
        return x * x * (3.0 - 2.0 * x)

    total = abs(to) * H / speed + 0.5 * ramp
    damage = Damage(model, law, energy) if law is not None else None
    rows = []
    for k in range(samples):
        if damage is None:
            pull = model.run(total / samples, factor)
        else:
            left, pulls = total / samples, []
            bit = min(left, damage_every * model._dt0)
            n = max(int(np.ceil(left / bit)), 1)
            for _ in range(n):
                pulls.append(model.run(left / n, factor))
                damage.update()
                out = damage.cracked()
                if len(out):
                    model.deactivate(out)
            pull = np.mean(pulls, axis=0)
        e = float(model.u[top, 2].mean() / H)
        rows.append((e, pull[0] / area, pull[1] / area, model.kinetic, model.internal_work, 1.0 - model.active_host.mean(), model.added_mass))
        if watch is not None:
            watch(model)
        if verbose:
            print(f"{e:8.4f} {pull[0] / area:9.2f} {pull[1] / area:9.2f} MPa  cracked {rows[-1][5]:.5f}  {model.steps} steps", flush=True)
    r = np.array(rows)
    stress = 0.5 * (r[:, 1] + r[:, 2])
    # a sample is the mean over its interval, so it belongs to the middle of it
    mid = np.r_[0.5 * r[0, 0], 0.5 * (r[1:, 0] + r[:-1, 0])]
    return dict(strain=mid, stress=stress, imbalance=np.abs(r[:, 1] - r[:, 2]) / np.abs(stress).max(),
                kinetic_share=r[:, 3] / np.maximum(r[:, 4], 1e-300), cracked_share=r[:, 5], added_mass=r[:, 6], model=model, damage=damage)
