"""Contact for the large-strain solver: crack faces, folding walls and the press plates.

Broken elements
    A crack has no width, but taking an element out leaves a gap of one element. So a broken element stays and keeps its resistance
    to losing volume, and nothing else: no tension, no shear, no friction. Its pressure acts on pairs of opposite faces
    with equal and opposite forces, and only if both are held: by metal, an end plane or a row of broken elements that ends at one. The volume counted is the one swept by these faces, so the
    pressure gives back no more work than was put in. Face forces are exact integrals,
    finite however the element is distorted. A weak drag between its corners keeps loose ones from flying off; it vanishes when
    the part is pressed slowly. When it has been smeared out to several times its first
    face area it is dropped.
Walls
    The outer faces of whole elements press on each other when they face each other and overlap. Force: overlap times a stiffness,
    shared with the faces opposite by a weight that fades with the sideways distance, so that faces need not line up. It acts on
    both faces alike, so momentum is kept. Faces that overlap already when they come to face each other are not pushed apart, only
    kept from sinking deeper; otherwise such a meeting would add energy. No friction.
Plates
    Nodes cannot move past the two end planes.

Pressures are limited to the hardness of the metal, three times its largest flow stress: more than that squeezes it out of the way."""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree


@lru_cache(maxsize=1)
def _kernels():
    import numba as nb

    @nb.njit(cache=True, parallel=True)
    def bags(which, X, u, v, drag, dt, cells, local, held, h, K, visc, most, lnJ, fe, worst):
        """Pressure of broken elements on those of their faces that are ``held``. ``worst`` gets their stiffness over that of
        the undeformed one, inf: to be dropped."""
        gp = 0.5 / np.sqrt(3.0)
        for m in nb.prange(len(which)):
            e = which[m]
            x = np.empty((8, 3))
            for i in range(3):
                mean = 0.0
                for a in range(8):
                    x[a, i] = X[cells[e, a], i] + u[cells[e, a], i]
                    mean += 0.125 * x[a, i]
                for a in range(8):
                    x[a, i] -= mean
            full = np.zeros((8, 3))              # dV/dx = integral of N n dA over the faces
            push = np.zeros((8, 3))              # of pairs of opposite held faces
            side = np.zeros((6, 3))              # area vectors of the faces
            V = 0.0
            for s in range(6):
                a, b, c, d = local[s]
                for q in range(4):
                    r, t = (-gp if q < 2 else gp), (-gp if q % 2 == 0 else gp)
                    N = ((0.5 - r) * (0.5 - t), (0.5 + r) * (0.5 - t), (0.5 + r) * (0.5 + t), (0.5 - r) * (0.5 + t))
                    y, R, T = np.empty(3), np.empty(3), np.empty(3)
                    for i in range(3):
                        y[i] = N[0] * x[a, i] + N[1] * x[b, i] + N[2] * x[c, i] + N[3] * x[d, i]
                        R[i] = (0.5 - t) * (x[b, i] - x[a, i]) + (0.5 + t) * (x[c, i] - x[d, i])
                        T[i] = (0.5 - r) * (x[d, i] - x[a, i]) + (0.5 + r) * (x[c, i] - x[b, i])
                    n = (0.25 * (R[1] * T[2] - R[2] * T[1]), 0.25 * (R[2] * T[0] - R[0] * T[2]), 0.25 * (R[0] * T[1] - R[1] * T[0]))
                    V += (y[0] * n[0] + y[1] * n[1] + y[2] * n[2]) / 3.0
                    for i in range(3):
                        side[s, i] += n[i]
                        for k in range(4):
                            full[local[s, k], i] += N[k] * n[i]
            for s in range(0, 6, 2):             # the two faces of a pair get equal and opposite forces
                if held[e, s // 2]:
                    for i in range(3):
                        n_i = 0.125 * (side[s, i] - side[s + 1, i])
                        for k in range(4):
                            push[local[s, k], i] += n_i
                            push[local[s + 1, k], i] -= n_i
            J = V / h ** 3
            if not J > 0.05:
                worst[e] = np.inf
                fe[e] = 0.0
                continue
            swept = 0.0                          # volume change made by the held faces alone, so that p dV is the work done on them
            for a in range(8):
                for i in range(3):
                    swept += push[a, i] * v[cells[e, a], i] * dt
            before = np.exp(lnJ[e])
            l = np.log(max(before + swept / h ** 3, 0.5 * before))
            p = 0.0
            if l < 0.0:
                p = K * l / np.exp(l)
                if p < -most:                    # crushed for good
                    l = -most / K
                    p = -most
                elif dt > 0:
                    p = min(max(p + visc * swept / h ** 3 / dt, -most), 0.0)
            lnJ[e] = l
            g2 = 0.0
            mean_v = np.zeros(3)
            for a in range(8):
                for i in range(3):
                    mean_v[i] += 0.125 * v[cells[e, a], i]
            for a in range(8):
                for i in range(3):
                    fe[e, a, i] = p * push[a, i] + drag * (v[cells[e, a], i] - mean_v[i])
                    g2 += full[a, i] ** 2
            worst[e] = g2 / (1.5 * h ** 4) if l < 0.05 else 1.0

    @nb.njit(cache=True, parallel=True)
    def geometry(faces, X, u, centre, normal, area):
        for f in nb.prange(len(faces)):
            a, b, c, d = faces[f]
            p = np.empty(3)
            q = np.empty(3)
            for i in range(3):
                xa, xb, xc, xd = X[a, i] + u[a, i], X[b, i] + u[b, i], X[c, i] + u[c, i], X[d, i] + u[d, i]
                centre[f, i] = 0.25 * (xa + xb + xc + xd)
                p[i], q[i] = xc - xa, xd - xb
            n0, n1, n2 = p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]
            s = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2) + 1e-300
            area[f] = 0.5 * s
            normal[f, 0], normal[f, 1], normal[f, 2] = n0 / s, n1 / s, n2 / s

    @nb.njit(cache=True)
    def press(pairs, rest, faces, centre, normal, area, v, h, k, c, most, deepest, out):
        """Adds the contact forces to ``out`` (nn, 3). ``rest``: overlap a pair had when it met, nan if it does not face each other now.
        Returns the number of touching pairs and the largest overlap."""
        count, worst = 0, 0.0
        for m in range(len(pairs)):
            a, b = pairs[m]
            d0, d1, d2 = centre[b, 0] - centre[a, 0], centre[b, 1] - centre[a, 1], centre[b, 2] - centre[a, 2]
            n0, n1, n2 = normal[a, 0] - normal[b, 0], normal[a, 1] - normal[b, 1], normal[a, 2] - normal[b, 2]
            s = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
            if s < 1.7320508:                    # normals less than 120 degrees apart
                rest[m] = np.nan
                continue
            n0, n1, n2 = n0 / s, n1 / s, n2 / s
            gap = d0 * n0 + d1 * n1 + d2 * n2
            A = min(0.5 * (area[a] + area[b]), 4.0 * h * h)
            r = np.sqrt(max(d0 * d0 + d1 * d1 + d2 * d2 - gap * gap, 0.0) / A)
            if r >= 1.0 or gap < -deepest:
                rest[m] = np.nan
                continue
            if rest[m] != rest[m] or gap > rest[m]:
                rest[m] = min(gap, 0.0)          # only further overlap is resisted
            gap -= rest[m]
            if gap >= 0.0:
                continue
            fa, fb = faces[a], faces[b]
            rate = 0.0                           # of the gap
            for i in range(4):
                rate += 0.25 * ((v[fb[i], 0] - v[fa[i], 0]) * n0 + (v[fb[i], 1] - v[fa[i], 1]) * n1 + (v[fb[i], 2] - v[fa[i], 2]) * n2)
            p = min(max(-k * gap / h - c * rate, 0.0), most) * A * (1.0 - r) * 0.25
            for i in range(4):
                out[fa[i], 0] -= p * n0
                out[fa[i], 1] -= p * n1
                out[fa[i], 2] -= p * n2
                out[fb[i], 0] += p * n0
                out[fb[i], 1] += p * n1
                out[fb[i], 2] += p * n2
            count += 1
            worst = max(worst, -gap)
        return count, worst

    @nb.njit(cache=True, parallel=True)
    def plates(X, u, v, ends, minv, axis, lo, hi, vlo, vhi, k, c, out):
        """Keeps nodes between the planes ``lo`` and ``hi``. Returns the push on each plate."""
        p0 = p1 = 0.0
        for n in nb.prange(len(u)):
            if ends[n] or minv[n] == 0.0:
                continue
            z = X[n, axis] + u[n, axis]
            if z < lo:
                f = max(k * (lo - z) - c * (v[n, axis] - vlo), 0.0)
                out[n, axis] += f
                p0 += f
            elif z > hi:
                f = max(k * (z - hi) + c * (v[n, axis] - vhi), 0.0)
                out[n, axis] -= f
                p1 += f
        return p0, p1

    @nb.njit(cache=True, parallel=True)
    def moved(u, old, minv):
        m = 0.0
        for n in nb.prange(len(u)):
            if minv[n] > 0.0:
                m = max(m, (u[n, 0] - old[n, 0]) ** 2 + (u[n, 1] - old[n, 1]) ** 2 + (u[n, 2] - old[n, 2]) ** 2)
        return m

    return SimpleNamespace(bags=bags, geometry=geometry, press=press, plates=plates, moved=moved)


def element_faces(points, cells):
    """(6, 4) corners of the faces, counter-clockwise seen from outside, and (ne, 6) the element behind each face or -1."""
    x = points[cells[0]] - points[cells[0]].mean(axis=0)
    local = []
    for axis in range(3):
        for side in (-1, 1):
            c = np.flatnonzero(x[:, axis] * side > 0)
            i, j = (axis + 1) % 3, (axis + 2) % 3
            local.append(c[np.argsort(side * np.arctan2(x[c, j], x[c, i]))])
    local = np.array(local, np.int64)
    faces = cells[:, local]
    key = np.sort(faces.reshape(-1, 4), axis=1)
    order = np.lexsort(key.T[::-1])
    same = np.flatnonzero((key[order][1:] == key[order][:-1]).all(axis=1))
    behind = np.full(len(key), -1, np.int64)
    one, two = order[same], order[same + 1]
    behind[one], behind[two] = two // 6, one // 6
    return local, behind.reshape(-1, 6)


class Contact:
    """Contact forces of a :class:`~tpmsfem.fem.large_strain.LargeStrainModel`, which creates and calls it.

    ``stiffness``: pressure per relative overlap, over the stiffness of the metal squeezed without widening; ``damping``: share of the critical
    one. ``deepest``: larger overlaps, in voxels, are taken for the far side of a thin wall."""

    def __init__(self, model, stiffness: float = 0.5, damping: float = 0.1, deepest: float = 0.45):
        m, self.model = model.material, model
        M = m.bulk + 4.0 * m.mu / 3.0
        self.k, self.deepest = stiffness * M, deepest * model.h
        self.c = damping * 2.0 * np.sqrt(stiffness * M * m.density)          # pressure per speed: faces carry density x h
        self.most = 3.0 * float(model._tab[1].max())                         # MPa
        self.drag = m.density * model._w / (50.0 * model._dt0)               # N per mm/s: loose corners slow down within 50 steps
        self._local, self._behind = element_faces(model.mesh.points, model._cells)
        self.force = np.zeros((model.nn, 3))
        self.touching, self.overlap, self.searches = 0, 0.0, 0
        self.push = np.zeros(2)                                              # of the part on the two plates
        self._margin = 0.5 * model.h
        self._old, self._next = None, 0
        self._keys, self.rest = np.zeros(0, np.int64), np.zeros(0)
        self.renew()

    def renew(self):
        """Call when elements have broken: other faces are outside now."""
        self._remember()
        M = self.model
        live = M.active_host
        self.broken = np.flatnonzero(M.broken)
        if len(self.broken):
            b = self._behind[self.broken].reshape(-1, 3, 2)                  # the two neighbours along each axis
            firm = ((b >= 0) & live[b]) | (M.ends[M._cells[self.broken][:, self._local]] > 0).all(axis=2).reshape(-1, 3, 2)
            number = np.full(M.ne + 1, -1)
            number[self.broken] = np.arange(len(self.broken))
            b = number[b]
            held = (firm | (b >= 0)).all(axis=2)
            while True:                                                      # a broken neighbour holds only if it is held itself
                new = held & (firm | ((b >= 0) & held[b, np.arange(3)[None, :, None]])).all(axis=2)
                if (new == held).all():
                    break
                held = new
            self._held = np.zeros((M.ne, 3), bool)
            self._held[self.broken] = held
        out = live[:, None] & ~((self._behind >= 0) & live[self._behind])
        self.faces = M._cells[np.nonzero(out)[0][:, None], self._local[np.nonzero(out)[1]]]
        self.owner = np.nonzero(out)[0]
        self.label = np.flatnonzero(out.ravel())                             # number of the face, the same for the whole run
        n = len(self.faces)
        self._geo = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
        self._old = None

    def _remember(self):
        order = np.argsort(self._keys)
        self._known = self._keys[order], self.rest[order]

    def _search(self):
        self._remember()
        centre, normal, _ = self._geo
        M, h = self.model, self.model.h
        pairs = cKDTree(centre).query_pairs(2.05 * h + self._margin, output_type="ndarray") if len(centre) else np.zeros((0, 2), np.int64)
        a, b = pairs[:, 0], pairs[:, 1]
        keep = ((normal[a] * normal[b]).sum(axis=1) < -0.3) & (self.owner[a] != self.owner[b])
        gap = ((centre[b] - centre[a]) * (normal[a] - normal[b])).sum(axis=1) / 2.0
        self.pairs = pairs[keep & (gap < 1.5 * self._margin) & (gap > -self.deepest - 1.5 * self._margin)].astype(np.int64)
        rest = np.full(len(self.pairs), np.nan)
        key = np.sort(self.label[self.pairs], axis=1) @ np.array([6 * M.ne, 1])
        if len(self._known[0]) and len(key):                                 # pairs that met before keep their rest overlap
            at = np.minimum(np.searchsorted(self._known[0], key), len(self._known[0]) - 1)
            old = self._known[0][at] == key
            rest[old] = self._known[1][at[old]]
        self._keys, self.rest = key, rest
        self._old = M.u.copy()
        self.searches += 1

    def pressures(self, dt):
        """Forces of the broken elements; returns their largest stiffness over that of an undeformed one."""
        M, b = self.model, self.broken
        if not len(b):
            return 1.0
        _kernels().bags(b, M.mesh.points, M.u, M.v, self.drag, dt, M._cells, self._local, self._held, M.h, M.material.bulk, M._visc, self.most, M._lnJ, M._fe, M._steep)
        return M._steep[b].max()

    def update(self):
        """Contact forces on the nodes at the present positions, in ``force``."""
        M, kern = self.model, _kernels()
        X = M.mesh.points
        kern.geometry(self.faces, X, M.u, *self._geo)
        if self._old is None or (M.steps >= self._next and kern.moved(M.u, self._old, M._minv) > (0.5 * self._margin) ** 2):
            self._search()
            self._next = M.steps + 20
        self.force[:] = 0.0
        self.touching, overlap = kern.press(self.pairs, self.rest, self.faces, *self._geo, M.v, M.h, self.k, self.c, self.most, self.deepest, self.force)
        self.overlap = max(self.overlap, overlap / M.h)
        a = M.axis
        low, high = np.flatnonzero(M.ends == 1)[:1], np.flatnonzero(M.ends == 2)[:1]
        if len(low) and len(high):
            i, j = low[0], high[0]
            self.push[:] = kern.plates(X, M.u, M.v, M.ends, M._minv, a, X[i, a] + M.u[i, a], X[j, a] + M.u[j, a], M.v[i, a], M.v[j, a],
                                       self.k * M.h, self.c * M.h ** 2, self.force)
