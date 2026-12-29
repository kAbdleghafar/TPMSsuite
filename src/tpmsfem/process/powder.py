"""Powder beds for the free-surface melt-pool model: sphere packing and voxelisation.

``rain_powder`` drops spheres one by one onto a floor (the plate or the part built so far)
and the spheres already placed. Each sphere tries several nearby landing points and keeps the
lowest resting position; that imitates rolling into pockets and gives a packing density of
about 0.5-0.6, like a spread powder layer. A recoater then removes every particle that
sticks out above the layer height.

``voxelise`` turns the spheres into cell fill levels (sub-sampled), for
:class:`tpmsfem.process.freesurface.FreeSurfaceMeltPool`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PowderBed:
    centres: np.ndarray        # (n, 3) [m]
    radii: np.ndarray          # (n,) [m]
    floor: float               # z of the floor [m]
    layer: float               # nominal layer thickness [m]
    extent: tuple              # (x0, x1, y0, y1) [m]

    @property
    def packing_density(self):
        """Particle volume / layer volume (floor to floor + layer)."""
        x0, x1, y0, y1 = self.extent
        return float((4.0 / 3.0 * np.pi * self.radii ** 3).sum() / ((x1 - x0) * (y1 - y0) * self.layer))

    def __len__(self):
        return len(self.radii)


def particle_sizes(n, d50=30e-6, sigma_ln=0.25, d_min=15e-6, d_max=45e-6, rng=None):
    """Diameters [m] from a log-normal distribution (median ``d50``, log standard deviation
    ``sigma_ln``), clipped to [d_min, d_max] by redrawing."""
    rng = np.random.default_rng(rng)
    out = np.empty(0)
    while out.size < n:
        d = d50 * np.exp(sigma_ln * rng.standard_normal(2 * n))
        out = np.r_[out, d[(d >= d_min) & (d <= d_max)]]
    return out[:n]


def heightfield_fn(surface_z, dx: float, origin=(0.0, 0.0)):
    """Bilinear interpolator ``floor_height(x, y) -> z`` [m] over a 2-D height array
    ``surface_z`` (shape ``(nx, ny)``, e.g. from ``FreeSurfaceMeltPool.surface_height()``)
    sampled at cell centres ``origin + (i + 0.5) * dx``. Ready to pass as ``floor_height``
    to :func:`rain_powder` for multi-layer topography recoating."""
    H = np.asarray(surface_z, dtype=np.float64)
    if H.ndim != 2:
        raise ValueError(f"surface_z must be 2-D, got shape {H.shape}")
    nx, ny = H.shape
    x0, y0 = float(origin[0]), float(origin[1])
    inv_dx = 1.0 / float(dx)

    def floor_height(x, y):
        fx = (x - x0) * inv_dx - 0.5
        fy = (y - y0) * inv_dx - 0.5
        i0 = int(np.floor(fx))
        j0 = int(np.floor(fy))
        tx = fx - i0
        ty = fy - j0
        if i0 < 0:
            i0, i1, tx = 0, 0, 0.0
        elif i0 >= nx - 1:
            i0, i1, tx = nx - 1, nx - 1, 0.0
        else:
            i1 = i0 + 1
        if j0 < 0:
            j0, j1, ty = 0, 0, 0.0
        elif j0 >= ny - 1:
            j0, j1, ty = ny - 1, ny - 1, 0.0
        else:
            j1 = j0 + 1
        z0 = H[i0, j0] * (1.0 - tx) + H[i1, j0] * tx
        z1 = H[i0, j1] * (1.0 - tx) + H[i1, j1] * tx
        return float(z0 * (1.0 - ty) + z1 * ty)

    return floor_height


def rain_powder(extent, floor, layer, d50=30e-6, sigma_ln=0.25, d_min=15e-6, d_max=45e-6, seed=0,
                n_try=4, reach=1.0, roll=True, floor_height=None, max_particles=200000, patience=400):
    """Spread one powder layer over ``extent = (x0, x1, y0, y1)`` [m] on a floor at height
    ``floor`` [m] (or a floor-height function ``floor_height(x, y)``), with a recoater at
    ``floor + layer``. Returns a :class:`PowderBed`."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = extent
    top = floor + layer
    cell = d_max
    nbx, nby = int(np.ceil((x1 - x0) / cell)) + 1, int(np.ceil((y1 - y0) / cell)) + 1
    grid = [[[] for _ in range(nby)] for _ in range(nbx)]
    C = np.zeros((max_particles, 3))
    R = np.zeros(max_particles)
    m = 0

    def rest_height(x, y, r):
        z = (floor_height(x, y) if floor_height is not None else floor) + r
        ix, iy = int((x - x0) / cell), int((y - y0) / cell)
        for jx in range(max(ix - 1, 0), min(ix + 2, nbx)):
            for jy in range(max(iy - 1, 0), min(iy + 2, nby)):
                for k in grid[jx][jy]:
                    dh2 = (C[k, 0] - x) ** 2 + (C[k, 1] - y) ** 2
                    s = R[k] + r
                    if dh2 < s * s:
                        z = max(z, C[k, 2] + np.sqrt(s * s - dh2))
        return z

    # particles land one at a time; one that would stick out above the recoater is swept
    # away (not placed), and spreading stops after ``patience`` such particles in a row
    dirs = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    sizes = iter(())
    misses = 0
    while m < max_particles and misses < patience:
        try:
            r = 0.5 * next(sizes)
        except StopIteration:
            sizes = iter(particle_sizes(1000, d50, sigma_ln, d_min, d_max, rng))
            continue
        xs = rng.uniform(x0 + r, x1 - r)
        ys = rng.uniform(y0 + r, y1 - r)
        best = None
        for _ in range(n_try):
            x = float(np.clip(xs + rng.uniform(-reach, reach) * r, x0 + r, x1 - r))
            y = float(np.clip(ys + rng.uniform(-reach, reach) * r, y0 + r, y1 - r))
            z = rest_height(x, y, r)
            if best is None or z < best[2]:
                best = (x, y, z)
        x, y, z = best
        if roll:                                       # roll downhill into a pocket
            step = 0.3 * r
            while step > 0.02 * r and z + r > (floor if floor_height is None else floor_height(x, y)) + r + 1e-12:
                moved = False
                for ang in dirs:
                    xn = float(np.clip(x + step * np.cos(ang), x0 + r, x1 - r))
                    yn = float(np.clip(y + step * np.sin(ang), y0 + r, y1 - r))
                    zn = rest_height(xn, yn, r)
                    if zn < z - 1e-12:
                        x, y, z, moved = xn, yn, zn, True
                        break
                if not moved:
                    step *= 0.5
        if z + r > top + 1e-12:
            misses += 1
            continue
        misses = 0
        C[m] = (x, y, z)
        R[m] = r
        grid[int((x - x0) / cell)][int((y - y0) / cell)].append(m)
        m += 1
    return PowderBed(C[:m].copy(), R[:m].copy(), floor, layer, extent)


def voxelise(bed: PowderBed, dx, shape, origin=(0.0, 0.0, 0.0), sub: int = 3, labels: bool = False):
    """Fill level of each cell (``shape``, cell size ``dx``, cell (0,0,0) starting at
    ``origin``) covered by the particles, from ``sub**3`` sample points per cell.

    ``labels=True`` also returns the particle of each cell (int32, the particle covering most
    of the cell; -1 where none), for the contact conductance of
    ``FreeSurfaceMeltPool.set_powder``."""
    fill = np.zeros(shape)
    lab = np.full(shape, -1, np.int32) if labels else None
    best = np.zeros(shape) if labels else None
    o = np.asarray(origin, float)
    s = (np.arange(sub) + 0.5) / sub
    for p, (c, r) in enumerate(zip(bed.centres, bed.radii)):
        lo = np.maximum(np.floor((c - r - o) / dx).astype(int), 0)
        hi = np.minimum(np.ceil((c + r - o) / dx).astype(int) + 1, shape)
        if np.any(hi <= lo):
            continue
        ax = [o[a] + (np.arange(lo[a], hi[a])[:, None] + s[None, :]).ravel() * dx for a in range(3)]
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        inside = (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= r * r
        n = [hi[a] - lo[a] for a in range(3)]
        frac = inside.reshape(n[0], sub, n[1], sub, n[2], sub).mean(axis=(1, 3, 5))
        blk = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        fill[blk] += frac
        if labels:
            take = frac > best[blk]
            lab[blk][take] = p
            best[blk] = np.maximum(best[blk], frac)
    fill = np.minimum(fill, 1.0)
    return (fill, lab) if labels else fill


# ------------------------------------------------------------------ powder conduction
#
# On a grid, two particles that touch (or nearly touch: closer than about a cell) share at
# least one whole cell face of solid metal, where real particles meet at a point through a gas
# film. With the solid conductivity on every metal face, a voxelised 40 um Ti-6Al-4V layer at
# 2.5 um conducts about 0.36 of the solid; a loose metal powder bed in argon conducts of order
# 1-5 % (set by the gas and the contact spots, not by the metal). FreeSurfaceMeltPool.set_powder
# scales the faces between different particles, and between a particle and the dense metal, by
# a contact factor until the cells melt. ``contact_factor`` chooses it so that the voxelised bed
# has a target effective conductivity, computed with the heat step's own face rule.

def effective_conductivity(fill, label, contact, eps_min=0.12, axis=0):
    """Effective conductivity / solid conductivity of a block of cells along ``axis``, with
    the face rule of ``FreeSurfaceMeltPool``'s heat step: a face between two metal cells
    (fill > 0) conducts min(1, fill_a / eps_min, fill_b / eps_min), times ``contact`` where
    the cells belong to different particles or one is dense metal (label -1) and the other a
    particle. Steady state with T = 1 and 0 on the two end faces; flux through the middle."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    f = np.clip(np.asarray(fill, float) / eps_min, 0.0, 1.0)
    mt = np.asarray(fill) > 0
    lab = np.asarray(label)
    sh = f.shape
    N = f.size
    idx = np.arange(N).reshape(sh)
    rows, cols, vals = [], [], []
    diag = np.zeros(N)
    g_mid = None

    def faces(ax):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax], b[ax] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        g = np.where(mt[a] & mt[b], np.minimum(f[a], f[b]), 0.0)
        cross = (lab[a] != lab[b]) & ((lab[a] >= 0) | (lab[b] >= 0))
        return a, b, np.where(cross, contact * g, g)

    for ax in range(3):
        a, b, g = faces(ax)
        if ax == axis:
            g_mid = g
        ia, ib, gv = idx[a].ravel(), idx[b].ravel(), g.ravel()
        rows += [ia, ib]
        cols += [ib, ia]
        vals += [-gv, -gv]
        np.add.at(diag, ia, gv)
        np.add.at(diag, ib, gv)
    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
    A = A + sp.diags(diag + 1e-12)
    first = np.take(idx, 0, axis=axis).ravel()
    last = np.take(idx, sh[axis] - 1, axis=axis).ravel()
    fixed = np.zeros(N, bool)
    fixed[first] = fixed[last] = True
    T = np.zeros(N)
    T[first] = 1.0
    free = ~fixed
    T[free] = sla.spsolve(A[free][:, free].tocsc(), -(A[free][:, fixed] @ T[fixed]))
    T = T.reshape(sh)
    k = sh[axis] // 2
    sl_a = [slice(None)] * 3
    sl_b = [slice(None)] * 3
    sl_a[axis], sl_b[axis] = k, k + 1
    gk = np.take(g_mid, k, axis=axis)
    flux = float((gk * (T[tuple(sl_a)] - T[tuple(sl_b)])).sum())
    area = N / sh[axis]
    return flux * (sh[axis] - 1) / area


def bed_block(fill, label, size=48):
    """A block of a voxelised bed for ``effective_conductivity``: at most ``size`` cells
    across, centred in x and y, from one cell above the lowest particle cell over the lower
    three quarters of the layer (the top is ragged)."""
    lab = np.asarray(label)
    zs = np.flatnonzero((lab >= 0).any(axis=(0, 1)))
    if zs.size < 4:
        raise ValueError("no powder layer in the labels")
    z0, z1 = zs[0] + 1, zs[0] + 1 + max(2, int(0.75 * (zs[-1] - zs[0])))
    sl = []
    for n in lab.shape[:2]:
        m = min(size, n - 2)
        c0 = (n - m) // 2
        sl.append(slice(c0, c0 + m))
    blk = (sl[0], sl[1], slice(z0, z1))
    return np.asarray(fill)[blk], lab[blk]


def contact_factor(fill, label, target=0.02, eps_min=0.12, size=48, tol=0.05):
    """The contact factor that gives the voxelised bed (``fill``, ``label`` from ``voxelise``)
    an effective conductivity of ``target`` x the solid's, in the plane of the layer (mean of
    x and y). Returns (factor, k_eff at factor, k_eff with no correction)."""
    f, lab = bed_block(fill, label, size)

    def k(c):
        return 0.5 * (effective_conductivity(f, lab, c, eps_min, 0) + effective_conductivity(f, lab, c, eps_min, 1))

    k1 = k(1.0)
    if target >= k1:
        return 1.0, k1, k1
    lo, hi = -6.0, 0.0                               # log10 of the factor
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        km = k(10.0 ** mid)
        if abs(km / target - 1.0) < tol:
            break
        lo, hi = (mid, hi) if km < target else (lo, mid)
    return 10.0 ** mid, km, k1
