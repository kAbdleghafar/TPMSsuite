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


def _make_dem_kernel():
    """Compile a Numba 3-D soft-sphere DEM kernel with 2-D cell hashing when Numba is available."""
    try:
        from numba import njit
    except ImportError:
        return None

    @njit(cache=True)
    def _dem_advance(pos, vel, rad, mass, active, H_grid, hx0, hy0, hdx, hdy,
                     x0, x1, y0, y1, floor_z, z_blade, blade_w,
                     x_blade_start, v_blade, g_eff, omega_n, zeta, mu_f,
                     dt, n_steps, cell, nbx, nby, x_grid_min, mu_gas):
        n = pos.shape[0]
        hnx, hny = H_grid.shape[0], H_grid.shape[1]
        head = np.empty(nbx * nby, np.int32)
        nxt = np.empty(n, np.int32)
        fx = np.empty(n, np.float64)
        fy = np.empty(n, np.float64)
        fz = np.empty(n, np.float64)
        x_kill = x1 + 2.5 * blade_w
        c_t_scale = 0.5
        wn2 = omega_n * omega_n
        for step in range(n_steps):
            xb = x_blade_start + v_blade * step * dt
            # build 2-D spatial hash
            for c_i in range(nbx * nby):
                head[c_i] = -1
            for i in range(n):
                if active[i] == 0:
                    continue
                if pos[i, 0] > x_kill:
                    active[i] = 0
                    continue
                ix = int(np.floor((pos[i, 0] - x_grid_min) / cell))
                iy = int(np.floor((pos[i, 1] - y0) / cell))
                if ix < 0:
                    ix = 0
                elif ix >= nbx:
                    ix = nbx - 1
                if iy < 0:
                    iy = 0
                elif iy >= nby:
                    iy = nby - 1
                cid = ix * nby + iy
                nxt[i] = head[cid]
                head[cid] = i
                fx[i] = 0.0
                fy[i] = 0.0
                fz[i] = -mass[i] * g_eff

            # sphere-sphere contacts (mass-scaled stiffness => uniform contact period across PSD)
            for i in range(n):
                if active[i] == 0:
                    continue
                px, py, pz = pos[i, 0], pos[i, 1], pos[i, 2]
                ri = rad[i]
                mi = mass[i]
                ix = int(np.floor((px - x_grid_min) / cell))
                iy = int(np.floor((py - y0) / cell))
                if ix < 0:
                    ix = 0
                elif ix >= nbx:
                    ix = nbx - 1
                if iy < 0:
                    iy = 0
                elif iy >= nby:
                    iy = nby - 1
                ix0 = ix - 1 if ix > 0 else 0
                ix1 = ix + 1 if ix + 1 < nbx else nbx - 1
                iy0 = iy - 1 if iy > 0 else 0
                iy1 = iy + 1 if iy + 1 < nby else nby - 1
                for gx in range(ix0, ix1 + 1):
                    for gy in range(iy0, iy1 + 1):
                        j = head[gx * nby + gy]
                        while j != -1:
                            if j > i:
                                dx_ = px - pos[j, 0]
                                dy_ = py - pos[j, 1]
                                dz_ = pz - pos[j, 2]
                                rsum = ri + rad[j]
                                d2 = dx_ * dx_ + dy_ * dy_ + dz_ * dz_
                                if d2 < rsum * rsum and d2 > 1e-30:
                                    d = np.sqrt(d2)
                                    ov = rsum - d
                                    invd = 1.0 / d
                                    nx_, ny_, nz_ = dx_ * invd, dy_ * invd, dz_ * invd
                                    rvx = vel[i, 0] - vel[j, 0]
                                    rvy = vel[i, 1] - vel[j, 1]
                                    rvz = vel[i, 2] - vel[j, 2]
                                    vn = rvx * nx_ + rvy * ny_ + rvz * nz_
                                    m_eff = (mi * mass[j]) / (mi + mass[j])
                                    k_ij = wn2 * m_eff
                                    c_n = 2.0 * zeta * omega_n * m_eff
                                    fn = k_ij * ov - c_n * vn
                                    if fn < 0.0:
                                        fn = 0.0
                                    vtx = rvx - vn * nx_
                                    vty = rvy - vn * ny_
                                    vtz = rvz - vn * nz_
                                    vt = np.sqrt(vtx * vtx + vty * vty + vtz * vtz)
                                    ftx = fty = ftz = 0.0
                                    if vt > 1e-12 and fn > 0.0:
                                        ft_mag = c_t_scale * c_n * vt
                                        f_lim = mu_f * fn
                                        if ft_mag > f_lim:
                                            ft_mag = f_lim
                                        s_t = -ft_mag / vt
                                        ftx, fty, ftz = s_t * vtx, s_t * vty, s_t * vtz
                                    ffx = fn * nx_ + ftx
                                    ffy = fn * ny_ + fty
                                    ffz = fn * nz_ + ftz
                                    fx[i] += ffx
                                    fy[i] += ffy
                                    fz[i] += ffz
                                    fx[j] -= ffx
                                    fy[j] -= ffy
                                    fz[j] -= ffz
                            j = nxt[j]

            # wall / floor / blade contacts + semi-implicit Euler integration
            for i in range(n):
                if active[i] == 0:
                    continue
                px, py, pz = pos[i, 0], pos[i, 1], pos[i, 2]
                vx, vy, vz = vel[i, 0], vel[i, 1], vel[i, 2]
                ri = rad[i]
                mi = mass[i]
                k_w = wn2 * mi
                c_w = 2.0 * zeta * omega_n * mi

                if px < x0 - blade_w:
                    zf = z_blade - 0.1 * blade_w
                    nfx, nfy, nfz = 0.0, 0.0, 1.0
                elif px < x0:
                    s_ramp = (px - (x0 - blade_w)) / blade_w
                    z_hi = z_blade - 0.1 * blade_w
                    zf = z_hi + s_ramp * (floor_z - z_hi)
                    slope = (floor_z - z_hi) / blade_w
                    inv_nf = 1.0 / np.sqrt(1.0 + slope * slope)
                    nfx, nfy, nfz = -slope * inv_nf, 0.0, inv_nf
                else:
                    fx_g = (px - hx0) / hdx
                    fy_g = (py - hy0) / hdy
                    gi = int(np.floor(fx_g))
                    gj = int(np.floor(fy_g))
                    tx = fx_g - gi
                    ty = fy_g - gj
                    if gi < 0:
                        gi = 0; gi1 = 0; tx = 0.0
                    elif gi >= hnx - 1:
                        gi = hnx - 1; gi1 = hnx - 1; tx = 0.0
                    else:
                        gi1 = gi + 1
                    if gj < 0:
                        gj = 0; gj1 = 0; ty = 0.0
                    elif gj >= hny - 1:
                        gj = hny - 1; gj1 = hny - 1; ty = 0.0
                    else:
                        gj1 = gj + 1
                    h00 = H_grid[gi, gj]
                    h10 = H_grid[gi1, gj]
                    h01 = H_grid[gi, gj1]
                    h11 = H_grid[gi1, gj1]
                    zf = ((1.0 - tx) * h00 + tx * h10) * (1.0 - ty) + ((1.0 - tx) * h01 + tx * h11) * ty
                    dhdx = ((h10 - h00) * (1.0 - ty) + (h11 - h01) * ty) / hdx if gi1 != gi else 0.0
                    dhdy = ((h01 - h00) * (1.0 - tx) + (h11 - h10) * tx) / hdy if gj1 != gj else 0.0
                    inv_nf = 1.0 / np.sqrt(1.0 + dhdx * dhdx + dhdy * dhdy)
                    nfx = -dhdx * inv_nf
                    nfy = -dhdy * inv_nf
                    nfz = inv_nf
                dist_f = (pz - zf) * nfz
                if dist_f < ri:
                    ov = ri - dist_f
                    vn = vx * nfx + vy * nfy + vz * nfz
                    fn = k_w * ov - c_w * vn
                    if fn < 0.0:
                        fn = 0.0
                    vtx = vx - vn * nfx
                    vty = vy - vn * nfy
                    vtz = vz - vn * nfz
                    vt = np.sqrt(vtx * vtx + vty * vty + vtz * vtz)
                    ftx = fty = ftz = 0.0
                    if vt > 1e-12 and fn > 0.0:
                        ft_mag = c_t_scale * c_w * vt
                        f_lim = mu_f * fn
                        if ft_mag > f_lim:
                            ft_mag = f_lim
                        s_t = -ft_mag / vt
                        ftx, fty, ftz = s_t * vtx, s_t * vty, s_t * vtz
                    fx[i] += fn * nfx + ftx
                    fy[i] += fn * nfy + fty
                    fz[i] += fn * nfz + ftz

                # lateral walls in y (and back feed wall at x_grid_min)
                if py - ri < y0:
                    ov = y0 - (py - ri)
                    fn = k_w * ov - c_w * vy
                    if fn > 0.0:
                        fy[i] += fn
                elif py + ri > y1:
                    ov = (py + ri) - y1
                    fn = k_w * ov + c_w * vy
                    if fn > 0.0:
                        fy[i] -= fn
                if px - ri < x_grid_min:
                    ov = x_grid_min - (px - ri)
                    fn = k_w * ov - c_w * vx
                    if fn > 0.0:
                        fx[i] += fn

                # moving rigid recoater blade: box x in [xb - blade_w, xb], z >= z_blade
                if v_blade > 0.0:
                    cx = px
                    if cx < xb - blade_w:
                        cx = xb - blade_w
                    elif cx > xb:
                        cx = xb
                    cz = pz if pz > z_blade else z_blade
                    bdx = px - cx
                    bdz = pz - cz
                    bd2 = bdx * bdx + bdz * bdz
                    if bd2 < ri * ri:
                        if bd2 > 1e-30:
                            bd = np.sqrt(bd2)
                            ov = ri - bd
                            bnx, bnz = bdx / bd, bdz / bd
                        else:
                            ov = ri
                            bnx, bnz = 1.0, 0.0
                        rvx_b = vx - v_blade
                        vn_b = rvx_b * bnx + vz * bnz
                        fn_b = 1.5 * k_w * ov - c_w * vn_b
                        if fn_b < 0.0:
                            fn_b = 0.0
                        vtx_b = rvx_b - vn_b * bnx
                        vty_b = vy
                        vtz_b = vz - vn_b * bnz
                        vt_b = np.sqrt(vtx_b * vtx_b + vty_b * vty_b + vtz_b * vtz_b)
                        ftx_b = fty_b = ftz_b = 0.0
                        if vt_b > 1e-12 and fn_b > 0.0:
                            ft_mag = c_t_scale * c_w * vt_b
                            f_lim = 0.25 * mu_f * fn_b
                            if ft_mag > f_lim:
                                ft_mag = f_lim
                            s_t = -ft_mag / vt_b
                            ftx_b, fty_b, ftz_b = s_t * vtx_b, s_t * vty_b, s_t * vtz_b
                        fx[i] += fn_b * bnx + ftx_b
                        fy[i] += fty_b
                        fz[i] += fn_b * bnz + ftz_b

                drag = 6.0 * np.pi * mu_gas * ri              # Stokes drag of the process gas
                fx[i] -= drag * vx
                fy[i] -= drag * vy
                fz[i] -= drag * vz

                inv_m = 1.0 / mi
                vx += (fx[i] * inv_m) * dt
                vy += (fy[i] * inv_m) * dt
                vz += (fz[i] * inv_m) * dt
                vel[i, 0], vel[i, 1], vel[i, 2] = vx, vy, vz
                pos[i, 0] = px + vx * dt
                pos[i, 1] = py + vy * dt
                pos[i, 2] = pz + vz * dt

    return _dem_advance


_DEM_KERNEL = None


def _get_dem_kernel():
    global _DEM_KERNEL
    if _DEM_KERNEL is None:
        _DEM_KERNEL = _make_dem_kernel() or False
    return _DEM_KERNEL if _DEM_KERNEL is not False else None


def spread_powder_dem(extent, floor, layer, *, d50=30e-6, sigma_ln=0.25, d_min=15e-6, d_max=45e-6,
                      seed=0, floor_height=None, blade_speed=0.10, friction=0.25, restitution=0.25,
                      density=4430.0, supply_factor=2.0, gravity=9.81, gas_viscosity=2.2e-5):
    """Spread a powder layer over ``extent = (x0, x1, y0, y1)`` [m] using a 3-D soft-sphere
    Discrete Element Method (DEM) recoater blade sweep.

    A metered powder supply settles under gravity ahead of and across the build area before a
    rigid recoater blade at clearance ``floor + layer`` sweeps in ``+x`` at ``blade_speed``
    [m/s] over the actual floor topography ``floor_height(x, y)`` (bilinearly interpolated with
    surface-normal contact and Coulomb friction). Surplus particles spill past ``x1`` and the
    remaining layer relaxes to static equilibrium. Returns a :class:`PowderBed`.

    ``gravity`` [m/s^2] and ``gas_viscosity`` [Pa s] (Stokes drag; argon at room temperature) are
    used as given. The contact stiffness is softened to keep the time step affordable: overlaps
    stay below about a tenth of a radius. Not modelled: cohesion, which makes real powder below
    about 40 um spread worse, and rolling resistance."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = [float(v) for v in extent]
    floor = float(floor)
    layer = float(layer)
    Lx, Ly = x1 - x0, y1 - y0
    top = floor + layer

    # sample floor_height onto a 2-D grid for fast bilinear + normal lookup
    h_res = min(0.5 * d_min, 5e-6)
    hnx = max(2, int(np.ceil(Lx / h_res)) + 1)
    hny = max(2, int(np.ceil(Ly / h_res)) + 1)
    hxs = np.linspace(x0, x1, hnx)
    hys = np.linspace(y0, y1, hny)
    hdx = float(hxs[1] - hxs[0]) if hnx > 1 else Lx
    hdy = float(hys[1] - hys[0]) if hny > 1 else Ly
    if floor_height is None:
        H_grid = np.full((hnx, hny), floor, dtype=np.float64)
    else:
        H_grid = np.empty((hnx, hny), dtype=np.float64)
        for ii, xv in enumerate(hxs):
            for jj, yv in enumerate(hys):
                H_grid[ii, jj] = float(floor_height(float(xv), float(yv)))

    # draw metered supply spheres (total solid volume = supply_factor * target layer volume at 0.50 packing)
    v_target = 0.50 * supply_factor * Lx * Ly * layer
    v_mean = (4.0 / 3.0) * np.pi * (0.5 * d50) ** 3
    n_est = max(24, int(np.ceil(1.25 * v_target / v_mean)))
    diams = particle_sizes(n_est, d50, sigma_ln, d_min, d_max, rng)
    vols = (np.pi / 6.0) * diams ** 3
    csum = np.cumsum(vols)
    k_cut = int(np.searchsorted(csum, v_target)) + 1
    diams = diams[:min(k_cut, len(diams))]
    rad = 0.5 * diams
    n = len(rad)
    mass = (4.0 / 3.0) * np.pi * rad ** 3 * float(density)

    # dispense supply loosely over [x_feed_lo, x1 - 0.5*d_max] (hopper pre-dose + feed bow wave)
    # so the blade shears and levels the entire bed cleanly without starving the trailing edge
    sp = 1.03 * d_max
    ny_lat = max(1, int(np.floor((Ly - d_max) / sp)) + 1)
    x_disp_lo = x0 - max(0.25 * Lx, 2.0 * d_max)
    x_disp_hi = x1 - 0.5 * d_max
    nx_lat = max(2, int(np.floor((x_disp_hi - x_disp_lo) / sp)) + 1)
    nz_lat = max(2, int(np.ceil(n / max(nx_lat * ny_lat, 1))))
    x_grid_min = x_disp_lo - 2.0 * d_max

    pos = np.empty((n, 3), dtype=np.float64)
    idx_p = 0
    order = rng.permutation(n)
    z_base_init = max(float(H_grid.max()), top - 0.1 * d_max)
    for kz in range(nz_lat + 2):
        for ix in range(nx_lat):
            for iy in range(ny_lat):
                if idx_p >= n:
                    break
                p = order[idx_p]
                r = rad[p]
                jit_x = rng.uniform(-0.18, 0.18) * (sp - 2.0 * r)
                jit_y = rng.uniform(-0.18, 0.18) * (sp - 2.0 * r)
                px = x_disp_lo + (ix + 0.5) * ((x_disp_hi - x_disp_lo) / max(nx_lat, 1)) + jit_x
                py = y0 + 0.5 * d_max + iy * ((Ly - d_max) / max(ny_lat - 1, 1)) if ny_lat > 1 else 0.5 * (y0 + y1)
                py = float(np.clip(py + jit_y, y0 + r, y1 - r))
                pz = z_base_init + 0.5 * d_max + kz * sp
                pos[p] = (px, py, pz)
                idx_p += 1
            if idx_p >= n:
                break
        if idx_p >= n:
            break
    vel = np.zeros((n, 3), dtype=np.float64)
    active = np.ones(n, dtype=np.int8)

    # uniform contact frequency omega_n => same contact duration for all particle sizes
    v_b = max(float(blade_speed), 0.02)
    r_ref = 0.5 * d50
    ov_target = 0.06 * r_ref
    g_eff = float(gravity)
    if g_eff <= 0.0:
        raise ValueError("gravity must be positive")
    drop = max(float(top - H_grid.min()), layer) + 2.0 * d_max
    v_max = max(v_b, np.sqrt(2.0 * g_eff * drop))              # fastest contact: blade or falling grain
    omega_n = max(v_max / ov_target, np.sqrt(25.0 * g_eff / ov_target))
    dt = float(min(0.24 / omega_n, 0.20 * d_min / v_b))
    e = float(np.clip(restitution, 0.05, 0.95))
    zeta = float(-np.log(e) / np.sqrt(np.pi ** 2 + np.log(e) ** 2))

    blade_w = float(d_max)
    cell = float(1.05 * d_max)
    nbx = max(2, int(np.ceil((x1 + 3.0 * blade_w - x_grid_min) / cell)) + 1)
    nby = max(2, int(np.ceil(Ly / cell)) + 1)

    kernel = _get_dem_kernel()
    if kernel is None:
        return rain_powder(extent, floor, layer, d50=d50, sigma_ln=sigma_ln, d_min=d_min, d_max=d_max,
                           seed=seed, floor_height=floor_height)

    def settle(x_blade, damping, height):
        """Run without blade motion until the grains rest (or ten free-fall times pass)."""
        t_fall = np.sqrt(2.0 * height / g_eff)
        drag_rate = 4.5 * float(gas_viscosity) / (float(density) * (0.5 * d_min) ** 2)
        t_max = 10.0 * t_fall + 3.0 * height * drag_rate / g_eff
        chunk = max(200, int(np.ceil(0.25 * t_fall / dt)))
        rest = 0.05 * np.sqrt(g_eff * r_ref)
        for _ in range(max(2, int(np.ceil(t_max / (chunk * dt))))):
            kernel(pos, vel, rad, mass, active, H_grid, x0, y0, hdx, hdy,
                   x0, x1, y0, y1, floor, top, blade_w,
                   x_blade, 0.0, g_eff, omega_n, damping, float(friction),
                   dt, chunk, cell, nbx, nby, x_grid_min, float(gas_viscosity))
            on = active == 1
            if not on.any() or np.quantile(np.linalg.norm(vel[on], axis=1), 0.98) < rest:
                break

    # Phase 1: settle dispensed powder onto floor / topography under gravity
    fall_h = max(nz_lat * sp + (z_base_init - float(H_grid.min())), 2.0 * layer)
    settle(x_grid_min, max(zeta, 0.50), fall_h)

    # Phase 2: sweep rigid recoater blade from x_disp_lo across x1 + d_max to shear & level the layer
    x_blade_start = x_disp_lo - 0.5 * d_max
    sweep_dist = (x1 + 1.2 * d_max) - x_blade_start
    n_sweep = max(180, int(np.ceil(sweep_dist / (v_b * dt))))
    kernel(pos, vel, rad, mass, active, H_grid, x0, y0, hdx, hdy,
           x0, x1, y0, y1, floor, top, blade_w,
           x_blade_start, v_b, g_eff, omega_n, zeta, float(friction),
           dt, n_sweep, cell, nbx, nby, x_grid_min, float(gas_viscosity))

    # Phase 3: critically-damped static relaxation after blade exits
    settle(x1 + 4.0 * blade_w, 0.80, 2.0 * layer)

    # collect particles resting inside the build area below blade clearance
    keep = ((active == 1)
            & (pos[:, 0] >= x0 + rad) & (pos[:, 0] <= x1 - rad)
            & (pos[:, 1] >= y0 + rad) & (pos[:, 1] <= y1 - rad)
            & (pos[:, 2] + rad <= top + 0.05 * d50))
    return PowderBed(pos[keep].copy(), rad[keep].copy(), floor, layer, extent)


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
