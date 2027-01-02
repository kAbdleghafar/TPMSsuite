"""Keyhole physics for the free-surface melt pool (:class:`tpmsfem.process.freesurface.FreeSurfaceMeltPool`).

* **Laser ray tracing** (:class:`RayTracer`). A Gaussian beam is cut into rays that come
  straight down. Each ray marches through the smoothed fill-level field until it meets the
  metal surface (fill = 1/2, located by bisection). There it deposits the Fresnel-absorbed
  share of its power in the metal cell behind the surface, and reflects specularly about the
  surface normal (the fill gradient). It bounces until it leaves the domain or its power
  drops below a threshold. In a deep keyhole the rays bounce several times, so the absorbed
  fraction rises from the flat-melt value towards ~0.7: the effect Gan et al. (2021) express
  by their Eq. 6. Polarisation is averaged (fibre lasers).
* **Fresnel absorption** (:func:`fresnel_absorptivity`). For a metal of complex refractive
  index n + ik. Optical constants of liquid alloys at 1070 nm are poorly known, so
  :func:`index_from_absorptivity` picks n and k that give a chosen normal-incidence
  absorptivity A0 (the flat-melt value) for a given k/n.
* **Bubbles** (:class:`BubbleModel`). Gas regions are labelled (18-neighbour connectivity, as
  the D3Q19 links). The region touching the top of the domain is the ambient gas: the open
  keyhole and the atmosphere, at ambient pressure. Every other region is a bubble with its own
  gas content, fixed when it pinches off (ambient pressure times its volume then), and an
  ideal-gas pressure p = p_amb (V0 / V)^gamma. Bubbles are followed between updates by their
  overlap: merging bubbles add their gas, a splitting bubble shares it by volume, a bubble
  that reopens to the ambient gas releases it. The pressure difference to ambient acts on the
  interface cells around each bubble, so a collapsing keyhole tip leaves a gas pore that
  resists closing and can be frozen in. Each bubble keeps the hottest wall temperature it has
  seen (``T_wall_hist``); ``pore`` marks a frozen bubble whose walls were molten at some time:
  a pore made by the melt, not a void sealed between cold powder particles.
* **Vapour jets** (:class:`VapourJets`, ``md.jets``; off by default): the vapour thrown off one
  wall pushes the wall it reaches. Each hot interface cell sends a straight jet along its
  outward normal carrying its recoil force; the force along the receiving wall's normal
  becomes a pressure there (the front wall's vapour on the rear wall, the side walls' on each
  other). Recoil alone acts only on the wall that evaporates.
* **Diagnostics** (:func:`keyhole_metrics`): depression depth below the original surface,
  front-wall angle and opening on the beam axis, and the bubbles (pores) with their sizes;
  (:func:`power_landing`) where the absorbed power lands: shares by depth quarter ahead of and
  behind the deepest point, on the rim, and the temperature where it lands.

Not modelled: the vapour plume as a gas flow (only its recoil on the wall and, with
:class:`VapourJets`, its push on the wall it reaches), plasma
absorption, beam divergence (rays are vertical; the Rayleigh length of LPBF beams is mm, far
longer than a keyhole) and the condensation of metal vapour in a closed bubble (its gas is
taken as ambient-pressure gas at pinch-off).
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import asnumpy, get_xp

try:
    import numba as nb
    HAVE_NUMBA = True
except Exception:                                  # pragma: no cover
    HAVE_NUMBA = False


# ====================================================================== Fresnel
def fresnel_absorptivity(cos_theta, n, k):
    """Absorptivity 1 - (R_s + R_p) / 2 of unpolarised light on a metal of complex refractive
    index N = n + ik, at incidence cos(theta) (theta from the surface normal)."""
    c = np.clip(np.asarray(cos_theta, float), 0.0, 1.0)
    N2 = complex(n, k) ** 2
    w = np.sqrt(N2 - (1.0 - c * c) + 0j)
    rs = (c - w) / (c + w)
    rp = (N2 * c - w) / (N2 * c + w)
    return 1.0 - 0.5 * (np.abs(rs) ** 2 + np.abs(rp) ** 2)


def index_from_absorptivity(A0, k_over_n=1.0):
    """(n, k) of a metal whose normal-incidence absorptivity 4n / ((n+1)^2 + k^2) is ``A0``,
    with k = ``k_over_n`` n (the metallic, larger root). k = n is the good-conductor limit
    behind Bramson's formula, the usual choice in keyhole models; a smaller k/n raises the
    grazing-incidence maximum (A0 = 0.26: 0.43 at 83 deg for k = n, 0.49 for k/n = 0.5, 0.34
    for 2). A0 is the flat-melt absorptivity (Gan et al.: Ti-6Al-4V 0.26, SS316 0.33)."""
    r2 = 1.0 + k_over_n ** 2
    a, b, c = A0 * r2, 2.0 * A0 - 4.0, A0
    n = (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)
    return n, k_over_n * n


# ====================================================================== ray tracing kernels
if HAVE_NUMBA:
    @nb.njit(cache=True, inline="always")
    def _sample(f, x, y, z):
        """Trilinear value of a cell-centred field at (x, y, z) in index units (cell i spans
        [i, i + 1))."""
        nx, ny, nz = f.shape
        qx, qy, qz = x - 0.5, y - 0.5, z - 0.5
        i = min(max(int(math.floor(qx)), 0), nx - 2)
        j = min(max(int(math.floor(qy)), 0), ny - 2)
        k = min(max(int(math.floor(qz)), 0), nz - 2)
        tx = min(max(qx - i, 0.0), 1.0)
        ty = min(max(qy - j, 0.0), 1.0)
        tz = min(max(qz - k, 0.0), 1.0)
        c00 = f[i, j, k] * (1 - tx) + f[i + 1, j, k] * tx
        c10 = f[i, j + 1, k] * (1 - tx) + f[i + 1, j + 1, k] * tx
        c01 = f[i, j, k + 1] * (1 - tx) + f[i + 1, j, k + 1] * tx
        c11 = f[i, j + 1, k + 1] * (1 - tx) + f[i + 1, j + 1, k + 1] * tx
        c0 = c00 * (1 - ty) + c10 * ty
        c1 = c01 * (1 - ty) + c11 * ty
        return c0 * (1 - tz) + c1 * tz

    @nb.njit(cache=True)
    def _deposit_cell(f, metal, x, y, z, nix, niy, niz):
        """Flat index of the metal cell that takes the absorbed power of a hit at (x, y, z):
        half a cell into the metal along the normal, else the cell of the hit point, else its
        fullest metal neighbour; -1 if there is none."""
        nx, ny, nz = f.shape
        for s in (0.5, 0.0):
            i, j, k = int(math.floor(x + s * nix)), int(math.floor(y + s * niy)), int(math.floor(z + s * niz))
            if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz and metal[i, j, k]:
                return (i * ny + j) * nz + k
        i0, j0, k0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
        best, bi = -1.0, -1
        for di in range(-1, 2):
            for dj in range(-1, 2):
                for dk in range(-1, 2):
                    i, j, k = i0 + di, j0 + dj, k0 + dk
                    if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz and metal[i, j, k] and f[i, j, k] > best:
                        best = f[i, j, k]
                        bi = (i * ny + j) * nz + k
        return bi

    @nb.njit(parallel=True, cache=True)
    def _trace(f, metal, xs, ys, ux, uy, uz, ps, z0, n_re, n_im, step, max_b, min_frac,
               plume_k, z_plume, hit_cell, hit_e, hit_cos, fate, left, plume_lost):
        """March every ray from height z0 (above all metal) along (ux, uy, uz); fate: 0 escaped
        upwards (above z0), 1 through a side, 2 power threshold or bounce limit reached, 3 hit
        the bottom. Optional Beer-Lambert vapour-plume attenuation ``plume_k`` [1/cell] below
        ``z_plume`` [cells] removes power into ``plume_lost`` while marching through gas."""
        nx, ny, nz = f.shape
        N2 = complex(n_re, n_im) ** 2
        max_steps = int(4.0 * (nx + ny + nz) / step) + 10
        att = math.exp(-plume_k * step) if plume_k > 0.0 else 1.0
        for r in nb.prange(xs.shape[0]):
            x, y, z = xs[r], ys[r], z0
            dx, dy, dz = ux[r], uy[r], uz[r]
            P = ps[r]
            P0 = P
            nb_ = 0
            ploss = 0.0
            fate[r] = 2
            while True:
                hit = False
                px, py, pz = x, y, z
                out = -1
                for _ in range(max_steps):
                    x += dx * step
                    y += dy * step
                    z += dz * step
                    if z > z0:
                        out = 0
                        break
                    if x < 1.0 or x >= nx - 1.0 or y < 1.0 or y >= ny - 1.0:
                        out = 1
                        break
                    if z < 1.0:
                        out = 3
                        break
                    if plume_k > 0.0 and z < z_plume:
                        Pn = P * att
                        ploss += P - Pn
                        P = Pn
                    if _sample(f, x, y, z) >= 0.5:
                        hit = True
                        break
                    px, py, pz = x, y, z
                if not hit:
                    fate[r] = out if out >= 0 else 1
                    left[r] = P
                    plume_lost[r] = ploss
                    break
                # bisection between the last gas point (p) and the first metal point
                ax, ay, az = px, py, pz
                bx, by, bz = x, y, z
                for _ in range(8):
                    mx, my, mz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
                    if _sample(f, mx, my, mz) >= 0.5:
                        bx, by, bz = mx, my, mz
                    else:
                        ax, ay, az = mx, my, mz
                hx, hy, hz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
                # normal into the metal: the gradient of the fill level
                h = 0.5
                gx = _sample(f, hx + h, hy, hz) - _sample(f, hx - h, hy, hz)
                gy = _sample(f, hx, hy + h, hz) - _sample(f, hx, hy - h, hz)
                gz = _sample(f, hx, hy, hz + h) - _sample(f, hx, hy, hz - h)
                gn = math.sqrt(gx * gx + gy * gy + gz * gz)
                if gn < 1e-12:
                    gx, gy, gz, gn = dx, dy, dz, 1.0
                nix, niy, niz = gx / gn, gy / gn, gz / gn
                c = dx * nix + dy * niy + dz * niz             # > 0: the ray runs into the metal
                if c < 1e-3:                                   # grazing, or a noisy normal
                    c = 1e-3
                c = min(c, 1.0)
                w = (N2 - (1.0 - c * c)) ** 0.5
                rs = (c - w) / (c + w)
                rp = (N2 * c - w) / (N2 * c + w)
                A = 1.0 - 0.5 * (abs(rs) ** 2 + abs(rp) ** 2)
                E = P * A
                hit_cell[r, nb_] = _deposit_cell(f, metal, hx, hy, hz, nix, niy, niz)
                hit_e[r, nb_] = E
                hit_cos[r, nb_] = c
                P -= E
                nb_ += 1
                if P < min_frac * P0 or nb_ >= max_b:
                    left[r] = P
                    plume_lost[r] = ploss
                    fate[r] = 2
                    break
                # specular reflection, restarting from the gas side
                dn = dx * nix + dy * niy + dz * niz
                dx, dy, dz = dx - 2.0 * dn * nix, dy - 2.0 * dn * niy, dz - 2.0 * dn * niz
                dl = math.sqrt(dx * dx + dy * dy + dz * dz)
                dx, dy, dz = dx / dl, dy / dl, dz / dl
                x, y, z = ax - 0.05 * nix, ay - 0.05 * niy, az - 0.05 * niz


    @nb.njit(cache=True)
    def _iface_cell(f, iface, x, y, z, nix, niy, niz):
        """Flat index of the interface cell that takes a vapour jet's push at the hit point
        (x, y, z) with normal (nix, niy, niz) into the metal: the cell of the hit point, half
        a cell into the metal, half a cell into the gas, else the neighbouring interface cell
        whose fill is nearest 1/2; -1 if there is none."""
        nx, ny, nz = f.shape
        for s in (0.0, 0.5, -0.5):
            i, j, k = int(math.floor(x + s * nix)), int(math.floor(y + s * niy)), int(math.floor(z + s * niz))
            if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz and iface[i, j, k]:
                return (i * ny + j) * nz + k
        i0, j0, k0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
        best, bi = 2.0, -1
        for di in range(-1, 2):
            for dj in range(-1, 2):
                for dk in range(-1, 2):
                    i, j, k = i0 + di, j0 + dj, k0 + dk
                    if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz and iface[i, j, k]:
                        d = abs(f[i, j, k] - 0.5)
                        if d < best:
                            best, bi = d, (i * ny + j) * nz + k
        return bi

    @nb.njit(parallel=True, cache=True)
    def _jet_trace(f, iface, sx, sy, sz, ux, uy, uz, step, min_travel, hit_cell, hit_cos, travel):
        """March every vapour jet from its source point along its unit direction through the
        smoothed fill ``f`` until it meets metal (fill >= 1/2). hit_cell: the receiving
        interface cell, or -1 escaped (top, sides, bottom), -2 met metal within
        ``min_travel`` cells (its own rough surface), -3 never left its own metal, -4 hit
        a surface from behind (noisy normal); hit_cos: cosine between the jet and the
        receiving wall's normal into the metal; travel [cells]."""
        nx, ny, nz = f.shape
        max_steps = int(4.0 * (nx + ny + nz) / step) + 10
        n_own = int(3.0 / step) + 1
        for r in nb.prange(sx.shape[0]):
            x, y, z = sx[r], sy[r], sz[r]
            dx, dy, dz = ux[r], uy[r], uz[r]
            hit_cell[r] = -1
            hit_cos[r] = 0.0
            travel[r] = 0.0
            left_own = False
            for _ in range(n_own):                         # out of the cell's own metal
                if _sample(f, x, y, z) < 0.5:
                    left_own = True
                    break
                x += dx * step
                y += dy * step
                z += dz * step
            if not left_own:
                hit_cell[r] = -3
                continue
            px, py, pz = x, y, z
            hit = False
            for _ in range(max_steps):
                x += dx * step
                y += dy * step
                z += dz * step
                if x < 1.0 or x >= nx - 1.0 or y < 1.0 or y >= ny - 1.0 or z < 1.0 or z >= nz - 1.0:
                    break
                if _sample(f, x, y, z) >= 0.5:
                    hit = True
                    break
                px, py, pz = x, y, z
            if not hit:
                continue
            ax, ay, az = px, py, pz
            bx, by, bz = x, y, z
            for _ in range(8):
                mx, my, mz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
                if _sample(f, mx, my, mz) >= 0.5:
                    bx, by, bz = mx, my, mz
                else:
                    ax, ay, az = mx, my, mz
            hx, hy, hz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
            d = math.sqrt((hx - sx[r]) ** 2 + (hy - sy[r]) ** 2 + (hz - sz[r]) ** 2)
            travel[r] = d
            if d < min_travel:
                hit_cell[r] = -2
                continue
            h = 0.5
            gx = _sample(f, hx + h, hy, hz) - _sample(f, hx - h, hy, hz)
            gy = _sample(f, hx, hy + h, hz) - _sample(f, hx, hy - h, hz)
            gz = _sample(f, hx, hy, hz + h) - _sample(f, hx, hy, hz - h)
            gn = math.sqrt(gx * gx + gy * gy + gz * gz)
            if gn < 1e-12:
                gx, gy, gz, gn = dx, dy, dz, 1.0
            nix, niy, niz = gx / gn, gy / gn, gz / gn
            c = dx * nix + dy * niy + dz * niz
            if c <= 0.0:
                hit_cell[r] = -4
                continue
            hit_cell[r] = _iface_cell(f, iface, hx, hy, hz, nix, niy, niz)
            hit_cos[r] = min(c, 1.0)


def smooth_fill(fill, passes=1):
    """[1 2 1] smoothing per axis (mirror at the array ends), as the solver applies before
    tracing (one pass puts the surface normal within ~1 deg on an inclined plane)."""
    e = np.asarray(fill, float)
    for _ in range(passes):
        for ax in range(3):
            n = e.shape[ax]
            lo = np.take(e, np.r_[0, np.arange(n - 1)], axis=ax)
            hi = np.take(e, np.r_[np.arange(1, n), n - 1], axis=ax)
            e = 0.25 * (lo + 2.0 * e + hi)
    return e


class RayTracer:
    """Laser absorption by ray tracing with Fresnel absorption and multiple reflections.

    ``A0`` (normal-incidence absorptivity of the flat melt) with ``k_over_n``, or the optical
    constants ``n``, ``k`` directly. ``spacing``: distance between rays in the beam plane
    [cells]; 0.25 converges the absorbed fraction of a sharp-tipped cavity to ~1 % (0.5: up
    to 0.06 off); ``cutoff``: beam radius traced, in 1/e^2 radii (2: 99.97 % of the power, kept
    exact by renormalising). ``max_bounces`` and ``min_power`` (fraction of a ray's power)
    end a ray; ``step``: marching step [cells]. ``box``: half-width of the box traced around
    the beam, in 1/e^2 radii (rays leaving it sideways are lost and counted).

    Optics options (all default to the vertical Gaussian beam of v1.0):
      * ``profile``: ``'gaussian'`` (default), ``'tophat'`` (uniform inside ``radius``), or
        ``'ring'`` (annular TEM01* ring ``(2 r^2 / w^2) exp(-2 r^2 / w^2)``).
      * ``ring_fraction``: power fraction in the annular ring for a hybrid core+ring Gaussian
        beam (0..1; defaults to 1.0 when ``profile == 'ring'``).
      * ``defocus`` [m] & ``rayleigh`` [m]: focal plane offset above the nominal surface
        (positive above, negative below) and Rayleigh length ``z_R``; when ``rayleigh > 0``,
        the beam expands as ``w(z) = w0 sqrt(1 + ((z - z_foc)/z_R)^2)`` with hyperbolic
        wavefront convergence/divergence.
      * ``tilt``: ``(theta_x, theta_y)`` [rad] galvo incidence tilt from vertical ``-z``; the
        launch point on ``z0`` is shifted so the beam axis still hits ``(xc, yc)`` at the
        nominal surface height.
      * ``plume_k`` [1/m]: Beer-Lambert vapour-plume attenuation coefficient along gas paths
        below the nominal surface height (0: off)."""

    def __init__(self, A0=None, n=None, k=None, k_over_n=1.0, spacing=0.25, cutoff=2.0, max_bounces=40,
                 min_power=1e-3, step=0.25, box=4.0, *, profile="gaussian", ring_fraction=0.0,
                 defocus=0.0, rayleigh=0.0, tilt=(0.0, 0.0), plume_k=0.0):
        if not HAVE_NUMBA:                         # pragma: no cover
            raise ImportError("RayTracer needs numba, on the GPU too: pip install numba")
        if n is None or k is None:
            if A0 is None:
                raise ValueError("give A0 (flat-melt absorptivity) or the optical constants n, k")
            n, k = index_from_absorptivity(A0, k_over_n)
        if profile not in ("gaussian", "tophat", "ring"):
            raise ValueError(f"unknown beam profile {profile!r}")
        if profile == "tophat" and ring_fraction > 0.0:
            raise ValueError("ring_fraction needs the gaussian or the ring profile")
        self.n, self.k = float(n), float(k)
        self.spacing, self.cutoff = float(spacing), float(cutoff)
        self.max_bounces, self.min_power, self.step = int(max_bounces), float(min_power), float(step)
        self.box = float(box)
        self.profile = str(profile)
        self.ring_fraction = 1.0 if (profile == "ring" and ring_fraction == 0.0) else float(ring_fraction)
        self.defocus = float(defocus)
        self.rayleigh = float(rayleigh)
        self.tilt = (float(tilt[0]), float(tilt[1]))
        self.plume_k = float(plume_k)

    @property
    def A0(self):
        return float(fresnel_absorptivity(1.0, self.n, self.k))

    def spread(self, height):
        """Beam radius over the waist radius, at most ``height`` [m] from the surface (1 for a
        collimated beam or a focus within the Rayleigh length)."""
        if self.rayleigh <= 0.0:
            return 1.0
        far = (abs(self.defocus) + float(height)) / self.rayleigh
        return max(1.0, math.sqrt(1.0 + far * far) / 1.5)

    def _weights(self, r2, radius):
        """Unnormalised ray power weights for radial squared distances ``r2`` [cells^2]."""
        u = r2 / max(radius * radius, 1e-30)
        if self.profile == "tophat":
            return np.ones_like(u)
        g = np.exp(-2.0 * u)
        rf = self.ring_fraction
        if rf > 0.0:
            return (1.0 - rf) * g + rf * (2.0 * u) * g
        return g

    def rays(self, xc, yc, power, radius):
        """Ray positions [cells] and powers [W] of the beam (1/e^2 or top-hat radius ``radius``
        in cells) centred at (xc, yc)."""
        s = self.spacing
        cut = 1.0 if self.profile == "tophat" else self.cutoff
        m = int(np.ceil(cut * radius / s))
        g = (np.arange(-m, m) + 0.5) * s           # symmetric about the axis, off the cell faces
        X, Y = np.meshgrid(xc + g, yc + g, indexing="ij")
        r2 = (X - xc) ** 2 + (Y - yc) ** 2
        keep = r2 <= (cut * radius) ** 2
        w = self._weights(r2[keep], radius)
        return X[keep].ravel(), Y[keep].ravel(), power * w / w.sum()

    def ray_bundle(self, xc, yc, power, radius, z0, z_ref=None, dx=None):
        """Launch positions ``(xs, ys)`` on height ``z0``, unit directions ``(ux, uy, uz)`` and
        powers ``ps`` [W], applying defocus/divergence and galvo tilt when configured."""
        z_ref_c = (z0 - 2.0) if z_ref is None else float(z_ref)
        w_launch = float(radius)
        swirl = alpha = 0.0
        if dx is not None and self.rayleigh > 0.0:
            zR_c = self.rayleigh / dx
            z_foc = z_ref_c + self.defocus / dx
            dz_f = z0 - z_foc
            w_launch = radius * math.sqrt(1.0 + (dz_f / zR_c) ** 2)
            # rays of a Gaussian beam are skew lines, not lines through the axis: each keeps its
            # distance r0 from the axis at the waist and passes it at the slope r0 / z_R, so
            # r(z)^2 = r0^2 (1 + (z/z_R)^2) at every height. Rays aimed at the axis would cross
            # there and focus tighter than the waist w0.
            alpha = dz_f / (zR_c * zR_c + dz_f * dz_f)
            swirl = zR_c / (zR_c * zR_c + dz_f * dz_f)

        tx, ty = self.tilt
        ax_x, ax_y, ax_z = math.tan(tx), math.tan(ty), -1.0
        # shift the launch centre on z0 so the tilted axis meets (xc, yc) at z_ref_c
        dz_surf = max(z0 - z_ref_c, 0.0)
        xc_l = xc - dz_surf * (ax_x / (-ax_z))
        yc_l = yc - dz_surf * (ax_y / (-ax_z))
        xs, ys, ps = self.rays(xc_l, yc_l, power, w_launch)
        rx = xs - xc_l
        ry = ys - yc_l
        # neighbouring rays turn opposite ways, so the bundle carries no net rotation
        turn = np.where((np.floor(rx / self.spacing) + np.floor(ry / self.spacing)) % 2 == 0, swirl, -swirl)
        vx = ax_x - alpha * rx - turn * ry
        vy = ax_y - alpha * ry + turn * rx
        vz = np.full_like(xs, ax_z)
        inv = 1.0 / np.sqrt(vx * vx + vy * vy + vz * vz)
        return (xs.astype(np.float64), ys.astype(np.float64),
                (vx * inv).astype(np.float64), (vy * inv).astype(np.float64), (vz * inv).astype(np.float64),
                ps.astype(np.float64))

    def _stats(self, dep_sum, hit_cell, hit_e, hit_cos, fate, left, plume_lost, ps):
        P = float(ps.sum())
        ok = hit_cell >= 0
        bounces = (hit_e > 0).sum(axis=1)
        first = hit_e[:, 0] > 0
        out = dict(absorbed=float(dep_sum) / P,
                   escaped_top=float(left[fate == 0].sum()) / P,
                   escaped_side=float(left[fate == 1].sum()) / P,
                   stopped=float(left[fate == 2].sum()) / P,
                   not_deposited=float(hit_e[~ok].sum()) / P,
                   bottom=float(left[fate == 3].sum()) / P,
                   plume_lost=float(plume_lost.sum()) / P,
                   mean_bounces=float((bounces * ps).sum() / P),
                   first_cos=float((hit_cos[first, 0] * ps[first]).sum() / max(float(ps[first].sum()), 1e-30)),
                   rays=int(ps.size))
        return out

    def trace(self, fill, metal, xc, yc, power, radius, *, dx=None, z_surface=None):
        """Trace the beam over a host array of (smoothed) fill levels ``fill`` with metal mask
        ``metal`` (both nx, ny, nz; index units: cell i spans [i, i + 1)). Returns the power
        absorbed per cell [W] and statistics: absorbed fraction, fractions escaped through
        the top and the sides, left when rays were stopped, not deposited (no metal cell
        found), plume-attenuated fraction, mean number of bounces, and power-weighted mean
        cosine of the first hit."""
        if not HAVE_NUMBA:                         # pragma: no cover
            raise RuntimeError("RayTracer.trace (CPU) needs numba")
        fill = np.ascontiguousarray(fill, dtype=np.float64)
        metal = np.ascontiguousarray(metal, dtype=np.bool_)
        any_m = np.nonzero((fill > 1e-6).any(axis=(0, 1)))[0]
        z0 = min(float(any_m.max()) + 2.0 if any_m.size else 1.0, float(fill.shape[2]) - 1.0 - 1e-6)
        z_ref = (z_surface / dx) if (z_surface is not None and dx is not None) else (z0 - 2.0)
        xs, ys, ux, uy, uz, ps = self.ray_bundle(xc, yc, power, radius, z0, z_ref=z_ref, dx=dx)
        nr, mb = xs.size, self.max_bounces
        hit_cell = np.full((nr, mb), -1, np.int64)
        hit_e = np.zeros((nr, mb))
        hit_cos = np.zeros((nr, mb))
        fate = np.zeros(nr, np.int64)
        left = np.zeros(nr)
        plume_lost = np.zeros(nr)
        pk_c = self.plume_k * dx if (dx is not None and self.plume_k > 0.0) else 0.0
        _trace(fill, metal, xs, ys, ux, uy, uz, ps,
               z0, self.n, self.k, self.step, mb, self.min_power,
               pk_c, z_ref, hit_cell, hit_e, hit_cos, fate, left, plume_lost)
        dep = np.zeros(fill.size)
        ok = hit_cell >= 0
        np.add.at(dep, hit_cell[ok], hit_e[ok])
        stats = self._stats(dep.sum(), hit_cell, hit_e, hit_cos, fate, left, plume_lost, ps)
        return dep.reshape(fill.shape), stats

    def trace_gpu(self, fill, metal, xc, yc, power, radius, *, dx=None, z_surface=None):
        """Trace the beam directly on the GPU (CuPy arrays ``fill``, ``metal``) with zero
        host copy of the 3-D volume. Returns (dep_gpu [W], stats)."""
        import cupy as cp
        from .freesurface_cuda import ray_trace
        any_m = cp.nonzero((fill > 1e-6).any(axis=(0, 1)))[0]
        z0 = min(float(int(any_m[-1])) + 2.0 if any_m.size else 1.0, float(fill.shape[2]) - 1.0 - 1e-6)
        z_ref = (z_surface / dx) if (z_surface is not None and dx is not None) else (z0 - 2.0)
        xs, ys, ux, uy, uz, ps = self.ray_bundle(xc, yc, power, radius, z0, z_ref=z_ref, dx=dx)
        pk_c = self.plume_k * dx if (dx is not None and self.plume_k > 0.0) else 0.0
        dep, hit_cell, hit_e, hit_cos, fate, left, plume_lost = ray_trace(
            fill, metal, xs, ys, ux, uy, uz, ps,
            z0, self.n, self.k, self.step, self.max_bounces, self.min_power, pk_c, z_ref,
        )
        # compact per-ray summaries (few KB) moved to host for stats
        stats = self._stats(
            float(dep.sum()),
            cp.asnumpy(hit_cell), cp.asnumpy(hit_e), cp.asnumpy(hit_cos),
            cp.asnumpy(fate), cp.asnumpy(left), cp.asnumpy(plume_lost), ps,
        )
        return dep, stats


# ====================================================================== vapour jets
class VapourJets:
    """The push of the vapour leaving one keyhole wall on the walls it reaches.

    The recoil pressure acts only on the wall that evaporates. The vapour it throws off,
    though, crosses the keyhole and pushes on the opposite wall: the front wall's vapour on the
    rear wall, the side walls' on each other. Here each hot interface cell sends one straight
    jet along its outward normal. A jet carries the cell's recoil force ``factor`` x p_r x area,
    the momentum the vapour takes away (Anisimov: the recoil is the vapour's momentum flux at
    the Knudsen layer). Where it meets metal, the force along the wall's normal becomes a
    pressure on the receiving interface cells, spread over one cell either way and scaled to
    keep the force. A jet that leaves the keyhole pushes nothing.

    Not modelled: the jet spreading and turning in the gas (a straight jet that stagnates on
    the wall is the upper bound, so ``factor`` < 1 brackets it), shear along the wall, and the
    heat and mass the vapour returns where it condenses.

    ``p_min`` [Pa]: cells with less recoil do not emit (1 kPa: about 2,350 C for Ti-6Al-4V).
    ``box``: half-width of the box around the beam, in 1/e^2 radii. ``min_travel`` [cells]: a
    jet that meets metal sooner has hit its own rough surface and is dropped. ``step``:
    marching step [cells]."""

    def __init__(self, factor=1.0, p_min=1e3, box=2.5, min_travel=1.5, step=0.5):
        if not HAVE_NUMBA:                         # pragma: no cover
            raise ImportError("VapourJets needs numba, on the GPU too: pip install numba")
        self.factor, self.p_min, self.box = float(factor), float(p_min), float(box)
        self.min_travel, self.step = float(min_travel), float(step)

    def trace(self, fill, iface, pos, dirs, force):
        """Jets over a host array of (smoothed) fill levels ``fill`` with the interface mask
        ``iface`` (index units: cell i spans [i, i + 1)). ``pos`` (3, m): source points,
        ``dirs`` (3, m): unit directions into the gas, ``force`` (m,) [N]. Returns the flat
        index of each jet's receiving cell (negative: none, see _jet_trace), the force it puts
        on that cell along the wall normal [N], and statistics."""
        fill = np.ascontiguousarray(fill, dtype=np.float64)
        iface = np.ascontiguousarray(iface, dtype=np.bool_)
        pos = np.asarray(pos, np.float64)
        dirs = np.asarray(dirs, np.float64)
        F = np.asarray(force, np.float64)
        m = F.size
        hit = np.full(m, -1, np.int64)
        cos = np.zeros(m)
        travel = np.zeros(m)
        if m:
            _jet_trace(fill, iface, *[np.ascontiguousarray(a) for a in (pos[0], pos[1], pos[2], dirs[0], dirs[1],
                                                                          dirs[2])],
                       self.step, self.min_travel, hit, cos, travel)
        Fn = np.where(hit >= 0, F * cos, 0.0)
        tot = float(F.sum())
        frac = (lambda sel: float(F[sel].sum()) / tot if tot > 0 else 0.0)
        stats = dict(jets=int(m), emitted_N=tot, landed=float(Fn.sum()) / tot if tot > 0 else 0.0,
                     reached=frac(hit >= 0), escaped=frac(hit == -1), own_surface=frac((hit == -2) | (hit == -3)),
                     backside=frac(hit == -4),
                     travel_cells=float((travel * F)[hit >= 0].sum() / max(F[hit >= 0].sum(), 1e-300)))
        return hit, Fn, stats


def smooth121(a, xp=np):
    """One [1 2 1] pass per axis over the last three axes, mirrored at the ends (any xp)."""
    for ax in range(a.ndim - 3, a.ndim):
        n = a.shape[ax]
        if n < 2:
            continue
        lo = xp.concatenate([xp.take(a, xp.arange(0, 1), axis=ax), xp.take(a, xp.arange(0, n - 1), axis=ax)], axis=ax)
        hi = xp.concatenate([xp.take(a, xp.arange(1, n), axis=ax), xp.take(a, xp.arange(n - 1, n), axis=ax)], axis=ax)
        a = 0.25 * (lo + 2.0 * a + hi)
    return a


def jet_pressure_field(hit, Fn, area, iface, xp=np):
    """Pressure [Pa] on the interface cells of a box from the jets' receiving cells ``hit``
    (flat indices into the box) and normal forces ``Fn`` [N]: the force per cell, spread by one
    [1 2 1] pass over the interface cells and divided by their area ``area`` [m^2], scaled so
    the pressure times the area adds up to the force that landed."""
    shape = iface.shape
    ok = hit >= 0
    F = xp.bincount(xp.asarray(hit[ok]), weights=xp.asarray(Fn[ok]), minlength=int(np.prod(shape)))
    F = F.reshape(shape)
    A = xp.where(iface, area, 0.0).astype(xp.float64)
    Fs = xp.where(iface, smooth121(F, xp), 0.0)
    As = smooth121(A, xp)
    p = xp.where(iface & (As > 0), Fs / xp.maximum(As, 1e-300), 0.0)
    tot, got = float(F.sum()), float((p * A).sum())
    if got > 0:
        p = p * (tot / got)
    return p


# ====================================================================== bubbles
def _ndimage(xp):
    if xp is np:
        import scipy.ndimage as ndi
    else:                                          # pragma: no cover - GPU
        import cupyx.scipy.ndimage as ndi
    return ndi


class BubbleModel:
    """Ideal-gas (and optional condensable metal-vapour) pressure in enclosed gas regions
    (bubbles, pores) of a free-surface lattice.

    Call :meth:`update` with the lattice flags and fill levels every few steps; it returns the
    pressure difference to ambient [Pa] on every interface cell next to a bubble (zero
    elsewhere) and keeps the list of bubbles in ``self.bubbles``. ``gamma``: 1 isothermal, 1.4
    adiabatic (diatomic gas). ``min_cells``: smaller gas regions are ignored (dp = 0): single
    empty cells in the melt are lattice noise, not resolvable pores. ``open_sides``: gas that
    reaches the side faces of the domain is ambient too, e.g. the gas in a powder bed, which
    connects to the chamber through the bed around the domain.

    Condensable vapour: when ``evaporation`` (an :class:`Evaporation` / :class:`AlloyEvaporation`)
    is given and ``inert_fraction < 1.0``, a hot bubble pinched off from molten metal traps
    ``inert_fraction`` of its volume as non-condensable shielding gas (e.g. Ar) at ambient
    pressure plus condensable metal vapour at ``p_sat(T_wall_mean)``: as the wall cools toward
    solidification, the vapour condenses and the bubble shrinks until the compressed inert gas
    balances ambient + Laplace pressure. Cold voids sealed between unmelted powder particles
    keep 100 % ambient gas."""

    def __init__(self, p_ambient=101325.0, gamma=1.0, min_cells=2, open_sides=False,
                 evaporation=None, inert_fraction=1.0):
        self.p_amb = float(p_ambient)
        self.open_sides = bool(open_sides)     # gas reaching the side faces is ambient too (a powder bed)
        self.gamma = float(gamma)
        self.min_cells = int(min_cells)
        self.evaporation = evaporation
        self.inert_fraction = float(np.clip(inert_fraction, 0.0, 1.0))
        self.ids = None               # per-cell bubble id of the last update (0: none / ambient)
        self.content = {}             # id -> inert gas content, as volume [cells] at ambient pressure
        self.next_id = 1
        self.bubbles = []             # list of dicts: id, volume [cells], V0, pressure [Pa], centroid [cells]
        self.released = 0             # bubbles that reopened to the ambient gas
        self.formed = 0
        self.hot = {}                 # id -> hottest metal ever seen around it (inherited through merges/splits)

    def update(self, flag, fill, T=None, T_solidus=None):
        """Relabel the gas, follow the bubbles and return the pressure difference to ambient on
        the interface cells around them. With the temperature ``T`` and ``T_solidus``, every
        bubble also gets the hottest and mean temperatures of the metal around it
        (``T_wall_max``, ``T_wall_mean``) and ``frozen`` = all of it below the solidus: a pore
        trapped by solidification."""
        from .freesurface import C, GAS, INTERFACE
        xp = get_xp()
        ndi = _ndimage(xp)
        flag, fill = xp.asarray(flag), xp.asarray(fill)
        if T is not None:
            T = xp.asarray(T)
        gas = flag == GAS
        g = np.indices((3, 3, 3)) - 1
        struct = xp.asarray((np.abs(g).sum(axis=0) <= 2).astype(np.int32))     # the 18 D3Q19 neighbours
        lab, nlab = ndi.label(gas, structure=struct)
        nlab = int(nlab)
        if nlab == 0:
            self.ids, self.bubbles = xp.zeros(flag.shape, np.int64), []
            return xp.zeros(flag.shape, dtype=fill.dtype)
        lab = lab.astype(np.int64)
        # the ambient gas: every region that reaches the top gas layer (below the top wall)
        amb = xp.zeros(nlab + 1, dtype=bool)
        top = lab[:, :, -2].ravel()
        amb[top] = True
        if self.open_sides:                    # the cells next to the side walls
            for face in (lab[1], lab[-2], lab[:, 1], lab[:, -2]):
                amb[face.ravel()] = True
        amb[0] = True
        # volume: gas cells plus the empty part of the interface cells next to them
        itf = flag == INTERFACE
        if xp is not np:
            from .freesurface_cuda import nb_max_i64
            nb_lab = nb_max_i64(lab, flag, fill.dtype)
        else:
            nb_lab = xp.zeros(flag.shape, np.int64)
            for c in C[1:]:
                nb_lab = xp.maximum(nb_lab, xp.roll(lab, shift=(-int(c[0]), -int(c[1]), -int(c[2])), axis=(0, 1, 2)))
            nb_lab = xp.where(itf, nb_lab, 0)
        vol = xp.bincount(lab.ravel(), minlength=nlab + 1).astype(float)
        vol = vol + xp.bincount(nb_lab.ravel(), weights=xp.where(itf, 1.0 - fill, 0.0).ravel(), minlength=nlab + 1)
        ncell = xp.bincount(lab.ravel(), minlength=nlab + 1)
        # follow the bubbles: overlap of the new regions with the old bubble ids
        content_new = np.zeros(nlab + 1)
        had_old = np.zeros(nlab + 1, dtype=bool)
        amb_h = asnumpy(amb)
        vol_h = asnumpy(vol)
        ncell_h = asnumpy(ncell)
        if self.ids is not None:
            sel = gas & (self.ids > 0)
            key = lab[sel] * (self.next_id + 1) + self.ids[sel]
            uk, cnt = xp.unique(key, return_counts=True)
            uk, cnt = asnumpy(uk), asnumpy(cnt)
            L, B = uk // (self.next_id + 1), uk % (self.next_id + 1)
            tot = {}
            for b, n in zip(B, cnt):
                tot[b] = tot.get(b, 0) + n
            hot_new = np.full(nlab + 1, -np.inf)
            for l_, b, n in zip(L, B, cnt):
                if b in self.content:
                    had_old[l_] = True
                    content_new[l_] += self.content[b] * n / tot[b]
                    hot_new[l_] = max(hot_new[l_], self.hot.get(int(b), -np.inf))
                    if amb_h[l_]:
                        self.released += 1
        else:
            hot_new = np.full(nlab + 1, -np.inf)
        enclosed = ~amb_h & (ncell_h >= self.min_cells)
        idx = np.nonzero(enclosed)[0]
        # metal wall temperatures around each bubble (computed before pressure so condensation can use them)
        T_wall = np.full(nlab + 1, np.nan)
        T_wall_mean = np.full(nlab + 1, np.nan)
        if T is not None and idx.size:
            sel = xp.nonzero(nb_lab > 0)
            lab_w, T_w = asnumpy(nb_lab[sel]), asnumpy(T[sel])
            T_wall = np.full(nlab + 1, -np.inf)
            np.maximum.at(T_wall, lab_w, T_w)
            T_sum = np.zeros(nlab + 1)
            T_cnt = np.zeros(nlab + 1)
            np.add.at(T_sum, lab_w, T_w)
            np.add.at(T_cnt, lab_w, 1.0)
            T_wall_mean = np.where(T_cnt > 0, T_sum / np.maximum(T_cnt, 1.0), np.nan)
            hot_new = np.maximum(hot_new, np.where(np.isfinite(T_wall), T_wall, -np.inf))
        # new bubbles (no gas from an old one): born at ambient pressure (cold voids: 100% inert gas;
        # hot molten bubbles with condensable vapour: inert_fraction of ambient volume + metal vapour)
        condense = (self.evaporation is not None) and (self.inert_fraction < 1.0)
        born = enclosed & ~had_old
        if condense:
            for i in np.nonzero(born)[0]:
                cold = (T_solidus is not None) and np.isfinite(T_wall[i]) and (T_wall[i] < T_solidus)
                content_new[i] = vol_h[i] if cold else self.inert_fraction * vol_h[i]
        else:
            content_new[born] = vol_h[born]
        self.formed += int(born.sum())
        # pressure per region: non-condensable inert gas + optional condensable metal vapour
        p_inert = np.full(nlab + 1, self.p_amb)
        p_vap = np.zeros(nlab + 1)
        V = np.maximum(vol_h, 1e-9)
        p_inert[enclosed] = self.p_amb * (content_new[enclosed] / V[enclosed]) ** self.gamma
        if condense and idx.size:
            for i in idx:
                tw_m = T_wall_mean[i] if np.isfinite(T_wall_mean[i]) else T_wall[i]
                was_hot = (T_solidus is None) or (hot_new[i] >= T_solidus)
                if was_hot and np.isfinite(tw_m):
                    Tk = max(float(tw_m) + 273.15, 300.0)
                    p_vap[i] = float(self.evaporation.p_sat(Tk, np))
        p = p_inert + p_vap
        dp_reg = np.where(enclosed, p - self.p_amb, 0.0)
        # ids for the next update
        ids_reg = np.zeros(nlab + 1, np.int64)
        ids_reg[idx] = self.next_id + np.arange(idx.size)
        self.content = {int(ids_reg[i]): float(content_new[i]) for i in idx}
        self.next_id += int(idx.size)
        self.ids = xp.asarray(ids_reg)[lab]
        self.hot = {int(ids_reg[i]): float(hot_new[i]) for i in idx}
        # bubble list with centroids
        self.bubbles = []
        if idx.size:
            coords = xp.indices(flag.shape)
            lr = lab.ravel()
            cen = [asnumpy(xp.bincount(lr, weights=coords[a].ravel().astype(float), minlength=nlab + 1)) for a in range(3)]
            for i in idx:
                tw = float(T_wall[i])
                twm = float(T_wall_mean[i])
                th = float(hot_new[i])
                frozen = bool(T_solidus is not None and np.isfinite(tw) and tw < T_solidus)
                self.bubbles.append(dict(id=int(ids_reg[i]), volume=float(vol_h[i]), V0=float(content_new[i]),
                                         pressure=float(p[i]), p_inert=float(p_inert[i]), p_vap=float(p_vap[i]),
                                         cells=int(ncell_h[i]),
                                         centroid=[float(cen[a][i] / max(ncell_h[i], 1)) + 0.5 for a in range(3)],
                                         T_wall_max=tw, T_wall_mean=twm, T_wall_hist=th, frozen=frozen,
                                         # a pore: frozen in after its walls were molten (not a sealed void
                                         # between cold powder particles)
                                         pore=bool(frozen and T_solidus is not None and th >= T_solidus)))
        # pressure difference on the interface cells around each bubble
        dpr = xp.asarray(dp_reg, dtype=fill.dtype)
        dp_gas = dpr[lab]
        if xp is not np:
            from .freesurface_cuda import nb_bubble_dp
            return nb_bubble_dp(dp_gas, flag, fill.dtype)
        hi = xp.zeros(flag.shape, dtype=fill.dtype)
        lo = xp.zeros(flag.shape, dtype=fill.dtype)
        for c in C[1:]:
            v = xp.roll(dp_gas, shift=(-int(c[0]), -int(c[1]), -int(c[2])), axis=(0, 1, 2))
            hi = xp.maximum(hi, v)
            lo = xp.minimum(lo, v)
        dp = xp.where(-lo > hi, lo, hi)
        return xp.where(itf, dp, 0.0)


# ====================================================================== diagnostics
def surface_heights(fill, dx):
    """Height [m] of the metal surface seen from above, per column: where the fill level (as
    given, e.g. smoothed once) first reaches 1/2 coming down, interpolated between cells.
    Low-fill specks above the surface (below 1/2) are not counted. Columns without metal: 0."""
    e = np.asarray(fill, float)
    nz = e.shape[2]
    has = e >= 0.5
    any_m = has.any(axis=2)
    k = nz - 1 - np.argmax(has[:, :, ::-1], axis=2)                  # topmost cell at or above 1/2
    lo = np.take_along_axis(e, k[:, :, None], axis=2)[:, :, 0]
    hi = np.take_along_axis(e, np.minimum(k + 1, nz - 1)[:, :, None], axis=2)[:, :, 0]
    frac = np.clip((lo - 0.5) / np.maximum(lo - hi, 1e-12), 0.0, 1.0)
    return np.where(any_m, (k + 0.5 + frac) * dx, 0.0)


def melt_diagnostics(md):
    """Peak temperature and flow speeds of the free-surface melt pool ``md``, counting metal
    only and keeping detached droplets apart from the pool.

    * ``T_max`` [degC]: hottest metal (interface or liquid) cell. Cells that emptied keep their
      last temperature in ``md.T``; they are not counted.
    * The metal is split into 18-connected bodies (the D3Q19 links); the largest is the plate
      with its melt pool. ``u_max`` [m/s] is the fastest cell of that body.
    * ``drops``: detached bodies holding molten metal (T >= solidus) - spatter. Their count,
      volume [um^3] (fill-weighted) and fastest cell ``u_max_drops`` [m/s]. Detached bodies that
      are all below the solidus (powder particles, frozen spatter) are not counted.
    * ``u_max_all`` [m/s] and ``u_max_all_at_um`` [x, y, z, um]: fastest metal cell anywhere."""
    from .freesurface import INTERFACE, LIQUID
    xp = get_xp()
    ndi = _ndimage(xp)
    flag, T, fill = md.lbm.flag, md.T, md.lbm.fill
    metal = (flag == LIQUID) | (flag == INTERFACE)
    nan = float("nan")
    out = dict(T_max=nan, u_max=nan, u_max_all=nan, u_max_drops=0.0, drops=0, drop_volume_um3=0.0,
               u_max_all_at_um=[nan, nan, nan])
    if not bool(metal.any()):
        return out
    scale = md.dx / md.dt
    sp = xp.where(metal, xp.sqrt((md.lbm.u ** 2).sum(axis=0)), 0.0) * scale
    out["T_max"] = float(xp.where(metal, T, -xp.inf).max())
    k = int(xp.argmax(sp))
    out["u_max_all"] = float(sp.ravel()[k])
    out["u_max_all_at_um"] = [float((c + 0.5) * md.dx * 1e6) for c in np.unravel_index(k, sp.shape)]
    g = np.indices((3, 3, 3)) - 1
    struct = xp.asarray((np.abs(g).sum(axis=0) <= 2).astype(np.int32))
    lab, n = ndi.label(metal, structure=struct)
    sizes = xp.bincount(lab.ravel(), minlength=int(n) + 1)
    sizes[0] = 0
    main = lab == int(xp.argmax(sizes))
    out["u_max"] = float(xp.where(main, sp, 0.0).max())
    hot = metal & ~main & (T >= md.Ts)
    if bool(hot.any()):
        drop_labels = xp.unique(lab[hot])
        drop = xp.isin(lab, drop_labels)
        out["drops"] = int(drop_labels.size)
        out["drop_volume_um3"] = float(xp.where(drop, fill, 0.0).sum()) * (md.dx * 1e6) ** 3
        out["u_max_drops"] = float(xp.where(drop, sp, 0.0).max())
    return out


def keyhole_metrics(md, x_l, y_l, radius, z_surface, window=3.0):
    """Keyhole depth and shape from the free-surface melt pool ``md`` with the beam at
    (x_l, y_l) [m], 1/e^2 radius ``radius`` [m] and the original surface at ``z_surface`` [m].
    The surface is the fill = 1/2 level of the once-smoothed fill field (the surface the rays
    see; isolated specks of metal in the keyhole do not count).

    * ``depth``: deepest point of the open depression within ``window`` radii of the beam
      axis, below the original surface [m]; ``centre_depth``: the same on the track centreline.
    * ``x_bottom``: where the deepest point is, relative to the beam axis [m] (negative: behind).
    * ``front_tan``: tan of the front-wall angle from the horizontal on the track centreline,
      a straight-line fit to the front wall between 20 and 80 % of the centreline depth.
    * ``opening``: length of the depression along the centreline at 10 % of its depth [m].
    * ``bubbles``: from ``md.bubbles`` if a :class:`BubbleModel` is attached: count, volume
      and equivalent diameters [m]."""
    dx = md.dx
    s = surface_heights(asnumpy(md.lbm.smoothed_fill(1)), dx)
    x = (np.arange(s.shape[0]) + 0.5) * dx
    y = (np.arange(s.shape[1]) + 0.5) * dx
    ix = (np.abs(x - x_l) <= window * radius)
    iy = (np.abs(y - y_l) <= window * radius)
    sub = s[np.ix_(ix, iy)]
    d = np.where(sub > 0, z_surface - sub, -np.inf)            # columns without metal: walls
    k = np.unravel_index(np.argmax(d), d.shape)
    depth = float(d[k])
    xb = float(x[ix][k[0]])
    out = dict(depth=depth, x_bottom=xb - x_l, front_tan=float("nan"), opening=float("nan"), centre_depth=float("nan"))
    j = int(np.argmin(np.abs(y - y_l)))
    prof = np.where(s[:, j] > 0, z_surface - s[:, j], 0.0)
    win = np.nonzero(ix)[0]
    ib = int(win[np.argmax(prof[win])])
    dc = float(prof[ib])
    out["centre_depth"] = dc
    if dc > 2 * dx:
        fr = ib
        while fr + 1 < len(prof) and prof[fr + 1] > 0.1 * dc:
            fr += 1
        bk = ib
        while bk - 1 >= 0 and prof[bk - 1] > 0.1 * dc:
            bk -= 1
        out["opening"] = float((fr - bk + 1) * dx)
        sel = np.arange(ib, fr + 1)
        sel = sel[(prof[sel] >= 0.2 * dc) & (prof[sel] <= 0.8 * dc)]
        if sel.size >= 2:
            slope = np.polyfit(x[sel], prof[sel], 1)[0]
            out["front_tan"] = float(abs(slope))
    bm = getattr(md, "bubbles", None)
    if bm is not None:
        vols = np.array([b["volume"] for b in bm.bubbles]) * dx ** 3
        out["n_bubbles"] = int(vols.size)
        out["bubble_volume"] = float(vols.sum())
        out["bubble_d_eq"] = [float((6.0 * v / np.pi) ** (1.0 / 3.0)) for v in vols]
    return out


LANDING_QUARTERS = (0.0, 0.25, 0.5, 0.75)


def power_landing(md, q, x_l, z_surface, depth, x_bottom, direction=1.0, temperature=True):
    """Where the absorbed power lands on a keyhole scanning along x: shares of the absorbed
    power density ``q`` [W/m^3] on the grid of ``md`` (e.g. the ray tracer's last trace) by
    depth below the original surface ``z_surface`` [m] and by side of the keyhole's deepest point.

    The keyhole is the one :func:`keyhole_metrics` measures with the beam at ``x_l`` [m]: depth
    ``depth`` [m], deepest point at ``x_l + x_bottom``; the beam moves towards +x
    (``direction`` = 1) or -x (-1). Ahead of the deepest point is the front (its side walls
    included), behind it the rear.

    * ``P_abs_W``: the absorbed power [W].
    * ``power_rim``: share absorbed above the original surface (rim, humps, spatter).
    * ``power_front_q1`` ... ``q4`` and ``power_rear_q1`` ... ``q4``: share absorbed in the
      quarters of the depth below the surface (q1: the top 25 %), ahead of and behind the deepest
      point. q4 also takes what lands below the deepest point. With the rim they add up to 1.
    * ``power_depth_mean`` [m]: the absorbed-power-weighted mean depth below the original
      surface (power above it counts negative).
    * ``T_abs_front_lower``, ``T_abs_front_upper``, ``T_abs_rear`` [degC]: the
      absorbed-power-weighted mean surface temperature (``md.surface_T``: the cell or the
      extrapolated one) where the power lands: the lower and upper half of the front and the
      rear, below the surface. Only with ``temperature``.

    With a keyhole shallower than two cells the depth shares and temperatures are NaN."""
    xp = get_xp()
    dx = md.dx
    nx, ny, nz = md.shape
    nan = float("nan")
    out = dict(P_abs_W=0.0, power_rim=nan, power_depth_mean=nan)
    for side in ("front", "rear"):
        out.update({f"power_{side}_q{i + 1}": nan for i in range(4)})
    if temperature:
        out.update(T_abs_front_lower=nan, T_abs_front_upper=nan, T_abs_rear=nan)
    P = xp.asarray(q) * dx ** 3                                   # W per cell
    Pxz = asnumpy(P.sum(axis=1)).astype(float)
    tot = float(Pxz.sum())
    out["P_abs_W"] = tot
    if not tot > 0:
        return out
    x = (np.arange(nx) + 0.5) * dx
    zeta = z_surface - (np.arange(nz) + 0.5) * dx                 # depth below the surface [m]
    out["power_rim"] = float(Pxz[:, zeta < 0].sum() / tot)
    out["power_depth_mean"] = float((Pxz.sum(axis=0) * zeta).sum() / tot)
    if not depth >= 2 * dx:
        return out
    f = zeta / depth
    ahead = (x - (x_l + x_bottom)) * np.sign(direction or 1.0) >= 0
    edges = LANDING_QUARTERS + (np.inf,)
    for i in range(4):
        band = (f >= edges[i]) & (f < edges[i + 1])
        out[f"power_front_q{i + 1}"] = float(Pxz[np.ix_(ahead, band)].sum() / tot)
        out[f"power_rear_q{i + 1}"] = float(Pxz[np.ix_(~ahead, band)].sum() / tot)
    if temperature:
        if getattr(md, "surface_T", "cell") == "extrapolated":
            n, _ = md.lbm.normal_curvature(1)
            T = md._surface_temperature(n)
        else:
            T = md.T
        PT = asnumpy((P * T).sum(axis=1)).astype(float)
        for key, rows, cols in (("T_abs_front_lower", ahead, f >= 0.5),
                                ("T_abs_front_upper", ahead, (f >= 0) & (f < 0.5)),
                                ("T_abs_rear", ~ahead, f >= 0)):
            p = Pxz[np.ix_(rows, cols)].sum()
            if p > 1e-6 * tot:
                out[key] = float(PT[np.ix_(rows, cols)].sum() / p)
    return out


def open_gas_reaches(flag, k_below):
    """True where the gas connected to the top of the domain (the open keyhole and the
    atmosphere) reaches below the cell layer ``k_below``: a keyhole broken through into what
    lies under a slab. Returns (reaches, number of such cells below)."""
    from .freesurface import GAS
    xp = get_xp()
    ndi = _ndimage(xp)
    g = np.indices((3, 3, 3)) - 1
    struct = xp.asarray((np.abs(g).sum(axis=0) <= 2).astype(np.int32))
    flag = xp.asarray(flag)
    lab, n = ndi.label(flag == GAS, structure=struct)
    if int(n) == 0:
        return False, 0
    top = xp.zeros(int(n) + 1, dtype=bool)
    top[lab[:, :, -2].ravel()] = True
    top[0] = False
    below = top[lab[:, :, 1:k_below]]
    cnt = int(below.sum())
    return cnt > 0, cnt


def depth_spectrum(t, depth, t0=None, t1=None, segment=None, f_min=None, smooth=None):
    """Power spectrum of keyhole-depth oscillations (Welch: linear detrend, Hann window, half
    overlap) over the window ``t0 <= t <= t1`` [s].

    The depth series is resampled to its median time step first. ``segment``: Welch segment
    length [s] (default: the whole window, i.e. the finest frequency resolution 1/T at the cost
    of a noisier estimate). Returns a dict with ``f`` [Hz], ``psd`` [m^2/Hz], the window length
    ``T`` and resolution ``df`` [Hz], the mean depth and the rms (std) of its fluctuations [m], the dominant frequency
    ``f_peak`` [Hz] (largest PSD above ``f_min``, default 2/T: slower trends are not
    oscillations), and the fraction of the fluctuation power in the bands below 1 kHz, 1-10 kHz,
    10-50 kHz and above 50 kHz.

    The frequency resolution is 1/T: a 250 us window resolves 4 kHz, so a spectrum in the
    1-10 kHz range X-ray studies report needs tracks of a millisecond or more.

    ``smooth`` [s]: for a non-stationary window (a keyhole deepening and recovering through a
    turn), the fluctuations about a Gaussian running mean of this width (sigma) are analysed
    instead of the depth itself. With 100 us the slow trend (below ~1 kHz) is removed, 3 kHz
    keeps 83 % of its amplitude and 5 kHz all of it."""
    t = np.asarray(t, float)
    d = np.asarray(depth, float)
    m = np.isfinite(d) & np.isfinite(t)
    if t0 is not None:
        m &= t >= t0
    if t1 is not None:
        m &= t <= t1
    t, d = t[m], d[m]
    if t.size < 16:
        raise ValueError("fewer than 16 samples in the window")
    h = float(np.median(np.diff(t)))
    tu = np.arange(t[0], t[-1] + 0.5 * h, h)
    du = np.interp(tu, t, d)
    mean = float(du.mean())
    if smooth:
        k = np.arange(-int(4 * smooth / h), int(4 * smooth / h) + 1) * h
        g = np.exp(-0.5 * (k / smooth) ** 2)
        num = np.convolve(du, g, mode="same")
        den = np.convolve(np.ones_like(du), g, mode="same")
        du = du - num / den
    T = tu[-1] - tu[0] + h
    n = tu.size
    L = n if segment is None else max(16, min(n, int(round(segment / h))))
    step = max(1, L // 2)
    win = np.hanning(L)
    scale = 1.0 / (np.sum(win ** 2) / h)              # one-sided PSD in m^2/Hz
    acc, k = 0.0, 0
    for s in range(0, n - L + 1, step):
        seg = du[s:s + L]
        x = np.arange(L)
        seg = seg - np.polyval(np.polyfit(x, seg, 1), x)
        acc = acc + np.abs(np.fft.rfft(seg * win)) ** 2
        k += 1
    psd = acc / k * scale
    psd[1:-1] *= 2.0
    f = np.fft.rfftfreq(L, h)
    lo = 2.0 / T if f_min is None else f_min
    sel = f >= lo
    f_peak = float(f[sel][np.argmax(psd[sel])]) if sel.any() else float("nan")
    df = f[1] - f[0]
    total = float(np.sum(psd[1:]) * df)
    bands = {}
    for name, (a, b) in {"<1kHz": (0, 1e3), "1-10kHz": (1e3, 1e4), "10-50kHz": (1e4, 5e4), ">50kHz": (5e4, np.inf)}.items():
        bm = (f > 0) & (f >= a) & (f < b)
        bands[name] = float(np.sum(psd[bm]) * df / total) if total > 0 else float("nan")
    return dict(f=f, psd=psd, T=T, df=float(1.0 / T), dt=h, mean=mean, rms=float(du.std()),
                f_peak=f_peak, band_fraction=bands, n=n, segments=k)
