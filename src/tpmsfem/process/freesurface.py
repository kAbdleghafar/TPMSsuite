"""Free-surface lattice Boltzmann melt-pool model (powder-scale LPBF, stage 1).

The melt is a free-surface flow on a D3Q19 lattice; the gas above it is not simulated
(Koerner et al., J. Mater. Process. Technol. 168 (2005) 263; Thuerey, PhD thesis,
Erlangen 2007):

* each cell is GAS, INTERFACE (partly filled, fill level eps = m / rho), LIQUID or WALL;
* interface cells exchange mass with their neighbours from the streamed populations;
  populations that would come from the gas are rebuilt from the gas pressure, which carries
  the Laplace pressure sigma * kappa (curvature from the fill-level field);
* cells fill (m > rho) or empty (m < 0) and the interface layer moves; the excess mass goes
  to the neighbouring interface cells, so the metal mass is conserved to round-off;
* collision: two-relaxation-time (TRT) with Guo forcing, so that the very low viscosity
  of liquid metal (tau ~ 0.51) stays stable;
* melting and solidification act on the flow through a Carman-Kozeny (Darcy) damping
  -C (1 - f_l)^2 / (f_l^3 + b) rho u, applied semi-implicitly so that a solid cell holds
  still for any C. Unmelted metal is therefore part of the lattice and the plate,
  the powder and the melt share one set of cells.

Heat: volumetric enthalpy on the same cells (metal only; finite volume, explicit), with
conduction, first-order upwind advection by the lattice velocity, and the laser absorbed
below the local surface height with an exponential depth (the same discretisation as
:class:`tpmsfem.process.MeltPoolModel`, so the two can be compared).

Stage 1 contains no Marangoni stress, recoil pressure or evaporation; those come next.

Arrays live on the active backend (NumPy or CuPy): the same code runs on a GPU.
Units: SI for the physical interface; the lattice works in lattice units
(dx = dt = 1, reference density 1).
"""
from __future__ import annotations

import io
import pickle
import time
from dataclasses import dataclass, field

import numpy as np

from ..backend import asnumpy, get_xp

GAS, INTERFACE, LIQUID, WALL = 0, 1, 2, 3

# D3Q19: rest, 6 faces, 12 edges
C = np.array([[0, 0, 0],
              [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
              [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
              [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
              [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1]], dtype=np.int64)
W = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)
OPP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17])
Q = 19


def _roll(xp, a, c):
    """Value at x - c (pull from the upstream neighbour along c)."""
    return xp.roll(a, shift=(int(c[0]), int(c[1]), int(c[2])), axis=(0, 1, 2))


def _nb(xp, a, c):
    """Value at the neighbour x + c."""
    return xp.roll(a, shift=(-int(c[0]), -int(c[1]), -int(c[2])), axis=(0, 1, 2))


def _face(xp, h2, h1, h0):
    """Value carried through a link from h1 (donor) to h0 (receiver), h2 the cell beyond the
    donor: the donor's value plus half its van Leer limited slope. It lies between h1 and h0,
    and is h1 where the profile has an extremum at the donor. Both cells of a link evaluate it
    from the same three values (exactly conservative)."""
    a, b = h1 - h2, h0 - h1
    ab = a * b
    pos = ab > 0.0
    return h1 + 0.5 * xp.where(pos, 2.0 * ab / xp.where(pos, a + b, 1.0), 0.0)


class FreeSurfaceLBM:
    """Free-surface D3Q19 TRT lattice Boltzmann solver in lattice units.

    ``flag``: int8 array (nx, ny, nz) with GAS / INTERFACE / LIQUID / WALL; ``fill``: fill
    level of interface cells (1 for liquid). Domain faces should be WALL or GAS cells: the
    shifts are periodic, and only cells next to a wall see across it.
    """

    def __init__(self, flag, fill=None, tau: float = 0.6, sigma: float = 0.0, gravity=(0.0, 0.0, 0.0),
                 magic: float = 3.0 / 16.0, rho_gas: float = 1.0, dtype=np.float64, fill_offset: float = 1e-3,
                 shift=None):
        self.xp = xp = get_xp()
        self.dtype = dtype
        # The populations are stored as f_i - w_i ("shifted") when ``shift`` is True; default:
        # in float32 only. At rest f_i = w_i (1/3, 1/18, 1/36) and the physics is the small
        # deviation from it (1e-6 to 1e-3): stored whole, float32 resolves it to only ~3e-8
        # (the spacing of floats near 1/3), and the rounding of every collision adds up to a
        # mass drift; stored as the deviation, the full 7 digits describe the physics
        # (Lehmann et al., Phys. Rev. E 106, 015308, 2022). Streaming, bounce-back, the
        # gas-side rebuild, the mass exchange and the TRT collision are unchanged in shifted
        # form (w_i = w_opp(i), and the collision uses differences only); the density is
        # 1 + sum(f). float64 stays unshifted (bit-for-bit as before).
        self.shifted = bool(np.dtype(dtype) == np.float32) if shift is None else bool(shift)
        # constants as Python floats: NumPy keeps the array's precision with them (a float64
        # scalar or int64 array element would silently promote float32 arithmetic to float64)
        self._w = [float(v) for v in W]
        self._c = [[float(v) for v in row] for row in C]
        flag = np.asarray(flag, dtype=np.int8)
        self.shape = flag.shape
        self.flag = xp.asarray(flag)
        fill = np.where(flag == LIQUID, 1.0, 0.0) if fill is None else np.asarray(fill, float)
        fill = np.where(flag == LIQUID, 1.0, np.where(flag == INTERFACE, fill, 0.0))
        self.rho = xp.ones(self.shape, dtype=dtype)
        self.u = xp.zeros((3,) + self.shape, dtype=dtype)
        self.mass = xp.asarray(fill, dtype=dtype)
        self.f = self._feq(self.rho, self.u)
        self.set_tau(tau, magic)
        # per-cell relaxation time tau(x, y, z) for temperature-dependent viscosity mu(T), set
        # by a coupler (FreeSurfaceMeltPool.viscosity_model); None uses the scalar ``self.tau``
        self.tau_field = None
        self.sigma = float(sigma)
        # per-cell surface tension (lattice units) for the Laplace pressure, set by a coupler
        # (FreeSurfaceMeltPool.sigma_T): where given it replaces ``sigma``; None: ``sigma`` everywhere
        self.sigma_field = None
        self.g = np.asarray(gravity, float)
        self.rho_gas = float(rho_gas)
        self.off = float(fill_offset)
        self.force = None              # extra body force (3, nx, ny, nz), lattice units, set by a coupler
        self.damping = None            # Darcy coefficient K (lattice units, per step), set by a coupler
        self.gas_pressure = None       # extra gas density (pressure * 3) on interface cells (recoil)
        self.solid = None              # bool mask of solid (unmelted) cells, set by a coupler: two
                                       # touching solid cells exchange no mass
        self.lost_mass = 0.0
        self.kappa = xp.zeros(self.shape, dtype=dtype)
        self.smooth = 1                # smoothing passes for the normal and curvature
        self.u_limit = 0.25            # lattice speed limit (Mach ~0.43); 0 or None: off
        self.h = None                  # optional scalar carried with the mass (e.g. enthalpy per mass):
                                       # moved along every link with the mass flux
        self.h_order = 1               # 1: the donor's value (upwind); 2: the donor's value plus half
                                       # its van Leer limited slope (_face), the new value bounded by
                                       # the cell's and its link partners' values (h_residual books
                                       # what the bound removes)
        self.h_residual = 0.0          # carried quantity (x mass) the bounded update could not place
        from . import freesurface_kernels as _k
        # fused numba kernels on the CPU (float64), fused CUDA kernels on CuPy; "array" (the
        # generic whole-array version, NumPy or CuPy) is the reference
        if xp is np:
            self.kernel = "numba" if (_k.available() and np.dtype(dtype) == np.float64 and not self.shifted) else "array"
        else:
            self.kernel = "cuda" if np.dtype(dtype) in (np.float64, np.float32) else "array"
        self.limited = 0               # most cells limited in one step
        self.min_fragment = 0.5        # isolated interface cells with less metal are dissolved (0: off)
        self.fragments_removed = 0
        # "gradient" (smoothed fill gradient, default) or "height" (height function with
        # consistency checks). The height function is 2-3x more accurate on a frozen surface
        # with exact volume fractions, but in a running simulation it gives larger spurious
        # currents (fill-level noise, switching to the fallback): experimental.
        self.curvature_method = "gradient"
        self.hf_smooth = False             # average the height-function curvature over neighbouring interface cells (experimental)
        self.rebuild_normal = False    # also rebuild populations arriving from the gas side (Koerner); off: no gain here
        # one-way mass exchange between interface cells of different type, after Thuerey (PhD
        # thesis, Erlangen 2007, Table 4.1): a cell with no liquid neighbour may only lose mass to
        # a standard one, a cell with no gas neighbour may only gain. Thuerey moves the whole
        # population; here the usual exchange is clipped to that direction, which stays
        # conservative and bounded (the full drain overdraws nearly empty cells and breaks the
        # bounded heat transport). It keeps stray, nearly empty cells from growing (they spray
        # off a keyhole wall under recoil). False: plain symmetric exchange.
        self.interface_rules = True
        # Smagorinsky constant of a sub-grid (LES) viscosity: the relaxation time of each cell
        # grows with its non-equilibrium stress, tau = (tau0 + sqrt(tau0^2 + 18 sqrt(2) Cs^2
        # |Pi_neq| / rho)) / 2 (Hou et al. 1996; Malaspinas & Sagaut 2012), TRT's odd rate
        # following the magic parameter. Needed when the cell Reynolds number u dx / nu is far
        # above ~10 (liquid Ti-6Al-4V at 20 m/s and 5 um: ~150), where the bare TRT blows up in
        # the bulk melt. 0: off (default).
        self.smagorinsky = 0.0
        # optional curved-wall signed distance field (< 0 inside solid wall, >= 0 in fluid/gas)
        # for Bouzidi linear interpolated bounce-back and smooth wall normals, plus optional
        # wetting contact angle [deg] (0 < theta < 180; None: neutral 90-degree mirror)
        self.wall_sdf = None
        self.contact_angle = None
        self.steps = 0
        self._nk_cache = None          # (key, arrays kept alive, (normal, curvature))

    def set_obstacle(self, sdf, contact_angle=None):
        """Mark cells with ``sdf < 0`` as curved solid ``WALL`` obstacles and store ``wall_sdf``
        for Bouzidi sub-cell bounce-back and smooth wetting normals. ``sdf`` has the lattice
        shape with negative values inside the solid and positive values in fluid/gas.
        Optionally sets ``contact_angle`` [deg]."""
        xp = self.xp
        phi = xp.asarray(sdf, dtype=self.dtype)
        if phi.shape != self.shape:
            raise ValueError(f"sdf shape {phi.shape} does not match lattice shape {self.shape}")
        obs = phi < 0.0
        self.wall_sdf = phi
        if contact_angle is not None:
            self.contact_angle = float(contact_angle)
        if bool(xp.any(obs)):
            self.flag = xp.where(obs, WALL, self.flag).astype(np.int8)
            self.mass = xp.where(obs, 0.0, self.mass)
            self.rho = xp.where(obs, 1.0, self.rho)
            self.u = xp.where(obs[None], 0.0, self.u)
            self._close_layer()
        self._nk_cache = None

    # ------------------------------------------------------------------ basics
    def set_tau(self, tau, magic=3.0 / 16.0):
        self.tau = float(tau)
        self.magic = float(magic)
        self.w_plus = 1.0 / self.tau
        lam = magic / (self.tau - 0.5)
        self.w_minus = 1.0 / (lam + 0.5)

    @property
    def nu(self):
        return (self.tau - 0.5) / 3.0

    def _feq_i(self, i, rho, u, drho=None, usq=None):
        """Equilibrium population i as stored (minus w_i when shifted; ``drho`` = rho - 1,
        computed from rho when not given)."""
        c, w = self._c[i], self._w[i]
        cu = c[0] * u[0] + c[1] * u[1] + c[2] * u[2]
        if usq is None:
            usq = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
        if self.shifted:
            d = rho - 1.0 if drho is None else drho
            return w * (d + rho * (3.0 * cu + 4.5 * cu * cu - 1.5 * usq))
        return w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)

    def _feq(self, rho, u, drho=None):
        """All equilibrium populations as stored (see ``shifted``)."""
        xp = self.xp
        usq = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
        f = xp.empty((Q,) + self.shape, dtype=self.dtype)
        for i in range(Q):
            f[i] = self._feq_i(i, rho, u, drho, usq)
        return f

    def populations(self):
        """The populations f_i themselves (float64), whatever the storage."""
        f = self.f.astype(np.float64)
        if self.shifted:
            f = f + self.xp.asarray(W, dtype=np.float64)[:, None, None, None]
        return f

    def set_shift(self, on):
        """Switch the storage of the populations (shifted: f_i - w_i), converting them."""
        on = bool(on)
        if on == self.shifted:
            return
        f = self.populations() if self.shifted else self.f.astype(np.float64)
        if on:
            f = f - self.xp.asarray(W, dtype=np.float64)[:, None, None, None]
            if self.kernel == "numba":
                self.kernel = "array"
        self.f = f.astype(self.dtype)
        self.shifted = on

    @property
    def fill(self):
        xp = self.xp
        eps = xp.where(self.flag == LIQUID, 1.0, xp.where(self.flag == INTERFACE, self.mass / self.rho, 0.0))
        return xp.clip(eps, 0.0, 1.0)

    def total_mass(self):
        """Metal mass in lattice units (interface cells: their mass; liquid cells: their density),
        summed in float64. With shifted populations a liquid cell's density is taken as
        1 + sum(f_i) from the populations themselves: ``rho`` (and ``mass``) hold 1 + drho
        rounded to the storage precision, which in float32 hides changes below ~6e-8."""
        xp = self.xp
        itf = self.flag == INTERFACE
        liq = self.flag == LIQUID
        m = float(xp.sum(xp.where(itf, self.mass, 0.0), dtype=np.float64))
        if self.shifted:
            d = self.f.sum(axis=0, dtype=np.float64)
            m += float(xp.sum(liq)) + float(xp.sum(xp.where(liq, d, 0.0)))
        else:
            m += float(xp.sum(xp.where(liq, self.mass, 0.0), dtype=np.float64))
        return m + self.lost_mass

    # ------------------------------------------------------------------ curvature
    def _shift_mirror(self, a, ax, d, wall):
        """Neighbour value along axis ``ax`` (d = +1 / -1); across a wall the cell's own value
        (a zero-gradient wall: 90 degree contact angle)."""
        xp = self.xp
        nb = xp.roll(a, -d, ax)
        return xp.where(xp.roll(wall, -d, ax), a, nb)

    def smoothed_fill(self, smooth: int = 1, eps=None):
        """The fill-level field smoothed ``smooth`` times with a [1 2 1] filter per axis;
        walls act as mirrors."""
        e = self.fill if eps is None else eps
        if self.kernel == "cuda":
            from .freesurface_cuda import smoothed_fill
            return smoothed_fill(self.flag, e, smooth, self.dtype)
        wall = self.flag == WALL
        sm = self._shift_mirror
        for _ in range(smooth):
            for ax in range(3):
                e = 0.25 * (sm(e, ax, -1, wall) + 2.0 * e + sm(e, ax, 1, wall))
        return e

    def normal_curvature(self, smooth: int = 1, eps=None):
        """Interface normal (unit, pointing into the liquid) and mean curvature (sum of the
        principal curvatures, positive for a convex liquid) from the fill-level field,
        smoothed ``smooth`` times with a [1 2 1] filter per axis. Walls act as mirrors.

        Without ``eps`` the result is cached until the flag, mass or density arrays change
        (they are replaced, never edited in place), so the coupler and the step share it."""
        if eps is None:
            key = (smooth, id(self.flag), id(self.mass), id(self.rho), self.contact_angle, id(self.wall_sdf))
            if self._nk_cache is not None and self._nk_cache[0] == key:
                return self._nk_cache[2]
            res = self._normal_curvature(smooth, None)
            # keep the arrays alive so that their ids stay unique while cached
            self._nk_cache = (key, (self.flag, self.mass, self.rho, self.wall_sdf), res)
            return res
        return self._normal_curvature(smooth, eps)

    def _normal_curvature(self, smooth, eps):
        xp = self.xp
        if self.kernel == "cuda":
            from .freesurface_cuda import normal_curvature
            return normal_curvature(self.flag, self.fill if eps is None else eps, smooth, self.dtype,
                                    contact_angle=self.contact_angle, wall_sdf=self.wall_sdf)
        wall = self.flag == WALL
        e = self.smoothed_fill(smooth, eps)
        sm = self._shift_mirror
        g = [0.5 * (sm(e, ax, 1, wall) - sm(e, ax, -1, wall)) for ax in range(3)]
        norm = xp.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2) + 1e-12
        n = [gi / norm for gi in g]
        if self.contact_angle is not None:
            n = self._apply_contact_angle(n, wall)
        div = sum(0.5 * (sm(n[ax], ax, 1, wall) - sm(n[ax], ax, -1, wall)) for ax in range(3))
        return xp.stack(n), -div

    def _apply_contact_angle(self, n, wall):
        """Enforce wetting contact angle ``self.contact_angle`` [deg] on triple-line cells
        adjacent to WALL: n_wet = -cos(theta) * n_wall + sin(theta) * t_hat."""
        xp = self.xp
        adj_wall = xp.zeros(self.shape, dtype=bool)
        for ax in range(3):
            adj_wall |= xp.roll(wall, -1, ax) | xp.roll(wall, 1, ax)
        adj = (~wall) & adj_wall
        if not bool(xp.any(adj)):
            return n
        non_wall = (~wall).astype(self.dtype)
        gw_bin = [0.5 * (xp.roll(non_wall, -1, ax) - xp.roll(non_wall, 1, ax)) for ax in range(3)]
        if self.wall_sdf is not None:
            phi = self.wall_sdf
            neg = phi < 0.0
            use_sdf = xp.zeros(self.shape, dtype=bool)
            for ax in range(3):
                use_sdf |= xp.roll(neg, -1, ax) | xp.roll(neg, 1, ax)
            gw_sdf = [0.5 * (xp.roll(phi, -1, ax) - xp.roll(phi, 1, ax)) for ax in range(3)]
            gw = [xp.where(use_sdf, gw_sdf[ax], gw_bin[ax]) for ax in range(3)]
        else:
            gw = gw_bin
        wn = xp.sqrt(gw[0] ** 2 + gw[1] ** 2 + gw[2] ** 2)
        nw = [gw[ax] / xp.maximum(wn, 1e-12) for ax in range(3)]
        n_mag = xp.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
        ndw = n[0] * nw[0] + n[1] * nw[1] + n[2] * nw[2]
        t = [n[ax] - ndw * nw[ax] for ax in range(3)]
        tn = xp.sqrt(t[0] ** 2 + t[1] ** 2 + t[2] ** 2)
        apply = adj & (wn >= 1e-6) & (n_mag >= 1e-4) & (tn >= 1e-4)
        th = float(np.radians(float(self.contact_angle)))
        cth, sth = float(np.cos(th)), float(np.sin(th))
        th_safe = xp.maximum(tn, 1e-12)
        return [xp.where(apply, -cth * nw[ax] + sth * (t[ax] / th_safe), n[ax]) for ax in range(3)]

    def curvature(self):
        return self.normal_curvature()[1]

    def height_function_curvature(self, normal=None, half: int = 3, fallback=None, return_valid=False):
        """Mean curvature by the height-function method (Cummins, Francois & Kothe 2005), with
        the usual consistency checks.

        The fill levels are summed along the axis closest to the interface normal over a
        (2 half + 1)-cell column, giving the local surface height on a 3 x 3 stencil of
        columns, and kappa = -div(grad h / sqrt(1 + |grad h|^2)) (the same expression whichever
        side the liquid is on). The heights are trusted only where all nine columns cross the
        surface cleanly: full liquid (fill > 0.99) at the liquid end of the column and empty
        (fill < 0.01) at the other end. Elsewhere ``fallback`` (default: the smoothed-gradient
        curvature) is used."""
        xp = self.xp
        e = self.fill
        if normal is None or fallback is None:
            n_, k_ = self.normal_curvature(1)
            normal = n_ if normal is None else normal
            fallback = k_ if fallback is None else fallback
        kap = fallback.copy()
        valid = xp.zeros(self.shape, dtype=bool)
        best = xp.argmax(xp.abs(normal), axis=0)
        for a in range(3):
            S = sum(xp.roll(e, k, a) for k in range(-half, half + 1))
            b, c = [ax for ax in range(3) if ax != a]
            # the column ends: +half and -half cells along a
            e_hi, e_lo = xp.roll(e, -half, a), xp.roll(e, half, a)
            na = normal[a]                                   # > 0: liquid towards +a
            ok = xp.where(na > 0, (e_hi > 0.99) & (e_lo < 0.01), (e_lo > 0.99) & (e_hi < 0.01))
            for db in (-1, 0, 1):                            # all nine columns of the stencil
                for dc in (-1, 0, 1):
                    if db or dc:
                        okn = xp.where(na > 0, (xp.roll(xp.roll(e_hi, -db, b), -dc, c) > 0.99)
                                       & (xp.roll(xp.roll(e_lo, -db, b), -dc, c) < 0.01),
                                       (xp.roll(xp.roll(e_lo, -db, b), -dc, c) > 0.99)
                                       & (xp.roll(xp.roll(e_hi, -db, b), -dc, c) < 0.01))
                        ok = ok & okn
            Sp_b, Sm_b = xp.roll(S, -1, b), xp.roll(S, 1, b)
            Sp_c, Sm_c = xp.roll(S, -1, c), xp.roll(S, 1, c)
            hb, hc = 0.5 * (Sp_b - Sm_b), 0.5 * (Sp_c - Sm_c)
            hbb, hcc = Sp_b - 2.0 * S + Sm_b, Sp_c - 2.0 * S + Sm_c
            hbc = 0.25 * (xp.roll(Sp_b, -1, c) - xp.roll(Sp_b, 1, c) - xp.roll(Sm_b, -1, c) + xp.roll(Sm_b, 1, c))
            k_a = -(hbb * (1.0 + hc * hc) + hcc * (1.0 + hb * hb) - 2.0 * hb * hc * hbc) / (1.0 + hb * hb + hc * hc) ** 1.5
            use = (best == a) & ok
            kap = xp.where(use, k_a, kap)
            valid = valid | use
        if self.hf_smooth:
            # average over the interface cells of the 3 x 3 x 3 neighbourhood (curvature
            # extension): removes the switching noise between valid and fallback cells
            itf = (self.flag == INTERFACE).astype(self.dtype)
            num, den = kap * itf, itf.copy()
            for i in range(1, Q):
                num = num + _nb(xp, kap * itf, C[i])
                den = den + _nb(xp, itf, C[i])
            kap = xp.where(den > 0, num / xp.maximum(den, 1.0), kap)
        return (kap, valid) if return_valid else kap

    # ------------------------------------------------------------------ one step
    def step(self):
        xp = self.xp
        flag, f = self.flag, self.f
        fluid = (flag == LIQUID) | (flag == INTERFACE)
        itf = flag == INTERFACE
        # gas density at the interface: Laplace pressure (+ recoil, set by a coupler)
        nrm, kap = self.normal_curvature(self.smooth)
        if self.sigma != 0.0 and self.curvature_method == "height":
            kap = self.height_function_curvature(nrm, fallback=kap)
        if self.sigma != 0.0:
            self.kappa = xp.clip(kap, -0.5, 0.5)
            sig = self.sigma if self.sigma_field is None else self.sigma_field
            rho_g = self.rho_gas + 3.0 * sig * self.kappa
        else:
            rho_g = xp.full(self.shape, self.rho_gas, dtype=self.dtype)
        if self.gas_pressure is not None:
            rho_g = rho_g + self.gas_pressure
        if self.kernel == "numba" and not self.rebuild_normal:
            self._step_numba(flag, fluid, itf, rho_g)
            return
        if self.kernel == "cuda" and not self.rebuild_normal:
            self._step_cuda(flag, fluid, itf, rho_g)
            return
        u = self.u
        eps = self.fill
        itype = self._itype(flag, itf)
        # streaming (pull), wall bounce-back, gas reconstruction, mass exchange
        fs = xp.empty_like(f)
        dm = xp.zeros(self.shape, dtype=self.dtype)
        carry = self.h is not None
        if carry:
            liq = flag == LIQUID
            m_old = xp.where(itf, self.mass, xp.where(liq, self.rho, 0.0))
            E_in = xp.zeros(self.shape, dtype=self.dtype)
            M_in = xp.zeros(self.shape, dtype=self.dtype)
            M_out = xp.zeros(self.shape, dtype=self.dtype)
            order2 = self.h_order == 2
            if order2:
                E_out = xp.zeros(self.shape, dtype=self.dtype)
                H_lo, H_hi = self.h.copy(), self.h.copy()
        for i in range(Q):
            c = C[i]
            fi = _roll(xp, f[i], c)
            if i == 0:
                fs[0] = fi
                continue
            src = _roll(xp, flag, c)
            o = OPP[i]
            if self.wall_sdf is not None:
                phi_c = self.wall_sdf
                phi_s = _roll(xp, phi_c, c)
                use_b = (src == WALL) & (phi_c > 0.0) & (phi_s < 0.0)
                if bool(use_b.any()):
                    qw = xp.clip(phi_c / xp.where(use_b, phi_c - phi_s, 1.0), 1e-3, 1.0)
                    bf = _nb(xp, flag, c)
                    b_ok = (bf == LIQUID) | (bf == INTERFACE)
                    fi_lt = xp.where(b_ok, 2.0 * qw * f[o] + (1.0 - 2.0 * qw) * _nb(xp, f[o], c), f[o])
                    inv = 0.5 / xp.maximum(qw, 0.5)
                    fi_ge = inv * f[o] + (1.0 - inv) * f[i]
                    fi_wall = xp.where(use_b, xp.where(qw < 0.5, fi_lt, fi_ge), f[o])
                    fs[0] = fs[0] - xp.where(use_b, fi_wall - f[o], 0.0)
                else:
                    fi_wall = f[o]
                fi = xp.where(src == WALL, fi_wall, fi)
            else:
                fi = xp.where(src == WALL, f[o], fi)
            ex = fi - f[o]                                   # mass exchange uses the streamed values
            if self.interface_rules:
                # between interface cells of different types: drain-only / fill-only (Thuerey)
                a_t, b_t = itype, _roll(xp, itype, c)
                one_way = (src == INTERFACE) & (a_t != b_t)
                loss = (a_t == 1) | (b_t == 2)
                ex_itf = xp.where(one_way, xp.where(loss, xp.minimum(ex, 0.0), xp.maximum(ex, 0.0)), ex)
            else:
                ex_itf = ex
            # rebuild what comes from the gas, and (Koerner 2005) everything arriving from the
            # gas side of the interface, so the gas pressure acts evenly on a staircase surface
            cn = self._c[i][0] * nrm[0] + self._c[i][1] * nrm[1] + self._c[i][2] * nrm[2]
            rebuild = itf & ((src == GAS) | ((cn > 0.0) & (src != WALL) & self.rebuild_normal))
            if bool(rebuild.any()):
                rec = self._feq_i(i, rho_g, u) + self._feq_i(o, rho_g, u) - f[o]
                fi = xp.where(rebuild, rec, fi)
            fs[i] = fi
            # mass exchange of interface cells with liquid / interface neighbours
            src_eps = _roll(xp, eps, c)
            wgt = xp.where(src == LIQUID, 1.0, xp.where(src == INTERFACE, 0.5 * (eps + src_eps), 0.0))
            if self.solid is not None:                 # touching solid interface cells (cold powder): nothing
                wgt = xp.where(self.solid & _roll(xp, self.solid, c) & (src == INTERFACE), 0.0, wgt)
            dm += xp.where(itf, wgt * ex_itf, 0.0)
            if carry:
                # mass through this link: weighted for interface cells, full for liquid cells
                J = xp.where(itf, wgt * ex_itf, xp.where(liq & ((src == LIQUID) | (src == INTERFACE)), ex, 0.0))
                Jp = xp.maximum(J, 0.0)
                M_in += Jp
                if order2:
                    # inflow from n = x - c: (x - 2c, n, x); outflow to n: (x + c, x, n); a third
                    # cell that is not metal gives the donor's own value
                    h, hn = self.h, _roll(xp, self.h, c)
                    f_in = xp.where(_roll(xp, fluid, 2 * c), _face(xp, _roll(xp, h, 2 * c), hn, h), hn)
                    f_out = xp.where(_nb(xp, fluid, c), _face(xp, _nb(xp, h, c), h, hn), h)
                    Jm = -xp.minimum(J, 0.0)
                    E_in += Jp * f_in
                    E_out += Jm * f_out
                    M_out += Jm
                    act = J != 0.0
                    H_lo = xp.where(act, xp.minimum(H_lo, hn), H_lo)
                    H_hi = xp.where(act, xp.maximum(H_hi, hn), H_hi)
                else:
                    E_in += Jp * _roll(xp, self.h, c)
                    M_out -= xp.minimum(J, 0.0)
        self.mass = xp.where(itf, self.mass + dm, self.mass)
        # macroscopic fields
        if self.shifted:
            drho = fs[0].copy()
            for i in range(1, Q):
                drho += fs[i]
            drho = xp.where(fluid, drho, 0.0)
            rho = 1.0 + drho
        else:
            rho = fs.sum(axis=0)
            rho = xp.where(fluid, rho, 1.0)
            drho = None
        j = xp.stack([sum(float(C[i, a]) * fs[i] for i in range(Q) if C[i, a] != 0) for a in range(3)])
        F = xp.zeros((3,) + self.shape, dtype=self.dtype)
        for a in range(3):
            if self.g[a] != 0.0:
                F[a] = rho * float(self.g[a])
        if self.force is not None:
            F = F + self.force
        K = self.damping if self.damping is not None else 0.0
        u = (j + 0.5 * F) / rho / (1.0 + 0.5 * K)
        if self.u_limit:
            # speed limiter (lattice Mach number): keeps violent recoil-driven spots stable;
            # counts how many cells it touched
            sp = xp.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
            over = sp > self.u_limit
            if bool(over.any()):
                self.limited = max(self.limited, int(xp.sum(over & fluid)))
                u = u * xp.where(over, self.u_limit / xp.maximum(sp, 1e-30), 1.0)
        F = F - K * rho * u
        u = xp.where(fluid, u, 0.0)
        F = xp.where(fluid, F, 0.0)
        # TRT collision with Guo forcing
        feq = self._feq(rho, u, drho)
        wp, wm = self.w_plus, self.w_minus
        t0 = self.tau if self.tau_field is None else self.tau_field
        if self.smagorinsky > 0.0:
            # non-equilibrium momentum flux, its norm, and the cell's relaxation rates
            neq = fs - feq
            P = {}
            for a in range(3):
                for b in range(a, 3):
                    P[a, b] = sum(float(C[i, a] * C[i, b]) * neq[i] for i in range(Q) if C[i, a] * C[i, b] != 0)
            Pn = xp.sqrt(P[0, 0] ** 2 + P[1, 1] ** 2 + P[2, 2] ** 2 + 2.0 * (P[0, 1] ** 2 + P[0, 2] ** 2 + P[1, 2] ** 2))
            te = 0.5 * (t0 + xp.sqrt(t0 * t0 + float(18.0 * np.sqrt(2.0)) * self.smagorinsky ** 2 * Pn / rho))
            wp = 1.0 / te
            wm = 1.0 / (self.magic / (te - 0.5) + 0.5)
        elif self.tau_field is not None:
            wp = 1.0 / t0
            wm = 1.0 / (self.magic / (t0 - 0.5) + 0.5)
        uF = u[0] * F[0] + u[1] * F[1] + u[2] * F[2]
        out = xp.empty_like(fs)
        for i in range(Q):
            o = OPP[i]
            fp, fm = 0.5 * (fs[i] + fs[o]), 0.5 * (fs[i] - fs[o])
            ep, em = 0.5 * (feq[i] + feq[o]), 0.5 * (feq[i] - feq[o])
            c, w = self._c[i], self._w[i]
            cF = c[0] * F[0] + c[1] * F[1] + c[2] * F[2]
            cu = c[0] * u[0] + c[1] * u[1] + c[2] * u[2]
            Sp = w * (9.0 * cu * cF - 3.0 * uF)
            Sm = w * 3.0 * cF
            out[i] = fs[i] - wp * (fp - ep) - wm * (fm - em) + (1.0 - 0.5 * wp) * Sp + (1.0 - 0.5 * wm) * Sm
        self.f = xp.where(fluid[None], out, fs)
        self.rho, self.u = rho, u
        self.mass = xp.where(flag == LIQUID, rho, self.mass)
        if carry and order2:
            self._mix2(fluid, m_old, M_in, E_in, M_out, E_out, H_lo, H_hi)
        elif carry:
            self._mix(fluid, m_old, M_in, E_in, M_out)
        self._convert()
        self.steps += 1

    def _itype(self, flag, itf):
        """Interface cell type for the exchange rules: 0 standard, 1 no liquid neighbour,
        2 no gas neighbour (int8; zero everywhere when the rules are off)."""
        xp = self.xp
        if not self.interface_rules:
            return xp.zeros(self.shape, dtype=np.int8)
        if self.kernel == "cuda":
            from .freesurface_cuda import itype
            return itype(flag, self.dtype)
        no_liq = itf & ~self._any_nb(flag == LIQUID)
        no_gas = itf & ~self._any_nb(flag == GAS)
        return xp.where(no_liq, 1, xp.where(no_gas, 2, 0)).astype(np.int8)

    def _step_numba(self, flag, fluid, itf, rho_g):
        """The same step as the array version, fused into one numba pass per cell."""
        from .freesurface_kernels import stream_collide
        sh = self.shape
        carry = self.h is not None
        if carry:
            m_old = np.where(itf, self.mass, np.where(flag == LIQUID, self.rho, 0.0))
        f_out = np.empty_like(self.f)
        rho, u, mass = np.empty(sh), np.empty((3,) + sh), np.empty(sh)
        E_in, M_in, M_out = (np.empty(sh), np.empty(sh), np.empty(sh)) if carry else (np.empty((1, 1, 1)),) * 3
        solid = self.solid if self.solid is not None else np.zeros(sh, bool)
        force = self.force if self.force is not None else np.zeros((3,) + sh)
        damp = self.damping if isinstance(self.damping, np.ndarray) else np.full(sh, float(self.damping or 0.0))
        h = self.h if carry else np.zeros((1, 1, 1))
        order = 2 if (carry and self.h_order == 2) else 1
        E_out, H_lo, H_hi = (np.empty(sh), np.empty(sh), np.empty(sh)) if order == 2 else (np.empty((1, 1, 1)),) * 3
        has_tau = self.tau_field is not None
        tau_arr = np.ascontiguousarray(self.tau_field, dtype=np.float64) if has_tau else np.empty((1, 1, 1))
        has_sdf = self.wall_sdf is not None
        sdf_arr = np.ascontiguousarray(self.wall_sdf, dtype=np.float64) if has_sdf else np.empty((1, 1, 1))
        n_lim = stream_collide(self.f, np.ascontiguousarray(flag), self.mass, np.ascontiguousarray(self.fill),
                               np.ascontiguousarray(rho_g), self.u, h, np.ascontiguousarray(solid),
                               np.ascontiguousarray(force), np.ascontiguousarray(damp), self.g.astype(np.float64),
                               self.w_plus, self.w_minus, float(self.u_limit or 0.0), carry, C, W, OPP,
                               f_out, rho, u, mass, E_in, M_in, M_out, np.ascontiguousarray(self._itype(flag, itf)),
                               self.tau, self.magic, float(self.smagorinsky), order, E_out, H_lo, H_hi,
                               tau_arr, has_tau, sdf_arr, has_sdf)
        self.limited = max(self.limited, int(n_lim))
        self.f, self.rho, self.u, self.mass = f_out, rho, u, mass
        if carry and order == 2:
            self._mix2(fluid, m_old, M_in, E_in, M_out, E_out, H_lo, H_hi)
        elif carry:
            self._mix(fluid, m_old, M_in, E_in, M_out)
        self._convert()
        self.steps += 1

    def _step_cuda(self, flag, fluid, itf, rho_g):
        """The same step as the array version, fused into one CUDA thread per cell."""
        from .freesurface_cuda import stream_collide
        xp = self.xp
        carry = self.h is not None
        if carry:
            m_old = xp.where(itf, self.mass, xp.where(flag == LIQUID, self.rho, 0.0))
        f_out, rho, u, mass, E_in, M_in, M_out, n_lim, order2 = stream_collide(self, flag, self._itype(flag, itf),
                                                                               rho_g, self.fill)
        self.limited = max(self.limited, n_lim)
        self.f, self.rho, self.u, self.mass = f_out, rho, u, mass
        if carry and order2 is not None:
            self._mix2(fluid, m_old, M_in, E_in, M_out, *order2)
        elif carry:
            self._mix(fluid, m_old, M_in, E_in, M_out)
        self._convert()
        self.steps += 1

    # ------------------------------------------------------------------ interface motion
    def _any_nb(self, mask):
        xp = self.xp
        if self.kernel == "numba":
            from .freesurface_kernels import nb_any
            return nb_any(np.ascontiguousarray(mask, dtype=np.bool_), C)
        if self.kernel == "cuda":
            from .freesurface_cuda import nb_any
            return nb_any(mask, self.dtype)
        out = xp.zeros(self.shape, dtype=bool)
        for i in range(1, Q):
            out |= _nb(xp, mask, C[i])
        return out

    def _nb_sum(self, a):
        """Sum of ``a`` over the 18 neighbours."""
        xp = self.xp
        if self.kernel == "numba":
            from .freesurface_kernels import nb_sum
            return nb_sum(np.ascontiguousarray(a, dtype=np.float64), C)
        if self.kernel == "cuda":
            from .freesurface_cuda import nb_sums
            return nb_sums([a], self.dtype)[0]
        out = xp.zeros(self.shape, dtype=self.dtype)
        for i in range(1, Q):
            out += _nb(xp, a, C[i])
        return out

    def _nb_sums(self, *arrays):
        """Neighbour sums of several fields (one pass with the numba kernel)."""
        if self.kernel == "numba":
            from .freesurface_kernels import nb_sum_stack
            return list(nb_sum_stack(np.ascontiguousarray(np.stack(arrays), dtype=np.float64), C))
        if self.kernel == "cuda":
            from .freesurface_cuda import nb_sums
            return nb_sums(list(arrays), self.dtype)
        return [self._nb_sum(a) for a in arrays]

    def _feq_cells(self, mask, rho, u):
        """Equilibrium populations written into ``self.f`` only at the cells in ``mask``."""
        xp = self.xp
        idx = xp.nonzero(mask)
        r = rho[idx]
        uu = [u[a][idx] for a in range(3)]
        usq = uu[0] ** 2 + uu[1] ** 2 + uu[2] ** 2
        for i in range(Q):
            self.f[i][idx] = self._feq_i(i, r, uu, None, usq)

    def _mix(self, mask, m_before, m_in, E_in, m_out, extra_true=None):
        """Update the carried value h of the cells in ``mask``: mass ``m_in`` arrives carrying
        ``E_in`` (= mass x its h), mass ``m_out`` leaves at the cell's own h. The new h is the
        mass-weighted mean of what stays and what arrives, so it never leaves the range of the
        values involved, and it is exact (conservative) unless a cell sends out more than it
        held; that difference is added to ``h_residual``."""
        if self.kernel == "cuda" and extra_true is None:
            from .freesurface_cuda import mix
            self.h, res = mix(mask, self.h, m_before, m_in, E_in, m_out, self.dtype)
            self.h_residual += res
            return
        xp = self.xp
        h = self.h
        base = xp.maximum(m_before - m_out, 0.0)
        denom = base + m_in
        h_new = xp.where(denom > 1e-12, (base * h + E_in) / xp.maximum(denom, 1e-12), h)
        m_after = m_before + m_in - m_out
        exact = m_before * h + E_in - m_out * h
        if extra_true is not None:
            exact = exact + extra_true
        self.h_residual += float(xp.sum(xp.where(mask, exact - m_after * h_new, 0.0)))
        self.h = xp.where(mask, h_new, h)

    def _mix2(self, mask, m_before, m_in, E_in, m_out, E_out, lo, hi):
        """The second-order update (h_order 2): mass ``m_out`` leaves carrying ``E_out`` (its link
        values, not the cell's own h). The new h is the exact balance divided by the new mass,
        bounded to [lo, hi] (the cell's and its active link partners' values); what the bound
        removes, and what an emptied cell cannot hold, is added to ``h_residual``."""
        if self.kernel == "cuda":
            from .freesurface_cuda import mix2
            self.h, res = mix2(mask, self.h, m_before, m_in, E_in, m_out, E_out, lo, hi, self.dtype)
            self.h_residual += res
            return
        xp = self.xp
        h = self.h
        m_after = m_before + m_in - m_out
        exact = m_before * h + E_in - E_out
        h_new = xp.where(m_after > 1e-12, exact / xp.maximum(m_after, 1e-12), h)
        h_new = xp.minimum(xp.maximum(h_new, lo), hi)
        self.h_residual += float(xp.sum(xp.where(mask, exact - m_after * h_new, 0.0)))
        self.h = xp.where(mask, h_new, h)

    def _distribute(self, excess, src_mask, recv_mask):
        """Spread ``excess`` of the cells in ``src_mask`` equally over their neighbours in
        ``recv_mask``; what has no receiver is spread over all interface cells."""
        xp = self.xp
        if not bool(xp.any(src_mask)):
            return
        ex = xp.where(src_mask, excess, 0.0)
        n = self._nb_sum(recv_mask.astype(self.dtype))
        share = xp.where(n > 0, ex / xp.maximum(n, 1.0), 0.0)
        if self.h is None:
            got = self._nb_sum(share)
        else:
            # positive excess brings the donor's h; a deficit is taken at the receiver's own h
            # (bounded), and the difference to the donor's value is booked in h_residual
            sp, sn = xp.maximum(share, 0.0), xp.minimum(share, 0.0)
            got_p, got_hp, got_n, got_hn = self._nb_sums(sp, sp * self.h, sn, sn * self.h)
            got = got_p + got_n
            r = recv_mask
            self._mix(r, self.mass, xp.where(r, got_p, 0.0), xp.where(r, got_hp, 0.0), xp.where(r, -got_n, 0.0),
                      extra_true=xp.where(r, got_hn - got_n * self.h, 0.0))
        self.mass = self.mass + xp.where(recv_mask, got, 0.0)
        orphan_mask = src_mask & (n <= 0)
        orphan = float(xp.sum(xp.where(orphan_mask, ex, 0.0)))
        if orphan != 0.0:
            n_itf = int(xp.sum(recv_mask))
            if n_itf:
                if self.h is not None:                # spread at the receivers' own h; book the difference
                    orphan_E = float(xp.sum(xp.where(orphan_mask, ex * self.h, 0.0)))
                    applied = float(xp.sum(xp.where(recv_mask, self.h, 0.0))) * orphan / n_itf
                    self.h_residual += orphan_E - applied
                self.mass = self.mass + xp.where(recv_mask, orphan / n_itf, 0.0)
            else:
                self.lost_mass += orphan

    def _convert(self):
        if self.kernel == "cuda":
            from .freesurface_cuda import convert_cuda
            convert_cuda(self)
            return
        xp = self.xp
        flag, rho, m = self.flag, self.rho, self.mass
        itf = flag == INTERFACE
        fill = itf & (m > (1.0 + self.off) * rho)
        empty = itf & (m < -self.off * rho) & ~fill
        if not bool(fill.any()) and not bool(empty.any()):
            self._close_layer()
            return
        excess_fill = m - rho
        excess_empty = m.copy()
        # filling: gas neighbours become interface, initialised from their fluid neighbours
        new_itf = (flag == GAS) & self._any_nb(fill)
        if bool(new_itf.any()):
            fluid = (flag == LIQUID) | (flag == INTERFACE)
            fl = fluid.astype(self.dtype)
            fields = [fl, fl * rho, fl * self.u[0], fl * self.u[1], fl * self.u[2]]
            if self.h is not None:
                fields.append(fl * self.h)
            sums = self._nb_sums(*fields)
            cnt, s_rho = sums[0], sums[1]
            s_u = xp.stack(sums[2:5])
            r0 = xp.where(cnt > 0, s_rho / xp.maximum(cnt, 1.0), 1.0)
            u0 = s_u / xp.maximum(cnt, 1.0)
            if self.h is not None:                     # new cells hold no mass yet: neighbours' value
                s_h = sums[5]
                self.h = xp.where(new_itf & (cnt > 0), s_h / xp.maximum(cnt, 1.0), self.h)
            self._feq_cells(new_itf, r0, u0)
            self.rho = xp.where(new_itf, r0, self.rho)
            self.u = xp.where(new_itf[None], u0, self.u)
            self.mass = xp.where(new_itf, 0.0, self.mass)
            flag = xp.where(new_itf, INTERFACE, flag).astype(np.int8)
        flag = xp.where(fill, LIQUID, flag).astype(np.int8)
        # emptying: liquid neighbours become interface (full)
        new_from_liq = (flag == LIQUID) & self._any_nb(empty)
        flag = xp.where(new_from_liq, INTERFACE, flag).astype(np.int8)
        flag = xp.where(empty, GAS, flag).astype(np.int8)
        self.flag = flag
        self.mass = xp.where(fill, self.rho, self.mass)
        self.mass = xp.where(empty, 0.0, self.mass)
        itf_now = self.flag == INTERFACE
        self._distribute(excess_fill, fill, itf_now)
        self._distribute(excess_empty, empty, itf_now)
        self._close_layer()

    def _close_layer(self):
        """Keep the interface closed: liquid cells next to gas become (full) interface
        cells; interface cells without gas neighbours become liquid. Isolated interface cells
        (no liquid or interface neighbour) holding less than ``min_fragment`` of a cell are
        dissolved: debris below the grid resolution, not resolvable spatter. Their mass goes to
        the interface (mass is conserved) and their heat is booked in ``h_residual``."""
        if self.kernel == "cuda":
            from .freesurface_cuda import close_layer_cuda
            close_layer_cuda(self)
            return
        xp = self.xp
        if self.min_fragment > 0.0:
            fl = (self.flag == LIQUID) | (self.flag == INTERFACE)
            lonely = (self.flag == INTERFACE) & ~self._any_nb(fl) & (self.mass < self.min_fragment)
            if bool(lonely.any()):
                excess = self.mass.copy()
                self.flag = xp.where(lonely, GAS, self.flag).astype(np.int8)
                self.mass = xp.where(lonely, 0.0, self.mass)
                self.fragments_removed += int(xp.sum(lonely))
                self._distribute(excess, lonely, self.flag == INTERFACE)
        gas = self.flag == GAS
        liq_gas = (self.flag == LIQUID) & self._any_nb(gas)
        if bool(liq_gas.any()):
            self.flag = xp.where(liq_gas, INTERFACE, self.flag).astype(np.int8)
        itf = self.flag == INTERFACE
        no_gas = itf & ~self._any_nb(self.flag == GAS)
        if bool(no_gas.any()):
            excess = self.mass - self.rho
            self.flag = xp.where(no_gas, LIQUID, self.flag).astype(np.int8)
            self.mass = xp.where(no_gas, self.rho, self.mass)
            self._distribute(excess, no_gas, self.flag == INTERFACE)


# ====================================================================== LPBF coupling
@dataclass
class SahooSurfaceTension:
    """Surface tension of a melt with a surface-active solute (Sahoo, DebRoy & McNallan,
    Metall. Trans. B 19 (1988) 483):

        sigma(T) = sigma_m - A (T - T_m) - R T Gamma_s ln(1 + K a_s),
        K = k1 exp(-dH0 / (R T)),

    so dsigma/dT = -A - R Gamma_s ln(1 + K a_s) - K a_s / (1 + K a_s) * Gamma_s dH0 / T.
    With a surface-active solute (sulfur, oxygen) dsigma/dT is positive at lower temperatures
    (inward Marangoni flow) and negative at higher ones. Defaults: the Fe-S constants of
    Sahoo et al.; ``a_s`` is the solute activity (~ wt%). T in degC."""
    a_s: float = 0.005
    A: float = 4.3e-4               # N/(m K), slope of the pure solvent
    gamma_s: float = 1.3e-8         # kmol/m^2, surface excess at saturation
    dH0: float = -1.66e8            # J/kmol, standard heat of adsorption
    k1: float = 3.18e-3             # entropy factor
    sigma_m: float = 1.8            # N/m at T_m
    T_m: float = 1350.0             # degC
    R: float = 8314.462618          # J/(kmol K)

    def _K(self, T, xp=np):
        Tk = xp.maximum(T + 273.15, 300.0)
        return self.k1 * xp.exp(xp.minimum(-self.dH0 / (self.R * Tk), 60.0)), Tk

    def sigma(self, T, xp=np):
        K, Tk = self._K(T, xp)
        return (self.sigma_m - self.A * (T - self.T_m)
                - self.R * Tk * self.gamma_s * xp.log1p(K * self.a_s))

    def dsigma_dT(self, T, xp=np):
        K, Tk = self._K(T, xp)
        Ka = K * self.a_s
        return -self.A - self.R * self.gamma_s * xp.log1p(Ka) - Ka / (1.0 + Ka) * self.gamma_s * self.dH0 / Tk

    def zero_crossing(self, lo=1000.0, hi=4000.0):
        """Temperature [degC] where dsigma/dT changes sign (inward below, outward above)."""
        T = np.linspace(lo, hi, 30001)
        d = self.dsigma_dT(T)
        k = np.nonzero(np.diff(np.sign(d)))[0]
        return float(T[k[0]]) if len(k) else float("nan")



@dataclass
class ArrheniusViscosity:
    """Temperature-dependent dynamic viscosity mu(T) = mu0 * exp(E_a / (R * T_K)) [Pa s],
    clamped to [mu_min, mu_max]. Defaults: Ti-6Al-4V liquid viscosity fit (~2.7 mPa s near
    liquidus 1933 K, ~1.2 mPa s at 3500 K)."""
    mu0: float = 4.6e-4       # Pa s
    E_a: float = 28500.0      # J/mol
    mu_min: float = 5e-4      # Pa s
    mu_max: float = 2e-2      # Pa s

    def mu(self, T, xp=np):
        """Dynamic viscosity [Pa s] at temperature T [degC]."""
        Tk = xp.maximum(T + 273.15, 300.0)
        expo = xp.minimum(self.E_a / (8.314462618 * Tk), 40.0)
        return xp.clip(self.mu0 * xp.exp(expo), self.mu_min, self.mu_max)


@dataclass
class LBMResult:
    dx: float
    dt: float
    T: np.ndarray
    T_peak: np.ndarray
    flag: np.ndarray
    fill: np.ndarray
    surface: np.ndarray            # surface height per column [m] (metal fill)
    u_max: float                   # m/s
    mass_error: float              # relative
    energy_balance: float          # (dE - absorbed + lost) / absorbed
    absorbed: float                # J
    steps: int
    seconds: float
    mlups: float
    energy_residual: float = 0.0   # part of the energy error booked by the bounded transport (relative)
    solidification: object = None  # optional MeltPoolResult-compatible G/R thermal history
    solute: object = None          # optional volatile-element mole fraction field (nx, ny, nz)
    powder: object = None          # bool, cells of powder particles that have not melted (nx, ny, nz)
    snapshots: list = field(default_factory=list)   # (t, T, fill) every ``snapshot_every`` steps of ``run``


class _PlainUnpickler(pickle.Unpickler):
    """Reads the numbers, dicts and arrays of a checkpoint and refuses anything else, so that a
    checkpoint from someone else cannot run code."""

    _NAMES = {"numpy": {"ndarray", "dtype", "_reconstruct", "scalar", "_frombuffer"}, "cupy": {"array", "ndarray"},
              "_codecs": {"encode"}}

    def find_class(self, module, name):
        if name in self._NAMES.get(module.split(".")[0], ()):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"checkpoint refers to {module}.{name}, which is not plain data")


class FreeSurfaceMeltPool:
    """Laser melting of a metal plate (optionally with powder) on the free-surface lattice.

    The domain is ``nx * ny * nz`` cells of size ``dx`` [m]; ``metal`` is a boolean array
    (True where there is metal at the start: plate and powder particles), with gas above.
    ``material``: :class:`tpmsfem.fem.materials.Material` with ``ThermalProperties`` (tpmsfem
    units; converted to SI here). ``viscosity`` [Pa s], ``sigma`` [N/m] surface tension.
    ``dt`` [s] sets the lattice time step; tau follows from the viscosity.
    ``mushy_C`` [1/s]: Carman-Kozeny constant of the Darcy damping.
    """

    def __init__(self, material, dx: float, metal, *, dt: float = 1e-7, viscosity: float = 5e-3,
                 sigma: float = 1.8, mushy_C: float = 1e9, T0: float = 25.0, T_max: float = 6000.0,
                 dtype=np.float64, magic: float = 3.0 / 16.0, smooth_surface_tension: bool = True,
                 dsigma_dT: float = 0.0, evaporation=None, recoil_factor: float = 0.54, emissivity: float = 0.0,
                 T_ambient: float = 25.0, gravity=(0.0, 0.0, -9.81), energy_transport: str = "fv",
                 thermal_expansion: float = 0.0, viscosity_model=None, evap_mass_loss: bool = False,
                 contact_angle=None, heat_window: bool = False, record_solidification: bool = False,
                 track_composition: bool = False, solute_index=None, D_solute: float = 5e-9):
        th = material.thermal
        self.xp = xp = get_xp()
        self.dtype = dtype
        self.dx, self.dt = float(dx), float(dt)
        metal = np.asarray(metal)
        self.shape = metal.shape
        wall = np.zeros(self.shape, bool)
        wall[0, :, :] = wall[-1, :, :] = wall[:, 0, :] = wall[:, -1, :] = wall[:, :, 0] = wall[:, :, -1] = True
        if metal.dtype == bool:
            fill = metal.astype(float)
        else:                                       # fill levels, e.g. from process.powder.voxelise
            fill = np.clip(metal.astype(float), 0.0, 1.0)
            fill[fill < 0.02] = 0.0
        fill[wall] = 0.0
        metal = fill > 0.0
        # SI properties
        self.rho0 = th.rho * 1e12
        tt, HH = th.enthalpy_table(T_lo=T0 - 50.0, T_hi=T_max, dT=1.0)
        self._tt = xp.asarray(tt, dtype=dtype)
        self._HH = xp.asarray(HH * 1e6, dtype=dtype)                    # mJ/mm^3 -> J/m^3
        self._kT = xp.asarray(th.conductivity(tt), dtype=dtype)
        dtt = np.diff(tt)
        self._uniform_table = bool(len(tt) > 1 and np.allclose(dtt, dtt[0], rtol=1e-12, atol=0.0))
        self.Ts, self.Tl = float(th.T_solidus), float(th.T_liquidus)
        self.T0 = float(T0)
        rc = self.rho0 * np.interp(tt, th.T, th.cp) * 1e-6
        alpha = th.conductivity(tt) / rc
        dt_heat = dx * dx / (6.0 * alpha.max())
        if self.dt > 0.9 * dt_heat:
            raise ValueError(f"dt = {dt:.2e} s exceeds the conduction limit {0.9 * dt_heat:.2e} s")
        # lattice
        nu = viscosity / self.rho0
        tau = 0.5 + 3.0 * nu * dt / dx ** 2
        sigma_lat = sigma * dt ** 2 / (self.rho0 * dx ** 3)
        flag = np.full(self.shape, GAS, np.int8)
        flag[metal] = LIQUID
        gas = ~metal & ~wall
        # partly filled cells, and full cells next to gas, are interface cells
        nbgas = np.zeros(self.shape, bool)
        for c in C[1:]:
            nbgas |= np.roll(gas, shift=(-c[0], -c[1], -c[2]), axis=(0, 1, 2))
        flag[metal & (nbgas | (fill < 1.0))] = INTERFACE
        flag[wall] = WALL
        # partly filled cells with no gas around them (necks between touching particles) are
        # filled: a voxelisation detail, not worth a mass redistribution on the first step
        enclosed = (flag == INTERFACE) & ~nbgas
        flag[enclosed] = LIQUID
        fill[enclosed] = 1.0
        g_lat = tuple(float(g) * dt * dt / dx for g in gravity)
        self.lbm = FreeSurfaceLBM(flag, fill, tau=tau, sigma=sigma_lat if smooth_surface_tension else 0.0,
                                  magic=magic, dtype=dtype, gravity=g_lat)
        if contact_angle is not None:
            self.lbm.contact_angle = float(contact_angle)
        self.mushy_C = float(mushy_C)
        self.tau, self.sigma_lat, self.sigma = tau, sigma_lat, float(sigma)
        # heat
        self.H = xp.full(self.shape, float(np.interp(T0, tt, HH * 1e6)), dtype=dtype)
        self.T = xp.full(self.shape, T0, dtype=dtype)
        self.z = (np.arange(self.shape[2]) + 0.5) * dx
        self.x = (np.arange(self.shape[0]) + 0.5) * dx
        self.y = (np.arange(self.shape[1]) + 0.5) * dx
        self.t = 0.0
        self.H_ref = float(np.interp(T0, tt, HH * 1e6))
        # surface physics (stage 2): Marangoni stress, recoil pressure, evaporation and radiation
        # a number [N/(m K)] or a model with dsigma_dT(T, xp), e.g. SahooSurfaceTension
        self.dsigma_dT = dsigma_dT if hasattr(dsigma_dT, "dsigma_dT") else float(dsigma_dT)
        self.evaporation = evaporation
        self.recoil_factor = float(recoil_factor)
        self.emissivity = float(emissivity)
        self.T_amb = float(T_ambient)
        self.lost = 0.0                       # J, through the surface
        self.thermal_expansion = float(thermal_expansion)
        self.buoyancy_T_ref = self.Tl         # [degC] reference temperature for Boussinesq buoyancy
        self.viscosity_model = viscosity_model
        self.tau_bounds = (0.5001, 2.0)       # safe lattice tau clamp when viscosity_model is set
        self.evap_mass_loss = bool(evap_mass_loss)
        self.evap_mass_lost = 0.0             # booked evaporated lattice mass
        self.evap_energy_lost = 0.0           # J, sensible+latent enthalpy carried out by vapour
        self.z_surface = None                 # optional nominal surface z [m] for ray-tracer defocus/plume
        # "fv": enthalpy advected by finite volumes with the cell velocity; "lbm": enthalpy
        # carried with the lattice mass flux itself (conserved through filling and emptying)
        self.energy_transport = energy_transport
        self.heat_weight = "mass"           # lattice mass (conserves heat through mass exchange) or "fill"
        # temperature that evaporation, radiation and recoil read on an interface cell: "cell" (the
        # cell's mean) or "extrapolated" (the near-surface profile extrapolated to the interface,
        # see _surface_temperature)
        self.surface_T = "cell"
        self.surface_T_depths = (1.0, 2.0)       # sample depths [cells] of the extrapolation
        # surface tension of the capillary (Laplace) pressure: False keeps the constant ``sigma``
        # (the v1.0 physics); True takes it at the temperature the recoil reads (``surface_T``):
        # sigma + dsigma_dT (T - sigma_T_ref) for a number dsigma_dT, or the model's sigma(T)
        # (e.g. SahooSurfaceTension), with T no lower than the solidus and sigma no lower than
        # sigma_min * sigma. The Marangoni term already uses that slope; with it the capillary
        # pressure of a keyhole wall at 3300-3600 C drops by 25-30 % (Ti-6Al-4V, -2.6e-4 N/(m K)).
        self.sigma_T = False
        self.sigma_T_ref = self.Tl            # [degC] where ``sigma`` holds (the liquidus)
        self.sigma_min = 0.1
        self.recoil_cap = 0.1                 # largest recoil density jump on the lattice (3 p dt^2 / rho dx^2)
        self.recoil_clipped = 0               # most interface cells clipped in one step
        # keyhole physics (tpmsfem.process.keyhole): a RayTracer replaces the vertical
        # Beer-Lambert column (re-traced every ``ray_every`` steps), a BubbleModel gives every
        # enclosed gas region its own pressure (updated every ``bubble_every`` steps)
        self.rays = None
        self.ray_every = 5
        self.ray_stats = {}
        self.bubbles = None
        self.bubble_every = 10
        self._bubble_dp = None
        # a VapourJets (tpmsfem.process.keyhole) adds the push of the vapour thrown off one
        # wall on the walls it reaches, recomputed every ``jet_every`` steps around the beam
        # (or where it last was); off by default
        self.jets = None
        self.jet_every = 10
        self.jet_stats = {}
        self._jet_p = None
        self._jet_at = None
        # active window: with ``window`` on, the flow (surface terms, solid/liquid coupling,
        # lattice step) runs only in a box around the hot metal and the beam, from below the
        # deepest hot cell up to the top of the domain (gas and spatter included). Outside it
        # the metal is solid (Darcy-damped, it does not move in the full model either) and the
        # gas is empty, so the flow there is frozen; the heat step, the ray tracer, the bubbles
        # and the surface losses still cover the whole domain. Metal in the box's halo is a
        # wall for the lattice (no-slip, mass conserved), and only the box interior is written
        # back. With nothing hot and the laser off the flow step is skipped altogether.
        # The halo (gas included) is a wall, so the box must keep the moving surface well
        # inside it: ``window_margin`` cells around the hot metal and the beam zone.
        self.window = False
        self.window_margin = 6             # cells around the hot metal and the beam zone
        self.window_T_margin = 150.0       # [degC] metal this far below the solidus counts as hot
        self.window_halo = 4               # frozen cells around the box on its inner faces
        self.window_full = 0.85            # above this share of the domain: no window
        self.window_stats = dict(steps=0, windowed=0, skipped=0, cell_share=0.0)
        # thermal active-box acceleration: when True, _heat_step restricts conduction and enthalpy
        # updates to a padded bounding box around thermally active cells (|T - T0| > heat_T_margin
        # or nonzero q / loss). Zero flux at the padded box boundary keeps energy exact.
        self.heat_window = bool(heat_window)
        self.heat_T_margin = 1e-3          # [degC] deviation from T0 that activates a cell
        self.heat_window_full = 0.85       # above this share of the domain: run full heat step
        self.heat_window_stats = dict(steps=0, windowed=0, skipped=0, cell_share=0.0)
        # solidification G-R history recording: when True, run() tracks liquidus crossings and
        # populates res.solidification (compatible with tpmsfem.process.solidification)
        self.record_solidification = bool(record_solidification)
        self._sol_rec = self._resume_sol = None
        self.solidification_every = 1      # steps between liquidus-crossing checks (1: every step)
        self._delta_cache = None           # (lbm step, surface area per interface cell) outside the box
        # heat-capacity floor of nearly empty interface cells: low enough to hold their heat,
        # high enough for the explicit conduction step to stay stable (6 alpha dt / dx^2 / cap < 1)
        self.eps_min = max(0.1, 1.25 * 6.0 * float(alpha.max()) * self.dt / dx ** 2)
        # powder contacts (set_powder): particle label per cell (-1: dense metal, melted, gas)
        self.powder_label = None
        self.powder_contact = 1.0
        # volatile-element compositional depletion (e.g. Al loss in Ti-6Al-4V)
        self.D_solute = float(D_solute)
        self.solute = None
        self.solute_index = -1
        self.solute_name = None
        self.solute_x0 = 0.0
        self._M_bar_over_M_vol = 1.0
        self.solute_lost = 0.0
        self._sol_net = 0.0               # kg, volatile element carried by the vapour at the melt's own fraction
        self._sol_deficit = None          # lattice mass times (x0 - x), summed over the metal (None: read the field)
        self._sol_booked = (0.0, 0.0, 0.0)
        self.solute_fix_every = 10        # steps between the balance corrections of _balance_solute
        if track_composition:
            from .meltpool import AlloyEvaporation
            if not isinstance(evaporation, AlloyEvaporation) or not evaporation.components:
                raise ValueError("track_composition=True requires an AlloyEvaporation with components")
            comps = evaporation.components
            idx = int(np.argmin([c.T_boil for c in comps])) if solute_index is None else int(solute_index)
            if not (0 <= idx < len(comps)):
                raise ValueError(f"solute_index={idx} out of range for {len(comps)} alloy components")
            self.solute_index = idx
            self.solute_name = comps[idx].name
            self.solute_x0 = float(comps[idx].x)
            x_sum = max(sum(float(c.x) for c in comps), 1e-12)
            M_bar = sum(float(c.x) * float(c.M) for c in comps) / x_sum
            self._M_bar_over_M_vol = float(M_bar / float(comps[idx].M))
            self.solute = xp.full(self.shape, self.solute_x0, dtype=dtype)

    # ------------------------------------------------------------------ obstacles & TPMS
    def set_obstacle(self, field_or_sdf, *, units: str = "auto", z_max=None, contact_angle=None):
        """Embed a curved solid obstacle (e.g. a :class:`tpmsfem.geometry.TPMS` or
        :class:`tpmsfem.geometry.Field`, or a 3-D signed distance array with ``sdf < 0`` inside
        solid) as ``WALL`` cells with Bouzidi sub-cell bounce-back and smooth wetting normals.

        ``units``: ``"auto"`` uses mm for :class:`tpmsfem.geometry.Field` instances and m for
        plain callables; pass ``"mm"`` or ``"m"`` explicitly if needed. ``z_max`` [m]: optional
        build-height clip (``sdf = max(sdf, z - z_max)``) leaving gas/powder headroom above."""
        if callable(field_or_sdf):
            from ..geometry.fields import Field
            use_mm = (units == "mm") or (units == "auto" and isinstance(field_or_sdf, Field))
            scale = 1e3 if use_mm else 1.0
            X, Y, Z = np.meshgrid(self.x * scale, self.y * scale, self.z * scale, indexing="ij")
            sdf = np.asarray(asnumpy(field_or_sdf(X, Y, Z)), dtype=np.float64)
            if use_mm:
                sdf = sdf * 1e-3                                  # mm -> m
        else:
            sdf = np.asarray(field_or_sdf, dtype=np.float64)
        if z_max is not None:
            Z_m = self.z[None, None, :]
            sdf = np.maximum(sdf, Z_m - float(z_max))
        self.lbm.set_obstacle(sdf, contact_angle=contact_angle)
        obs = self.xp.asarray(sdf < 0.0)
        self.H = self.xp.where(obs, self.H_ref, self.H)
        self.T = self.xp.where(obs, self.T0, self.T)
        self._delta_cache = None
        return sdf

    # ------------------------------------------------------------------ powder & recoat
    def set_powder(self, label, contact=None, target=0.02):
        """Give the powder particles point-like contacts. ``label``: the particle of each cell
        (``powder.voxelise(..., labels=True)``; -1 for dense metal and gas). Until a cell melts,
        the conduction across a face between different particles, or between a particle and
        dense metal, is scaled by ``contact``. Without it, the factor is chosen so that the bed
        conducts ``target`` x the solid (``powder.contact_factor``, with this model's face rule;
        loose metal powder in argon: of order 0.01-0.05). On a grid a contact is at least one
        cell face of solid metal, so a voxelised bed would otherwise conduct about a third of
        the solid. Returns (contact, k_eff / k_solid with it, without it)."""
        from .powder import contact_factor
        lab = np.asarray(label, np.int32)
        if contact is None:
            contact, k, k1 = contact_factor(asnumpy(self.lbm.fill), lab, target, self.eps_min)
        else:
            k = k1 = None
        self.powder_label = self.xp.asarray(lab)
        self.powder_contact = float(contact)
        return self.powder_contact, k, k1

    def recoat(self, layer: float, *, floor=None, d50: float = 30e-6, sigma_ln: float = 0.25,
               d_min: float = 15e-6, d_max: float = 45e-6, seed: int = 0, contact=None,
               target_k: float = 0.02, T_powder=None, sub: int = 3, method: str = "rain",
               **spread_kwargs):
        """Spread a fresh blade-leveled powder layer of nominal thickness ``layer`` [m] onto the
        actual solidified surface topography :meth:`surface_height`.

        ``method``: ``"rain"`` (fast geometric rain-drop packing via :func:`powder.rain_powder`,
        default) or ``"dem"`` (3-D soft-sphere Discrete Element Method recoater blade sweep via
        :func:`powder.spread_powder_dem`). Existing solidified metal (``powder_label == -1``)
        and buried subsurface pores are left untouched. Updates lattice flags, fill, populations,
        enthalpy, temperature, solute composition, and powder contact labels, and resets
        ``self.t = 0`` so the next :meth:`run` scans Layer N+1 cleanly. Returns the new
        :class:`PowderBed`."""
        from .powder import contact_factor, heightfield_fn, rain_powder, spread_powder_dem, voxelise
        xp, dx = self.xp, self.dx
        nx, ny, nz = self.shape
        surf = asnumpy(self.surface_height())
        if floor is None:
            interior = surf[1:-1, 1:-1] if (nx > 2 and ny > 2) else surf
            floor = float(np.median(interior))
        else:
            floor = float(floor)
        top = floor + float(layer)
        max_top = (nz - 2) * dx
        if top > max_top + 1e-12:
            raise ValueError(
                f"recoat blade height {top * 1e6:.1f} um exceeds domain interior {(nz - 2) * dx * 1e6:.1f} um; "
                f"increase nz to at least {int(np.ceil(top / dx)) + 2}")
        extent = (dx, (nx - 1) * dx, dx, (ny - 1) * dx)
        fh = heightfield_fn(surf, dx)
        if method == "dem":
            bed = spread_powder_dem(extent, floor=floor, layer=float(layer), d50=d50, sigma_ln=sigma_ln,
                                    d_min=d_min, d_max=d_max, seed=seed, floor_height=fh, **spread_kwargs)
        elif method == "rain":
            bed = rain_powder(extent, floor=floor, layer=float(layer), d50=d50, sigma_ln=sigma_ln,
                              d_min=d_min, d_max=d_max, seed=seed, floor_height=fh, **spread_kwargs)
        else:
            raise ValueError(f"unknown recoat method {method!r}; expected 'rain' or 'dem'")
        p_fill, p_lab = voxelise(bed, dx, self.shape, sub=sub, labels=True)
        flag_np = asnumpy(self.lbm.flag).copy()
        mass_np = asnumpy(self.lbm.mass).copy()
        rho_np = asnumpy(self.lbm.rho).copy()
        Z_c = self.z[None, None, :]
        # guard: only populate GAS cells at or above the local surface height (never fill buried pores)
        add_mask = (flag_np == GAS) & (p_fill >= 0.02) & (Z_c >= surf[:, :, None] - 0.5 * dx)
        if np.any(add_mask):
            fill_new = np.clip(p_fill, 0.0, 1.0)
            new_flag = flag_np.copy()
            new_flag[add_mask] = LIQUID
            gas_now = new_flag == GAS
            nbgas = np.zeros(self.shape, bool)
            for c in C[1:]:
                nbgas |= np.roll(gas_now, shift=(-c[0], -c[1], -c[2]), axis=(0, 1, 2))
            new_itf = add_mask & (nbgas | (fill_new < 1.0))
            new_flag[new_itf] = INTERFACE
            # enclosed partly-filled newly added necks become full liquid (as in __init__)
            enc_new = add_mask & (new_flag == INTERFACE) & ~nbgas
            new_flag[enc_new] = LIQUID
            fill_new[enc_new] = 1.0
            # previously exposed interface cells now completely buried under new powder become LIQUID
            enc_old = (flag_np == INTERFACE) & ~nbgas
            new_flag[enc_old] = LIQUID
            mass_np[add_mask] = fill_new[add_mask]
            mass_np[enc_old] = rho_np[enc_old]
            rho_np[add_mask] = 1.0
            add_d = xp.asarray(add_mask)
            self.lbm.flag = xp.asarray(new_flag, dtype=np.int8)
            self.lbm.mass = xp.asarray(mass_np, dtype=self.dtype)
            self.lbm.rho = xp.asarray(rho_np, dtype=self.dtype)
            self.lbm.u = xp.where(add_d[None], 0.0, self.lbm.u)
            self.lbm._feq_cells(add_d, self.lbm.rho, self.lbm.u)
            Tp = self.T0 if T_powder is None else float(T_powder)
            Hp = float(np.interp(Tp, asnumpy(self._tt), asnumpy(self._HH)))
            self.T = xp.where(add_d, Tp, self.T)
            self.H = xp.where(add_d, Hp, self.H)
            if self.solute is not None:
                self.solute = xp.where(add_d, self.solute_x0, self.solute).astype(self.dtype, copy=False)
            # update powder labels: keep existing dense (-1) and unmelted Layer N particles;
            # offset new particle IDs so they never collide with remaining Layer N particles
            if self.powder_label is None:
                lab_all = np.full(self.shape, -1, np.int32)
                offset = 0
            else:
                lab_all = asnumpy(self.powder_label).copy()
                offset = max(0, int(lab_all.max()) + 1)
            lab_all[add_mask] = np.where(p_lab[add_mask] >= 0, p_lab[add_mask] + offset, -1)
            if contact is None:
                try:
                    c_fac, _, _ = contact_factor(p_fill, p_lab, target_k, self.eps_min)
                except ValueError:
                    c_fac = self.powder_contact if self.powder_label is not None else float(target_k)
            else:
                c_fac = float(contact)
            self.powder_label = xp.asarray(lab_all, dtype=np.int32)
            self.powder_contact = float(c_fac)
        self.lbm._nk_cache = None
        self._delta_cache = None
        self._resume_acc = None
        self.t = 0.0
        return bed

    def shift_z_slab(self, nz_shift: int, T_peak=None):
        """Archive the bottom ``nz_shift`` interior z-layers and shift the active GPU/CPU slab
        downward by ``nz_shift`` cells, opening fresh ``GAS`` headroom at the top for the next
        recoated layer.

        This enables arbitrarily tall multi-layer LPBF builds inside a fixed compact z-slab.
        Returns a dict of NumPy arrays of shape ``(nx, ny, nz_shift)`` containing the archived
        ``flag``, ``fill``, ``T``, ``T_peak`` (if provided), ``powder_label``, and ``solute``."""
        xp = self.xp
        nx, ny, nz = self.shape
        s = int(nz_shift)
        if not (1 <= s < nz - 2):
            raise ValueError(f"nz_shift={s} must be in [1, {nz - 3}] for nz={nz}")

        # Archive the bottom s interior slices [1 : 1 + s] before shifting
        sl_arch = (slice(None), slice(None), slice(1, 1 + s))
        archived = dict(
            flag=asnumpy(self.lbm.flag[sl_arch]).copy(),
            fill=asnumpy(self.lbm.fill[sl_arch]).copy(),
            T=asnumpy(self.T[sl_arch]).copy(),
            T_peak=None if T_peak is None else asnumpy(T_peak[sl_arch]).copy(),
            powder_label=None if self.powder_label is None else asnumpy(self.powder_label[sl_arch]).copy(),
            solute=None if self.solute is None else asnumpy(self.solute[sl_arch]).copy(),
        )

        # Shift interior [1 + s : nz - 1] -> [1 : nz - 1 - s]
        k_keep = nz - 1 - s
        src = (slice(None), slice(None), slice(1 + s, nz - 1))
        dst = (slice(None), slice(None), slice(1, k_keep))
        top_new = (slice(None), slice(None), slice(k_keep, nz - 1))

        flag_new = self.lbm.flag.copy()
        flag_new[dst] = self.lbm.flag[src]
        flag_new[top_new] = GAS
        # Restore outer side walls on the newly opened top region
        flag_new[0, :, :] = WALL
        flag_new[-1, :, :] = WALL
        flag_new[:, 0, :] = WALL
        flag_new[:, -1, :] = WALL
        flag_new[:, :, 0] = WALL
        flag_new[:, :, -1] = WALL

        mass_new = self.lbm.mass.copy()
        mass_new[dst] = self.lbm.mass[src]
        mass_new[top_new] = 0.0

        rho_new = self.lbm.rho.copy()
        rho_new[dst] = self.lbm.rho[src]
        rho_new[top_new] = 1.0

        u_new = self.lbm.u.copy()
        u_new[(slice(None),) + dst] = self.lbm.u[(slice(None),) + src]
        u_new[(slice(None),) + top_new] = 0.0

        f_new = self.lbm.f.copy()
        f_new[(slice(None),) + dst] = self.lbm.f[(slice(None),) + src]
        # Fresh top GAS cells get rest equilibrium populations
        zero_u = xp.zeros((3, nx, ny, s), dtype=self.dtype)
        one_r = xp.ones((nx, ny, s), dtype=self.dtype)
        for q_i in range(Q):
            f_new[(q_i,) + top_new] = self.lbm._feq_i(q_i, one_r, zero_u)

        H_new = self.H.copy()
        H_new[dst] = self.H[src]
        H_new[top_new] = self.H_ref

        T_new = self.T.copy()
        T_new[dst] = self.T[src]
        T_new[top_new] = self.T0

        self.lbm.flag = flag_new.astype(np.int8)
        self.lbm.mass = mass_new
        self.lbm.rho = rho_new
        self.lbm.u = u_new
        self.lbm.f = f_new
        self.lbm.kappa = xp.zeros(self.shape, dtype=self.dtype)
        self.H = H_new
        self.T = T_new

        if self.powder_label is not None:
            pl_new = self.powder_label.copy()
            pl_new[dst] = self.powder_label[src]
            pl_new[top_new] = -1
            self.powder_label = pl_new.astype(np.int32)
        if self.solute is not None:
            sol_new = self.solute.copy()
            sol_new[dst] = self.solute[src]
            sol_new[top_new] = self.solute_x0
            self.solute = sol_new
        if self.bubbles is not None:
            self.bubbles.ids = None
            self._bubble_dp = None
        self.z_offset = getattr(self, "z_offset", 0.0) + s * self.dx
        self.lbm._nk_cache = None
        self._delta_cache = None
        self._resume_acc = None
        self.lbm._close_layer()
        return archived

    def _contact_scale(self, a_, b_):
        """Conductance factor of the faces between the slices a_ and b_ (powder contacts)."""
        la, lb = self.powder_label[a_], self.powder_label[b_]
        cross = (la != lb) & ((la >= 0) | (lb >= 0))
        return self.xp.where(cross, self.powder_contact, 1.0).astype(self.dtype)

    def _melt_powder(self):
        """Cells that reach the solidus stop being powder: their faces conduct fully from then on."""
        if self.powder_label is not None:
            self.powder_label = self.xp.where(self.T >= self.Ts, -1, self.powder_label).astype(np.int32)

    # ------------------------------------------------------------------ active window
    def _window_box(self, xl, yl, radius):
        """Slices (x, y, z) of the active box with its halo; None when nothing can flow (no
        hot metal, laser off); the whole domain when the box would be nearly as large."""
        dx = self.dx
        nx, ny, nz = self.shape
        m = self.metal()
        hot = m & (self.T >= self.Ts - self.window_T_margin)
        lo, hi = [None] * 3, [None] * 3
        for a, axes in enumerate(((1, 2), (0, 2), (0, 1))):
            idx = np.flatnonzero(asnumpy(hot.any(axis=axes)))
            if idx.size:
                lo[a], hi[a] = int(idx[0]), int(idx[-1])
        if xl is not None:
            # the beam spot: the metal it is about to melt. Rays reflected further out heat the
            # metal there (the heat step covers the whole domain), and a cell warmed to within
            # window_T_margin of the solidus joins the box at the next step.
            R = 1.5 * radius / dx + 2
            ic, jc = xl / dx, yl / dx
            b = [(int(np.floor(ic - R)), int(np.ceil(ic + R))), (int(np.floor(jc - R)), int(np.ceil(jc + R)))]
            for a in range(2):
                lo[a] = b[a][0] if lo[a] is None else min(lo[a], b[a][0])
                hi[a] = b[a][1] if hi[a] is None else max(hi[a], b[a][1])
            i0, i1 = max(b[0][0], 0), min(b[0][1] + 1, nx)
            j0, j1 = max(b[1][0], 0), min(b[1][1] + 1, ny)
            col = np.flatnonzero(asnumpy(m[i0:i1, j0:j1, :].any(axis=(0, 1))))
            top = int(col[-1]) if col.size else nz - 1
            kb = int(top - R)
            lo[2] = kb if lo[2] is None else min(lo[2], kb)
        if lo[0] is None:
            return None
        pad = self.window_margin + self.window_halo
        sl = (slice(max(lo[0] - pad, 0), min(hi[0] + pad + 1, nx)),
              slice(max(lo[1] - pad, 0), min(hi[1] + pad + 1, ny)),
              slice(max(lo[2] - pad, 0), nz))
        share = np.prod([s.stop - s.start for s in sl]) / float(nx * ny * nz)
        if share >= self.window_full:
            return (slice(0, nx), slice(0, ny), slice(0, nz))
        return sl

    def _surface_delta(self):
        """Surface area per interface cell [in dx^2], as in ``_surface_terms`` (cached for the
        losses outside the active box, refreshed every 100 lattice steps)."""
        xp = self.xp
        key = self.lbm.steps // 100
        if self._delta_cache is not None and self._delta_cache[0] == key:
            return self._delta_cache[1]
        flag = self.lbm.flag
        gas = flag == GAS
        n_arr, _ = self.lbm.normal_curvature(1)
        faces = xp.zeros(self.shape, dtype=self.dtype)
        for ax in range(3):
            faces += xp.roll(gas, -1, ax).astype(self.dtype) + xp.roll(gas, 1, ax).astype(self.dtype)
        l1 = xp.maximum(xp.abs(n_arr[0]) + xp.abs(n_arr[1]) + xp.abs(n_arr[2]), 1.0)
        delta = xp.where(flag == INTERFACE, faces / l1, 0.0)
        self._delta_cache = (key, delta)
        return delta

    def _outside_loss(self):
        """Radiation and evaporation [W/m^3] of the whole surface, from the cached surface
        area: the losses of the (cold, static) surface outside the active box."""
        if self.emissivity <= 0.0 and self.evaporation is None:
            return None
        xp, dx, T = self.xp, self.dx, self.T
        q = xp.zeros(self.shape, dtype=self.dtype)
        if self.emissivity > 0.0:
            q += self.emissivity * 5.670374419e-8 * ((T + 273.15) ** 4 - (self.T_amb + 273.15) ** 4)
        if self.evaporation is not None:
            q += self.evaporation.flux(T, xp) * 1e3
        return xp.where(self.metal(), q * self._surface_delta() / dx, 0.0)

    def _window_flow(self, sl):
        """Surface terms, coupling and one lattice step in the box ``sl``; returns the surface
        loss over the whole domain."""
        import copy
        xp = self.xp
        full = tuple(self.shape)
        W = copy.copy(self)
        L = copy.copy(self.lbm)
        W.lbm = L

        def cut(obj):
            for k, v in list(vars(obj).items()):
                if isinstance(v, xp.ndarray) and v.ndim >= 3 and tuple(v.shape[-3:]) == full:
                    setattr(obj, k, xp.ascontiguousarray(v[(Ellipsis,) + sl]))
        cut(W)
        cut(L)
        ws = tuple(s.stop - s.start for s in sl)
        W.shape = L.shape = ws
        L._nk_cache = None
        W._delta_cache = None
        # the halo on the inner faces is a wall for this step, gas included: no mass may be
        # handed to a halo cell (filling interface cells share their excess with neighbouring
        # new interface cells), since the halo is not written back
        h = self.window_halo
        isl, fsl = [], []
        for a, s in enumerate(sl):
            a0 = 0 if s.start == 0 else h
            a1 = ws[a] if s.stop == full[a] else ws[a] - h
            isl.append(slice(a0, a1))
            fsl.append(slice(s.start + a0, s.start + a1))
        isl, fsl = tuple(isl), tuple(fsl)
        inner = xp.zeros(ws, bool)
        inner[isl] = True
        L.flag = xp.where(inner, L.flag, WALL).astype(np.int8)
        # class methods, not instance attributes: a profiler may have wrapped the full model's
        # methods, and those wrappers (copied with the instance) would step the whole domain
        loss_w = type(W)._surface_terms(W)
        type(W)._couple(W)
        L.h = W.H
        type(L).step(L)
        W.H = L.h
        W.T = type(W)._update_T_metal(W)
        for full_obj, win_obj, names in ((self.lbm, L, ("f", "flag", "mass", "rho", "u", "kappa")),
                                         (self, W, ("H", "T"))):
            for k in names:
                getattr(full_obj, k)[(Ellipsis,) + fsl] = getattr(win_obj, k)[(Ellipsis,) + isl]
        self.lbm.h = self.H
        # a surface cell at the box edge sees the halo as wall and may have turned liquid next to
        # real gas beyond it; restore the interface layer (as _close_layer: mass = density, so
        # conservative), or that cell would stream from the gas once the box moves
        fl = self.lbm.flag
        bad = (fl == LIQUID) & self.lbm._any_nb(fl == GAS)
        if bool(bad.any()):
            self.lbm.flag = xp.where(bad, INTERFACE, fl).astype(np.int8)
        for k in ("lost_mass", "h_residual", "limited", "fragments_removed", "steps"):
            setattr(self.lbm, k, getattr(L, k))
        self.recoil_clipped = W.recoil_clipped
        self.evap_mass_lost = W.evap_mass_lost
        self.evap_energy_lost = W.evap_energy_lost
        loss = self._outside_loss()
        if loss_w is not None:
            loss[fsl] = loss_w[isl]
        st = self.window_stats
        st["windowed"] += 1
        st["cell_share"] += float(np.prod(ws)) / float(np.prod(full))
        return loss

    # ------------------------------------------------------------------ helpers
    def _T_of_H(self, H):
        return self.xp.interp(H.ravel(), self._HH, self._tt).reshape(H.shape)

    def _update_T_metal(self):
        """Update temperature T(H) on metal cells (fused CUDA kernel on GPU)."""
        if self.lbm.kernel == "cuda":
            from .freesurface_cuda import T_of_H
            return T_of_H(self.lbm.flag, self.H, self.T, self._HH, self._tt, self.dtype)
        return self.xp.where(self.metal(), self._T_of_H(self.H), self.T)

    def metal(self):
        f = self.lbm.flag
        return (f == LIQUID) | (f == INTERFACE)

    def surface_height(self):
        """Height [m] of the first metal surface seen from above, per column: the bottom of
        the topmost cell holding metal plus its fill level (z = 0 is the bottom of the
        domain, i.e. of the wall layer). Powder gaps below it are not counted."""
        xp, dx = self.xp, self.dx
        eps = self.lbm.fill
        nz = self.shape[2]
        has = eps > 1e-6
        k_top = nz - 1 - xp.argmax(has[:, :, ::-1], axis=2)                       # topmost cell with metal
        any_m = has.any(axis=2)
        f_top = xp.take_along_axis(eps, k_top[:, :, None], axis=2)[:, :, 0]
        return xp.where(any_m, (k_top + f_top) * dx, 0.0)

    def _laser_source(self, x_l, y_l, power, absorptivity, radius, depth):
        """Absorbed power density [W/m^3], exactly A*P in total. The beam comes straight down
        and is absorbed along each column by Beer-Lambert over the *metal* it crosses (depth
        ``depth`` of metal): each cell takes exp(-s/d) - exp(-(s + eps dx)/d), with s the
        metal above it and eps its fill level. Gaps between powder particles let the light
        through, and a thin sliver of metal takes only its share."""
        xp, dx = self.xp, self.dx
        X, Y = xp.meshgrid(xp.asarray(self.x), xp.asarray(self.y), indexing="ij")
        f = xp.exp(-2.0 * ((X - x_l) ** 2 + (Y - y_l) ** 2) / radius ** 2)
        f = f / (f.sum() * dx * dx)
        qs = absorptivity * power * f                                         # W/m^2
        eps = xp.where(self.metal(), self.lbm.fill, 0.0)
        d = depth if depth > 0 else 0.25 * dx
        below_top = xp.cumsum(eps[:, :, ::-1], axis=2)[:, :, ::-1] * dx           # metal from the top down to the cell bottom
        above = below_top - eps * dx                                           # metal above the cell
        wz = (xp.exp(-above / d) - xp.exp(-below_top / d)) / dx
        norm = wz.sum(axis=2, keepdims=True) * dx
        wz = xp.where(norm > 0, wz / xp.maximum(norm, 1e-30), 0.0)
        return qs[:, :, None] * wz

    def energy(self):
        """Thermal energy of the metal [J] above the initial state: each cell weighted by its
        metal mass (lattice mass, 1 for a full cell at the reference density)."""
        xp = self.xp
        return float(xp.sum(xp.where(self.metal(), self._weight() * (self.H - self.H_ref), 0.0))) * self.dx ** 3

    def _weight(self):
        """Metal content of a cell for the heat balance: its fill level (volume fraction,
        ``heat_weight='fill'``) or its lattice mass (``'mass'``, which also counts the small
        lattice compressions)."""
        return self.lbm.fill if self.heat_weight == "fill" else self.lbm.mass

    def _heat_window_box(self, q, loss):
        """Padded 3-D slice around thermally active cells (|T - T0| > heat_T_margin or nonzero
        q / loss); returns None when nothing is active, or full-domain slices when the box
        exceeds ``heat_window_full``."""
        xp = self.xp
        nx, ny, nz = self.shape
        active = xp.abs(self.T - self.T0) > self.heat_T_margin
        if q is not None and not np.isscalar(q):
            active = active | (xp.abs(q) > 1.0)
        if loss is not None:
            active = active | (xp.abs(loss) > 1.0)
        if self.lbm.kernel == "cuda":
            # In C-order (nx, ny, nz), slicing axis 0 alone is a zero-copy contiguous view on GPU
            # and needs only a single reduction instead of 3 syncs + 7 sub-array copies.
            idx = np.flatnonzero(asnumpy(active.any(axis=(1, 2))))
            if idx.size == 0:
                return None
            i0, i1 = max(int(idx[0]) - 2, 0), min(int(idx[-1]) + 3, nx)
            if (i1 - i0) / float(nx) >= self.heat_window_full:
                return (slice(0, nx), slice(0, ny), slice(0, nz))
            return (slice(i0, i1), slice(0, ny), slice(0, nz))
        sl = []
        for a, axes in enumerate(((1, 2), (0, 2), (0, 1))):
            idx = np.flatnonzero(asnumpy(active.any(axis=axes)))
            if idx.size == 0:
                return None
            n = self.shape[a]
            # 2-cell halo: explicit 1-step conduction has 1-cell stencil, so boundary fluxes are zero
            sl.append(slice(max(int(idx[0]) - 2, 0), min(int(idx[-1]) + 3, n)))
        sl = tuple(sl)
        share = float(np.prod([s.stop - s.start for s in sl])) / float(nx * ny * nz)
        if share >= self.heat_window_full:
            return (slice(0, nx), slice(0, ny), slice(0, nz))
        return sl

    def _heat_step(self, q, loss=None):
        """Advance the enthalpy one step, conservatively. A cell's heat capacity is its metal
        mass m. Each face's conductance is scaled by min(1, m_a / eps_min, m_b / eps_min), so a
        nearly empty or overdrawn surface cell exchanges heat only in proportion to what it
        holds, and every cell changes by exactly the flux it exchanges divided by its mass:
        conduction (and the finite-volume advection) conserve energy exactly and stay stable.
        Sources and surface losses go in with a capacity floored at ``eps_min``. Returns the
        energy [J] that ``q`` and ``loss`` [W/m^3] put in and took out."""
        xp, dx, dt = self.xp, self.dx, self.dt
        sl = None
        if self.heat_window:
            self.heat_window_stats["steps"] += 1
            box = self._heat_window_box(q, loss)
            if box is None:
                self.heat_window_stats["skipped"] += 1
                return 0.0, 0.0
            if tuple(s.stop - s.start for s in box) != tuple(self.shape):
                sl = box
                self.heat_window_stats["windowed"] += 1
                self.heat_window_stats["cell_share"] += (
                    float(np.prod([s.stop - s.start for s in sl])) / float(np.prod(self.shape)))
        if self.lbm.kernel == "cuda" and self._uniform_table:
            from .freesurface_cuda import heat_step
            if sl is None:
                self.H, self.T, e_in, e_out = heat_step(
                    self.lbm.flag, self.T, self.H, self._weight(), self.lbm.u, q, loss,
                    self.energy_transport != "lbm", dx, dt, self.eps_min, self._tt, self._kT, self._HH,
                    self.dtype, label=self.powder_label, contact=self.powder_contact)
                self._melt_powder()
                return e_in, e_out
            q_s = q[sl] if (q is not None and not np.isscalar(q)) else q
            l_s = loss[sl] if loss is not None else None
            u_s = self.lbm.u[(slice(None),) + sl] if self.energy_transport != "lbm" else self.lbm.u
            lab_s = self.powder_label[sl] if self.powder_label is not None else None
            H_s, T_s, e_in, e_out = heat_step(
                self.lbm.flag[sl], self.T[sl], self.H[sl], self._weight()[sl], u_s, q_s, l_s,
                self.energy_transport != "lbm", dx, dt, self.eps_min, self._tt, self._kT, self._HH,
                self.dtype, label=lab_s, contact=self.powder_contact)
            self.H[sl] = H_s
            self.T[sl] = T_s
            if self.powder_label is not None:
                self.powder_label[sl] = xp.where(T_s >= self.Ts, -1, self.powder_label[sl]).astype(np.int32)
            return e_in, e_out
        if sl is None:
            T, H = self.T, self.H
            m = self.metal()
            w_arr = self._weight()
            u_arr = self.lbm.u
            q_s, l_s = q, loss
            lab_s = self.powder_label
            sh = self.shape
        else:
            T, H = self.T[sl], self.H[sl]
            fl_s = self.lbm.flag[sl]
            m = (fl_s == LIQUID) | (fl_s == INTERFACE)
            w_arr = self._weight()[sl]
            u_arr = self.lbm.u[(slice(None),) + sl]
            q_s = q[sl] if (q is not None and not np.isscalar(q)) else q
            l_s = loss[sl] if loss is not None else None
            lab_s = self.powder_label[sl] if self.powder_label is not None else None
            sh = T.shape
        k = xp.interp(T.ravel(), self._tt, self._kT).reshape(sh)
        u = u_arr * (dx / dt)                                                 # m/s
        mass = xp.maximum(xp.where(m, w_arr, 0.0), 0.0)
        s_cell = xp.clip(mass / self.eps_min, 0.0, 1.0)
        div = xp.zeros(sh, dtype=self.dtype)
        for ax in range(3):
            a_ = [slice(None)] * 3
            b_ = [slice(None)] * 3
            a_[ax], b_[ax] = slice(None, -1), slice(1, None)
            a_, b_ = tuple(a_), tuple(b_)
            both = m[a_] & m[b_]
            ka, kb = k[a_], k[b_]
            kf = 2.0 * ka * kb / (ka + kb)
            if lab_s is not None:
                la, lb = lab_s[a_], lab_s[b_]
                cross = (la != lb) & ((la >= 0) | (lb >= 0))
                kf = kf * xp.where(cross, self.powder_contact, 1.0).astype(self.dtype)
            flux = xp.where(both, kf * (T[b_] - T[a_]) / dx, 0.0)              # W/m^2 into a
            if self.energy_transport != "lbm":
                # advection (upwind), face velocity = mean of the two cells
                uf = 0.5 * (u[ax][a_] + u[ax][b_])
                adv = xp.where(both, uf * xp.where(uf > 0, H[a_], H[b_]), 0.0)
                flux = flux - adv
            flux = flux * xp.minimum(s_cell[a_], s_cell[b_])
            div[a_] += flux / dx
            div[b_] -= flux / dx
        cap = xp.maximum(mass, self.eps_min)
        live = m & (mass > 1e-9)
        dH = dt * div / xp.maximum(mass, 1e-9)
        src = q_s - (l_s if l_s is not None else 0.0)
        dH = dH + dt * src / cap
        H_new = xp.where(live, H + dH, H)
        T_new = xp.where(m, self._T_of_H(H_new), T)
        if sl is None:
            self.H, self.T = H_new, T_new
            self._melt_powder()
        else:
            self.H[sl] = H_new
            self.T[sl] = T_new
            if self.powder_label is not None:
                self.powder_label[sl] = xp.where(T_new >= self.Ts, -1, self.powder_label[sl]).astype(np.int32)
        frac = xp.where(live, mass / cap, 0.0)
        e_in = float(xp.sum(frac * q_s)) * dx ** 3 * dt if (q_s is not None and not np.isscalar(q_s)) else 0.0
        e_out = float(xp.sum(frac * l_s)) * dx ** 3 * dt if l_s is not None else 0.0
        return e_in, e_out

    def _surface_temperature(self, n, depths=None, max_shift=1500.0):
        """Temperature at the interface [degC] for evaporation, radiation and recoil.

        On each interface cell: the temperature profile under the surface, sampled at
        ``depths`` cells (default ``self.surface_T_depths``) below the interface along the
        normal ``n`` (unit, into the metal; trilinear over metal cells only), extrapolated to
        the interface with the polynomial through the samples (linear for two depths,
        quadratic for three). Elsewhere, and where a sample has too little metal around it
        (thin films, droplets), the cell temperature. The interface point is the cell centre
        moved against the normal by (fill - 1/2) cells (exact for a plane along a lattice
        axis); the shift from the cell temperature is capped at ``max_shift`` K.

        Why: an interface cell's mean lies about q dx / (2 k) below the surface temperature
        while a flux q is conducted into the metal: 250-350 K at 10 GW/m^2 with 2.5-3.33 um
        cells, near the boiling point, where the vapour pressure doubles every ~170 K. The
        linear extrapolation from 1 and 2 cells brings that under 50 K at 2.5 um; the quadratic
        one overshoots in thin thermal layers (tools/lbm/keyhole_wall_checks.py)."""
        xp = self.xp
        T = self.T
        I, J, K = xp.nonzero(self.lbm.flag == INTERFACE)
        if int(I.size) == 0:
            return T
        dt_ = self.dtype
        m = self.metal()
        nx, ny, nz = self.shape
        nn = [n[a][I, J, K] for a in range(3)]
        off = xp.clip(self.lbm.mass[I, J, K] / self.lbm.rho[I, J, K], 0.0, 1.0) - 0.5      # fill - 1/2
        base = [idx.astype(dt_) + 0.5 - off * nn[a] for a, idx in enumerate((I, J, K))]   # interface point

        def sample(d):
            q = [base[a] + d * nn[a] - 0.5 for a in range(3)]        # in cell-centre units
            i0 = [xp.floor(v).astype(np.int64) for v in q]
            t = [q[a] - i0[a] for a in range(3)]
            acc = xp.zeros_like(q[0])
            wsum = xp.zeros_like(q[0])
            for a in (0, 1):
                ii = xp.clip(i0[0] + a, 0, nx - 1)
                wa = t[0] if a else 1.0 - t[0]
                for b in (0, 1):
                    jj = xp.clip(i0[1] + b, 0, ny - 1)
                    wb = wa * (t[1] if b else 1.0 - t[1])
                    for c in (0, 1):
                        kk = xp.clip(i0[2] + c, 0, nz - 1)
                        w = xp.where(m[ii, jj, kk], wb * (t[2] if c else 1.0 - t[2]), 0.0)
                        acc += w * T[ii, jj, kk]
                        wsum += w
            return acc / xp.maximum(wsum, 1e-12), wsum
        depths = tuple(self.surface_T_depths if depths is None else depths)
        Tc = T[I, J, K]
        ext = xp.zeros_like(Tc)
        ok = xp.ones(Tc.shape, bool)
        for i, di in enumerate(depths):              # Lagrange weights of the value at depth 0
            L = 1.0
            for j, dj in enumerate(depths):
                if j != i:
                    L *= dj / (dj - di)
            Ti, wi = sample(di)
            ext += L * Ti
            ok &= wi > 0.5
        Ts = xp.where(ok, xp.clip(ext, Tc - max_shift, Tc + max_shift), Tc)
        out = T.copy()
        out[I, J, K] = Ts.astype(T.dtype)
        return out

    def capillary_sigma(self, T):
        """Surface tension [N/m] of the capillary pressure at T [degC] with ``sigma_T`` on:
        sigma + dsigma_dT (T - sigma_T_ref), or the model's sigma(T), with T no lower than the
        solidus and the result no lower than sigma_min * sigma."""
        xp = self.xp
        Tq = xp.maximum(T, self.Ts)                                       # self.Ts: the solidus
        ds = self.dsigma_dT
        sig = ds.sigma(Tq, xp) if hasattr(ds, "sigma") else self.sigma + ds * (Tq - self.sigma_T_ref)
        return xp.maximum(sig, self.sigma_min * self.sigma)

    def _evap_local(self, T_field):
        """Evaluate alloy evaporation (p_tot [Pa], mdot_tot [kg/(m^2 s)], q_evap [W/m^2],
        mdot_vol [kg/(m^2 s)]) using local volatile-element mole fraction ``self.solute``."""
        xp = self.xp
        ev = self.evaporation
        R_GAS = 8.314462618
        Tk = xp.maximum(T_field + 273.15, 300.0)
        x_loc = xp.clip(self.solute, 0.0, 1.0)
        x0 = self.solute_x0
        sc_vol = (x_loc / x0) if x0 > 1e-12 else 1.0
        sc_rem = ((1.0 - x_loc) / (1.0 - x0)) if (1.0 - x0) > 1e-12 else 1.0
        p_tot = xp.zeros(self.shape, dtype=self.dtype)
        mdot_tot = xp.zeros(self.shape, dtype=self.dtype)
        q_evap = xp.zeros(self.shape, dtype=self.dtype)
        mdot_vol = xp.zeros(self.shape, dtype=self.dtype)
        inv_tk = 1.0 / Tk
        inv_sqrt_tk = 1.0 / xp.sqrt(Tk)
        for s, c in enumerate(ev.components):
            expo = xp.minimum((c.H_vap / R_GAS) * (1.0 / (c.T_boil + 273.15) - inv_tk), 50.0)
            comp_sc = sc_vol if s == self.solute_index else sc_rem
            ps = (c.x * c.gamma * ev.p0) * comp_sc * xp.exp(expo)
            mfac = (1.0 - ev.beta_r) * np.sqrt(c.M / (2.0 * np.pi * R_GAS))
            mds = mfac * ps * inv_sqrt_tk
            p_tot = p_tot + ps
            mdot_tot = mdot_tot + mds
            q_evap = q_evap + mds * (c.H_vap / c.M)
            if s == self.solute_index:
                mdot_vol = mds
        return p_tot, mdot_tot, q_evap, mdot_vol

    def _solute_step(self):
        """Advance volatile-element mole fraction ``self.solute`` in molten metal (T >= Ts):
        upwind advection + liquid diffusion + selective HKL vaporization sink. The advection is a
        weighted mean of the neighbours, so the fraction never leaves the range around it, but it
        does not conserve the element by itself: :meth:`_balance_solute` closes the balance."""
        if self.solute is None or self.solute_index < 0 or self.evaporation is None:
            return
        n_arr, _ = self.lbm.normal_curvature(1)
        if self.lbm.kernel == "cuda":
            from .freesurface_cuda import solute_step
            if solute_step(self, n_arr):
                return
        xp, dx, dt = self.xp, self.dx, self.dt
        flag = self.lbm.flag
        m = self.metal()
        molten = m & (self.T >= self.Ts)
        x = self.solute
        mass = xp.maximum(self.lbm.mass, 0.0)
        cap = xp.maximum(mass, self.eps_min)
        u = self.lbm.u * (dx / dt)
        w_sum = xp.zeros(self.shape, dtype=self.dtype)
        wx_diff = xp.zeros(self.shape, dtype=self.dtype)
        d_fac = self.D_solute / dx
        for ax in range(3):
            a_ = [slice(None)] * 3
            b_ = [slice(None)] * 3
            a_[ax], b_[ax] = slice(None, -1), slice(1, None)
            a_, b_ = tuple(a_), tuple(b_)
            both = molten[a_] & molten[b_]
            uf = 0.5 * (u[ax][a_] + u[ax][b_])                       # velocity from a toward b
            # flow into a from b: u_in_a = -uf
            wa = xp.where(both, (dt / dx) * (d_fac + xp.maximum(-uf, 0.0)), 0.0)
            w_sum[a_] += wa
            wx_diff[a_] += wa * (x[b_] - x[a_])
            # flow into b from a: u_in_b = +uf
            wb = xp.where(both, (dt / dx) * (d_fac + xp.maximum(uf, 0.0)), 0.0)
            w_sum[b_] += wb
            wx_diff[b_] += wb * (x[a_] - x[b_])
        adv_diff = xp.where(w_sum > 1.0, wx_diff / xp.maximum(w_sum, 1.0), wx_diff)
        gas = flag == GAS
        faces = xp.zeros(self.shape, dtype=self.dtype)
        for ax in range(3):
            faces += xp.roll(gas, -1, ax).astype(self.dtype) + xp.roll(gas, 1, ax).astype(self.dtype)
        l1 = xp.maximum(xp.abs(n_arr[0]) + xp.abs(n_arr[1]) + xp.abs(n_arr[2]), 1.0)
        delta = xp.where((flag == INTERFACE) & molten, faces / l1, 0.0)
        _, mdot_tot, _, mdot_vol = self._evap_local(self.T)
        x_loc = xp.clip(x, 0.0, 1.0)
        net_rate = self._M_bar_over_M_vol * mdot_vol - x_loc * mdot_tot
        dx_evap = -(dt * delta / (self.rho0 * dx * cap)) * net_rate
        self.solute_lost += float(xp.sum(xp.where((delta > 0.0) & (mdot_vol > 0.0),
                                                  mdot_vol * delta * dt * (dx * dx), 0.0), dtype=np.float64))
        self._sol_net += float(xp.sum(x_loc * mdot_tot * delta, dtype=np.float64)) * dt * dx * dx
        xn = xp.clip(x + adv_diff + dx_evap, 0.0, 1.0)
        self.solute = xp.where(molten, xn, x).astype(self.dtype, copy=False)

    def _solute_deficits(self):
        """Lattice mass times (x0 - x), summed over the solid and over the molten metal."""
        xp = self.xp
        d = xp.where(self.metal(), self.lbm.mass * (self.solute_x0 - self.solute), 0.0)
        hot = self.T >= self.Ts
        tot = float(xp.sum(d, dtype=np.float64))
        mol = float(xp.sum(xp.where(hot, d, 0.0), dtype=np.float64))
        return tot - mol, mol

    def _balance_solute(self):
        """Close the balance of the volatile element. What is missing from the metal compared with
        the starting fraction ``x0`` may change only by what evaporated, which is booked. The
        depletion of the molten cells is scaled so that its total matches the bookings: the
        pattern stays, and undepleted metal is untouched."""
        if self.solute is None or self.solute_index < 0 or self.evaporation is None:
            return
        cell = self.rho0 * self.dx ** 3
        if self._sol_deficit is None:
            self._sol_deficit = sum(self._solute_deficits())
            self._sol_booked = (self.solute_lost, self._sol_net, self.evap_mass_lost)
            return
        g0, n0, m0 = self._sol_booked
        self._sol_booked = (self.solute_lost, self._sol_net, self.evap_mass_lost)
        gain = self._M_bar_over_M_vol * (self.solute_lost - g0) / cell
        # the vapour also takes metal away: at x0 this leaves the deficit as it is
        gain -= self.solute_x0 * (self.evap_mass_lost - m0) if self.evap_mass_loss else (self._sol_net - n0) / cell
        self._sol_deficit += gain
        solid, molten = self._solute_deficits()
        want = self._sol_deficit - solid
        if molten <= 1e-12 or want <= 0.0:
            return                        # nothing depleted to scale: the difference stays booked
        xp = self.xp
        x = xp.clip(self.solute_x0 - (want / molten) * (self.solute_x0 - self.solute), 0.0, 1.0)
        self.solute = xp.where(self.metal() & (self.T >= self.Ts), x, self.solute).astype(self.dtype, copy=False)

    def _surface_terms(self):
        """Marangoni force and recoil pressure for the lattice, and the surface heat loss
        [W/m^3], with the interface spread over the cells by |grad eps| (continuum surface
        force)."""
        xp, dx, dt = self.xp, self.dx, self.dt
        n_arr, _ = self.lbm.normal_curvature(1)
        if self.lbm.kernel == "cuda":
            from .freesurface_cuda import surface_terms
            res = surface_terms(self, n_arr)
            if res is not False:
                return res[1]
        m = self.metal()
        # surface area per interface cell [in dx^2]: its faces to the gas, divided by
        # |nx| + |ny| + |nz| (a staircase overstates a tilted surface by that factor);
        # walls are mirrors. A flat surface gets exactly 1 per column.
        flag = self.lbm.flag
        gas = flag == GAS
        n = [n_arr[a] for a in range(3)]
        faces = xp.zeros(self.shape, dtype=self.dtype)
        for ax in range(3):
            faces += xp.roll(gas, -1, ax).astype(self.dtype) + xp.roll(gas, 1, ax).astype(self.dtype)
        l1 = xp.maximum(xp.abs(n[0]) + xp.abs(n[1]) + xp.abs(n[2]), 1.0)
        delta = xp.where(flag == INTERFACE, faces / l1, 0.0)
        T = self.T
        Tk = xp.where(m, T, 0.0)
        # the temperature the surface physics reads (Marangoni keeps the cell field)
        Ts = self._surface_temperature(n) if self.surface_T == "extrapolated" else T
        if self.sigma_T and self.lbm.sigma != 0.0:
            # the capillary pressure with the surface tension at that temperature (interface
            # cells), as a ratio to sigma, so the lattice value is exact at the reference
            ratio = self.capillary_sigma(Ts) / self.sigma
            self.lbm.sigma_field = xp.where(flag == INTERFACE, self.lbm.sigma * ratio,
                                            self.lbm.sigma).astype(self.dtype, copy=False)
        else:
            self.lbm.sigma_field = None
        use_local_evap = self.solute is not None and self.solute_index >= 0 and self.evaporation is not None
        if use_local_evap:
            p_loc, mdot_loc, q_evap_loc, _ = self._evap_local(Ts)
        loss = None
        if self.emissivity > 0.0 or self.evaporation is not None:
            q = xp.zeros(self.shape, dtype=self.dtype)
            if self.emissivity > 0.0:
                q += self.emissivity * 5.670374419e-8 * ((Ts + 273.15) ** 4 - (self.T_amb + 273.15) ** 4)
            if self.evaporation is not None:
                q += q_evap_loc if use_local_evap else self.evaporation.flux(Ts, xp) * 1e3  # mW/mm^2 -> W/m^2
            loss = xp.where(m, q * delta / dx, 0.0)
        F_lat = None
        if hasattr(self.dsigma_dT, "dsigma_dT") or self.dsigma_dT != 0.0:
            gT = []
            for ax in range(3):
                up = xp.roll(m, -1, ax)
                dn = xp.roll(m, 1, ax)
                Tu = xp.where(up, xp.roll(Tk, -1, ax), T)
                Td = xp.where(dn, xp.roll(Tk, 1, ax), T)
                w = xp.where(up & dn, 0.5, 1.0)
                gT.append(w * (Tu - Td) / dx)                                             # K/m
            nT = n[0] * gT[0] + n[1] * gT[1] + n[2] * gT[2]
            ds = self.dsigma_dT.dsigma_dT(T, xp) if hasattr(self.dsigma_dT, "dsigma_dT") else self.dsigma_dT
            Fm = [ds * (gT[a] - n[a] * nT) * delta / dx for a in range(3)]                # N/m^3
            scale = dt * dt / (self.rho0 * dx)
            hot = m & (T > self.Ts)
            F_lat = xp.stack([xp.where(hot, Fm[a] * scale, 0.0) for a in range(3)])
        if self.thermal_expansion != 0.0 and any(g != 0.0 for g in self.lbm.g):
            # Boussinesq thermal buoyancy: F_b = -rho0 * g * beta * (T - T_ref) on molten metal
            # In lattice force units: -g_lat * beta * (T - T_ref)
            hot = m & (T > self.Ts)
            b_fac = xp.where(hot, -self.thermal_expansion * (T - self.buoyancy_T_ref), 0.0)
            Fb = xp.stack([(float(self.lbm.g[a]) * b_fac).astype(self.dtype, copy=False) for a in range(3)])
            F_lat = Fb if F_lat is None else F_lat + Fb
        if F_lat is not None:
            self.lbm.force = F_lat
        if self.evap_mass_loss and self.evaporation is not None and hasattr(self.evaporation, "mass_flux"):
            # Hertz-Knudsen-Langmuir evaporative mass removal from interface cells (capped safely
            # at half the cell's metal mass per step and booked for exact conservation accounting)
            mdot = mdot_loc if use_local_evap else self.evaporation.mass_flux(Ts, xp)     # kg/(m^2 s)
            dm_raw = xp.where(flag == INTERFACE, mdot * delta * dt / (self.rho0 * dx), 0.0)
            dm_evap = xp.minimum(dm_raw, 0.5 * xp.maximum(self.lbm.mass, 0.0)).astype(self.dtype, copy=False)
            self.lbm.mass = self.lbm.mass - dm_evap
            dm_pair = asnumpy(xp.stack([xp.sum(dm_evap, dtype=np.float64),
                                        xp.sum(dm_evap * (self.H - self.H_ref), dtype=np.float64)]))
            self.evap_mass_lost += float(dm_pair[0])
            self.evap_energy_lost += float(dm_pair[1]) * dx ** 3
        # the lattice carries density jumps of a few percent; beyond that the step is too long
        cap = self.recoil_cap if self.recoil_cap else np.inf
        gp = None
        if self.evaporation is not None and self.recoil_factor > 0.0:
            ev = self.evaporation
            Tk_ = xp.maximum(Ts + 273.15, 300.0)
            p_r = self.recoil_factor * (p_loc if use_local_evap else ev.p_sat(Tk_, xp))   # Pa
            if self._jet_p is not None:                  # the vapour jets from the other walls
                p_r = p_r + self._jet_p
            p_lat = p_r * dt * dt / (self.rho0 * dx * dx)
            rp = xp.where(self.lbm.flag == INTERFACE, 3.0 * p_lat, 0.0)
            self.recoil_clipped = max(self.recoil_clipped, int(xp.sum(rp > cap)))
            gp = xp.minimum(rp, cap)
        if self._bubble_dp is not None:
            # bubble gas pressure (difference to ambient) on the cells around each bubble
            bp = xp.clip(3.0 * self._bubble_dp * dt * dt / (self.rho0 * dx * dx), -cap, cap)
            gp = bp if gp is None else gp + bp
        if gp is not None:
            self.lbm.gas_pressure = gp
        return loss

    def _jet_pressure(self, x_l, y_l, radius):
        """Pressure [Pa] of the vapour jets (``self.jets``) on the interface cells, full
        domain shape: jets from the interface cells within ``jets.box`` radii of (x_l, y_l)
        whose recoil reaches ``jets.p_min``, traced on the host over the smoothed fill."""
        from .keyhole import jet_pressure_field
        xp, dx = self.xp, self.dx
        J = self.jets
        nx, ny, nz = self.shape
        out = xp.zeros(self.shape, dtype=self.dtype)
        if self.evaporation is None or self.recoil_factor <= 0.0:
            return out
        half = int(np.ceil(J.box * radius / dx)) + 4
        ic, jc = int(x_l / dx), int(y_l / dx)
        i0, i1 = max(ic - half, 0), min(ic + half + 1, nx)
        j0, j1 = max(jc - half, 0), min(jc + half + 1, ny)
        sub = (slice(i0, i1), slice(j0, j1), slice(None))
        flag = self.lbm.flag[sub]
        itf = flag == INTERFACE
        n_arr, _ = self.lbm.normal_curvature(1)
        Ts = (self._surface_temperature(n_arr) if self.surface_T == "extrapolated" else self.T)[sub]
        n_s = n_arr[(slice(None),) + sub]
        ev = self.evaporation
        Tk = xp.maximum(Ts + 273.15, 300.0)
        p_r = self.recoil_factor * ev.p_sat(Tk, xp)
        # faces to the gas per interface cell, as in _surface_terms, in the box with one cell more
        a0, a1, b0, b1 = max(i0 - 1, 0), min(i1 + 1, nx), max(j0 - 1, 0), min(j1 + 1, ny)
        gas = self.lbm.flag[a0:a1, b0:b1, :] == GAS
        faces = xp.zeros(gas.shape, dtype=self.dtype)
        for ax in range(3):
            faces += xp.roll(gas, -1, ax).astype(self.dtype) + xp.roll(gas, 1, ax).astype(self.dtype)
        faces = faces[i0 - a0:i1 - a0, j0 - b0:j1 - b0, :]
        l1 = xp.maximum(xp.abs(n_s[0]) + xp.abs(n_s[1]) + xp.abs(n_s[2]), 1.0)
        area = xp.where(itf, faces / l1, 0.0) * dx * dx                                   # m^2
        emit = itf & (p_r >= J.p_min) & (area > 0)
        ii, jj, kk = xp.nonzero(emit)
        nv = xp.stack([n_s[a][emit] for a in range(3)])                                  # into the metal
        nn = xp.sqrt((nv ** 2).sum(axis=0))
        ok = nn > 1e-6
        nv = nv[:, ok] / nn[ok]
        fl = self.lbm.fill[sub][emit][ok]
        c = xp.stack([ii[ok], jj[ok], kk[ok]]).astype(xp.float64) + 0.5
        pos = c - (fl - 0.5)[None, :] * nv                                                # interface point
        F = J.factor * (p_r * area)[emit][ok]
        e = self.lbm.smoothed_fill(1)[sub]
        hit, Fn, st = J.trace(asnumpy(e), asnumpy(itf), asnumpy(pos), asnumpy(-nv), asnumpy(F))
        p = jet_pressure_field(hit, Fn, area, itf, xp)
        out[sub] = p.astype(self.dtype)
        st["p_max_Pa"] = float(p.max()) if p.size else 0.0
        self.jet_stats = st
        return out

    def _ray_source(self, x_l, y_l, power, radius):
        """Absorbed power density [W/m^3] from the ray tracer, traced in a box of
        ``rays.box`` radii around the beam over the smoothed fill levels (on GPU when on CuPy,
        else on the host via Numba)."""
        xp, dx = self.xp, self.dx
        nx, ny, nz = self.shape
        rc = radius / dx
        # a defocused beam is wider at the surface than at its waist
        half = int(np.ceil(self.rays.box * rc * self.rays.spread(self.shape[2] * dx))) + 4
        ic, jc = int(x_l / dx), int(y_l / dx)
        i0, i1 = max(ic - half, 0), min(ic + half + 1, nx)
        j0, j1 = max(jc - half, 0), min(jc + half + 1, ny)
        e = self.lbm.smoothed_fill(1)[i0:i1, j0:j1, :]
        m = self.metal()[i0:i1, j0:j1, :]
        if xp is not np:
            dep, st = self.rays.trace_gpu(e, m, x_l / dx - i0, y_l / dx - j0, power, rc,
                                          dx=dx, z_surface=self.z_surface)
        else:
            dep, st = self.rays.trace(asnumpy(e), asnumpy(m), x_l / dx - i0, y_l / dx - j0, power, rc,
                                      dx=dx, z_surface=self.z_surface)
        self.ray_stats = st
        q = xp.zeros(self.shape, dtype=self.dtype)
        q[i0:i1, j0:j1, :] = xp.asarray(dep / dx ** 3, dtype=self.dtype)
        return q

    def _couple(self):
        """Darcy damping from the liquid fraction (lattice units); cells below the solidus are
        solid for the free surface (no mass exchange, no filling or emptying). When
        ``viscosity_model`` is set, updates per-cell ``lbm.tau_field`` from mu(T)."""
        if self.lbm.kernel == "cuda" and (self.viscosity_model is None or isinstance(self.viscosity_model, ArrheniusViscosity)):
            from .freesurface_cuda import couple
            self.lbm.damping, self.lbm.solid, self.lbm.tau_field = couple(
                self.T, self.Ts, self.Tl, self.mushy_C, self.dt, self.dx, self.rho0, self.dtype,
                self.viscosity_model, self.tau_bounds)
            return
        xp = self.xp
        fl = xp.clip((self.T - self.Ts) / max(self.Tl - self.Ts, 1e-9), 0.0, 1.0)
        self.lbm.damping = self.mushy_C * self.dt * (1.0 - fl) ** 2 / (fl ** 3 + 1e-3)
        self.lbm.solid = self.T < self.Ts
        if self.viscosity_model is not None:
            Tq = xp.maximum(self.T, self.Ts)
            mu_T = self.viscosity_model.mu(Tq, xp)
            tau_T = 0.5 + 3.0 * (mu_T / self.rho0) * self.dt / (self.dx ** 2)
            lo, hi = self.tau_bounds
            self.lbm.tau_field = xp.clip(tau_T, lo, hi).astype(self.dtype, copy=False)
        else:
            self.lbm.tau_field = None

    def _new_metal_cells(self, before):
        """Gas cells that became interface: give them the mean enthalpy of their metal
        neighbours."""
        xp = self.xp
        m = self.metal()
        new = m & ~before
        if not bool(new.any()):
            return
        s = xp.zeros(self.shape, dtype=self.dtype)
        n = xp.zeros(self.shape, dtype=self.dtype)
        mb = before.astype(self.dtype)
        for c in C[1:]:
            w = _nb(xp, mb, c)
            s += w * _nb(xp, self.H, c)
            n += w
        self.H = xp.where(new, xp.where(n > 0, s / xp.maximum(n, 1.0), self.H_ref), self.H)
        self.T = xp.where(new, self._T_of_H(self.H), self.T)

    # ------------------------------------------------------------------ checkpoints
    _STATE_LBM = ("f", "flag", "mass", "rho", "u", "kappa")

    def save_state(self, path):
        """Write the evolving state (lattice, enthalpy, time, bubbles) to ``path`` (.npz), so
        a long run can be resumed with :meth:`load_state` and the same ``run`` call: ``run``
        continues from ``self.t`` along the same path."""
        arr = {f"lbm_{k}": asnumpy(getattr(self.lbm, k)) for k in self._STATE_LBM}
        arr.update(H=asnumpy(self.H), T=asnumpy(self.T))
        if self.powder_label is not None:                 # melted particles have left the powder
            arr.update(powder_label=asnumpy(self.powder_label), powder_contact=np.float64(self.powder_contact))
        if self.solute is not None:
            arr.update(solute=asnumpy(self.solute))
        meta = dict(t=self.t, lost=self.lost, lbm_steps=self.lbm.steps, lbm_lost_mass=self.lbm.lost_mass,
                    recoil_clipped=self.recoil_clipped, limited=self.lbm.limited, f_shifted=self.lbm.shifted,
                    evap_mass_lost=self.evap_mass_lost, evap_energy_lost=self.evap_energy_lost,
                    solute_lost=self.solute_lost)
        if getattr(self, "_acc", None) is not None:      # saved during run(): its running balances
            meta["run_acc"] = dict(self._acc, h_residual=self.lbm.h_residual)
            arr.update(run_T_peak=asnumpy(self._T_peak))
            if self._sol_rec is not None:
                arr.update({f"sol_{k}": asnumpy(v) if hasattr(v, "shape") else np.float64(v)
                            for k, v in self._sol_rec.items()})
        bub = None
        if self.bubbles is not None:
            b = self.bubbles
            bub = dict(ids=None if b.ids is None else asnumpy(b.ids), content=b.content, next_id=b.next_id,
                       released=b.released, formed=b.formed, hot=getattr(b, "hot", {}))
        arr["meta"] = np.frombuffer(pickle.dumps(dict(meta=meta, bubbles=bub)), dtype=np.uint8)
        # write a temporary file, then rename it over the old checkpoint: a run stopped during
        # the save (a preempted VM) keeps the previous complete checkpoint
        import os
        path = os.fspath(path)
        tmp = path + ".part"
        with open(tmp, "wb") as fh:
            np.savez(fh, **arr)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    def load_state(self, path):
        xp = self.xp
        d = np.load(path)
        for k in self._STATE_LBM:
            setattr(self.lbm, k, xp.asarray(d[f"lbm_{k}"]))
        self.H, self.T = xp.asarray(d["H"]), xp.asarray(d["T"])
        if "powder_label" in d.files:       # also into a model that has not been recoated itself
            self.powder_label = xp.asarray(d["powder_label"])
            if "powder_contact" in d.files:
                self.powder_contact = float(d["powder_contact"])
        if "solute" in d.files and self.solute is not None:
            self.solute = xp.asarray(d["solute"], dtype=self.dtype)
        m = _PlainUnpickler(io.BytesIO(d["meta"].tobytes())).load()
        # populations stored as f or as f - w (checkpoints before the shifted storage: f)
        want = self.lbm.shifted
        self.lbm.shifted = bool(m["meta"].get("f_shifted", False))
        self.lbm.set_shift(want)
        self.t, self.lost = m["meta"]["t"], m["meta"]["lost"]
        self.evap_mass_lost = float(m["meta"].get("evap_mass_lost", 0.0))
        self.evap_energy_lost = float(m["meta"].get("evap_energy_lost", 0.0))
        self.solute_lost = float(m["meta"].get("solute_lost", 0.0))
        self.lbm.steps, self.lbm.lost_mass = m["meta"]["lbm_steps"], m["meta"]["lbm_lost_mass"]
        self.recoil_clipped, self.lbm.limited = m["meta"]["recoil_clipped"], m["meta"]["limited"]
        acc = m["meta"].get("run_acc")       # the next run() continues these balances
        self._resume_acc = None if acc is None else dict(
            acc, T_peak=xp.asarray(d["run_T_peak"]) if "run_T_peak" in d.files else None)
        self._resume_sol = {k[4:]: xp.asarray(d[k]) for k in d.files if k.startswith("sol_")} or None
        self._sol_deficit = None
        if m["bubbles"] is not None and self.bubbles is not None:
            b, s = self.bubbles, m["bubbles"]
            b.ids = None if s["ids"] is None else xp.asarray(s["ids"])
            b.content, b.next_id, b.released, b.formed = s["content"], s["next_id"], s["released"], s["formed"]
            b.hot = s.get("hot", {})

    def _metal_grad_T(self, T, metal_mask, mask):
        """Thermal gradient components [K/mm] at the cells of ``mask``, using only neighbouring
        metal cells (central difference when both neighbours are metal, one-sided at free
        surfaces and domain faces)."""
        xp = self.xp
        h_mm = self.dx * 1e3
        idx = xp.nonzero(mask)
        comps = []
        for ax in range(3):
            n = T.shape[ax]
            i = idx[ax]
            ip = xp.minimum(i + 1, n - 1)
            im = xp.maximum(i - 1, 0)
            sel_p, sel_m = list(idx), list(idx)
            sel_p[ax], sel_m[ax] = ip, im
            mp = metal_mask[tuple(sel_p)] & (ip != i)
            mm = metal_mask[tuple(sel_m)] & (im != i)
            Tc = T[idx].astype(xp.float64)
            Tp = xp.where(mp, T[tuple(sel_p)].astype(xp.float64), Tc)
            Tm = xp.where(mm, T[tuple(sel_m)].astype(xp.float64), Tc)
            span = (mp.astype(xp.float64) + mm.astype(xp.float64)) * h_mm
            d = xp.where(span > 0.0, (Tp - Tm) / xp.maximum(span, 1e-30), 0.0)
            comps.append(d)
        return comps

    # ------------------------------------------------------------------ run
    def run(self, laser, path, t_extra: float = 0.0, verbose: bool = False, frozen_flow: bool = False,
            snapshot_every: int = 0, callback=None, callback_every: int = 0):
        """Scan ``path`` (list of :class:`tpmsfem.process.ScanVector`, positions in **m**,
        speed in m/s) with ``laser`` (:class:`tpmsfem.process.Laser`, radius and depth in
        **m**), then cool for ``t_extra`` s. ``frozen_flow``: skip the flow (conduction only,
        for comparison with the conduction model). With a ray tracer (``self.rays``) the
        laser's absorptivity and depth are not used: Fresnel absorption decides.
        ``callback(md, t, x_l, y_l)`` is called every ``callback_every`` steps (x_l, y_l: beam
        position [m], None when the laser is off)."""
        xp, dx, dt = self.xp, self.dx, self.dt
        seg = []
        tc = 0.0
        for v in path:
            L = float(np.hypot(v.x1 - v.x0, v.y1 - v.y0))
            seg.append((tc, tc + L / v.speed, v))
            tc += L / v.speed
        t_end = tc + t_extra
        acc, self._resume_acc = getattr(self, "_resume_acc", None), None
        if acc is None:
            m0 = self.lbm.total_mass()
            self.lost = 0.0
            self.evap_mass_lost = 0.0
            self.evap_energy_lost = 0.0
            self.solute_lost = 0.0
            self.lbm.h_residual = 0.0
            E0 = self.energy()
            absorbed, n = 0.0, 0
            T_peak = self.T.copy()
        else:       # resumed from a checkpoint: the balances and the peak cover the whole run
            m0, E0, absorbed, n = acc["m0"], acc["E0"], acc["absorbed"], acc["n"]
            self.lbm.h_residual = acc["h_residual"]
            T_peak = acc["T_peak"] if acc["T_peak"] is not None else self.T.copy()
        self._acc = dict(m0=m0, E0=E0, absorbed=absorbed, n=n)
        self._T_peak = T_peak
        self._sol_deficit = None
        self._balance_solute()
        rec_sol = bool(self.record_solidification)
        sol_every = max(1, int(getattr(self, "solidification_every", 1)))
        if rec_sol:
            n_melt = xp.zeros(self.shape, dtype=np.int32)
            t_melt = xp.full(self.shape, np.nan, dtype=np.float64)
            t_sol = xp.full(self.shape, np.nan, dtype=np.float64)
            cr = xp.full(self.shape, np.nan, dtype=np.float64)
            G_arr = xp.full(self.shape, np.nan, dtype=np.float64)
            gdir = xp.full(self.shape + (3,), np.nan, dtype=np.float64)
            T_prev = xp.ascontiguousarray(self.T.copy(), dtype=self.dtype)
            m_prev = xp.ascontiguousarray(self.metal(), dtype=np.uint8) if self.lbm.kernel == "cuda" else self.metal()
            t_prev_sol = self.t
            back, self._resume_sol = self._resume_sol, None
            if acc is not None and back is not None:       # resumed: go on with the saved record
                n_melt, t_melt, t_sol = back["n_melt"], back["t_melt"], back["t_sol"]
                cr, G_arr, gdir = back["cr"], back["G"], back["gdir"]
                T_prev, m_prev = back["T_prev"].astype(T_prev.dtype), back["m_prev"].astype(m_prev.dtype)
                t_prev_sol = float(back["t_prev"])
        t_start = time.perf_counter()
        n0 = n
        snaps = []
        q_rays, P_rays, iseg = None, None, 0
        while self.t < t_end - 1e-15:
            tm = self.t + 0.5 * dt
            q = None
            xl = yl = None
            while iseg < len(seg) and seg[iseg][1] <= tm:    # segments are in time order
                iseg += 1
            if iseg < len(seg) and seg[iseg][0] <= tm:
                a, b, v = seg[iseg]
                P = laser.power if v.power is None else v.power
                if P > 0:
                    s = (tm - a) / (b - a)
                    xl, yl = v.x0 + s * (v.x1 - v.x0), v.y0 + s * (v.y1 - v.y0)
                    if self.rays is not None:
                        if q_rays is None or n % self.ray_every == 0:
                            q_rays, P_rays = self._ray_source(xl, yl, P, laser.radius), P
                        # between traces the absorbed share is kept; the power may change (ramps)
                        q = q_rays if P == P_rays else q_rays * (P / P_rays)
                    else:
                        q = self._laser_source(xl, yl, P, laser.absorptivity, laser.radius, laser.depth)
            if q is None:
                q_rays = None
            if self.bubbles is not None and not frozen_flow and n % self.bubble_every == 0:
                self._bubble_dp = self.bubbles.update(self.lbm.flag, self.lbm.fill, self.T, self.Ts)
            if self.jets is not None:
                if xl is not None:
                    self._jet_at = (xl, yl)
                if self._jet_at is not None and not frozen_flow and (n % self.jet_every == 0 or self._jet_p is None):
                    self._jet_p = self._jet_pressure(self._jet_at[0], self._jet_at[1], laser.radius)
            mode, win = "full", None
            if self.window and not frozen_flow and self.energy_transport == "lbm":
                win = self._window_box(xl, yl, laser.radius)
                self.window_stats["steps"] += 1
                if win is None:
                    mode = "skip"
                elif tuple(s.stop - s.start for s in win) != tuple(self.shape):
                    mode = "window"
            if mode == "skip":                       # nothing hot, laser off: the flow is frozen
                loss = self._outside_loss()
                self.window_stats["skipped"] += 1
            elif mode == "window":
                loss = self._window_flow(win)
            else:
                loss = self._surface_terms()
                if not frozen_flow:
                    self._couple()
                    before = self.metal()
                    if self.energy_transport == "lbm":
                        self.lbm.h = self.H
                        self.lbm.step()
                        self.H = self.lbm.h
                        self.T = self._update_T_metal()
                    else:
                        self.lbm.step()
                        self._new_metal_cells(before)
            e_in, e_out = self._heat_step(q if q is not None else 0.0, loss)
            if self.solute is not None:
                self._solute_step()
                if (n + 1) % self.solute_fix_every == 0 or self.t + dt >= t_end - 1e-15:
                    self._balance_solute()
            absorbed += e_in
            self.lost += e_out
            m_now = self.metal()
            T_peak = xp.maximum(T_peak, xp.where(m_now, self.T, -1e9))
            self.t += dt
            n += 1
            if rec_sol and (n % sol_every == 0 or self.t >= t_end - 1e-15):
                dt_sol = max(self.t - t_prev_sol, dt)
                if self.lbm.kernel == "cuda":
                    from .freesurface_cuda import record_solidification_cuda
                    record_solidification_cuda(
                        self.lbm.flag, self.T, T_prev, m_prev, self.Tl, t_prev_sol, dt_sol,
                        dx * 1e3, n_melt, t_melt, t_sol, cr, G_arr, gdir, self.dtype)
                    t_prev_sol = self.t
                else:
                    T_now = self.T
                    up = m_now & (T_now >= self.Tl) & (~m_prev | (T_prev < self.Tl))
                    if bool(up.any()):
                        frac = xp.where(m_prev[up],
                                        (self.Tl - T_prev[up]) / xp.maximum(T_now[up] - T_prev[up], 1e-12),
                                        0.5)
                        t_melt[up] = t_prev_sol + frac * dt_sol
                        n_melt[up] += 1
                    down = m_now & m_prev & (T_prev >= self.Tl) & (T_now < self.Tl)
                    if bool(down.any()):
                        frac = (T_prev[down] - self.Tl) / xp.maximum(T_prev[down] - T_now[down], 1e-12)
                        t_sol[down] = t_prev_sol + frac * dt_sol
                        cr[down] = (T_prev[down] - T_now[down]) / dt_sol
                        gv = self._metal_grad_T(T_now, m_now, down)
                        g_mag = xp.sqrt(gv[0] ** 2 + gv[1] ** 2 + gv[2] ** 2)
                        G_arr[down] = g_mag
                        gdir[down] = xp.stack(gv, axis=-1) / xp.maximum(g_mag, 1e-30)[:, None]
                    T_prev = T_now.copy()
                    m_prev = m_now
                    t_prev_sol = self.t
            self._acc["absorbed"], self._acc["n"], self._T_peak = absorbed, n, T_peak
            if rec_sol:
                self._sol_rec = dict(n_melt=n_melt, t_melt=t_melt, t_sol=t_sol, cr=cr, G=G_arr, gdir=gdir,
                                     T_prev=T_prev, m_prev=m_prev, t_prev=t_prev_sol)
            if callback is not None and callback_every and n % callback_every == 0:
                callback(self, self.t, xl, yl)
            if snapshot_every and n % snapshot_every == 0:
                snaps.append((self.t, asnumpy(self.T[:, :, :]).astype(np.float32), asnumpy(self.lbm.fill).astype(np.float32)))
            if verbose and n % 500 == 0:
                um = float(xp.sqrt((self.lbm.u ** 2).sum(axis=0)).max()) * dx / dt
                print(f"  t = {self.t * 1e6:7.1f} us  T_max {float(self.T.max()):6.0f} C  u_max {um:5.2f} m/s  "
                      f"mass err {(self.lbm.total_mass() + self.evap_mass_lost - m0) / m0:.1e}  ({time.perf_counter() - t_start:.0f} s)",
                      flush=True)
        secs = time.perf_counter() - t_start
        E1 = self.energy()
        um = float(xp.sqrt((self.lbm.u ** 2).sum(axis=0)).max()) * dx / dt
        ebal = ((E1 - E0) + self.evap_energy_lost - absorbed + self.lost) / max(absorbed, 1e-30)
        T_np, Tp_np = asnumpy(self.T), asnumpy(T_peak)
        sol_res = None
        if rec_sol:
            from .meltpool import MeltPoolResult
            Gn = asnumpy(G_arr)
            cr_n = asnumpy(cr)
            with np.errstate(invalid="ignore", divide="ignore"):
                Rn = cr_n / Gn
            sol_res = MeltPoolResult(
                dx * 1e3, self.x * 1e3, self.y * 1e3, self.z * 1e3, T_np, Tp_np,
                asnumpy(n_melt), asnumpy(t_melt), asnumpy(t_sol), cr_n, Gn, Rn, asnumpy(gdir),
                {}, [], dt, n, secs, False, self.Ts, self.Tl, absorbed, ebal,
            )
        solute_np = asnumpy(self.solute) if self.solute is not None else None
        res = LBMResult(dx, dt, T_np, Tp_np, asnumpy(self.lbm.flag), asnumpy(self.lbm.fill),
                        asnumpy(self.surface_height()), um, (self.lbm.total_mass() + self.evap_mass_lost - m0) / m0,
                        ebal, absorbed, n, secs,
                        (n - n0) * np.prod(self.shape) / secs / 1e6,
                        self.lbm.h_residual * dx ** 3 / max(absorbed, 1e-30), sol_res, solute_np,
                        None if self.powder_label is None else asnumpy(self.powder_label >= 0), snaps)
        return res
