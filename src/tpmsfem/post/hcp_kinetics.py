"""Strain-induced FCC -> HCP (epsilon) transformation: how much HCP forms with plastic strain.

Level 1 of the FCC -> HCP question (Level 0, tpmsfem.post.fcc_faults, says where faults can
extend). The HCP volume fraction follows an Olson-Cohen type law in the equivalent plastic
strain (Olson & Cohen, Metall. Trans. A 6 (1975) 791):

    f = f0 + (1 - f0) [1 - exp(-beta (1 - exp(-alpha eps_p))^n)],

with f0 the HCP present before straining (athermal martensite of the as-built material). In
Olson & Cohen's picture (1 - exp(-alpha eps_p)) is the volume fraction of shear bands and the
exponent n counts how many must meet to nucleate martensite (n ~ 4.5 for alpha' at shear-band
intersections). For epsilon martensite, which grows from overlapping stacking faults inside
single bands, a lower n is appropriate. Two shapes are offered:

* ``"exponential"``: n = 1 in the small-strain limit, f = f0 + (1 - f0)(1 - exp(-k eps_p));
* ``"sigmoidal"``: n = 2 with a given alpha (default 5): slow at small strain, then faster.

Both have one free rate constant, fitted with :meth:`StrainInducedHCP.fit` to one measured
(plastic strain, fraction) point. With a single data point the shape at small strains is not
constrained: use the two shapes as a band.

Evaluated from the plastic-strain history of a J2 model, the law is a one-way coupling (Level
1a). tpmsfem.fem.transformation couples it back to the stresses and makes the rate depend on the
stress state (Level 1b).

Calibration preset: LPBF Fe50Mn30Co10Cr10 (at%), room-temperature tension, EBSD: 0.94 % HCP as
built, 20.6 % at 10 % and 28.1 % at 20 % strain; yield 487.6 MPa, tensile strength (engineering)
744.9 MPa, elongation 22.3 % (Li et al., Micromachines 15 (2024) 123, doi:10.3390/mi15010123,
Table 1, Figs. 13 and 16). The 10 % value is printed only in Fig. 16b. Level 1a missed it and used
the 20 % point alone (:func:`femncocr_lpbf`), which puts its two shapes at 16 % and 12 % HCP at
10 % strain: too low. Use :func:`femncocr_lpbf_two_point`, through both points. The equiatomic
CoCrFeMnNi does not transform at room temperature (it twins), so f stays at 0 for it.

Stress state. :class:`StressStateFactor` is the mechanical work of the transformation per unit of
von Mises stress, relative to uniaxial tension:

    s = [g M(theta) + dV eta] / [g M(0) + dV / 3],

with g = 1/sqrt(8) the FCC -> HCP shear, M(theta) the largest Schmid factor on the 12
leading-partial systems (post.fcc_faults) averaged over random grains, theta the Lode angle (0
tension, 30 shear, 60 deg compression), dV the volume change and eta = mean stress / von Mises
stress. That the kinetic rate is proportional to this work is an assumption: no HCP fractions
measured in compression were found for this alloy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: LPBF Fe50Mn30Co10Cr10, room temperature (Micromachines 15 (2024) 123)
FEMNCOCR_LPBF = dict(source="Micromachines 15 (2024) 123, doi:10.3390/mi15010123", f0=0.0094, strain=0.20, f=0.281,
                     yield_MPa=487.6, uts_MPa=744.9, elongation=0.223, strain_mid=0.10, f_mid=0.206)

#: Tensile flow curves of the same study (true stress [MPa] against true plastic strain), digitised
#: from the inset of its Fig. 13c with E = 200 GPa; the first point is the reported yield stress.
#: Integrating the hardening rate of the main panel gives the same stress rises within 2 %.
#: Fe30Mn50Co10Cr10 is the variant that stays FCC.
FEMNCOCR_FLOW = dict(
    eps_p=(0.0, 0.0073, 0.0122, 0.0171, 0.0270, 0.0467, 0.0714, 0.0962, 0.1457, 0.1954),
    sigma=(487.6, 547.0, 564.0, 581.0, 609.0, 661.0, 713.0, 767.0, 852.0, 924.0))
FE30MN50_FLOW = dict(
    eps_p=(0.0, 0.0069, 0.0119, 0.0168, 0.0267, 0.0466, 0.0714, 0.0962, 0.1460, 0.1958),
    sigma=(580.7, 611.0, 626.0, 637.0, 655.0, 687.0, 720.0, 751.0, 801.0, 839.0))

#: Lattice parameters of Fe50Mn30Co10Cr10: a of both phases [nm] before deformation, Low Temp. Phys.
#: 48 (2022) 845 (taken from a search excerpt of that paper, not checked in its table), and c/a =
#: 1.616 (Bu et al., Phys. Rev. Lett. 122 (2019) 075502, as quoted in doi:10.1038/s41598-019-49904-5).
#: They give a contraction of 0.9 %; the excerpt's values after deformation give 1.7 %.
FEMNCOCR_LATTICE = dict(a_fcc=0.3607, a_hcp=0.2552, c_over_a=1.616)

SHEAR_FCC_HCP = 1.0 / np.sqrt(8.0)      # a/6<112> on every second {111} plane


@dataclass(frozen=True)
class StrainInducedHCP:
    """HCP fraction against equivalent plastic strain (see the module docstring)."""
    f0: float = 0.0
    beta: float = 0.0
    alpha: float = 5.0
    n: float = 2.0
    shape: str = "sigmoidal"          # or "exponential" (then beta is the rate k)

    def fraction(self, eps_p):
        e = np.maximum(np.asarray(eps_p, dtype=float), 0.0)
        if self.shape == "exponential":
            g = 1.0 - np.exp(-self.beta * e)
        else:
            g = 1.0 - np.exp(-self.beta * (1.0 - np.exp(-self.alpha * e)) ** self.n)
        return self.f0 + (1.0 - self.f0) * g

    @classmethod
    def fit(cls, eps_p: float, f: float, f0: float = 0.0, shape: str = "sigmoidal", alpha: float = 5.0,
            n: float = 2.0) -> "StrainInducedHCP":
        """The law of the given shape through (eps_p, f), starting at f0."""
        if not f0 <= f < 1.0:
            raise ValueError("need f0 <= f < 1")
        g = (f - f0) / (1.0 - f0)
        a = -np.log(1.0 - g)
        if shape == "exponential":
            return cls(f0=f0, beta=a / eps_p, alpha=alpha, n=1.0, shape="exponential")
        return cls(f0=f0, beta=a / (1.0 - np.exp(-alpha * eps_p)) ** n, alpha=alpha, n=n, shape="sigmoidal")


    @classmethod
    def fit_points(cls, eps_p, f, f0: float = 0.0, n: float = 1.0) -> "StrainInducedHCP":
        """The law with exponent ``n`` through two points (eps_p[0], f[0]) and (eps_p[1], f[1]):
        fits both ``alpha`` and ``beta``."""
        (e1, e2), (f1, f2) = eps_p, f
        if not (0 < e1 < e2 and f0 < f1 < f2 < 1.0):
            raise ValueError("need 0 < eps_p[0] < eps_p[1] and f0 < f[0] < f[1] < 1")
        g1, g2 = (-np.log((1.0 - v) / (1.0 - f0)) for v in (f1, f2))
        ratio = lambda a: (np.expm1(-a * e2) / np.expm1(-a * e1)) ** n - g2 / g1
        lo, hi = 1e-6, 200.0 / e1
        if ratio(lo) < 0:
            raise ValueError(f"the fraction rises faster than eps_p^{n:g} between the points: use a larger n")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if ratio(mid) > 0 else (lo, mid)
        return cls(f0=f0, beta=g1 / (-np.expm1(-lo * e1)) ** n, alpha=lo, n=n, shape="sigmoidal")


def volume_change(a_fcc: float, a_hcp: float, c_over_a: float) -> float:
    """Relative volume change FCC -> HCP (4 atoms per FCC cell, 2 per HCP cell)."""
    return np.sqrt(3.0) * a_hcp ** 3 * c_over_a / a_fcc ** 3 - 1.0


def lode_angle(sig):
    """Lode angle [rad] of stresses [xx, yy, zz, yz, xz, xy], shape (..., 6): 0 in uniaxial tension, pi/6
    in shear, pi/3 in uniaxial compression."""
    from ..fem import constitutive as C
    xp = C.array_module(sig)
    s = C.dev(sig)
    q = xp.maximum(xp.sqrt(1.5 * C.ddot(s, s)), 1e-30)
    J3 = (s[..., 0] * (s[..., 1] * s[..., 2] - s[..., 3] ** 2) - s[..., 5] * (s[..., 5] * s[..., 2]
          - s[..., 3] * s[..., 4]) + s[..., 4] * (s[..., 5] * s[..., 3] - s[..., 1] * s[..., 4]))
    return xp.arccos(xp.clip(13.5 * J3 / q ** 3, -1.0, 1.0)) / 3.0


class StressStateFactor:
    """Transformation work per unit of von Mises stress relative to uniaxial tension (see the
    module docstring). ``dV``: volume change; ``n_rot`` random grain orientations."""

    def __init__(self, dV: float = 0.0, n_rot: int = 4000, seed: int = 0):
        from . import fcc_faults as FF
        self.dV = float(dV)
        self.lode = np.linspace(0.0, np.pi / 3.0, 31)
        t = self.lode[:, None] + np.array([0.0, -2.0, 2.0]) * np.pi / 3.0
        S = np.zeros((len(t), 6))
        S[:, :3] = 2.0 / 3.0 * np.cos(t)                       # deviators with von Mises stress 1
        self.schmid = FF._tau_lead(S, FF.random_rotations(n_rot, seed=seed), 64).mean(axis=1)
        self._ref = SHEAR_FCC_HCP * self.schmid[0] + self.dV / 3.0

    def __call__(self, sig):
        """Factor for stresses [xx, yy, zz, yz, xz, xy] (NumPy or CuPy), shape (..., 6)."""
        from ..fem import constitutive as C
        xp = C.array_module(sig)
        q = xp.maximum(C.von_mises(sig), 1e-30)
        theta = lode_angle(sig)
        M = xp.interp(theta.ravel(), xp.asarray(self.lode), xp.asarray(self.schmid)).reshape(theta.shape)
        return xp.maximum(SHEAR_FCC_HCP * M + self.dV * C.trace(sig) / 3.0 / q, 0.0) / self._ref


class TabulatedStressState:
    """Kinetic factor against the Lode angle of the stress [deg]: 0 tension, 30 shear, 60 compression.
    For factors from a polycrystal model or from tests; linear in between, no effect of pressure."""

    def __init__(self, lode_deg, s):
        self.lode, self.s = np.radians(np.asarray(lode_deg, float)), np.asarray(s, float)

    def __call__(self, sig):
        from ..fem import constitutive as C
        xp = C.array_module(sig)
        theta = lode_angle(sig)
        return xp.interp(theta.ravel(), xp.asarray(self.lode), xp.asarray(self.s)).reshape(theta.shape)


def femncocr_lpbf_two_point(n: float = 1.0, E_MPa: float = 200e3) -> StrainInducedHCP:
    """The law through both measured points of LPBF Fe50Mn30Co10Cr10 (10 % and 20 % strain, taken
    as engineering strain and converted to true plastic strain). n = 1 and n = 2 bracket the shape
    below 10 %, where nothing was measured."""
    d, c = FEMNCOCR_LPBF, FEMNCOCR_FLOW
    out = []
    for e in (d["strain_mid"], d["strain"]):
        e = np.log1p(e)
        ep = e
        for _ in range(50):
            ep = e - np.interp(ep, c["eps_p"], c["sigma"]) / E_MPa
        out.append(ep)
    return StrainInducedHCP.fit_points(out, (d["f_mid"], d["f"]), d["f0"], n=n)


def femncocr_lpbf(shape: str = "sigmoidal", E_MPa: float = 200e3) -> StrainInducedHCP:
    """Level 1a's law: fitted to the 20 % point of LPBF Fe50Mn30Co10Cr10 only (plastic strain =
    20 % - UTS/E). It misses the 10 % point; see :func:`femncocr_lpbf_two_point`."""
    d = FEMNCOCR_LPBF
    eps_p = d["strain"] - d["uts_MPa"] / E_MPa
    return StrainInducedHCP.fit(eps_p, d["f"], d["f0"], shape=shape)
