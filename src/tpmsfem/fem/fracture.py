"""Ductile fracture: a damage sum over the plastic strain, weighted by the stress state.

``D = sum d(eps_p) / eps_f(eta)``; a material point cracks at ``D = 1`` (Bao & Wierzbicki; Li et al. 2024, eq. 17). ``eta`` is the
stress triaxiality, mean stress over von Mises stress: 1/3 in tension, 0 in shear, -1/3 in compression. Metals pulled
apart (high ``eta``) crack after much less plastic strain than sheared ones, and below a cut-off in compression not at all.

The fracture strain belongs to a material *and* an element size: a strain that concentrates is larger in smaller
elements. Use the constants with elements close to the size they were fitted for, or refit them.

With a fracture energy (``Damage(..., energy=)``, large-strain solver only) an element does not vanish at ``D = 1`` but softens over a plastic
*displacement*, strain times element size, chosen so that a crack takes the same energy per area in elements of any size. What
is left of the size dependence is the strain up to ``D = 1``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .materials import FlowTable, Material


@dataclass(frozen=True)
class BaoWierzbicki:
    """``eps_f = B1 eta^2 + B2 eta + B3`` up to ``eta_split``, ``B4 + B5 exp(B6 eta)`` above, infinite below ``eta_cut``.

    The defaults are those of Li et al., Additive Manufacturing 86 (2024) 104192, Table 4, for Ti-6Al-4V from laser
    powder-bed fusion, heated to 800 C for 40 min, in 0.15 mm elements: 0.07 in tension, 0.36 in shear."""
    B1: float = 2.7213
    B2: float = -0.5345
    B3: float = 0.3566
    B4: float = 0.07
    B5: float = 0.001
    B6: float = -3.388
    eta_split: float = 0.3
    eta_cut: float = -1.0 / 3.0

    def strain(self, eta) -> np.ndarray:
        eta = np.asarray(eta, float)
        low = self.B1 * eta ** 2 + self.B2 * eta + self.B3
        high = self.B4 + self.B5 * np.exp(self.B6 * eta)
        return np.where(eta < self.eta_cut, np.inf, np.where(eta <= self.eta_split, low, high))


@dataclass(frozen=True)
class JohnsonCookFracture:
    """``eps_f = D1 + D2 exp(D3 eta)`` (no rate or temperature terms), infinite below ``eta_cut``."""
    D1: float
    D2: float
    D3: float
    eta_cut: float = -1.0 / 3.0

    def strain(self, eta) -> np.ndarray:
        eta = np.asarray(eta, float)
        return np.where(eta < self.eta_cut, np.inf, self.D1 + self.D2 * np.exp(self.D3 * eta))


#: Ti-6Al-4V of Li et al. 2024 (Tables 4 and 5), to be used with ``BaoWierzbicki()``
TI6AL4V_LI2024 = Material(
    "Ti6Al4V_Li2024", E=110_000.0, nu=0.3, yield_stress=750.0, density=4.4e-9,
    flow=FlowTable([0.0, 0.004, 0.008, 0.012, 0.016, 0.026, 0.035, 0.042, 0.06, 0.1, 0.14, 0.18, 1.0],
                   [750.0, 765.0, 771.0, 775.0, 779.0, 787.0, 792.0, 795.0, 797.0, 799.0, 802.0, 806.0, 810.0],
                   name="Li et al. 2024, Table 5"))


def triaxiality(sig) -> np.ndarray:
    """Mean stress over von Mises stress of Voigt stresses ``(..., 6)``; 0 where there is no stress."""
    s = np.asarray(sig, float)
    p = s[..., :3].mean(axis=-1)
    d = s[..., :3] - p[..., None]
    vm = np.sqrt(1.5 * (d ** 2).sum(axis=-1) + 3.0 * (s[..., 3:] ** 2).sum(axis=-1))
    return np.where(vm > 1e-9, p / np.where(vm > 1e-9, vm, 1.0), 0.0)


class Damage:
    """The damage sum of every element of a :class:`~tpmsfem.fem.model.SolidModel` (element means of stress and plastic strain).

    Plastic strain from before the tracker was made, such as that of printing, does not count. ``energy``: fracture energy [N/mm]; from
    ``D = 1`` on the stress falls to zero in a straight line over the plastic displacement ``2 energy / flow stress`` at ``D = 1``.
    Pressure is not reduced, a crack can be pressed shut. ``lost`` is the share of its strength an element has lost."""

    def __init__(self, model, law, energy: Optional[float] = None):
        if not model.plastic:
            raise ValueError("ductile fracture needs a material that yields")
        if energy is not None and not hasattr(model, "intact"):
            raise ValueError("softening with a fracture energy needs the large-strain solver")
        self.energy, self.lost = energy, np.zeros(model.ne)
        self._table = None if energy is None else model.material.flow_table()
        self.model, self.law = model, law
        self.D = np.zeros(model.ne)
        self._slope = np.zeros(model.ne)                      # strength lost per plastic strain
        self._alpha = self._mean_alpha()

    def _mean_alpha(self):
        return self.model.plastic_strain()[1].mean(axis=1)

    def update(self) -> np.ndarray:
        """Add the plastic strain since the last call; returns the damage before it."""
        before, alpha = self.D.copy(), self._mean_alpha()
        step = np.maximum(alpha - self._alpha, 0.0)
        eps_f = self.law.strain(triaxiality(self.model.stress().mean(axis=1)))
        act = self.model.active_host
        add = np.where(act, step / eps_f, 0.0)
        self.D += add
        if self.energy is not None:
            over = np.where(self.D >= 1.0, step * np.clip((self.D - 1.0) / np.maximum(add, 1e-300), 0.0, 1.0), 0.0)     # strain past D = 1
            hit = np.flatnonzero(over > 0.0)
            first = hit[before[hit] < 1.0]
            self._slope[first] = self.model.h * self._table(alpha[first]) / (2.0 * self.energy)
            self.lost[hit] += over[hit] * self._slope[hit]
            self.model.intact[hit] = np.maximum(1.0 - self.lost[hit], 0.0)
        self._alpha = alpha
        return before

    def cracked(self) -> np.ndarray:
        """Elements still in the model whose damage has reached 1, with a fracture energy those that have lost all strength."""
        return np.flatnonzero(self.model.active_host & (self.D >= 1.0 if self.energy is None else self.lost >= 1.0))


def share_to_crack(before: np.ndarray, after: np.ndarray) -> Optional[float]:
    """Share of a load step after which the first element reaches ``D = 1`` (linear in between); None if none does."""
    hit = (after >= 1.0) & (before < 1.0)
    if not hit.any():
        return None
    return float(((1.0 - before[hit]) / (after[hit] - before[hit])).min())
