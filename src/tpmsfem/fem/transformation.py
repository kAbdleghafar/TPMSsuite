"""Strain-induced FCC -> HCP transformation coupled to the stresses (Level 1b).

:class:`TransformingSolid` drives a plastic :class:`~tpmsfem.fem.model.SolidModel` in small load
increments. After each one it updates, at every integration point:

* the HCP fraction, f = law(z) with dz = s d(eps_p): the kinetic law measured in tension
  (post.hcp_kinetics), run faster or slower by the stress-state factor s (s = 1 in tension);
* the transformation volume change, an isotropic eigenstrain (dV / 3) (f - f0);
* the flow stress, sigma_y = measured tensile curve(eps_p) + h [f - law(eps_p)].

eps_p counts from the moment the object is created: plastic strain that the model already carries
(e.g. from a build simulation, hot, where FCC is stable) forms no HCP.

The measured tensile curve already contains the hardening by the HCP that forms in tension, and
its plastic strain already contains the transformation shear. So only the difference from tension
is added, and a tensile test returns the measured curve. The transformation shear is taken along
the J2 flow direction; variant selection grain by grain is not resolved.

The update is explicit: the eigenstrain and the yield shift of one increment act in the next.
:meth:`TransformingSolid.solve` ends with an equilibrium solve at the final load, which applies the
last update. The error falls with ``n_inc``; repeat with twice as many to check.
"""
from __future__ import annotations

from ..backend import asnumpy


class TransformingSolid:
    """``law``: post.hcp_kinetics.StrainInducedHCP. ``dV``: volume change of the transformation
    (negative: contraction). ``stress_factor``: callable (stress) -> s, None for s = 1.
    ``hardening`` h [MPa] per unit HCP fraction. ``cells``: elements that transform (default all).

    The model's eigenstrain is used for the volume change: do not set another one."""

    def __init__(self, model, law, dV: float = 0.0, stress_factor=None, hardening: float = 0.0, cells=None):
        if not model.plastic:
            raise ValueError("a strain-induced transformation needs a plastic material")
        if model._has_eig:
            raise ValueError("the model already has an eigenstrain; TransformingSolid needs it for the volume change")
        xp = model.xp
        self.model, self.law, self.dV = model, law, float(dV)
        self.stress_factor, self.hardening = stress_factor, float(hardening)
        self.mask = xp.zeros((model.ne, 1), dtype=model.dtype)
        self.mask[slice(None) if cells is None else xp.asarray(cells)] = 1.0
        self.z = xp.zeros((model.ne, model.nq), dtype=model.dtype)       # tension-equivalent plastic strain
        self._alpha0 = model.alpha.copy()
        self._alpha = model.alpha.copy()
        if self.dV:
            import numpy as np
            model.set_eigenstrain(np.arange(model.ne), [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 0.0)

    def _fraction(self, e):
        # same formula as StrainInducedHCP.fraction, on the active array backend
        xp, l = self.model.xp, self.law
        g = l.beta * (e if l.shape == "exponential" else (-xp.expm1(-l.alpha * e)) ** l.n)
        return l.f0 - (1.0 - l.f0) * xp.expm1(-g)

    def _update(self):
        md, xp = self.model, self.model.xp
        da = xp.maximum(md.alpha - self._alpha, 0.0)
        self._alpha = md.alpha.copy()
        s = 1.0 if self.stress_factor is None else self.stress_factor(md.sig)
        self.z += s * da
        f = self._fraction(self.z)
        if self.dV:
            md.eig_target[...] = self.dV / 3.0 * (f - self.law.f0) * self.mask
        if self.hardening:
            md.set_yield_shift(self.hardening * (f - self._fraction(md.alpha - self._alpha0)) * self.mask)

    def solve(self, n_inc: int = 4, **kw):
        """Ramp the model's loads and prescribed displacements to their targets in ``n_inc``
        increments with a transformation update after each. ``kw`` goes to ``SolidModel.solve``."""
        md, xp = self.model, self.model.xp
        fixed = xp.asarray(md.fixed_host)
        u0, u1 = md.u.copy(), md.u_bc_target.copy()
        f0, f1 = md.f_ext_applied.copy(), md.f_ext_target.copy()
        info = None
        try:
            for k in range(1, n_inc + 1):
                t = k / n_inc
                md.u_bc_target = xp.where(fixed, u0 + t * (u1 - u0), u1)
                md.f_ext_target = f0 + t * (f1 - f0)
                info = md.solve(n_inc=1, **kw)
                self._update()
        finally:
            md.u_bc_target, md.f_ext_target = u1, f1
        if self.dV or self.hardening:
            info = md.solve(n_inc=1, **kw)
            self._update()
        return info

    def fraction(self):
        """HCP fraction at the integration points, (ne, nq); 0 in elements that do not transform."""
        return asnumpy(self._fraction(self.z) * self.mask)
