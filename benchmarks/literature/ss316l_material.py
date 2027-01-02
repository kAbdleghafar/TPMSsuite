"""316L stainless steel for the free-surface flow solver, with the interface of ``ti64_material.py``.

Temperatures in K here, as in the sources:

* melting range, latent heats, boiling point, molar mass, viscosity, emissivity, solid c_p and k, liquid k: Table 2 of
  "Understanding Melt Pool Behavior of 316L Stainless Steel ..." (Micromachines 15 (2024) 170, PMC10890519), the paper
  the bare tracks in ``data/ss316l_bare_tracks.json`` come from;
* liquid density 6881 kg/m^3: Gan et al. 2021, Supplementary Table 1 (the first paper's 8200 - 0.77 T gives 6873 at the liquidus);
* surface tension 1.8 N/m at 1700 K, -1.0e-3 N/(m K): Table 1 of arXiv:2012.08788, "close to the parameters for stainless
  steel". Another 316L model (University of Padova repository, handle 11577/3477455) uses -0.8e-3. Sulphur can lower the slope or
  turn its sign; the content of the printed powder is not known;
* absorptivity of the flat melt 0.28: the smallest value Ye et al. (LLNL-JRNL-763217, Table 1) measured for 316L.

The surface tension falls to 0.4 N/m at the boiling point, so the capillary pressure has to follow the temperature
(``sigma_T`` of the solver), which the Ti-6Al-4V runs leave out.
"""
import numpy as np

from tpmsfem.fem.materials import Material, ThermalProperties
from tpmsfem.process import Evaporation

K0 = 273.15
SS316L = dict(
    source="Micromachines 15 (2024) 170, Table 2; surface tension: arXiv:2012.08788, Table 1",
    rho_solid=7950.0, rho_liquid=6881.0, T_solidus_K=1658.0, T_liquidus_K=1723.0, latent_J_kg=2.6e5,
    T_boil_K=3090.0, L_v_J_kg=7.45e6, M_kg_mol=0.05593, sigma_N_m=1.8, dsigma_dT=-1.0e-3, viscosity_Pa_s=6.0e-3,
    emissivity=0.5, eta_min=0.28, sigma_T=True,
)


def property_set(name="ss316l"):
    if name != "ss316l":
        raise ValueError(f"unknown property set {name!r}")
    return dict(SS316L)


def thermal_properties(d=None):
    """One lattice density, the liquid's; the solid's c_p is scaled so that rho c_p is the real one (as for Ti-6Al-4V)."""
    d = d or property_set()
    Tl = d["T_liquidus_K"]
    TK = np.r_[np.arange(300.0, Tl, 50.0), Tl - 0.1, Tl, d["T_boil_K"], 6000.0]
    solid = TK < Tl
    cp = np.where(solid, 415.0 + 0.1838 * TK, 830.0) * np.where(solid, d["rho_solid"], d["rho_liquid"]) / d["rho_liquid"]
    k = np.where(solid, 9.23 + 0.0139 * TK, 5.5 + 0.0133 * np.minimum(TK, d["T_boil_K"]))
    return ThermalProperties.from_si(TK - K0, k, cp, d["rho_liquid"], d["latent_J_kg"], d["T_solidus_K"] - K0, Tl - K0)


def material(d=None):
    d = d or property_set()
    return Material("316L", 193_000.0, 0.28, thermal=thermal_properties(d), density=d["rho_liquid"] * 1e-12)


def evaporation(d=None):
    d = d or property_set()
    return Evaporation(T_boil=d["T_boil_K"] - K0, L_v=d["L_v_J_kg"], M=d["M_kg_mol"])
