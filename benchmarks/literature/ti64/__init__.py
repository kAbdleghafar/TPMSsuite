"""Sourced Ti-6Al-4V property dataset (properties.json in this folder; README.md lists the sources).

Every entry carries its source and a status: verified (read in the primary source), baseline
(the keyhole solver's Gan et al. 2021 set), secondary, derived or unverified. Temperatures in K,
everything else SI.

    import ti64                                  # with benchmarks/literature on sys.path
    ti64.value("density_liquid", 2500.0)         # first entry (the measured one where there is one)
    ti64.value("cp_liquid", 2500.0, source="gan2021")
    ti64.p_vap_alloy(3500.0)                     # Pa, Raoult's law over Ti, Al, V
    ti64.effective_clausius_clapeyron(ti64.p_vap_alloy)
    ti64.property_set("mohr2020")                # a drop-in for ti64_material.GAN2021

Outside a property's T_range_K the value is an extrapolation; ``in_range`` tells.
"""
import functools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "properties.json")
R_GAS = 8.314462618        # J/(mol K)
ATM = 101325.0             # Pa
LORENZ = 2.45e-8           # W Ohm / K^2, as used by Mohr et al. 2020


@functools.lru_cache(maxsize=1)
def load():
    with open(DATA) as f:
        return json.load(f)


def _pick(rows, source):
    if source is None:
        return rows[0]
    for r in rows:
        if r["source"] == source:
            return r
    raise KeyError(f"no entry from {source!r}; have {[r['source'] for r in rows]}")


def entry(name, source=None, element=None):
    """The entry of property ``name`` (of the alloy, or of ``element``) from ``source``
    (default: the first, which is the measured value where there is one)."""
    d = load()
    rows = d["elements"][element][name] if element else d["properties"][name]
    return _pick(rows, source)


def evaluate(e, T=None):
    """Evaluate one entry at T [K] (scalar or array)."""
    m = e.get("model", "constant")
    T = None if T is None else np.asarray(T, float)
    if m == "constant":
        v = e["value"]
        return v if T is None else np.full_like(T, v, dtype=float)
    if m == "linear":
        return e["a"] + e["b"] * (T - e["T_ref"])
    if m == "poly1":
        return e["c0"] + e["c1"] * T
    if m == "log10_AB_Pa":
        return 10.0 ** (e["A"] - e["B"] / T)
    if m == "mondal_atm":
        return ATM * 10.0 ** (-e["A"] / T + e["B"] + e["C"] * np.log10(T) + 1e-3 * e["D"] * T)
    if m == "clausius_clapeyron":
        return e["p0"] * np.exp(e["L"] * e["M"] / R_GAS * (1.0 / e["T_boil"] - 1.0 / T))
    raise ValueError(f"unknown model {m!r}")


def value(name, T=None, source=None, element=None):
    return evaluate(entry(name, source, element), T)


def in_range(name, T, source=None, element=None):
    e = entry(name, source, element)
    if "T_range_K" not in e:
        return np.ones_like(np.asarray(T, float), dtype=bool)
    lo, hi = e["T_range_K"]
    T = np.asarray(T, float)
    return (T >= lo) & (T <= hi)


def sources(status=None):
    """{key: source record}; with ``status``, only the sources cited by entries of that status."""
    d = load()
    if status is None:
        return d["sources"]
    used = set()

    def walk(o):
        if isinstance(o, dict):
            if o.get("status") == status and "source" in o:
                used.add(o["source"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(d)
    return {k: d["sources"][k] for k in sorted(used)}


# ---------------------------------------------------------------------------------- derived
def k_liquid_wf(T, lorenz=LORENZ):
    """Liquid thermal conductivity [W/(m K)] by Wiedemann-Franz from Mohr et al.'s resistivity
    fit (1750-2000 K). Above 2000 K this extrapolates the resistivity line (derived, untested)."""
    T = np.asarray(T, float)
    return lorenz * T / value("resistivity_liquid", T)


def p_vap_element(el, T, source="mondal2022"):
    """Vapour pressure [Pa] of pure liquid ``el`` (Ti, Al, V)."""
    return value("vapour_pressure", T, source=source, element=el)


def redlich_kister_gamma_al(T):
    """Activity coefficient of Al in liquid Ti-Al at Ti-6Al-4V's Al mole fraction, from the
    Redlich-Kister terms read from Mohr et al. Table 1 (binary; V ignored). UNVERIFIED: the sign
    of L0 is a reading of a garbled extraction, and the assessment is extrapolated above ~2000 K."""
    d = load()
    rk = d["activity"]["redlich_kister_liquid"]["Al-Ti"]
    xa = d["composition"]["mole_fraction"]["Al"]
    xb = 1.0 - xa
    T = np.asarray(T, float)
    L = [rk[k][0] + rk[k][1] * T for k in ("L0", "L1", "L2")]
    # R T ln(gamma_A) = x_B^2 [L0 + L1 (3 x_A - x_B) + L2 (x_A - x_B)(5 x_A - x_B)]
    g = xb ** 2 * (L[0] + L[1] * (3 * xa - xb) + L[2] * (xa - xb) * (5 * xa - xb))
    return np.exp(g / (R_GAS * T))


def p_vap_alloy(T, gamma_al=1.0, gamma_ti=1.0, gamma_v=1.0, source="mondal2022", parts=False):
    """Total vapour pressure [Pa] over liquid Ti-6Al-4V, p = sum x_i gamma_i p_i (Raoult's law
    with activity coefficients; 1 = ideal). ``gamma_al`` may be a number, a callable of T, or
    "rk" for redlich_kister_gamma_al. With parts=True, returns (total, {el: partial})."""
    x = load()["composition"]["mole_fraction"]
    T = np.asarray(T, float)
    if gamma_al == "rk":
        gamma_al = redlich_kister_gamma_al
    gam = dict(Ti=gamma_ti, Al=gamma_al, V=gamma_v)
    part = {}
    for el in ("Ti", "Al", "V"):
        g = gam[el](T) if callable(gam[el]) else gam[el]
        part[el] = x[el] * g * p_vap_element(el, T, source)
    tot = part["Ti"] + part["Al"] + part["V"]
    return (tot, part) if parts else tot


def effective_clausius_clapeyron(p_fn, T_lo=3000.0, T_hi=4000.0, n=101):
    """Least-squares fit of ln p = a - b/T over [T_lo, T_hi]; returns the Clausius-Clapeyron
    parameters the solver's Evaporation takes: T_boil [K] (p = 1 atm) and L_v M / R [K]."""
    T = np.linspace(T_lo, T_hi, n)
    lp = np.log(p_fn(T))
    slope, a = np.polyfit(1.0 / T, lp, 1)
    b = -slope
    fit = np.exp(a - b / T)
    return dict(T_boil_K=float(b / (a - np.log(ATM))), LvM_over_R_K=float(b),
                max_rel_err=float(np.max(np.abs(fit / np.exp(lp) - 1.0))), T_range_K=[T_lo, T_hi])


def alloy_vapours(gamma_al=1.0, source="mondal2022"):
    """The alloy's vapour for the solver (tpmsfem.process.Vapour fields; T_boil in degC): each
    element's normal boiling point and H_vap from ``source`` (Mondal et al. 2022 Table 1 by
    default), its mole fraction in Ti-6Al-4V and molar mass; ``gamma_al`` the Al activity
    coefficient (1: ideal). The Clausius-Clapeyron curves these give stay within ~10% of
    Mondal's fitted curves at 2500-3800 K (tests)."""
    d = load()
    x, M = d["composition"]["mole_fraction"], d["composition"]["molar_mass_kg_mol"]
    return [dict(name=el, x=x[el], gamma=gamma_al if el == "Al" else 1.0, M=M[el],
                 T_boil=float(value("T_boil", source=source, element=el)) - 273.15,
                 H_vap=float(value("H_vap", source=source, element=el))) for el in ("Ti", "Al", "V")]


# ------------------------------------------------------------------------- solver property sets
_GAN_KEYS = dict(T_solidus_K="T_solidus", T_liquidus_K="T_liquidus", latent_J_kg="latent_heat_fusion",
                 T_boil_K="T_boil", L_v_J_kg="L_vap", emissivity="emissivity", eta_min="absorptivity_flat_1070nm")


def property_set(name="gan2021"):
    """A dict with the keys of ti64_material.GAN2021 (+ cp_liquid, k_liquid).

    * "gan2021": the solver's baseline, from this dataset;
    * "measured": "mohr2020" with the flat-surface absorptivity (the ray tracer's A0) NIST measured
      before the keyhole formed, 0.32 instead of 0.26;
    * "mohr2020": the baseline with the liquid properties Mohr et al. measured at the liquidus
      (rho 4087, c_p 930, k 29.8, sigma 1.493 - 1.9e-4 (T - T_liq), viscosity 4 mPa s); solid,
      phase-change, vapour and optical values stay Gan et al.'s (nothing measured to replace them).
    """
    d = {k: float(value(v, source="gan2021")) for k, v in _GAN_KEYS.items()}
    d.update(rho_solid=float(value("density_solid", source="gan2021")),
             rho_liquid=float(value("density_liquid", source="gan2021")),
             cp_liquid=float(value("cp_liquid", source="gan2021")),
             k_liquid=float(value("k_liquid", source="gan2021")),
             M_kg_mol=float(entry("vapour_pressure_alloy", source="gan2021")["M"]),
             sigma_N_m=float(entry("surface_tension", source="gan2021")["a"]),
             dsigma_dT=float(entry("surface_tension", source="gan2021")["b"]),
             viscosity_Pa_s=float(value("viscosity", source="gan2021")),
             source=load()["sources"]["gan2021"]["citation"])
    if name == "gan2021":
        return d
    if name == "mohr2020":
        Tl = d["T_liquidus_K"]
        st = entry("surface_tension", source="mohr2020")
        d.update(rho_liquid=float(value("density_liquid", Tl, source="mohr2020")),
                 cp_liquid=float(value("cp_liquid", source="mohr2020")),
                 k_liquid=float(value("k_liquid", source="mohr2020")),
                 sigma_N_m=float(st["a"] + st["b"] * (Tl - st["T_ref"])), dsigma_dT=float(st["b"]),
                 viscosity_Pa_s=float(value("viscosity", source="mohr2020")),
                 source="Gan et al. 2021 with the liquid properties of " + load()["sources"]["mohr2020"]["citation"])
        return d
    if name == "measured":
        d = property_set("mohr2020")
        a0 = next(e for e in load()["properties"]["absorptance_nist_mds2525"] if e["window_us"] == [0, 700])
        d.update(eta_min=float(a0["value"]),
                 source=d["source"] + "; flat-surface absorptivity 0.323 measured by NIST (mds2-2525) before the "
                                      "keyhole formed")
        return d
    raise KeyError(name)


def compare(T_liquid=(1933.0, 2500.0, 3500.0)):
    """Rows (property, T, dataset value and source, solver value, ratio) for the README table."""
    rows = []
    for name in ("density_liquid", "cp_liquid", "k_liquid", "surface_tension", "viscosity"):
        for T in T_liquid:
            e = entry(name)
            v, g = float(evaluate(e, T)), float(value(name, T, source="gan2021"))
            rows.append(dict(property=name, T_K=T, value=v, source=e["source"], status=e["status"],
                             extrapolated=bool(not in_range(name, T)), solver=g, ratio=v / g))
    for T in (3000.0, 3500.0, 4000.0):
        g = float(value("vapour_pressure_alloy", T, source="gan2021"))
        for label, kw in (("p_vap_alloy ideal", {}), ("p_vap_alloy gamma_Al RK", dict(gamma_al="rk"))):
            v = float(p_vap_alloy(T, **kw))
            rows.append(dict(property=label, T_K=T, value=v, source="mondal2022", status="derived",
                             extrapolated=T > 3370.0, solver=g, ratio=v / g))
    return rows
