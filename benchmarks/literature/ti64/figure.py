"""The sourced Ti-6Al-4V liquid properties against the keyhole solver's (Gan et al. 2021) set.

    python benchmarks/literature/ti64/figure.py      # writes ti64_vs_solver.png and comparison.md here

Solid lines: inside the source's measured range; dotted: extrapolated. Orange is always the
solver's value.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ti64  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
T = np.linspace(1900.0, 4000.0, 400)


def style(ax, title, unit):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylabel(unit, fontsize=8, color=INK2)
    ax.set_xlabel("T [K]", fontsize=8, color=INK2)
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(labelsize=7, colors=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def ranged(ax, name, color, label, source=None, element=None, fn=None):
    """Plot an entry: solid inside its T range, dotted outside."""
    y = fn(T) if fn else ti64.value(name, T, source=source, element=element)
    inside = ti64.in_range(name, T, source=source, element=element)
    ax.plot(T, np.where(inside, y, np.nan), color=color, lw=2, label=label)
    ax.plot(T, np.where(inside, np.nan, y), color=color, lw=1.5, ls=":")
    return y


def point(ax, x, y, color, label, yerr=None):
    ax.errorbar([x], [y], yerr=yerr, fmt="o", ms=6, color=color, mec="white", mew=1.5, capsize=2, label=label)


def tag(ax, x, y, text, color=INK2):
    ax.annotate(text, (x, y), xytext=(4, 2), textcoords="offset points", fontsize=7, color=color)


def main():
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 7.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    Tl = 1933.0

    ax = axs[0, 0]
    y = ranged(ax, "density_liquid", BLUE, "Mohr 2020 (ISS-EML)", "mohr2020")
    ax.axhline(3920.0, color=ORANGE, lw=2, label="solver (Gan 2021)")
    tag(ax, 3500, y[np.searchsorted(T, 3500)], "Mohr, extrapolated")
    style(ax, "Liquid density", "kg/m³")

    ax = axs[0, 1]
    point(ax, Tl - 100, 930.0, BLUE, "Mohr 2020 (undercooled liquid)", 20.0)
    point(ax, 1919.0, 830.0, AQUA, "Mills 2002 (quoted by Mohr)")
    ax.axhline(830.0, color=ORANGE, lw=2, label="solver (Gan 2021)")
    ax.set_xlim(T[0] - 150, T[-1])
    style(ax, "Liquid heat capacity", "J/(kg K)")

    ax = axs[0, 2]
    ranged(ax, "resistivity_liquid", BLUE, "Wiedemann–Franz from Mohr's ρₑ(T)", "mohr2020",
           fn=ti64.k_liquid_wf)
    point(ax, Tl, 29.8, BLUE, None)
    point(ax, 1919.0, 33.3, AQUA, "Mills 2002 (quoted by Mohr)")
    ax.axhline(33.4, color=ORANGE, lw=2, label="solver (Gan 2021)")
    tag(ax, 3300, float(ti64.k_liquid_wf(3300.0)), "extrapolated")
    style(ax, "Liquid thermal conductivity", "W/(m K)")

    ax = axs[1, 0]
    ranged(ax, "surface_tension", BLUE, "Mohr 2020", "mohr2020")
    ax.plot(T, ti64.value("surface_tension", T, source="gan2021"), color=ORANGE, lw=2, label="solver (Gan 2021)")
    style(ax, "Surface tension", "N/m")

    ax = axs[1, 1]
    ax.fill_between([1700, 1850], 5.0, 8.0, color=BLUE, alpha=0.18, lw=0, label="Mohr 2020, measured (undercooled)")
    point(ax, Tl, 4.0, BLUE, "Mohr 2020, Arrhenius at T_liq")
    ax.axhline(2.66, color=ORANGE, lw=2, label="solver (Gan 2021)")
    ax.set_xlim(1650, T[-1])
    ax.set_ylim(0, 9)
    style(ax, "Viscosity", "mPa s")

    ax = axs[1, 2]
    Tv = np.linspace(2500.0, 4000.0, 300)
    gan = ti64.value("vapour_pressure_alloy", Tv, source="gan2021")
    tot, part = ti64.p_vap_alloy(Tv, parts=True)
    rk = ti64.p_vap_alloy(Tv, gamma_al="rk")
    atm = ti64.ATM
    ax.semilogy(Tv, tot / atm, color=VIOLET, lw=2, label="alloy, ideal (Raoult)")
    ax.semilogy(Tv, rk / atm, color=VIOLET, lw=1.5, ls="--", label="alloy, γ_Al Redlich–Kister (unverified)")
    ax.semilogy(Tv, part["Al"] / atm, color=YELLOW, lw=1.5, label="Al partial (ideal)")
    ax.semilogy(Tv, part["Ti"] / atm, color=AQUA, lw=3.5, label="Ti partial")
    ax.semilogy(Tv, gan / atm, color=ORANGE, lw=1.5, label="solver: pure Ti, Clausius–Clapeyron")
    ax.axvline(3370.0, color=INK2, lw=0.8, ls=":")
    tag(ax, 3370.0, 0.02, "Al fit ends")
    ax.axhline(1.0, color=GRID, lw=1)
    style(ax, "Vapour pressure (Mondal 2022 element fits)", "p [atm]")
    ax.set_ylim(1e-2, 20)

    for a in axs.flat:
        a.legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle("Ti-6Al-4V: sourced liquid properties vs the keyhole solver's set   (dotted = extrapolated)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    out = os.path.join(HERE, "ti64_vs_solver.png")
    fig.savefig(out, dpi=170)
    print(out)

    lines = ["| property | T [K] | dataset | source (status) | solver | ratio |", "|---|---|---|---|---|---|"]
    for r in ti64.compare():
        ex = " (extrap.)" if r["extrapolated"] else ""
        lines.append(f"| {r['property']} | {r['T_K']:.0f} | {r['value']:.4g}{ex} | {r['source']} ({r['status']}) "
                     f"| {r['solver']:.4g} | {r['ratio']:.2f} |")
    for name, fn in (("solver (pure Ti)", lambda t: ti64.value("vapour_pressure_alloy", t, source="gan2021")),
                     ("alloy ideal", ti64.p_vap_alloy),
                     ("alloy gamma_Al RK", lambda t: ti64.p_vap_alloy(t, gamma_al="rk"))):
        f = ti64.effective_clausius_clapeyron(fn)
        lines.append(f"\nEffective Clausius-Clapeyron fit 3000-4000 K, {name}: T_boil = {f['T_boil_K']:.0f} K, "
                     f"L_v M / R = {f['LvM_over_R_K']:.0f} K (max error {100 * f['max_rel_err']:.1f}%)")
    md = os.path.join(HERE, "comparison.md")
    open(md, "w").write("\n".join(lines) + "\n")
    print(md)


if __name__ == "__main__":
    main()
