# Ti-6Al-4V property dataset

This folder holds the sourced Ti-6Al-4V property data used by the keyhole solver and its validation.

| File | What it is |
|---|---|
| `properties.json` | The data: every value with its units, temperature range, uncertainty, source and status. |
| `__init__.py` | The loader (`import ti64` with `benchmarks/literature` on `sys.path`). It evaluates each property as a function of T, gives the vapour pressure over the alloy, and builds solver property sets. |
| `figure.py` | Writes `ti64_vs_solver.png` and `comparison.md`. |
| `tests/test_ti64_dataset.py` | Tests: equations against the values printed in the papers, boiling points, the alloy sums, and the solver sets. |

## Rules

- **Only values we actually read.** Every number was copied from a source we read, or was computed here from such numbers.
- **Every entry has a `status`:**
  - `verified`: read in the primary source.
  - `baseline`: the solver's current value.
  - `secondary`: quoted by a later paper.
  - `derived`: computed here.
  - `unverified`: do not use without checking.
- **Temperatures are in K; all other quantities are SI.**
- **Extrapolation is marked.** Outside an entry's `T_range_K` the value is an extrapolation. `ti64.in_range()` tells you, and the figure draws extrapolated parts dotted.

## Sources

| Key | Source | What we took | Access |
|---|---|---|---|
| `mohr2020` | Mohr, Wunderlich, Novakovic, Ricci, Fecht, *Adv. Eng. Mater.* 22 (2020) 2000169, [doi:10.1002/adem.202000169](https://doi.org/10.1002/adem.202000169) | Liquid and solid density (Eqs. 20, 21); resistivity (Eqs. 18, 19); liquid k by Wiedemann–Franz; surface tension (Eq. 23); viscosity; liquid c_p; T_liq; pure-metal surface tension and Redlich–Kister terms (Table 1) | Full text, CC BY |
| `mondal2022` | Mondal, Mukherjee, Finch, Saha, Gao, Palmer, DebRoy, *Materials* 16 (2023) 50, [doi:10.3390/ma16010050](https://doi.org/10.3390/ma16010050) | Vapour-pressure fits for Ti, Al and V to above their boiling points (Table 2); boiling points and enthalpies of vaporisation (Table 1) | Full text (PMC9821539), CC BY 4.0 |
| `wikipedia_vp` | *Vapor pressures of the elements (data page)*, Wikipedia, CR2 rows; element infoboxes | Liquid vapour pressures of Ti, Al and V near the melting point; boiling points; ΔH_vap | Tertiary source |
| `gan2021` | Gan et al., *Nat. Commun.* 12 (2021) 2379, Suppl. Table 1, [doi:10.1038/s41467-021-22704-0](https://doi.org/10.1038/s41467-021-22704-0) | The solver's set (`../ti64_material.py`) | Baseline |
| `mills2002_via_mohr` | Mills, *Recommended Values of Thermophysical Properties for Selected Commercial Alloys* (2002), as quoted by Mohr et al. | Liquid c_p 0.83 J/(g K); k 33.3 W/(m K) at 1919 K | Secondary |
| `kaschnitz2002`, `boivineau2006`, `derimow2021`, `htmp2016_review` | Pulse heating (to ~2300 K); pulse heating far into the liquid; in-situ absorptance; Al activity | Nothing: abstracts only or not read | Leads for the gaps below |

## The solver's set against the measurements

The figure `ti64_vs_solver.png` plots these comparisons; the full table is in `comparison.md`.

### Liquid properties at the liquidus

| Property | Mohr 2020 | Solver (Gan 2021) | Ratio |
|---|---|---|---|
| ρ | 4087 kg/m³ | 3920 kg/m³ | 1.04 |
| c_p | 930 ± 20 J/(kg K) | 830 J/(kg K) | 1.12 |
| k | 29.8 W/(m K) | 33.4 W/(m K) | 0.89 |
| σ | 1.493 N/m | 1.65 N/m | 0.90 |
| dσ/dT | −1.9e-4 N/(m K) | −2.6e-4 N/(m K) | |
| μ | ≈ 4 mPa s | 2.66 mPa s | 1.5 |

Together, ρ·c_p of the melt is 17% higher than the solver's value.

### Vapour pressure: the largest difference

The solver uses pure-Ti Clausius–Clapeyron (T_b = 3560 K). Ti-6Al-4V is 10.2 at% Al, and Al is far more volatile than Ti. Raoult's law with the Mondal fits gives:

| T | Alloy, ideal | Al share of the vapour | Ratio to the solver | Ratio with γ_Al (Redlich–Kister) |
|---|---|---|---|---|
| 3000 K | 0.37 atm | 82% | 6.1 | 4.2 |
| 3500 K | 2.2 atm | 65% | 2.9 | 2.8 |
| 4000 K | 8.9 atm | 45% | 1.7 | 1.9 |

- **Fit for the solver:** a Clausius–Clapeyron fit over 3000–4000 K gives an effective T_b = 3259 K and L_v·M/R = 38,050 K. This is ready for the solver's `Evaporation`. The solver currently uses T_b = 3560 K and L_v·M/R = 53,430 K.
- **Effect:** at 3500 K the wall feels about 3× the recoil the solver now gives it.
- **Caveats:**
  - The Al fit holds to 3370 K, so 3500–4000 K is an extrapolation.
  - The Al activity coefficient in liquid Ti-6Al-4V is uncertain. Values reported near 2073 K are 0.03–0.12, all unverified. The binary Redlich–Kister reading from Mohr et al. Table 1 gives 0.16 at 2073 K and ≈ 0.9 at 3500 K. That reading is unverified: a sign was lost in text extraction, and the binary assessment is extrapolated.

### In the solver

`tools/lbm/keyhole_ti64.py --props mohr2020` runs Gan's set with the Mohr 2020 liquid values for ρ, c_p, k, σ(T) and μ. The run tag gains `_mohr2020`. The default, `gan2021`, is unchanged.

The alloy vapour pressure is not wired into the solver yet; the effective fit above is the input it needs.

## Gaps (what is missing)

1. **Optical constants.** We have no source for n and k of liquid Ti or Ti-6Al-4V at 1070 nm. The solver uses A0 = 0.26 with k/n = 1.
2. **Liquid k, c_p and ρ above ~2000–2300 K.** The keyhole wall runs at 3000–4000 K.
   - The Wiedemann–Franz line extrapolated from Mohr's resistivity reaches 61 W/(m K) at 3500 K. That is an extrapolation of a fit made over 1750–2000 K.
   - Boivineau et al. 2006 (pulse heating far into the liquid) is the source to read next.
3. **Viscosity versus T.** We have only 5–8 mPa s at 1700–1850 K and ≈ 4 mPa s at the liquidus; the paper gives no Arrhenius parameters.
4. **Emissivity of the liquid.** Mohr 2020 shows it in a figure only.
5. **Al activity at keyhole temperatures.** See above.
6. **In-situ absorptance versus keyhole depth** (Derimow et al. 2021; Cunningham et al. 2019). No numbers extracted yet.

To add a value, append an entry with `source`, `status`, `model` and units to `properties.json`, add the source to `sources`, rerun `figure.py`, then rerun the tests.
