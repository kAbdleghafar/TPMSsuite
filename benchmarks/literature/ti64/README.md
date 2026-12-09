# Ti-6Al-4V property dataset

This folder holds the sourced Ti-6Al-4V property data used by the keyhole solver and its validation.

| File | What it is |
|---|---|
| `properties.json` | The data: every value with its units, temperature range, uncertainty, source and status. |
| `__init__.py` | The loader (`import ti64` with `benchmarks/literature` on `sys.path`). It evaluates each property as a function of T, gives the vapour pressure over the alloy, and builds solver property sets. |
| `figure.py` | Writes `ti64_vs_solver.png` and `comparison.md`. |
| `nist_mds2525.py` | Absorptance window means from NIST's two calibrated CSVs. |
| `nist_mds2525_xray.py` | Keyhole depth versus time, segmented from NIST's processed X-ray frames. |
| `zhang2025_gpr.py` | Reads the training rows out of Zhang et al.'s `GPRTi.mat`. |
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
| `nist_mds2525` | Simonds et al., NIST AM Bench 2022 challenge data, [doi:10.18434/mds2-2525](https://doi.org/10.18434/mds2-2525) | Ti-6Al-4V absorptance versus time: a stationary spot and a 0.7 m/s scan | Data files read |
| `cook2023` | Cook and Ritchie, *Opt. Laser Technol.* 162 (2023) 109247, [doi:10.1016/j.optlastec.2023.109247](https://doi.org/10.1016/j.optlastec.2023.109247) | Absorptivity of molten Ti-6Al-4V at 1.07 µm, 0.27 ± 0.03, fitted by calibrated CFD to conduction-mode tracks; fusion and HAZ dimensions of 11 single tracks on a bare plate (`tracks_cook2023`) | Full text read |
| `zhang2025` | Zhang et al., *Int. J. Heat Mass Transf.* 250 (2025) 127279, [doi:10.1016/j.ijheatmasstransfer.2025.127279](https://doi.org/10.1016/j.ijheatmasstransfer.2025.127279) | X-ray keyhole depths and absorptance, bare Ti64 plates | Full text (arXiv v2) |
| `paulson2020_mdf` | Paulson et al., MDF [doi:10.18126/yjyd-kayg](https://doi.org/10.18126/yjyd-kayg) | Run list only (raw X-ray and IR frames) | File index read |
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

`--props measured` is `mohr2020` with the ray tracer's flat-surface absorptivity A0 = 0.323, the value NIST measured before the keyhole formed (Gan's is 0.26). The run tag gains `_measured`. `--A0 X` overrides A0 for any set (tag `_A0<X>`); `--k-over-n K` sets the ratio of the refractive index's imaginary to real part that the ray tracer derives n and k from (tag `_kn<K>`; default 1).

`--vapour alloy` sets the recoil and evaporation from the alloy's vapour (`AlloyEvaporation` in `tpmsfem.process`).
- **Model:** each element's Clausius–Clapeyron curve, using Mondal's boiling points and enthalpies of vaporisation, times its mole fraction. `--gamma-al G` sets the Al activity coefficient (default 1, ideal).
- **Agreement:** the solver's curves are within 10% of Mondal's fitted curves over 2500–3800 K. The alloy boils at 3261 K.
- **Evaporative cooling:** each element's mass flux is multiplied by its own latent heat.
- **Run tags:** `_vapAlloy`, or `_vapAlloyG<G>` when G ≠ 1.

### Absorptance: NIST mds2-2525

Source: Simonds et al., [doi:10.18434/mds2-2525](https://doi.org/10.18434/mds2-2525).
- **Method:** integrating-sphere absorptance measured at the same time as X-ray imaging.
- **Setup:** bare Ti-6Al-4V plate, 1070 nm, 1/e² diameter 122.5 µm, incidence 7°, argon.
- **Reproduce:** `nist_mds2525.py` computes the window means below from the two calibrated CSVs. The CSVs total 13 MB and are not kept in the repo.

| case | window | absorptance |
|---|---|---|
| stationary, 102 W, 2 ms | 0–700 µs, before the keyhole | 0.32 ± 0.03 |
| stationary | 1.5–2.0 ms, keyhole | 0.65 ± 0.06 |
| scan 0.7 m/s, 192–196 W (r₀ 61 µm, Gan Ke ≈ 3.1) | 0.1–0.3 ms, start-up | 0.71 ± 0.02 |
| scan | 0.5–1.9 ms, steady track | **0.495 ± 0.019** |

The same scan has a keyhole depth measured from its X-ray video. Zhang et al. 2025 (IJHMT 250, 127279; arXiv:2402.16190) give 200 W, 0.7 m/s, r₀ 60 µm: **55 ± 5 µm**, with absorptance 0.50. At 254 W they measured an absorptance of 0.64. A second case, 196 W at 1.0 m/s with r₀ 50 µm, has a depth of 72 ± 3 µm. These are `keyhole_xray` in `properties.json`, and cases `Z200` and `Z196` in `keyhole_ti64.py`.

Their Ti64 absorptance model, `GPRTi.mat` in [ML-model-for-the-Laser-absorptance](https://github.com/Barry-ZhangUofT/ML-model-for-the-Laser-absorptance), carries its 25 training rows (`absorptance_zhang2025`; extracted by `zhang2025_gpr.py`):
- **2 rows are measured:** 0.50 and 0.642, at 200 and 254 W, 0.7 m/s, r₀ 60 µm.
- **23 rows are model results:** the absorptance their CFD needed to reproduce X-ray keyhole depths, at r₀ 50 µm and 0.8–1.2 m/s. Most values are 0.6–0.87; at 1.1 m/s they are 0.49–0.68. These depend on their model; they are not measurements.
- **One row is unusable:** 1% at 311 W, 1.0 m/s, which is almost certainly an entry error.
- **No depths:** the depths themselves are not in the file.

**Against our solver:**

| case | our solver absorbed | Zhang's nearest case | what their CFD needed |
|---|---|---|---|
| T2: 209 W, 1.1 m/s, r₀ 47.5 µm | 0.35 | 197 W, 1.1 m/s, r₀ 50 µm | 0.49 |
| T4: 312.5 W, 0.9 m/s | 0.59 | 311 W, 0.9 m/s | 0.75 |

At similar settings, our solver absorbs 25–30% less than their model needed to get the measured depths right.

The Paulson et al. 2020 powder-bed X-ray set (MDF, [doi:10.18126/yjyd-kayg](https://doi.org/10.18126/yjyd-kayg)) has only raw frames: 15 runs, 9.9 GB, no depth table.

### Keyhole depth from the NIST X-ray frames

The record's processed archives hold the X-ray video of both cases, 50,000 frames/s (20 µs apart), as MATLAB figures with axes in µm. `nist_mds2525_xray.py` measures the keyhole in each frame:
- **Scale:** from the tick labels.
- **Surface:** a straight line fitted to the plate surface in a temporal median image. For the scan, the median runs over laser-on frames, where the moving keyhole drops out. For the spot, it runs over frames after solidification.
- **Keyhole:** the bright vapour region open to that line.
- **Depth:** its deepest point, measured perpendicular to the line.

This is simple thresholding: it sees the bright core of the keyhole, so a faint tip can be missed.

| case | window | depth | absorptance, same window |
|---|---|---|---|
| scan 0.7 m/s, ~194 W | 0.13–0.49 ms, start-up | 102 ± 20 µm | 0.71 (0.1–0.3 ms) |
| scan | 0.49–1.95 ms, steady | **63.5 ± 2.9 µm** (58–71) | 0.495 |
| stationary, 102 W | 0.92–1.48 ms | 80 ± 24 µm | |
| stationary | 1.5–2.0 ms | **116 ± 25 µm** (33–151; it oscillates) | 0.652 |

Checks:
- **Scan:** the keyhole tip moves through the frames at 0.711 m/s, against a nominal 0.7 m/s. The steady depth moves by less than 2 µm for thresholds of 25–40 grey levels.
- **Stationary spot:**
  - The keyhole opens at 0.85 ms, where the absorptance jumps (0.86 ms). This timing assumes the keyhole collapse between two frames marks the end of the 2.0 ms pulse.
  - At a threshold of 40 the late depth is 95 ± 37 µm, because the narrow tip is fainter.
- **Against Zhang et al.:** they give 55 ± 5 µm for the same scan video. We have not resolved whether the 8 µm difference comes from the method or the reference surface.

The entries are in `keyhole_xray` (source `nist_mds2525`, status `derived`).

### Runs with the measured set

The GPU group `nist` runs the scan case (`Z200`) with the pure-Ti vapour and with the alloy vapour. The group `measured` runs T2, T4 and Z200 with `--props measured --vapour alloy`. Compare Z200 with an absorptance of 0.495 and a depth of 55–64 µm.

The group `spot` runs the stationary spot (case `NSPOT`: 102 W for 2.0 ms, r₀ 61.25 µm) with the same settings at k/n 0.5. `tools/lbm/nist_spot_check.py` compares it with the absorptance at 1.5–2.0 ms (0.652 ± 0.063) and the depth (116 ± 25 µm) from the table above.

## Gaps (what is missing)

1. **Optical constants.** We have no source for n and k of liquid Ti or Ti-6Al-4V at 1070 nm. The solver uses A0 = 0.26 with k/n = 1. NIST measured 0.32 before the keyhole formed (see above); `--props measured` uses it.
2. **Liquid k, c_p and ρ above ~2000–2300 K.** The keyhole wall runs at 3000–4000 K.
   - The Wiedemann–Franz line extrapolated from Mohr's resistivity reaches 61 W/(m K) at 3500 K. That is an extrapolation of a fit made over 1750–2000 K.
   - Boivineau et al. 2006 (pulse heating far into the liquid) is the source to read next.
3. **Viscosity versus T.** We have only 5–8 mPa s at 1700–1850 K and ≈ 4 mPa s at the liquidus; the paper gives no Arrhenius parameters.
4. **Emissivity of the liquid.** Mohr 2020 shows it in a figure only.
5. **Al activity at keyhole temperatures.** See above.
6. **Keyhole depth in the NIST absorptance runs.** These are now segmented from the X-ray frames (above), but only by simple thresholding. The scan disagrees with Zhang et al.'s 55 µm. No numbers have been extracted from Derimow et al. 2021 or Cunningham et al. 2019.

To add a value, append an entry with `source`, `status`, `model` and units to `properties.json`, add the source to `sources`, rerun `figure.py`, then rerun the tests.
