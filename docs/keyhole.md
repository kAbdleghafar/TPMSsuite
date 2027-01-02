# Keyholes: depth, stability and pores

**Question.** When does the laser drill a keyhole instead of melting a shallow pool? How deep is
it, how much does it fluctuate, and when does it start trapping pores? The mechanism: local
evaporation on the front wall, a bulge, a vapour jet against the back wall, and a bubble
pinched off at the keyhole tip that the solidification front freezes in as a pore.

The work runs in two stages:
* **Stage 1 (this page, done).** Process maps from the scaling laws of Gan et al. These are
  checked against operando X-ray keyhole depths, Ti-6Al-4V first, then applied to IN625 and the
  CoCrFeMnNi gyroid.
* **Stage 2 (solver done, production runs on a GPU next).** Keyhole dynamics in the
  free-surface flow solver: ray tracing with multiple reflections, a bubble model for pores,
  and the numerics a keyhole needs. Small cases are checked on a CPU here; the X-ray cases run
  on a GPU ([Stage 2](#stage-2-keyhole-dynamics-in-the-flow-solver)).

## Stage 1: scaling laws

**Laws.** From Gan, Kafka, Parab, Zhao, Fang, Heinonen, Sun & Liu, Nat. Commun. 12 (2021) 2379
(CC BY 4.0). They are implemented in `tpmsfem.process.defects`:

| quantity | law (Gan et al.) | function |
|---|---|---|
| keyhole number | Ke = η P / ((T_l − T₀) π ρ c_p √(α v r₀³)) | `keyhole_number` |
| process absorptivity | η = 0.7 [1 − exp(−0.6 Ke_m L_d*)], Ke_m L_d* = η_m P / ((T_l − T₀) π ρ c_p v r₀²); floored at η_m | `keyhole_absorptivity`, `keyhole_porosity_number` |
| keyhole depth | e* = e / r₀ = 0.4 (Ke − 1.4), zero below 1.4 | `keyhole_aspect_ratio`, `keyhole_depth` |
| fluctuation | Δe* = 0.36 Ke^0.86 (range of e* over time) | `keyhole_fluctuation` |
| regime | conduction ≤ 1.4 < transition ≤ 6 < keyhole | `keyhole_regime` |
| stability | stable ≤ 16 (almost no pores) < intermediate ≤ 30 < chaotic (pores, spatter) | `keyhole_stability` |
| porosity | φ = 0.10 erfc(NED − 1.51) + 0.01 erf(Ke_m L_d* − 2.32) + 0.055 | `normalized_energy_density`, `gan_porosity` |
| all at once | arrays over power and speed | `keyhole_state` |

**Conventions.** The thresholds hold only with the conventions under which they were fitted:
* liquid properties at the liquidus;
* the process absorptivity of Eq. 6. It rises from the flat-melt value η_m towards 0.7 as the
  depression traps reflections.

A fixed flat-surface absorptivity puts Ke on a different scale. The paper does not state the
unit of φ in the porosity law, so only its two midpoints are used as criteria:
* NED = 1.51, for lack of fusion;
* Ke_m L_d* = 2.32, for keyhole pores.

**Script:** `benchmarks/literature/keyhole_maps.py` (seconds). **Tests:**
`tests/test_defects.py`. They check the limits, the regime edges, that the diffusivity cancels
in Ke_m L_d*, the reproduction of the data set's absorptivity column, and three X-ray depths.

## Validation on X-ray keyhole depths

**Data.** Gan et al. Supplementary Data 1, transcribed unchanged to
`benchmarks/literature/data/gan2021_keyhole_xray.json`. It holds 87 keyhole depths from
synchrotron X-ray imaging of bare plates under argon (APS 32-ID-B):
* 71 Ti-6Al-4V, the tracks of Cunningham et al., Science 363 (2019) 849: r₀ = 47.5 and 70 µm,
  100–520 W, 0.4–1.2 m/s, depths 15–445 µm;
* 9 Al6061 and 7 SS316.

**Two routes for the absorptivity.**
* *Published η.* Use the absorptivity column of the data set. This checks Ke and the depth law
  as implemented.
* *Predictive.* Compute η from Eq. 6 with the flat-melt η_m of their Supplementary Table 1:
  Ti-6Al-4V 0.26, SS316 0.33, Al6061 0.01. This is the chain applied to a new alloy:
  P, v, r₀ → η → Ke → e.

| material | n | published η: depth RMSE, bias, R² (e*) | predictive: depth RMSE, bias, R² (e*) |
|---|---|---|---|
| **Ti-6Al-4V** | 71 | **18 µm, −7 µm, 0.977** | **17 µm, −2 µm, 0.981** |
| SS316 | 7 | 25 µm, −24 µm, 0.958 | 12 µm, −1 µm, 0.991 |
| Al6061 | 9 | 23 µm, +15 µm, 0.970 | 87 µm, +80 µm, 0.59 |
| all | 87 | 20 µm, −6 µm, 0.977 | 32 µm, +7 µm, 0.925 |

![keyhole maps](img/keyhole_maps.png)

**Reading the validation.**
* **Ti-6Al-4V keyhole depths are predicted to 17–18 µm RMS over 15–445 µm** (mean relative
  error 16–17 %), from the process parameters alone (panel b).
* **The law is not just a Ti-6Al-4V fit.** Fitted to the 16 Al6061 and SS316 tracks only,
  e* = 0.388 (Ke − 1.02) predicts the 71 Ti-6Al-4V depths with RMSE 18 µm (R² 0.978).
  Gan's universal 0.4 (Ke − 1.4) gives the same. Ti-6Al-4V alone gives 0.404 (Ke − 1.08)
  (panel a).
* **The regime edges hold on the data.**
  * Of the 35 tracks with Ke ≤ 6, 33 have e* ≤ 2, Gan's transition range.
  * Of the 52 tracks above 6, 51 have e* > 2.
* **The absorptivity column is Eq. 6 with a slightly different η_m.** It is reproduced exactly
  with η_m = 0.242 (Ti-6Al-4V), 0.256 (SS316) and 0.0075 (Al6061), floored at the table values.
  * Using the table values instead costs nothing for Ti-6Al-4V and SS316.
  * For Al6061 it overestimates the depth by 80 µm. The table gives η_m = 0.01 to one significant
    figure, and the depth is steeply sensitive to it: ±10 % in η_m moves the mean depth error by
    ±24 µm (Ti-6Al-4V ±7 µm, SS316 ±8 µm). With 0.01, Eq. 6 gives an absorptivity 22–30 % above
    the data set's on every Al6061 track.
  * The η_m that zeroes the Al6061 mean error is 0.0069 (RMSE 19 µm), close to the 0.0075 that
    reproduces the absorptivity column. It is fitted to the test tracks, so it is a diagnosis,
    not a validation (`keyhole_maps.py`, `eta_m_sensitivity`).
  * Our alloys have η_m near the steels, so they are in the well-behaved range.
* **Front-wall angle, for stage 2.** tan θ = 0.77 e* + 0.49 (r = 0.988, n = 87). A flow
  solver with ray tracing has to reproduce this wall angle, not only the depth.
* **Fluctuation (Eq. 5) is not checked here.** The data set gives the time-averaged depth only.

**IN625 check on AM-Bench 2018** (bare plate, r₀ 85 µm). The measured pools have D/W =
0.28–0.29.
* With η_m = 0.33, Ke is 2.0 (A), 1.9 (B) and 1.5 (C): just past the conduction edge. With the
  85 µm spot, η stays at η_m.
* The predicted depressions are shallow: 21, 15 and 4 µm.
* This agrees with the independent calibration of the conduction model on case B: absorptivity
  0.323 and an absorption depth of 15.3 µm, the effective treatment of a shallow vapour
  depression.
* The agreement depends on η_m: 6 µm with η_m = 0.28, 25 µm with 0.38.

## IN625: Locatelli et al. (2026), with the consistent Ke

**The experiment.** Print Genius 150, 30 µm layers, 50 µm hatch, plate at 80 °C. Their text
reports:
* keyhole pores at 250 and 300 W, 0.5 m/s;
* dense parts at 150–300 W and 1.0–1.5 m/s.

The spot radius is not reported, so it is scanned from 20 to 60 µm. The pore criterion is
Ke > 16.

| η_m | outcomes reproduced (of 10) | spot radius that reproduces all |
|---|---|---|
| 0.28 | 10 | 39–45 µm |
| 0.33 | 10 | 40–46 µm |
| 0.38 | 10 | 41–47 µm |

* **All ten outcomes are reproduced for r₀ = 40–46 µm, whatever η_m** (panel c). At 43 µm:
  * the porous cases have Ke = 18.6 and 23.1;
  * the dense ones have Ke = 3.3–13.4;
  * the 1/e² diameter is 86 µm, typical of LPBF machines.
* **This supersedes the 30 µm radius of [porosity_maps.md](porosity_maps.md).** That estimate
  used a fixed absorptivity of 0.32 and properties at 700 °C, not Gan's convention. On the
  consistent scale, 30 µm reproduces only 5 of the 10 outcomes: the dense 1.0 m/s cases come
  out at Ke 17–28.
* **The porosity-law midpoint agrees.** At 43 µm, Ke_m L_d* = 2.32 reproduces 9 of 10. The miss
  is 300 W at 1.0 m/s (2.56), which is reported dense (dashed line in panel d).

## The CoCrFeMnNi gyroid

**Inputs.** The study's settings: 200 W, 0.75 m/s, r₀ 35 µm, 30 µm layers. The part
temperatures come from the heat-accumulation study ([process_models.md](process_models.md)
§7.1). η_m = 0.33 (0.28–0.38).

| part temperature | η | Ke | keyhole depth (range over time) | regime | r₀ 45 µm: Ke, depth |
|---|---|---|---|---|---|
| 80 °C (plate) | 0.62 | 14.8 (14.0–15.3) | 187 µm (124–251) | keyhole, stable | 8.3, 125 µm |
| 140 °C (~9 mm up) | 0.62 | 15.7 | 201 µm (133–268) | keyhole, stable | 9.0, 136 µm |
| 300 °C | 0.65 | 18.8 | 244 µm (165–322) | keyhole, intermediate | 11.0, 173 µm |
| 500 °C (upper bound) | 0.67 | 24.1 | 318 µm (221–416) | keyhole, intermediate | 14.8, 241 µm |

**Reading the gyroid results.**
* **The gyroid study runs in keyhole mode.** The keyhole is about 190 µm deep, six layers.
  This is at the edge of the stable range (Ke 14.8 against 16), panels e and f.
* **Heat accumulation pushes it over.** Ke crosses 16 at a part temperature of about 155 °C.
  The heat-accumulation study (about 7 °C per mm) puts this near 11 mm of build height, above
  the study's 8 mm columns. With η_m = 0.38 the crossing comes at 122 °C, about 6 mm up, so
  the top of a column would cross it. Taller builds, or a hotter part, enter the range where
  keyhole pores appear.
* **The spot size decides more than the alloy data.** With a 45 µm radius, as inferred for the
  IN625 machine, Ke stays at 8–15 up to 500 °C: stable throughout.
  * The full η_m range moves Ke by ±0.6 only.
  * Measuring the spot of the machine used is therefore the most useful single input.
* **Consequence for the earlier gyroid results.** The conduction model of §7 gave a 54 µm deep
  pool at this point. A 190 µm keyhole means a deeper, narrower pool and different
  solidification conditions at its root. The cell sizes and segregation of §7 belong to the
  upper pool, where the conduction model was validated (Piglione et al.). Stage 2 will quantify
  the root.

## Limits

* **Range of the data.** The laws were fitted to bare plates in argon with r₀ = 44–70 µm.
  * The gyroid's 35 µm spot is an extrapolation, as is the low end of the inferred IN625
    radius.
  * A powder layer shifts the absorptivity at low power. Gan et al. find the effect on the
    keyhole small once the powder melts.
* **η_m is not measured for IN625 or CoCrFeMnNi.** The SS316 value is used, with ±0.05 bounds.
* **IN625 liquid properties.** The repository table ends at 870 °C and is held constant to the
  liquidus. Ke scales as (ρ c_p k)^−1/2, so a 30 % error in that product moves Ke by 15 %.
* **Pores are inferred from thresholds,** Ke 16 and 30 and the midpoint of the porosity law,
  not simulated. The fluctuation law is taken from the paper without an independent check.
* **The IN625 check is again one data set from text.** The spot is inferred, not measured.

## Stage 2: keyhole dynamics in the flow solver

The free-surface lattice Boltzmann solver ([freesurface_lbm.md](freesurface_lbm.md)) already
had melting, Marangoni flow, recoil pressure, evaporation and radiation. Stage 2 adds what a
keyhole needs (`tpmsfem.process.keyhole`, hooks in `FreeSurfaceMeltPool`).

**Laser ray tracing** (`RayTracer`, `md.rays`).
* **Rays.** The Gaussian beam is cut into vertical rays 0.25 cells apart, out to two 1/e²
  radii; the power is renormalised exactly.
* **Marching.** Each ray marches through the once-smoothed fill-level field until it crosses
  fill = ½, located by bisection.
* **Absorption.** It deposits the Fresnel-absorbed share of its power in the metal cell half
  a cell behind the surface.
* **Reflection.** It reflects specularly about the surface normal (the fill gradient) and
  marches on, until it leaves upwards or sideways, or keeps less than 0.1 % of its power.
* **Optics.**
  * Unpolarised Fresnel absorption for a complex index n + ik.
  * n and k are chosen so that normal incidence gives the flat-melt absorptivity (Ti-6Al-4V
    0.26, Gan et al.), with k = n, the good-conductor limit behind Bramson's formula.
  * The absorptivity then peaks at 0.43 near 83° incidence.
* **Cost and update rate.** The trace runs on the host (numba, parallel over rays) in a box
  of four radii around the beam, every `ray_every` steps. A production-size trace (72,000
  rays, a keyhole 90 cells deep) takes 0.2 s on four cores.

**Bubbles** (`BubbleModel`, `md.bubbles`).
* **Regions.** Gas regions are labelled with the 18-neighbour connectivity of the D3Q19
  links. The region reaching the top of the domain is the ambient gas: the atmosphere and the
  open keyhole.
* **Pressure.** Every other region is a bubble. Its gas content is fixed when it pinches off
  (ambient pressure times its volume then), and its pressure is p_amb (V₀/V)^γ (γ = 1,
  isothermal).
* **Tracking.** Bubbles are followed between updates by their overlap:
  * merging bubbles add their gas;
  * a splitting bubble shares its gas by overlap;
  * a bubble that reopens to the ambient gas releases its gas.
* **Coupling.** The pressure difference to ambient acts on the interface cells around the
  bubble, so a bubble pinched off at the keyhole tip resists closing and can be frozen in as a
  pore.
* **GPU.** Labelling uses `cupyx.scipy.ndimage` on the GPU.

**Diagnostics** (`keyhole_metrics`):
* the depth below the original surface (first metal seen from above, within three radii of
  the beam);
* the position of the bottom;
* the front-wall angle and the opening on the track centreline;
* the bubbles with their volumes and centroids.

**Numerics a keyhole needs.** The first 5 µm checks of case T3 (260 W, 0.6 m/s) failed in
three ways. Each fix is now in the solver:
1. **Time step.** With dt = dx/(100 m/s) the recoil cap (a lattice density jump of 0.1)
   acted once the wall passed ~4,250 °C. The wall then overheated, and the speed limiter
   acted in hundreds of cells. Keyhole runs now use dt = dx/(250 m/s): lattice Mach 0.1 at
   25 m/s, and recoil pressures up to ~80 atm within the cap.
2. **Stray interface cells.** Nearly empty interface cells sprayed off the keyhole wall and
   filled the depression with a cloud of fragments. The exchange between interface cells of
   different type now runs one way only (after Thürey 2007):
   * a cell with no liquid neighbour may only lose mass;
   * a cell with no gas neighbour may only gain.

   It is clipped rather than forced, so it stays conservative and keeps the bounded heat
   transport exact. This is now the default (`lbm.interface_rules`).
3. **Bulk instability.** Liquid Ti-6Al-4V has ν = 6.8e-7 m²/s. At 20 m/s the cell Reynolds
   number u·dx/ν is ~150 at 5 µm and ~75 at 2.5 µm. The bare two-relaxation-time collision
   ran away in the melt under the keyhole: 2 → 727 cells at the speed limit in 3 µs. A shorter
   step cannot help, because this number does not depend on dt.

   A Smagorinsky sub-grid viscosity (`lbm.smagorinsky`, Cs = 0.15 for keyholes; off by
   default) raises the relaxation time where the non-equilibrium stress is large, as LBM
   melt-pool codes usually do. From the same state the bulk then stays at 10–17 m/s.

**Verification** (`tests/test_keyhole.py`, `tests/test_freesurface.py`):

| check | result |
|---|---|
| Fresnel at normal incidence | 4n/((n+1)² + k²) = A0 to 1e-12 |
| flat plate | absorbs A0 to 2e-3; deposit centred, Gaussian width within 5 % |
| inclined plane, 20° and 35° | first-hit incidence within 0.006 in cos θ (~1°); one bounce, Fresnel A(θ) |
| paraboloid keyhole, depth/rim radius 0, 2, 4.5 | absorbed 0.30 → 0.52 → 0.62, converged to 1 % in ray spacing; every watt accounted for |
| bubble in a liquid block | one bubble at ambient pressure; compressed, p = p_amb V₀/V exactly; reopened, released |
| melt pool with rays and bubbles | mass to 1e-12, energy balance = booked residual to 1e-9, flat plate 0.26 |
| numba and array (GPU) steps | agree to round-off, with and without the sub-grid viscosity |
| sub-grid viscosity | damps an unresolved 4-cell shear wave by more than half; leaves a resolved one within 3 % and a resting fluid at rest |

### CPU check: case T3 at 5 µm

**Setup.** `tools/lbm/keyhole_ti64.py T3 --dx 5e-6 --dt 2e-8 --track 72e-6 ...`. The results
are in `tools/lbm/keyhole_runs/cpu_check/`; the figure is drawn by
`tools/lbm/keyhole_figure.py check tools/lbm/keyhole_runs/cpu_check`.
* Ti-6Al-4V, 260 W, 0.6 m/s, r₀ 47.5 µm. X-ray steady depth 169 µm, Ke 10.9 (stable).
* 5 µm cells, 20 ns steps, 120 µs (72 µm of track).
* 0.16 M cells; 38 min on four CPU cores (0.42 MLUPS).

![CPU check](img/keyhole_cpu_check.png)

**Reading the check.**
* **A keyhole forms and deepens steadily.** On the centreline it is 30, 75 and 100 µm deep at
  40, 80 and 120 µs. It is still deepening at the end: the 169 µm steady depth needs the
  longer tracks.
* **The ray tracer gives the absorption rise of a keyhole.** The absorbed fraction goes from
  the flat-melt 0.26 to 0.37, 0.54 and 0.61 at those times, with 3.3 bounces per ray at the
  end. Gan et al.'s absorptivity for this case, from their ray-tracing model and measured
  absorptivities, is 0.57.
* **Conservation and stability.**
  * Mass error 7e-13; booked energy residual 0.4 %.
  * The speed limiter acted in 2 cells over the whole run, the recoil cap in 1.
* **Wall temperature.** It peaks at 4,300–5,300 °C, where evaporation balances the absorbed
  flux.
* **No bubbles formed.** At Ke 10.9 the keyhole is in Gan's stable range, where pores are
  rare.
* **What remains.**
  * A few isolated, less-than-half-full specks of metal float in the keyhole. They no longer
    grow, and the rays and diagnostics ignore them (they work on the fill = ½ surface).
  * 5 µm puts only 19 cells across the beam. Depth, front-wall angle and pores are judged at
    2.5 µm on the GPU.


### Production runs (GPU)

`tools/lbm/keyhole_ti64.py` runs the six X-ray cases below; `tools/lbm/run_keyhole_gpu.sh`
runs them in a row on a CUDA GPU (CuPy for the flow, numba for the rays). Each case:
* writes a diagnostics line every 1 µs and a centreline section to
  `tools/lbm/keyhole_runs/` (the fields of the stored runs are on Zenodo, [10.5281/zenodo.25908563](https://doi.org/10.5281/zenodo.25908563):
  `python tools/zenodo/stored.py T3_dx2.5um` gets those of a run);
* checkpoints every 20 minutes, so rerunning the same command resumes. Checkpoints and run files are
  written to a temporary file and renamed, so a VM preempted during a save keeps the previous
  checkpoint. A checkpoint that cannot be read (left by older, in-place saves) is renamed
  `*_checkpoint_broken_<time>.npz` and the run starts again (`tools/lbm/runfiles.py`);
* is read by `tools/lbm/keyhole_figure.py`, which compares the second half of each track with
  the X-ray depth, Gan's Eq. 6 absorptivity and the measured front-wall correlation.

| case | power, speed | X-ray depth | Ke (Gan) | cells at 2.5 µm | memory (est.) |
|---|---|---|---|---|---|
| T1 | 129.4 W, 0.4 m/s | 85 µm | 5.8 | 4.5 M | 4 GB |
| T2 | 209.3 W, 1.1 m/s | 79 µm | 4.2 | 4.5 M | 4 GB |
| T3 | 260.2 W, 0.6 m/s | 169 µm | 10.9 | 5.7 M | 5 GB |
| T4 | 312.5 W, 0.9 m/s | 172 µm | 9.8 | 5.8 M | 5 GB |
| T5 | 364.8 W, 0.7 m/s | 257 µm | 15.1 | 7.7 M | 7 GB |
| T6 | 468.0 W, 0.7 m/s | 351 µm | 20.7 | 9.8 M | 9 GB |

All cases use r₀ = 47.5 µm, a 500 µm track and 100 µs of cooling, dt = 10 ns at 2.5 µm: 55,000–135,000 steps.
T5 and T6 straddle the Ke 16 pore threshold: the bubble model should start trapping pores
there.

**The validation batch.** `WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh validate` runs
T3, T6, T5, T4, T1 and T2 on bare plate.
* **Settings.** 2.5 µm cells, float32, no 3-D snapshots (override with DX, DTYPE, SNAP).
* **Box margins.** The box keeps its walls away from the melt:
  * 300 µm of plate before the start (`--lead`);
  * 150 µm of gas (`--gas`);
  * side walls at least ~100 µm beyond the melt pool (`--half-width` 150–250 µm by case).
* **Why the margins.** Two box artefacts showed up in the T6 powder runs:
  * with a 100 µm lead, the melt thrown backwards climbed the start wall up to the ceiling;
  * with 150 µm half-width, the pool reached the side walls.
* **Size and time.** 7.5–23.5 M cells; about a day on an L4 in all.
* **Output.** After each case, `keyhole_figure.py validate RUN.json ...` redraws
  `docs/img/keyhole_validation.png` (depth, absorbed fraction and front wall against the
  measurements). It also prints the table: X-ray and simulated depth with the error,
  absorptivity, front-wall tangent, bubbles and pores per mm.
* **Before it (for comparison):**
  * T3 on bare plate at 3.33 µm: 136 µm against 169 µm (−20 %), absorbed 0.68 against Gan's 0.57.
  * T6 with a 40 µm powder layer: 229 µm against the bare-plate 351 µm (−35 %). Not a like-for-like
    comparison: the batch's bare-plate T6 separates the solver from the powder.
* **A pattern to check.** Shallower keyholes while absorbing more point to energy going sideways
  (wide pools) rather than to the laser.
* **Box-size studies.** `--label NAME` keeps such runs apart (it is appended to the file names).

**Pass rule, fixed on 3 December 2026 before any 2.5 µm result was seen.** The flow solver counts as
validated for bare-plate keyhole depth only if both hold for T1–T6 at 2.5 µm:
1. **Each case within ±20 %.** The mean depth over the second half of the track is within ±20 % of
   the X-ray depth. That is on a par with the validated scaling law (mean error 16–17 %) and the
   AM-Bench melt-pool depths (−17 … +11 %), and about the frame-to-frame scatter of the measured
   depth.
2. **No drift with Ke.** The least-squares line of the signed error against Ke changes by less than
   20 percentage points between the lowest and the highest Ke tested. A growing error with depth
   would point to a missing mechanism even if every case is inside the band.

`keyhole_figure.py validate` applies the rule and writes `keyhole_validation_verdict.json` (PASS,
FAIL, or INCOMPLETE while cases are missing). The rule is not to be changed after the results are in.
If it fails, the solver stays out of the v1.0 paper and the energy-partition and grid-convergence
studies come first.

**Verdict: FAIL** (`tools/lbm/keyhole_runs/keyhole_validation_verdict.json`, `logs/validate.log`). The flow
solver is not part of the v1.0 claims.

| case | P, v | Ke | X-ray depth | simulated | error | absorbed: Gan → sim |
|---|---|---|---|---|---|---|
| T2 | 209 W, 1.1 m/s | 4.4 | 79 µm | 33 µm | −58 % | |
| T4 | 312 W, 0.9 m/s | 10.1 | 172 µm | 105 µm | −39 % | 0.52 → 0.56 |
| T3 | 260 W, 0.6 m/s | 11.2 | 169 µm | 138 µm | −19 % | 0.57 → 0.66 |
| T5 | 365 W, 0.7 m/s | 15.5 | 257 µm | 179 µm | −30 % | 0.61 → 0.70 |
| T6 | 468 W, 0.7 m/s | 21.0 | 351 µm | 243 µm | −31 % | 0.65 → 0.76 |
| T1 (stopped at 895 µs) | 129 W, 0.4 m/s | 6.1 | 85 µm | ~25 µm | −71 % | |

* **Both conditions fail.** Five of six cases are outside ±20 %; the fitted error changes by 37
  points across Ke (allowed: 20).
* **Not resolution between 3.33 and 2.5 µm.** T3 gave −20 % at 3.33 µm and −19 % at 2.5 µm. That
  step is small: the wall checks below find two errors proportional to the cell size, and it changes
  each of them by only a quarter, so a finer grid is not ruled out.
* **Not an unfinished keyhole.** In every finished case the depth is flat across the averaging
  window (first, middle and last third within 3 µm; T6 244 / 245 / 241 µm).
* **Not the recoil cap.** At most 21 interface cells were clipped in any one step (T6), none in T2.
* **The deficit follows scan speed.** Across the five finished cases the error correlates with
  the speed at r = −0.98 and hardly with Ke: T3 and T4 have nearly the same Ke and X-ray depth
  (169, 172 µm) but give 138 and 105 µm. A straight-line fit of the simulated e/r₀ gives about
  0.27 (Ke − 1.4), against Gan's 0.4 (Ke − 1.4): the same onset, two-thirds of the slope.
* **Energy goes sideways.** The runs absorb more than Gan's absorptivity yet drill less, and the
  front wall is flatter than the X-ray fit at the same depth (T3: tan 1.82 against 2.72).
* **The melt-velocity limit is reached.** The fastest cell hits the 0.25 lattice-speed limit
  (62.5 m/s at 2.5 µm) in 11–18 % of the logged steps of T3–T6, but in only 0.4 % of T2, the worst
  finished case, so the limit alone does not explain the deficit.
* **A bookkeeping bug, now fixed.** T4 was resumed from a checkpoint during cooling. `run()`
  restarted its energy balance, mass balance and peak temperature from zero on resuming, so its
  JSON reports an energy balance of −4.5e23 and its `T_peak` covers only the cooling part.
  The depths come from the run log and are not affected. Checkpoints now carry these balances
  (`test_resumed_run_keeps_its_energy_balance`).

The next study (v1.1) gets its own pass rule, written down before it runs.

### v1.1 diagnosis, step 1: how the solver heats a keyhole wall

In the validation runs the keyhole walls sit near or below the boiling point (3,287 °C), where the
recoil pressure is only about 0.5 atm. `tools/lbm/keyhole_wall_checks.py` (CPU, about 5 minutes;
results in `tools/lbm/keyhole_wall_checks.json`) asks where the wall heat goes:
* a uniform beam heats flat and inclined walls with the flow frozen, compared with exact or
  fine-grid 1-D solutions;
* a hot pulse in a uniform melt flow measures how much heat the flow spreads numerically.

* **The stepped surface is not the problem.**
  * *Area.* Surface area per interface cell, the weight of evaporation and radiation: within 2.2 %
    of the true area at 0–75°.
  * *Absorption.* Absorbed fraction on the plane: within 1–4 % of the Fresnel value. All of it reaches
    the heat equation; none is lost to the heat-capacity floor of nearly empty cells.
  * *Conduction.* Constant properties at 1 GW/m²: cell temperatures are within 0.05 % (flat plate,
    full top cell) to 6 % (30° and 60°) of the exact solution.
  * *Ti-6Al-4V at 10 GW/m².* The 45° and 60° walls stay within 50 K of the flat wall until boiling.
* **The surface cell lags the surface.** Evaporation and recoil read the mean temperature of the
  interface cell. While conduction carries most of the absorbed flux, that mean lies about
  q·dx/(2k) below the true surface temperature. Lag at 10 GW/m², Ti-6Al-4V (1-D reference on a
  0.1 µm grid):

  | cells | wall | 2 µs | 8 µs | 16 µs | 32 µs |
  |---|---|---|---|---|---|
  | | reference surface temperature | 1,934 °C | 3,283 °C | 3,875 °C | 4,076 °C |
  | 1.25 µm | flat | 169 K | 83 K | −1 K | −13 K |
  | 2.5 µm | flat | 313 K | 248 K | 35 K | −7 K |
  | 3.33 µm | flat | 346 K | 354 K | 64 K | −4 K |
  | 2.5 µm | flat, top cell 20 % full | 415 K | 369 K | 138 K | 45 K |
  | 2.5 µm | 45° | 340 K | 290 K | 72 K | −42 K |
  | 3.33 µm | 45° | 432 K | 405 K | 123 K | −44 K |

  * *Near boiling.* The validation walls are near boiling, where a 250–350 K lag at 2.5–3.33 µm
    means the recoil is evaluated 3–4 times too low.
  * *Above about 3,800 °C.* Once evaporation takes a large share of the flux, the evaporation pins
    the cell temperature itself and the lag closes.
* **The melt flow spreads heat numerically.** Both enthalpy transports (`lbm` and `fv`) are
  first-order upwind.
  * *Size.* A hot pulse in a uniform flow spreads with an extra diffusivity of u·dx/2·(1 − u·dt/dx),
    matched to within 4 %. At 2.5 µm that is 0.6, 1.2 and 2.2–2.3 times the physical diffusivity of
    liquid Ti-6Al-4V at 5, 10 and 20 m/s.
  * *Effect on the wall.* Where the flow runs along a wall inclined to the grid, this acts as extra
    conductivity and draws heat from the wall into the melt.
  * *Consequence.* Switching the transport from `lbm` to `fv` would not change it.
* **What this means.**
  * Both errors cool the wall where the recoil is computed, and both shrink with the cell size.
  * Neither is shown to cause the depth deficit. They are the first candidates for step 2:
    * a surface temperature for evaporation and recoil, reconstructed at the interface instead of
      taken as the cell mean;
    * a higher-order, limited enthalpy transport;
    * a grid study beyond the 3.33 → 2.5 µm step.
  * The run logs keep only the fastest cell's speed (13–45 m/s), not the speed along the walls, so
    they cannot say how large the numerical spreading is in the runs.

### v1.1 diagnosis, step 2a: surface temperature for evaporation and recoil

**What changed.** `FreeSurfaceMeltPool.surface_T` is a new option.
* `"cell"` is the default: the v1.0 physics, and every result above.
* `"extrapolated"` makes evaporation, radiation and recoil read the temperature at the interface
  instead of the interface cell's mean (`_surface_temperature`):
  * the profile under the surface is sampled 1 and 2 cells below the interface, along the normal;
  * it is extrapolated linearly to the interface.
* Marangoni stresses still use the cell field.
* In the run script: `tools/lbm/keyhole_ti64.py --surface-T extrapolated`. It adds `_sTx` to the
  file names, so it never resumes or overwrites a v1.0 run.

**Checks** (`keyhole_wall_checks.py exact ti64`).
* *Constant flux, constant properties.* The temperature the surface physics reads is now 2–5 % of
  the surface rise below the exact surface temperature, against 6–15 % for the cell mean.
* *Ti-6Al-4V at 10 GW/m².* Lag of the temperature the surface physics reads behind the 1-D
  reference surface temperature (negative: reads too hot):

  | cells | wall | mode | 2 µs | 8 µs | 16 µs | 32 µs |
  |---|---|---|---|---|---|---|
  | 2.5 µm | flat | cell | 313 K | 248 K | 35 K | −7 K |
  | | | extrapolated | 11 K | −1 K | −26 K | −17 K |
  | 2.5 µm | 45° | cell | 340 K | 290 K | 72 K | −42 K |
  | | | extrapolated | 26 K | 46 K | −6 K | −14 K |
  | 2.5 µm | 60° | cell | 336 K | 284 K | 22 K | −116 K |
  | | | extrapolated | −21 K | 15 K | −52 K | −60 K |
  | 2.5 µm | flat, top cell 20 % full | cell | 415 K | 369 K | 138 K | 45 K |
  | | | extrapolated | −112 K | −68 K | −35 K | −21 K |
  | 3.33 µm | flat | cell | 346 K | 354 K | 64 K | −4 K |
  | | | extrapolated | 99 K | 32 K | −28 K | −17 K |
  | 3.33 µm | 45° | cell | 432 K | 405 K | 123 K | −44 K |
  | | | extrapolated | 154 K | 76 K | 10 K | −12 K |

  * *Near and above boiling (8–32 µs).* The lag was 250–400 K in the conduction phase; it is now
    within ±76 K in every case, and within 50 K on flat and 45° walls at 2.5 µm.
  * *Thin top cell.* It now reads 68–112 K too hot before boiling: its absorbed power goes into
    the cell below, so the extrapolation reaches about 0.2 cell above where the heat enters.
  * *Quadratic extrapolation.* Sampling 1, 2 and 3 cells deep overshoots thin thermal layers by up
    to 330 K, so the default stays linear.
* *Tests.*
  * `test_extrapolated_surface_temperature_closes_the_half_cell_lag`: flat plate, cell lag 11 %
    against 3 % extrapolated; the energy balance still closes with evaporation.
  * `test_melt_pool_with_rays_and_bubbles` now also runs with `"extrapolated"`: mass and energy
    are still conserved with flow, rays and bubbles.

**CPU pilot: T3 at 5 µm, both modes.**
* *Setup.* Same box and settings as the CPU check above: 72 µm of track, 120 µs. Logs are in
  `tools/lbm/keyhole_runs/surfaceT_pilot/`, and `keyhole_figure.py compare` writes `comparison.json`
  there.
* *Why 5 µm.* At 5 µm the cell lag is about twice that at 2.5 µm, so any effect should show.
* *Depth.*

  | | 40–80 µs | 80–120 µs | 100–120 µs |
  |---|---|---|---|
  | cell | 57.0 µm | 86.4 µm | 91.9 µm |
  | extrapolated | 58.4 µm | 93.6 µm | 100.0 µm |

  The gap grows as the keyhole deepens: +0.7 µm over 20–60 µs, +5.6 µm over 60–120 µs (+8 %).
  The keyhole is still deepening at 120 µs (X-ray steady depth 169 µm), so the pilot cannot be
  compared with the X-ray depth.
* *Flow.*
  * The melt is calmer: the fastest cell's median speed is 9.5–9.8 m/s against 17–19 m/s.
  * Fewer droplets are thrown off (4 against 12 at the end), and the recoil cap never acted.
* *Conservation.* Mass error 7e-13 in both runs; energy residual (booked) 0.25 % against 0.45 %.
* *Reading.*
  * The surface-temperature lag deepens the keyhole, but by much less than the deficit (−19 %
    for T3 at 2.5 µm, −58 % for T2).
  * At 2.5 µm, where the lag is half as large, the effect should be smaller still.
  * Whether it grows to steady state is for the GPU runs (step 2c): T2 and T4 at 2.5 µm,
    `WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh surfaceT`, compared with their
    validation runs in `keyhole_runs/surfaceT_comparison.json`. Answered below: +15–16 %.

### v1.1 diagnosis, step 2b: second-order heat carried by the melt

**What changed.** `FreeSurfaceLBM.h_order` is a new option for `energy_transport="lbm"`.
* `1` is the default: upwind, the v1.0 physics, and every result above. Each link of the lattice
  carries its mass flux times the donor cell's enthalpy.
* `2` carries the donor's value plus half its van Leer limited slope (`_face`).
  * *The three cells.* The value is built from the donor, the receiver and the cell beyond the
    donor. Both cells of a link compute it from the same three values, so heat is conserved
    exactly.
  * *Fallback.* Where the cell beyond the donor is not metal (gas, wall, the window's halo), the
    link carries the donor's own value.
  * *Bound.* The new value (`_mix2`) is the exact balance divided by the new mass, kept within
    the values of the cell and its active link partners. What the bound removes, and what an
    emptied cell cannot hold, is booked in `h_residual` (reported as `energy_residual`).
* It runs in the array step, the numba kernel and the CUDA kernel.
* In the run script: `tools/lbm/keyhole_ti64.py --h-order 2`. It adds `_h2` to the file names.

**Checks.**
* *Numerical spreading* (`keyhole_wall_checks.py transport`, liquid Ti-6Al-4V at 2.5 µm): extra
  diffusivity in units of the melt's own:

  | | 5 m/s | 10 m/s | 20 m/s |
  |---|---|---|---|
  | upwind (`lbm`, v1.0) | 0.60 | 1.17 | 2.23 |
  | second order | 0.004 | −0.016 | −0.12 |
  | `fv` | 0.60 | 1.18 | 2.33 |

  The small negative value at 20 m/s is the explicit time step's u²·dt/2.
* *Periodic pulse* (`test_second_order_carry_cuts_the_numerical_diffusion`). A Gaussian pulse at
  lattice speed 0.05 spreads by 0.12 cells² in 200 steps, against 9.5 with upwind. Σ(mass·h) is
  exact and no new extrema appear.
* *Kernels.*
  * The numba kernel equals the array version bit for bit.
  * The CUDA kernel source, compiled for the CPU, equals numba bit for bit over a droplet run.
    Both orders were tested, with damping, a solid mask, a body force and the sub-grid viscosity.
  * The CuPy tests (`test_cuda_kernel_matches_array_version`,
    `test_cuda_melt_pool_matches_array_version`) now cover order 2 too; they run on a GPU only.
* *Conservation with flow, rays and bubbles.*
  `test_energy_conserved_with_flow_and_mass_carried_heat` and
  `test_melt_pool_with_rays_and_bubbles` run with order 2 as well: mass is conserved and the
  energy balance closes on the booked residual. On the Marangoni track that residual is 2.4e-4
  of the absorbed energy, against 4.3e-4 upwind.

**CPU pilot: T3 at 5 µm.** Same box and settings as the 2a pilot; logs in
`tools/lbm/keyhole_runs/order2_pilot/`, with `keyhole_figure.py compare` (v1.0 against 2b, 2a
against 2a + 2b) in `comparison.json` there.
* *Depth.*

  | | 40–80 µs | 80–120 µs | 100–120 µs | fastest cell, median, 60–120 µs | droplets at 120 µs |
  |---|---|---|---|---|---|
  | v1.0 (cell, upwind) | 57.0 µm | 86.4 µm | 91.9 µm | 19.3 m/s | 12 |
  | 2a: extrapolated surface temperature | 58.4 µm | 93.6 µm | 100.0 µm | 9.7 m/s | 4 |
  | 2b: second order | 53.1 µm | 84.0 µm | 89.8 µm | 27.5 m/s | 17 |
  | 2a + 2b | 57.2 µm | 92.0 µm | 98.3 µm | 9.5 m/s | 2 |

* *Conservation.* Mass error 7e-13 in all four runs. Energy residual (booked): 0.49 % with
  second order against 0.45 % upwind; 0.35 % with 2a + 2b against 0.25 % with 2a.
* *Reading.*
  * Second order does not deepen the keyhole at 5 µm: it is 2–3 µm (3 %) shallower. Each pilot
    is a single run, so a difference this small may be scatter.
  * The melt moves faster (median fastest cell 27.5 against 19.3 m/s) and throws off more
    droplets. A likely cause, not tested: with less numerical diffusion the temperature
    differences along the surface stay sharper and drive stronger Marangoni and recoil flows.
  * A likely reason the depth does not change, not tested: upwind spreads heat along the flow,
    and the melt flows mostly along the keyhole wall rather than through it. Step 1's extra
    conductivity then draws less heat out of the wall than its size suggested.
  * With the extrapolated surface temperature, second order changes nothing that matters: the
    keyhole is 1–2 µm shallower than with 2a alone, and the flow is as calm (9.5 against
    9.7 m/s).
  * So, of the two step-1 errors, only the surface-temperature lag moves the depth, by +8 % at
    5 µm. The numerical spreading, though 0.6–2.2 times the melt's conductivity, does not.
    Neither comes near the validation deficit (−19 to −58 %).
  * *What this means for step 2c (GPU).*
    * The 2a runs (`surfaceT`: T2 and T4 at 2.5 µm) remain the useful test: does the
      surface-temperature effect grow at steady state? (Done; see step 2c.)
    * The 2b runs (`order2`) are low priority. If run, T2 alone is enough (`SURFACE_CASES=T2:150e-6`),
      to confirm at 2.5 µm what the pilot shows at 5 µm.
    * The grid check (T2 at 1.67 µm) is still open. So is everything step 1 did not check:
      multiple reflections in a deep keyhole (step 1 checked absorption on a single wall), the
      recoil model and the material data.

### v1.1 diagnosis, step 2c: the surface temperature on the GPU

**Runs.** `WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh surfaceT` on an A100: T2 and T4 at
2.5 µm, float32, in the validation box, side by side (1.1 h and 1.6 h). Everything else is as
in the validation runs; the only change is `--surface-T extrapolated`.
* Results: `tools/lbm/keyhole_runs/T2_dx2.5um_sTx_f32.*`, `T4_dx2.5um_sTx_f32.*`,
  `surfaceT_comparison.json`.
* Logs: `surfaceT_T2.log`, `surfaceT_T4.log` and `surfaceT.log` (the final compare) in
  `tools/lbm/keyhole_runs/logs/`, with the other batch logs.

**Depth** (mean over the second half of the track, as in the pass rule):

| case | scan speed | Ke | X-ray | v1.0 (cell) | extrapolated | gain | deficit closed |
|---|---|---|---|---|---|---|---|
| T2 | 1.1 m/s | 4.4 | 79 µm | 33 µm (−58 %) | 38 µm (−52 %) | +5 µm (+16 %) | 11 % |
| T4 | 0.9 m/s | 10.1 | 172 µm | 105 µm (−39 %) | 121 µm (−30 %) | +15 µm (+15 %) | 23 % |

**The rest of the run:**

| | T2 v1.0 | T2 extrapolated | T4 v1.0 | T4 extrapolated |
|---|---|---|---|---|
| absorbed (Gan's measured: 0.36, 0.52) | 0.31 | 0.35 | 0.56 | 0.59 |
| front-wall tangent | 0.91 | 1.01 | 1.50 | 1.71 |
| fastest cell, median | 13 m/s | 15 m/s | 40 m/s | 19 m/s |
| logged steps at the speed limit | 0.9 % | 2.6 % | 10 % | 1.4 % |
| droplets at the end | 0 | 1 | 994 | 6 |
| bubbles formed per mm (frozen in as pores) | 0 | 0 | 44 (0) | 798 (2) |

* *Steady.* The depth is flat over the averaging window: thirds 38.5 / 38.3 / 38.6 µm (T2) and
  122.6 / 119.7 / 119.7 µm (T4).
* *Conservation.* Mass error 1e-8 (float32); booked energy residual 0.07 % (T2) and 0.13 % (T4).
  The v1.0 T4 run lost its energy balance on a resume (the bookkeeping bug above); its depths are
  not affected.

**Reading.**
* At steady state the extrapolated surface temperature deepens both keyholes by 15–16 %, about
  twice the 5 µm pilot's +8 % (which was still deepening).
* That closes only 11 % (T2) and 23 % (T4) of the deficit. Both cases stay far outside the ±20 %
  band.
* The scan-speed pattern stays: T2 (1.1 m/s) is still the worst, and the T2–T4 gap is
  22 points, against 19.5.
* T4's melt is much calmer: droplets 994 → 6, speed-limit hits 10 % → 1.4 %. Its keyhole tip now
  pinches off many short-lived bubbles, two of which freeze in as pores. These pores are not
  compared with X-ray porosity here.
* T2 now absorbs about what Gan measured (0.35 against 0.36). T4 and the v1.0 T3–T6 runs absorb
  more than measured, yet still drill less: the "energy goes sideways" pattern stays.
* *Where the diagnosis stands.*
  * Of the two numerical errors found in step 1, the surface-temperature lag is worth keeping
    fixed: it moves the depth the right way, calms the melt and conserves as well. The
    second-order transport changes nothing (step 2b).
  * Neither explains most of the deficit, and neither touches its dependence on scan speed.
    Step 3 (a pre-registered rule on held-out tracks) would fail as things stand, so it waits.
  * Still open:
    * the grid check on the worst case (T2 at 1.67 µm with the extrapolated surface temperature,
      `WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh grid`, about 25 M cells, compared in
      `keyhole_runs/grid_comparison.json`);
    * the front wall: the simulated walls are flatter than the X-ray fits, and the deficit grows
      with scan speed, as it would if the wall drilled too slowly for the intensity it absorbs
      (step 2d below);
    * multiple reflections in a deep keyhole, the recoil model and the material data.

### v1.1 diagnosis, step 2d: how fast the solver drills a wall

**Question.** The validation keyholes absorb at least the measured power yet drill too shallow,
their front walls are flatter than the X-ray fits, and the deficit grows with the scan speed.
* The finished T2–T6 walls have 0.46–0.56 of the tangent the X-ray fit gives at the X-ray depth
  (0.67–0.88 of the fit at their own, shallower depth).
* A wall that drills too slowly for the intensity it absorbs would settle flatter. In a steady
  keyhole the front wall recedes along its normal at v sin θ while it absorbs I cos θ per unit
  area. If the drilling speed were proportional to the absorbed intensity (an assumption), then
  tan θ = k I / v, and a wall drilling at a fraction f of the right speed would settle at f times
  the right tangent.
* This check measures how fast the solver drills under a known absorbed intensity, without the
  scan, the rays or the reflections.

**Setup** (`tools/lbm/keyhole_drill_check.py`).
* A stationary top-hat beam of radius a = 30 µm drills a Ti-6Al-4V plate: 110 µm of metal,
  30 µm of gas, 130 µm wide.
* The absorbed intensity I goes into the top metal of each column inside the beam (the solver's
  column deposit, area-weighted at the rim; no rays, no reflections).
* The physics is that of the validation runs: flow, Marangoni, recoil (0.54 p_sat), evaporation
  and radiation, the sub-grid viscosity 0.15, and the extrapolated surface temperature (step 2a)
  unless marked "cell".
* A run ends at 80 µs (10 GW/m²: 120 µs) or once the hole is 60 µm deep.
* Logged every 0.5 µs, at the bottom (interface cells within a/2 of the axis, medians):
  * the depth;
  * the surface temperature T_s;
  * the recoil pressure at T_s;
  * the capillary pressure σκ, with the curvature the solver applies;
  * the melt speed;
  * the share of the absorbed energy lost to evaporation and radiation.
* Drilling speeds are straight-line fits of depth against time over three depth bands:
  0.25–0.5 a, 0.5–1 a and 1–2 a.

**Yardstick: a Semak–Matsunawa type model.**
* The recoil pushes the melt at the bottom out through the rim of the hole at the Bernoulli
  speed u_B = √(2 p_r / ρ). The melt layer is as thick as the steady thermal layer above the
  melting point.
* Mass balance gives the ejection speed v_ej = √(2 α u_B ln((T_s − T₀)/(T_m − T₀)) / a). The
  evaporative recession adds to it.
* The energy balance at the bottom, I = v (e(T_s) − e(T₀)) + q_evap(T_s), then fixes the drilling
  speed and the surface temperature for an intensity I.
* Variant "with capillary": the melt is driven by the recoil less 2σ/a = 1.10 bar, the capillary
  pressure of a hemispherical bottom of radius a.
* The model ignores viscous losses, lateral conduction, melt flowing back from the walls, and
  the depth of the hole. It is a yardstick, not an exact solution.

| absorbed intensity | model: T_s, v | with capillary: T_s, v |
|---|---|---|
| 10 GW/m² | 2955 °C, 0.99 m/s | 3467 °C, 0.79 m/s |
| 20 GW/m² | 3351 °C, 1.73 m/s | 3547 °C, 1.59 m/s |
| 40 GW/m² | 3821 °C, 2.92 m/s | 3867 °C, 2.85 m/s |

![drilling check](img/keyhole_drill.png)

**Drilling speed** (m/s; T_s: the extrapolated surface temperature, median over 0.5–2 a; the
cell run applies the cell temperature, in brackets):

| run | 0.25–0.5 a | 0.5–1 a | 1–2 a | T_s | model with capillary |
|---|---|---|---|---|---|
| 20 GW/m², 5 µm | 1.23 | 0.88 | 0.43 | 3557 °C | 1.59 m/s, 3547 °C |
| 20 GW/m², 3.33 µm | 1.28 | 0.92 | 0.44 | 3579 °C | |
| 20 GW/m², 2.5 µm | 1.27 | 0.98 | 0.56 | 3501 °C | |
| 20 GW/m², 2.5 µm, cell temperature | 1.22 | 0.83 | 0.51 | 3631 °C (cell 3589 °C) | |
| 20 GW/m², 3.33 µm, half the surface tension | 1.60 | 1.29 | 0.66 | 3335 °C | 1.65 m/s, 3458 °C |
| 40 GW/m², 2.5 µm | 2.84 | 2.93 | 2.26 | 3879 °C | 2.85 m/s, 3867 °C |
| 10 GW/m², 2.5 µm | 0.29 | 0.13 (reaches 0.8 a) | – | 3619 °C | 0.79 m/s, 3467 °C |

**What drives the melt out** (median recoil and capillary pressure at the bottom, bar):

| run | 0.25–0.5 a | 0.5–1 a | 1–2 a |
|---|---|---|---|
| 20 GW/m², 3.33 µm | 2.51 − 0.91 = +1.60 | 2.44 − 1.28 = +1.16 | 1.36 − 1.55 = −0.19 |
| 20 GW/m², 3.33 µm, half σ | 1.87 − 0.37 = +1.50 | 1.27 − 0.59 = +0.68 | 0.60 − 0.77 = −0.17 |
| 20 GW/m², 2.5 µm | 2.39 − 0.98 = +1.41 | 2.70 − 1.35 = +1.35 | 0.91 − 1.48 = −0.57 |
| 40 GW/m², 2.5 µm | 9.07 − 0.24 = +8.82 | 8.56 − 0.35 = +8.20 | 3.74 − 1.23 = +2.51 |
| 10 GW/m², 2.5 µm | 1.83 − 1.07 = +0.76 | 1.97 − 1.37 = +0.60 | – |

* *Conservation.* Mass error at most 1e-12. The booked energy residual is 0.3–1 % of the
  absorbed energy. At most 8 cells hit the speed limit in any one step; recoil was clipped only
  at 40 GW/m² (at most 8 interface cells in a step).
* *Reproducible.* The runs repeated with the capillary logging (3.33 µm full and half σ, 40 GW/m²
  and 20 GW/m² at 2.5 µm) gave the same depths and speeds.

**Finer grids (GPU) and float32** (20 GW/m²; `run_closed_keyhole_gpu.sh drill` on an A100,
float64, results in `keyhole_runs/drill_gpu/`; float32 on the CPU):

| run | 0.25–0.5 a | 0.5–1 a | 1–2 a | net drive at 1–2 a | T_s |
|---|---|---|---|---|---|
| 2.5 µm, GPU | 1.27 | 0.98 | 0.54 | −0.64 bar | 3480 °C |
| 1.67 µm, GPU | 1.51 | 1.20 | 0.54 | −0.03 bar | 3512 °C |
| 1.25 µm, GPU | 1.72 | 1.24 | 0.50 | +0.05 bar | 3533 °C |
| 0.833 µm, GPU (stopped at 60 µs, 54 µm deep) | 1.42 | 0.88 | 0.57 | −0.51 bar | 3480 °C |
| 3.33 µm, float32 (CPU) | 1.31 | 0.94 | 0.49 | −0.07 bar | 3572 °C |
| 3.33 µm, float64 (CPU, above) | 1.28 | 0.92 | 0.44 | −0.19 bar | 3579 °C |

* The GPU reproduces the CPU at 2.5 µm (1.27 / 0.98 / 0.54 against 1.27 / 0.98 / 0.56 m/s).
* *The stall does not depend on the grid.* At 1–2 a the hole drills at 0.50–0.57 m/s from 5 µm
  down to 0.833 µm, and the net drive there stays near zero. The 0.833 µm run collapses and
  refills at the same depth as the 2.5 µm one (from about 45 µm to 35 µm).
* *The shallow hole is not settled.* At 0.25–0.5 a the speed rises from 1.27 m/s (2.5 µm) to 1.51
  (1.67 µm) and 1.72 (1.25 µm), above the model's 1.59. Then it falls to 1.42 at 0.833 µm.
  This band spans only 5–7 µs, so it is noisy.
* *float32 is not the cause.* float32 drills like float64 (1.31 / 0.94 / 0.49 against
  1.28 / 0.92 / 0.44 m/s), within the scatter between grids. Its mass error is 1e-9.

**Reading.**
* *Where the model's assumptions hold, the solver drills as the model says.*
  * At 40 GW/m² the recoil at the bottom is about 9 bar, against 0.2–0.4 bar of capillary
    pressure while the hole is shallow. The heat stays near the bottom: the thermal layer α/v is
    about 4 µm against a = 30 µm (Péclet number v a/α ≈ 8).
  * There the solver drills at 2.84–2.93 m/s at 3879 °C, against the model's 2.85–2.92 m/s at
    3821–3867 °C.
  * So the solver reproduces the drilling mechanism the model describes: the recoil pushes the
    melt out.
* *Nearer the capillary limit the solver drills slower, and the hole stalls as it deepens.*
  * At 20 GW/m², while the hole is shallower than a/2, the recoil is 2.4–2.5 bar against
    0.9–1.0 bar. The solver drills at 1.23–1.28 m/s, 0.8 of the model with capillary.
  * As the hole deepens, the bottom cools (the recoil drops to 0.9–1.4 bar at 1–2 a) and narrows
    (the capillary pressure rises to 1.5–1.6 bar).
  * The two balance at about 1.2 a; the median net drive below that is −0.2 to −0.6 bar. From
    there the hole grows only in spurts and partly refills in between: 0.43–0.56 m/s.
  * At 10 GW/m² the hole hardly deepens: 0.29 m/s, then 0.13 m/s, and 24 µm (0.8 a) after
    120 µs.
    * The bottom is hot (3619 °C, 150 K above the model with capillary) and its recoil exceeds
      the capillary pressure by 0.6–0.8 bar. The melt moves at about 4 m/s, yet little of it
      leaves.
    * At these speeds the thermal layer (α/v = 35–80 µm) is wider than the beam, so most of the
      heat goes sideways. The model, which is one-dimensional, does not apply here.
* *Capillarity sets the pace near the limit.*
  * With half the surface tension the shallow hole drills at 1.60 m/s; the model with half the
    capillary pressure gives 1.65 m/s.
  * The deep band rises to 0.66 m/s. The bottom then runs cooler, so the net drive comes out
    about the same (+1.5 / +0.7 / −0.2 bar).
  * The hole still stalls below about a. Weaker capillarity lets it get there sooner; it does
    not remove the stall.
* *Grid.*
  * The stall is a property of the solver, not of its grid: from 5 µm down to 0.833 µm the
    deep band stays at 0.43–0.57 m/s.
  * The shallow band agrees on the CPU grids (1.23 / 1.28 / 1.27 m/s at 5 / 3.33 / 2.5 µm).
    It rises on the finer GPU grids (1.5–1.7 m/s at 1.67 and 1.25 µm), which is not settled.
* *Surface temperature.* With the cell temperature the hole drills 4–15 % slower than with the
  extrapolated one (20 GW/m²), in line with step 2c.
* *What the check cannot judge.*
  * The model has no depth, no melt flowing back from the walls and no lateral conduction. So
    the slow-down below the limit and the stall cannot be judged against it.
  * Why the bottom cools as the hole deepens (heat into the walls, or cooler melt draining back
    from them) was not tested.

**What it means for the validation.**
* A rough estimate puts the validation front walls near the capillary limit, where the solver
  drills slower than the model, not at 40 GW/m², where it matches.
  * The X-ray front walls of T2–T6 lean 61–81° from the horizontal and take an incident
    intensity of 21–29 GW/m² (the Gaussian's peak, projected on the fitted wall).
  * The first hit absorbs 0.30–0.42 of it (the solver's Fresnel law at those angles), so about
    8–9 GW/m² before reflections. That is close to the 10 GW/m² run, where the stationary hole
    barely deepens. (With the ray tracer instead of the column deposit, the same intensity
    drills the stationary hole to 60 µm in 77 µs: step 2f.)
* A scanning front wall is not a stationary hole: the scan brings cold metal at v, so less heat
  goes sideways. The stationary speeds do not transfer directly.
* No wall in this check is compared with a measured drilling speed. So the check cannot say the
  solver drills too slowly near the limit, and it does not explain why the deficit grows with
  the scan speed.
* What it does is narrow the question to the balance at a hot, curved wall between:
  * the recoil (the 0.54 p_sat law sets how fast the drive grows with temperature);
  * the surface temperature the wall reaches;
  * the capillary pressure;
  * the heat that leaves sideways.

**Next.**
* *A physical correction: the surface tension at the wall temperature* (implemented and
  checked in step 2e below). The capillary pressure used a constant σ = 1.65 N/m, the value
  near the melting point, while the Marangoni term already used dσ/dT = −2.6e-4 N/(m K). So at
  a 3300–3600 °C keyhole wall, where σ is 1.15–1.22 N/m, the solver held the keyhole shut with
  25–30 % too much capillary pressure.
* T2 at 1.67 µm (`WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh grid`): a scanning front wall
  is closer to the shallow hole, whose speed rose on the finer GPU grids.
* Vapour flow: the solver applies the vapour as a pressure only. The shear of the vapour jet,
  which carries melt up and out along the walls, is not modelled.
* Stationary-beam X-ray drilling of Ti-6Al-4V (depth against time) with a known absorbed power,
  if such data can be found: the only absolute test of the slow-down near the limit.

### v1.1 diagnosis, step 2e: surface tension at the wall temperature

**Why.**
* The solver held the keyhole shut with a constant surface tension, σ = 1.65 N/m, while its
  Marangoni term used the slope of the same property set, dσ/dT = −2.6e-4 N/(m K). With that
  slope σ is 1.15–1.22 N/m at a 3300–3600 °C keyhole wall, so the capillary pressure there was
  25–30 % too high.
* Step 2d found that near the capillary limit, where the validation front walls sit, the
  drilling follows the recoil less the capillary pressure.
* Making the two terms consistent is a correction, not a fit: σ, dσ/dT and the reference
  temperature come from the property set and are not adjusted to the X-ray depths.

**What changed** (`FreeSurfaceMeltPool.sigma_T`; off by default, so the v1.0 results stand).
* The Laplace pressure of each interface cell takes σ(T) = σ + dσ/dT (T − T_liquidus), at the
  temperature the recoil reads (`surface_T`).
  * σ = 1.65 N/m is taken to hold at the liquidus (1660 °C), the usual reference of a tabulated
    surface tension.
  * T is taken no lower than the solidus, and σ no lower than 0.1 σ (never reached here).
  * With a surface-tension model such as `SahooSurfaceTension`, the model's σ(T).
* The Marangoni force is unchanged: it already used the slope.
* In the lattice, `FreeSurfaceLBM.sigma_field` holds σ per cell. The gas-side density is formed
  before the kernels, so the numba and CUDA paths need no change.
* *Tests* (`tests/test_freesurface.py`):
  * a per-cell σ equal to the constant repeats the run to the bit; half of it gives half the
    Laplace jump (within the 8 % of the existing Laplace test);
  * the field follows the linear law, the solidus clamp, the floor, the extrapolated surface
    temperature and the Sahoo model;
  * a droplet 3000 K above the liquidus with dσ/dT = −3e-4 N/(m K) carries the Laplace pressure
    of half σ (1.07 times it, against 2.13 times without the option). At the liquidus the
    option repeats the constant-σ run to the bit.
* Switches: `keyhole_ti64.py --sigma-T` and `keyhole_drill_check.py --sigma-T` (files `*_sigT*`).

**Drilling check** (the step 2d setup; the capillary pressure is logged with the local σ, and
the model's capillary pressure is taken at σ(T_s)):

![drilling with sigma(T)](img/keyhole_drill_sigmaT.png)

**Drilling speed** (m/s, fitted over the depth bands as in step 2d; T_s: the extrapolated
surface temperature, median over 0.5–2 a; the model with capillary at σ(T_s) for the σ(T) runs):

| run | 0.25–0.5 a | 0.5–1 a | 1–2 a | 60 µm deep at | T_s | model with capillary |
|---|---|---|---|---|---|---|
| 20 GW/m², 3.33 µm, constant σ (step 2d) | 1.28 | 0.92 | 0.44 | not in 80 µs (57.5 µm) | 3579 °C | 1.59 m/s, 3547 °C |
| 20 GW/m², 3.33 µm, σ(T) | 1.33 | 0.99 | 0.50 | not in 80 µs (59.5 µm) | 3450 °C | 1.62 m/s, 3497 °C |
| 20 GW/m², 3.33 µm, half σ (step 2d) | 1.60 | 1.29 | 0.66 | 64.8 µs | 3335 °C | 1.65 m/s, 3458 °C |
| 20 GW/m², 2.5 µm, constant σ (step 2d) | 1.27 | 0.98 | 0.56 | 77.0 µs | 3501 °C | 1.59 m/s, 3547 °C |
| 20 GW/m², 2.5 µm, σ(T) | 1.57 | 0.88 | 0.54 | 71.5 µs | 3453 °C | 1.62 m/s, 3497 °C |
| 10 GW/m², 2.5 µm, constant σ (step 2d) | 0.29 | 0.13 (reaches 0.8 a) | – | 24.6 µm after 120 µs | 3619 °C | 0.79 m/s, 3467 °C |
| 10 GW/m², 2.5 µm, σ(T) | 0.36 | 0.14 (reaches 0.9 a) | – | 26.1 µm after 120 µs | 3544 °C | 0.82 m/s, 3390 °C |

**What drives the melt out** (median recoil and capillary pressure at the bottom, bar):

| run | 0.25–0.5 a | 0.5–1 a | 1–2 a |
|---|---|---|---|
| 20 GW/m², 3.33 µm, constant σ | 2.51 − 0.91 = +1.60 | 2.44 − 1.28 = +1.16 | 1.36 − 1.55 = −0.19 |
| 20 GW/m², 3.33 µm, σ(T) | 2.27 − 0.60 = +1.66 | 1.79 − 0.94 = +0.85 | 0.94 − 1.14 = −0.20 |
| 20 GW/m², 3.33 µm, half σ | 1.87 − 0.37 = +1.50 | 1.27 − 0.59 = +0.68 | 0.60 − 0.77 = −0.17 |
| 20 GW/m², 2.5 µm, constant σ | 2.39 − 0.98 = +1.41 | 2.70 − 1.35 = +1.35 | 0.91 − 1.48 = −0.57 |
| 20 GW/m², 2.5 µm, σ(T) | 1.97 − 0.57 = +1.40 | 2.00 − 0.82 = +1.18 | 0.84 − 0.88 = −0.04 |
| 10 GW/m², 2.5 µm, constant σ | 1.83 − 1.07 = +0.76 | 1.97 − 1.37 = +0.60 | – |
| 10 GW/m², 2.5 µm, σ(T) | 1.49 − 0.80 = +0.69 | 1.51 − 0.98 = +0.53 | – |

* *Conservation* (σ(T) runs). Mass error at most 1.3e-12; booked energy residual 0.3–0.7 % of
  the absorbed energy; one cell hit the speed limit once (10 GW/m²); no recoil was clipped.

**Reading.**
* *σ(T) lowers the capillary pressure as intended.* At the bottom it drops by a quarter to two
  fifths: at 20 GW/m², from 0.91 / 1.28 / 1.55 to 0.60 / 0.94 / 1.14 bar (3.33 µm) and from
  0.98 / 1.35 / 1.48 to 0.57 / 0.82 / 0.88 bar (2.5 µm). σ itself falls by about 28 % (to
  1.18 N/m at 3450 °C); at 2.5 µm the bottom is also less curved.
* *The bottom runs cooler, and the drive stays about where it was.*
  * T_s falls by 50–130 K at 20 GW/m² (to about 3450 °C) and by 75 K at 10 GW/m², and the
    recoil falls with it.
  * While the hole is shallower than a, the recoil less the capillary pressure stays within
    about 0.3 bar of the constant-σ runs.
  * Below about a it is near zero in every run: −0.6 to 0 bar, with constant σ, σ(T) or half σ.
* *The hole drills a little faster and still stalls.*
  * At 20 GW/m², 2.5 µm, it reaches 60 µm 7 % sooner (71.5 against 77.0 µs). At 3.33 µm the two
    runs reach 30 and 45 µm within 1 µs of each other and end 2 µm apart after 80 µs. Half σ,
    a larger change, reaches 60 µm at 64.8 µs.
  * The band speeds move by −10 to +24 %; the shallow band spans only 5–7 µs and is the
    noisiest. Below about a the hole still advances in spurts, at 0.50–0.54 m/s (0.44–0.56 with
    constant σ).
  * At 10 GW/m², near the absorbed intensity of the validation front walls (step 2d), the hole
    reaches 20 µm in 66 µs instead of 81 µs and is 26 µm deep after 120 µs instead of 25 µm. It
    still drills at 0.14–0.36 m/s, against the model's 0.82 m/s.
* *Why so little* (a reading, not tested). The bottom cools until the drive is about what it
  was. Weaker capillarity lets the melt leave at a lower temperature, but heating the metal to
  that temperature still takes most of the absorbed intensity. A bottom 130 K cooler saves
  3.5 % of the heat per cubic metre of metal (e(3450 °C) against e(3579 °C)), about the size of
  the gains here.

**What it means for the validation.**
* σ(T) is the consistent physics, costs no run time and conserves as before. It is recommended
  for the v1.1 runs that follow.
* On its own it is unlikely to close much of the deficit (after step 2c: T2 −52 %, T4 −30 %).
  Near the front-wall intensities it deepens the stationary hole by about 6 % in 120 µs. That
  is an expectation from the drilling check; the GPU runs below measure it.
* Within this check, the capillary term is not what stalls the hole: with constant σ, σ(T) or
  half σ, with the cell or the extrapolated surface temperature, and on grids from 5 µm to
  0.833 µm, the hole slows below about a to 0.43–0.66 m/s. What is left is the heat balance at
  the bottom (heat into the walls, cooler melt flowing back), the resolution at a scanning front
  wall, and the vapour flow. Without an absolute measurement none of these can be judged.
  *Step 2f:* the stall comes from the check's beam, which holds the absorbed power fixed while
  the hole deepens. With the validation runs' ray tracer the hole drills through.

**Next.**
* *What σ(T) does to the validation keyholes* (GPU):
  `WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh sigmaT` runs T2 and T4 at 2.5 µm (float32,
  extrapolated surface temperature) with σ(T) and compares them with the step 2c runs in
  `keyhole_runs/sigmaT_comparison.json` (about 6–8 h).
* *The grid check on the worst case, with σ(T)*:
  `SIGMA_T=1 WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh grid` (T2 at 1.67 µm, about 25 M
  cells, compared with the 2.5 µm σ(T) run in `keyhole_runs/grid_comparison.json`, so it needs
  the sigmaT group first). A scanning front wall keeps meeting fresh metal, like the shallow
  hole, whose speed rose on the finer GPU grids (step 2d). Its thermal layer also thins as the
  scan speeds up, which would fit a deficit that grows with the scan speed. Not tested.
* *An absolute drilling test.* Stationary-beam measurements of depth and absorptance taken
  together would judge the slow-down near the capillary limit, which the model here cannot.
  Candidates (material, spot and power still to be checked):
  * Allen et al., Phys. Rev. Applied 13, 064070 (2020): inline coherent imaging of the
    vapour-depression depth with integrating-sphere absorptance under a stationary beam;
  * Simonds et al., Applied Materials Today (2021), "The causal relationship between melt pool
    geometry and energy absorption measured in real time during laser-based manufacturing":
    Ti-6Al-4V bare plate and powder, absorption with synchrotron X-ray imaging.
* Vapour flow, as in step 2d.

### v1.1 diagnosis, step 2f: the drilling check with the solver's ray tracer

**Why.**
* In steps 2d and 2e the stationary hole stalls below about a, whatever the surface tension,
  the surface temperature or the grid. Snapshots of the 3.33 µm, 20 GW/m² run (every 1 µs,
  rerun bit for bit) show why its bottom cools:
  * the hole narrows into a tip: 12 µm in radius a/6 above the deepest point, against a = 30 µm;
  * the column deposit puts each column's power into the first metal it meets, so most of the
    beam lands on the walls. Below a, 15 % reaches the bottom (within a/6 of the deepest point)
    and 60 % the walls higher up;
  * the bottom's temperature follows the share it gets (correlation 0.57 over the snapshots
    deeper than a).
* The drop is in the bottom cells themselves, not only in the logged median over the a/2
  column (which also takes in wall cells): their median is 3454 °C at 1–2 a, against 3670 °C at
  0.5–1 a. (The check never uses the active window, which plays no part here.)
* The column deposit is the check's own simplification. The validation runs absorb the beam
  with the ray tracer: Fresnel absorption at each hit and multiple reflections, which send
  light from steep walls down the hole and trap it in a deep one.
* The question: does the stall survive the validation runs' optics?

**What changed** (`keyhole_drill_check.py --beam`; the default stays `column`).
* `rays`: the solver's ray tracer with the validation optics (flat-melt absorptivity 0.26,
  k/n = 1, a trace every 10 steps), and the same top-hat as rays of equal power
  (`TopHatRays`). The incident power is I πa²/0.26, so a flat plate absorbs I; a deepening
  hole traps reflections and absorbs more.
* `rays-fixed`: the same rays, every trace rescaled to the column runs' absorbed power. Only
  where the power lands differs from the column deposit.
* Every run now logs where the absorbed power lands, by height above the deepest point: the
  bottom (below a/6), the tip walls (a/6 to a/2), the walls above, and the rim (above the
  plate). It also logs the bottom's own temperature and the tip radius (`landing` in the
  summary). The 3.33 µm column run was repeated with this logging; it matches the saved run to
  rounding.
* *Checks.* On a flat plate the rays absorb 0.260 of the incident power, and the absorbed power
  equals the column runs'. The column mode repeats the saved 5 µm run exactly.

![drilling with the ray tracer](img/keyhole_drill_rays.png)

**Drilling** (constant σ, extrapolated surface temperature, float64; speeds in m/s, fitted
over the depth bands as in step 2d; the absorbed intensity is the mean over the top-hat at
1–2 a):

| run | 0.25–0.5 a | 0.5–1 a | 1–2 a | 30 µm at | 60 µm at | absorbed intensity |
|---|---|---|---|---|---|---|
| 20 GW/m², 3.33 µm, column (step 2d) | 1.28 | 0.92 | 0.44 | 27.8 µs | not in 80 µs (57.5 µm) | 20 GW/m² |
| 20 GW/m², 3.33 µm, rays, same absorbed power | 1.15 | 1.72 | 0.73 | 22.8 µs | 51.1 µs | 20 GW/m² |
| 20 GW/m², 3.33 µm, rays, physical | 2.08 | 3.27 | 2.23 | 16.7 µs | 28.3 µs | 42 GW/m² |
| 10 GW/m², 2.5 µm, column (step 2d) | 0.29 | 0.13 (reaches 0.8 a) | – | not in 120 µs (24.6 µm) | – | 10 GW/m² |
| 10 GW/m², 2.5 µm, rays, same absorbed power | 0.24 | 0.20 | spurts | 105.5 µs | not in 120 µs | 10 GW/m² |
| 10 GW/m², 2.5 µm, rays, physical | 0.32 | 1.37 | 1.35 | 56.5 µs | 76.5 µs | 22 GW/m² |

**Where the power lands, and what drives the melt out** (20 GW/m², 3.33 µm; shares of the
absorbed power, means per band; the bottom's temperature and the recoil less the capillary
pressure at the bottom, medians):

| run | band | bottom | tip walls | walls above | rim | bottom temperature | recoil − capillary | tip radius |
|---|---|---|---|---|---|---|---|---|
| column | 0.5–1 a | 30 % | 34 % | 25 % | 12 % | 3670 °C | 2.44 − 1.28 = +1.16 bar | 14.6 µm |
| | 1–2 a | 15 % | 19 % | 60 % | 6 % | 3454 °C | 1.36 − 1.55 = −0.19 bar | 11.6 µm |
| rays, same absorbed power | 0.5–1 a | 33 % | 35 % | 24 % | 7 % | 3669 °C | 2.41 − 1.41 = +1.00 bar | 15.5 µm |
| | 1–2 a | 20 % | 20 % | 54 % | 6 % | 3555 °C | 1.42 − 1.67 = −0.25 bar | 9.2 µm |
| rays, physical | 0.5–1 a | 37 % | 32 % | 26 % | 5 % | 3813 °C | 3.42 − 1.11 = +2.31 bar | 12.4 µm |
| | 1–2 a | 22 % | 29 % | 45 % | 4 % | 3837 °C | 3.60 − 1.14 = +2.46 bar | 11.9 µm |

At 10 GW/m², 1–2 a: the rays with the same absorbed power put 22 % on the bottom, which sits at
3328 °C with −1.10 bar of drive; with physical absorption 16 % of a power 2.2 times larger, at
3707 °C and +0.34 bar.

* *Conservation.* Mass error at most 1.3e-12; booked energy residual 0.20–0.47 % of the
  absorbed energy. The speed limit acted on at most one cell; recoil was clipped only in the
  20 GW/m² physical run (4 interface cells).

**Reading.**
* *With the absorbed power held fixed, the stall stays.* The rays put a little more of it on
  the bottom below a (20–22 % against 15 %), and the median drive there is still negative
  (−0.25 bar at 20 GW/m², −1.1 bar at 10 GW/m²).
  * The timing differs. At 20 GW/m² the ray-traced hole reaches 60 µm at 51 µs. At
    10 GW/m² it is shallower than the column run for the first 70 µs (12.3 against 17.2 µm at
    60 µs), then collapses and reopens between 7.5 and 40.8 µm.
  * These are single runs of a hole that collapses and refills, so the difference is not a
    settled gain.
* *With physical absorption, the stall goes.*
  * As the hole deepens it traps reflections. The absorbed share rises from 0.26 to 0.55–0.58
    below a (up to 0.61–0.66; 2.6–2.8 hits per ray), and the absorbed intensity over the
    top-hat roughly doubles (20 → 42 and 10 → 22 GW/m²).
  * The bottom stays hot (3710–3840 °C below a), the drive stays positive (+0.3 to +2.5 bar),
    and the hole drills through. It reaches 60 µm at 28 µs (20 GW/m²) and 77 µs (10 GW/m²),
    against 57.5 µm after 80 µs and 24.6 µm after 120 µs with the column deposit.
  * At 10 GW/m² the hole first creeps as with the column deposit (16.8 µm at 50 µs). Once it
    is about half of a deep, the trapped light raises the absorbed power, and it breaks out:
    from 19 to 60 µm in 23 µs, while the absorbed share climbs from 0.40 to 0.63.
  * At 20 GW/m², absorbing 42 GW/m² below a, it drills at 2.2 m/s, near the yardstick at
    40 GW/m² (2.85–2.92 m/s). The 40 GW/m² column run of step 2d agreed with it the same way.
* *So the stall of steps 2d and 2e comes from the check's beam.* It holds the absorbed power
  fixed while the hole deepens. A real deepening hole, and the solver's ray tracer, absorb
  more. The step 2e reading (the bottom cools until the drive is about what it was) holds for
  that fixed-power beam only.

**What it means for the validation.**
* With the validation optics, the solver drills a stationary hole at about the rate its
  absorbed intensity implies. The drilling check therefore no longer points at the melt
  physics at the bottom of a hole. Step 2d's comparison of the validation front walls
  (8–9 GW/m² at the first hit) with the stalled 10 GW/m² column run no longer holds either.
* The validation runs trace rays and absorb at least the measured fraction (T2 0.35 against
  Gan's 0.36; T3–T6 more than his), yet drill too shallow. A keyhole shallower than the
  measured one that absorbs as much either puts its power where it does not deepen the keyhole,
  or turns it into less drilling. What is left is specific to the scanning keyhole:
  * *Where its absorbed power lands:* the lower front wall, against the upper front wall, the
    rear and side walls, and the rim. The validation logs keep only the total.
  * *The resolution of the scanning front wall:* its thermal layer α/v is about 9 µm (under 4
    cells) at T2's 1.1 m/s, against 17 µm at T3's 0.6 m/s.
  * *The recoil law:* the yardstick uses the same 0.54 p_sat, so agreeing with it does not test
    the law.
  * *The optics:* the flat-melt absorptivity 0.26 and k/n = 1 set how much each hit absorbs
    and how much light goes down the hole. They are not checked against a stationary-beam
    measurement.
* Not tested: σ(T) with the ray tracer, and grids other than 3.33 µm (20 GW/m²) and 2.5 µm
  (10 GW/m²) for the ray-traced beam.

**Next.**
* *Log where the absorbed power lands in the validation runs*: done.
  [`power_landing`](../src/tpmsfem/process/keyhole.py) books the ray tracer's last deposit to
  the rim (above the original surface) and to the quarters of the keyhole depth, ahead of and
  behind its deepest point. It also gives the power-weighted mean landing depth and the
  power-weighted surface temperature where the power lands (lower front half, upper front half,
  rear). `keyhole_ti64.py` logs it every microsecond (`power_*` and `T_abs_*`; laser on only).
  `keyhole_figure.py compare` averages it over the track's second half. It changes no physics;
  runs logged before it have no landing fields.
* The GPU runs of step 2e and the grid check, as listed there: `grid` first (T2 at 1.67 µm
  without σ(T)), then `sigmaT`. Both now log the landing. The 2.5 µm T2 run the grid check
  compares with was logged before that, so `LANDING_BASE=1` reruns it first with the landing
  logged (`*_landing*` files, about 1 h more), for a like-for-like landing comparison across the
  two grids.
* *An absolute drilling test* (step 2e's candidates). Depth and absorptance measured together
  under a stationary beam would also judge the optics.

### v1.1 diagnosis, step 2g: the vapour's push on the opposite wall

**Why.** The solver's recoil (0.54 p_sat) pushes only the wall that evaporates. In a real
keyhole the vapour thrown off the front wall crosses the keyhole and pushes the rear wall; the
side walls push each other. That holds a keyhole open and drives melt out of its bottom, and it
is specific to a moving keyhole, so it was the first candidate on the flow side.

**What changed.** [`VapourJets`](../src/tpmsfem/process/keyhole.py) (`md.jets`, off by default;
`keyhole_ti64.py --jets F`):
* Every interface cell within 2.5 beam radii whose recoil reaches 1 kPa sends one straight jet
  along its outward normal. The jet carries F × the cell's recoil force: the momentum the vapour
  takes away (in Anisimov's model the recoil is the vapour's momentum flux).
* Jets march through the smoothed fill like the laser rays. Where one meets metal again (after
  more than 1.5 cells), the force along that wall's normal becomes a pressure on the receiving
  interface cells, spread over one cell and scaled to keep the force. A jet that leaves the
  keyhole pushes nothing.
* Updated every `jet_every` steps (10) on the full domain, around the beam; added to the recoil
  on the lattice, under the same cap. F = 1 is the upper bound: a straight jet that stagnates on
  the wall. Not modelled: the jet spreading and turning in the gas, shear along the wall, and the
  heat and mass the vapour returns where it condenses.
* The run logs `jet_*`: jets, emitted force, the share that landed, escaped or hit its own
  surface, the mean travel and the largest pressure.

**Checks** (`tests/test_keyhole.py`):
* Two parallel walls: every jet crosses at normal incidence and lands on the opposite cell; the
  pressure times the area adds up to the emitted force; inside, the pressure is force / area
  (4 % less from the one-cell spreading); the emitting wall gets nothing; a jet from a flat plate
  escapes.
* A slot in the solver whose left wall is at 3,700 °C: the right wall gets 0.998 × the left
  wall's recoil; the left wall gets nothing. A run with jets, rays and the active window keeps
  mass to 1e-12 and the energy balance to 1e-9.

**Result: the simulated keyholes are too open for the vapour to reach another wall.**
* *CPU, T2 at 5 µm* (80 µm track): every jet escaped (landed 0.00 at every log), and the run
  matched the run without jets in every logged digit. At 26 µm deep under a 95 µm wide beam the
  keyhole is a bowl, and a bowl's normals all point out of it.
* *The 2.5 µm validation keyholes:* [`keyhole_jets_reach.py`](../tools/lbm/keyhole_jets_reach.py)
  casts the jets on the centreline sections saved every microsecond, over the second half of the
  track, weighted by the recoil at the cell temperature (a slot 8 cells wide and 25 deep gives
  0.53). Share of the recoil whose jet reaches another wall
  (`tools/lbm/keyhole_runs/jets_reach.json`):

  | case | speed | depth error (2.5 µm) | jets that reach a wall |
  |---|---|---|---|
  | T2 | 1.1 m/s | −52 % (step 2c) | 0.00 |
  | T4 | 0.9 m/s | −30 % (step 2c) | 0.03 (0–0.27) |
  | T5 | 0.7 m/s | −30 % (v1.0) | 0.22 (0.03–0.57) |
  | T3 | 0.6 m/s | −19 % (v1.0) | 0.24 (0.02–0.55) |
  | T6 | 0.7 m/s | −31 % (v1.0) | 0.52 (0.14–0.87) |

* So, as modelled, the jets act on the deep, slow keyholes and not at all on T2, the worst case.
  They cannot explain a deficit that grows with the scan speed, and they cannot start the
  deepening of a shallow, open keyhole: they need walls that already face each other. In a real
  keyhole that is already deep and narrow they would help keep it so.
* Limits: the centreline plane only (the side walls, which face each other across the track, are
  not in it, though at T2's depth the keyhole is a bowl that way too); cell temperatures, not the
  extrapolated surface temperature; T3, T5 and T6 from the v1.0 runs.

**What it means.** The flow-side candidate that is specific to a scanning keyhole does not act on
T2. What is left points at the energy side: how hot the lower front wall gets
(`T_abs_front_lower`, logged since the landing logging) against the about 3,600 °C its recoil
needs to beat the capillary pressure of the tip, and the optics that set how much of the beam
reaches it.

**Next.**
* Read `T_abs_front_lower` from the 1.67 µm grid run.
* `--k-over-n` (optics) and `--smagorinsky 0.1` (sub-grid viscosity) on T2 at 2.5 µm: no new code.
* The GPU group `jets` (`WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh jets`, T2 and T4 at
  2.5 µm, about 3 h) would measure the 3-D effect; on the evidence above it is not a priority
  for T2.

### v1.1 diagnosis, step 2h: a sourced Ti-6Al-4V property set

Every v1.0 run uses Gan et al.'s property set. We gathered what has been measured into
[benchmarks/literature/ti64/](../benchmarks/literature/ti64/README.md). In that dataset, every
value has its source, temperature range and status (verified, baseline, secondary, derived or
unverified), and a loader evaluates the properties as functions of T.

**Liquid at the liquidus.** Mohr et al. 2020 measured the liquid in levitation on the ISS. Against
the solver's values:

| property | Mohr et al. 2020 | solver |
|---|---|---|
| ρ | 4087 kg/m³ | 3920 kg/m³ |
| c_p | 930 J/(kg K) | 830 J/(kg K) |
| k | 29.8 W/(m K) | 33.4 W/(m K) |
| σ | 1.493 − 1.9e-4 (T − T_liq) N/m | 1.65 − 2.6e-4 (T − T_liq) N/m |
| μ | ≈ 4 mPa s | 2.66 mPa s |

These are differences of 10–50%. The larger ρ·c_p (+17%) would make the keyhole shallower, the
lower k and σ deeper. `--props mohr2020` runs this set.

**Vapour pressure: the larger lever.** The solver's recoil uses pure Ti (T_b = 3560 K).
- **Raoult's law** over Ti, Al and V, with the element fits of Mondal et al. 2022, gives 2.9× the
  solver's pressure at 3500 K. Al is 65% of the vapour.
- **Equal recoil 230–280 K cooler.** The alloy reaches the recoil the solver needs at 3,400 °C
  (or 3,600 °C) at 3,120 °C (or 3,370 °C).
- **Activity coefficient.** With the Redlich–Kister activity of Al (an unverified reading,
  extrapolated), the factor at 3500 K is 2.8.
- **Fit for the solver.** An effective Clausius–Clapeyron fit over 3000–4000 K gives
  T_b = 3259 K and L_v·M/R = 38,050 K (the solver uses 53,430 K).

**Caveats.** The Al fit ends at 3370 K. The Al activity in liquid Ti-6Al-4V at these temperatures
is not settled. No source for the 1070 nm optical constants of the liquid has been read.

**What it means.** At the temperatures the walls reach, the alloy's vapour pushes about 3× harder
than the solver assumes. That acts on the side the step 2g analysis points to: how hot the lower
front wall must get. It is the first material-property candidate that could move T2.

**The option.** `--vapour alloy` uses the alloy's vapour (`AlloyEvaporation`) in the recoil and in
the evaporative cooling.
- **Model:** each element's Clausius–Clapeyron curve (Mondal's boiling point and H_vap) times its
  mole fraction. `--gamma-al` sets the Al activity coefficient.
- **Agreement:** within 10% of Mondal's fitted curves over 2500–3800 K. The alloy boils at 3261 K.
- **Size of the change at 3500 K:** the recoil is 2.9× the pure-Ti value and the evaporative heat
  flux 2.6×.
- **GPU group:** `vapour` runs T2 and T4 at 2.5 µm. Add `PROPS=mohr2020` to also use the measured
  liquid properties.

**Measured absorptance (NIST mds2-2525).** NIST measured the absorptance of bare Ti-6Al-4V with an
integrating sphere at the same time as X-ray imaging (1070 nm, 1/e² radius 61 µm):
- **Stationary 102 W pulse:** 0.32 before the keyhole formed, then 0.65 with it.
- **Scan at 0.7 m/s and ≈ 196 W** (Gan Ke ≈ 3.1): 0.495 ± 0.019 along the steady track.

Zhang et al. 2025 measured the keyhole depth in the same X-ray video: 55 ± 5 µm, at 200 W and r₀
60 µm. Their second case, 196 W at 1.0 m/s and r₀ 50 µm, gave 72 ± 3 µm. These are cases `Z200`
and `Z196`.

Zhang et al.'s absorptance model stores its training set (benchmarks/literature/ti64/): the
absorptance their CFD needed to reproduce X-ray keyhole depths at r₀ 50 µm.
- **Near T2** (197 W, 1.1 m/s) it is 0.49; our T2 absorbs 0.35.
- **Near T4** (311 W, 0.9 m/s) it is 0.75; our T4 absorbs 0.59.

Their values are model-dependent, but they point the same way as the measurements: our ray tracer
absorbs too little, by 25–30% at these settings.

**Keyhole depth from NIST's X-ray frames.** `benchmarks/literature/ti64/nist_mds2525_xray.py`
segments the record's processed X-ray frames (50,000 frames/s) by simple thresholding of the
bright keyhole against a fitted surface line:

| case | window | depth | absorptance |
|---|---|---|---|
| scan, 0.7 m/s, ~194 W | 0.49–1.95 ms, steady | 63.5 ± 2.9 µm | 0.495 |
| stationary spot, 102 W | 1.5–2.0 ms | 116 ± 25 µm (oscillating) | 0.652 |

Two checks support the scale and the timing:
- **Scan:** the keyhole tip moves at 0.711 m/s through the frames; the nominal speed is 0.7 m/s.
- **Stationary spot:** the keyhole opens at 0.85 ms, where the absorptance jumps (0.86 ms).

Zhang et al. give 55 ± 5 µm for the scan; the 8 µm difference is not resolved. The Z200 target is
therefore a depth of 55–64 µm at an absorptance of 0.495.

**The measured set.** `--props measured` is `mohr2020` with A0 = 0.323, the flat-surface value NIST
measured, in place of Gan's 0.26. `--A0` and `--k-over-n` set the optics directly.

First CPU check: T2, 5 µm, an 80 µm track, float32. These depths are at 70 µs, before steady state
(the measured depth is 79.5 µm):

| run | depth | absorbed | T at the lower front wall |
|---|---|---|---|
| v1.0 (gan2021, Ti vapour) | 25.8 µm | 0.30 | 3185 °C |
| alloy vapour | 32.4 µm | 0.35 | 3132 °C |
| measured set + alloy vapour | 48.4 µm | 0.46 | 3001 °C |

- **Depth:** the measured set with the alloy vapour drills 1.9× as fast as v1.0, and the keyhole is
  still deepening at 70 µs.
- **Absorption:** the higher A0 raises the absorbed fraction more than in proportion (0.35 → 0.46
  for 0.26 → 0.32), because multiple reflections compound it. The value nears what Zhang et al.'s
  model needed at this setting (0.49).

Z200 on the CPU (200 W, 0.7 m/s, r₀ 60 µm; 5 µm, a 150 µm track, float32). The v1.0 run stopped at
120 µs (the job's time limit):

| t | v1.0: depth, absorbed | measured set + alloy vapour: depth, absorbed, T lower front |
|---|---|---|
| 60 µs | 15.6 µm, 0.26 | 26.6 µm, 0.37, 3127 °C |
| 100 µs | 21.7 µm, 0.26 | 46.3 µm, 0.47, 2944 °C |
| 120 µs | 24.3 µm, 0.26 | 52.0 µm, 0.48, 2846 °C |
| 140–210 µs | | 56–64 µm, 0.46–0.50, 2800–2890 °C |
| measured | | 55 ± 5 µm (Zhang) / 63.5 ± 2.9 µm (our segmentation), 0.495 ± 0.019 |

- **Result:** with the measured set and the alloy vapour, Z200 lands on both measurements at once:
  depth and absorbed fraction. v1.0 reaches less than half the depth and absorbs about half as
  much.
- **Caveat 1, resolution:** this is a 5 µm grid (12 cells per beam radius). For v1.0, 5 µm and
  2.5 µm agree (below: 26 µm and 0.27 at 100–200 µs on the GPU).
- **Caveat 2, track length:** the track is short; the depth still rises slowly (60 → 64 µm over the
  last 50 µs).

The GPU's Z200 run in the `measured` group, at 2.5 µm, is the test of whether this holds.

**GPU, 2.5 µm, alloy vapour only** (Gan's properties and A0 = 0.26; `vapour_comparison.json`;
`N196` is the NIST scan as first defined, 196.2 W, 0.7 m/s, r₀ 61 µm, the same case as `Z200`):

| case | measured | v1.0: depth, absorbed | alloy vapour: depth, absorbed |
|---|---|---|---|
| T2 (209 W, 1.1 m/s) | 79.5 µm | 38.5 µm (−52%), 0.35 | 46.8 µm (−41%), 0.38 |
| T4 (312.5 W, 0.9 m/s) | 172 µm | 121 µm (−30%), 0.59 | 133 µm (−23%), 0.61 |
| N196, 400–700 µs | 55–64 µm, 0.495 | 32.6 µm, 0.26 | 43.7 µm, 0.32 |

The alloy vapour alone adds 8–12 µm and a few percent of absorption. On the NIST case it
leaves the absorbed fraction at 0.32 against 0.495: the rest has to come from the optics. On the
CPU at 5 µm the measured set (A0 0.323 and Mohr's liquid) with the alloy vapour reached 0.48 on the
same case. The 2.5 µm runs of the `measured` group (k/n 1, then `KN=0.5`) separate the two.

First of those: T2, measured set + alloy vapour, k/n 0.5 (log, single time): 65.4 µm (−18%),
absorbed 0.58, 11% of the power on the rim, one pore and up to 10 drops. It absorbs more than the
0.49 Zhang et al.'s model needed near this setting and is still 18% shallow.

**k/n 0.5 on the GPU, 2.5 µm, measured set + alloy vapour** (`*_vapAlloy_measured_kn0.5_f32`;
means over the second half of the laser-on time, ± the standard deviation of the log):

| case | measured depth | depth | error | measured absorptance | absorbed |
|---|---|---|---|---|---|
| Z200 (200 W, 0.7 m/s, r₀ 60 µm) | 63.5 ± 2.9 µm (our segmentation); 55 ± 5 µm (Zhang) | 72.7 ± 1.6 µm | +14% / +32% | **0.495 ± 0.019** (NIST) | **0.498 ± 0.009** |
| T2 (209 W, 1.1 m/s) | 79.5 µm | 66.6 ± 1.0 µm | −16% | (Zhang's model: 0.49) | 0.53 |
| T4 (312.5 W, 0.9 m/s) | 172 µm | 152.9 ± 3.1 µm | −11% | (Zhang's model: 0.75) | 0.72 |

- **Calibration case:** on the only case with absorptance measured during the X-ray video, k/n 0.5
  reproduces it (0.498 against 0.495 ± 0.019). k/n = 0.5 is therefore the calibrated value. On the
  same case, the v1.0 set (`N196`) absorbed 0.26 at 32.6 µm.
- **Depths:** the error now has both signs: Z200 too deep, T2 and T4 too shallow. All three are
  within ±20% against our segmentation of the NIST video. Against Zhang et al.'s 55 µm, Z200 is
  +32%. Our segmentation measures from the original plate surface, as the solver does; the
  reference Zhang et al. used is not stated.
- **Against Gan et al.'s absorptivities** (0.36 for T2, 0.52 for T4), the calibrated solver
  absorbs much more. Those values come from Gan's fit, not from a measurement on these tracks;
  NIST's measurement on Z200 supports the solver's level.
- **Stability:** the start-up overshoot (absorbed 0.54, rim 9%, one bubble at 100–200 µs) settles
  by 400 µs. T4 forms up to 11 bubbles early and 4 late.

**Validation: all six Gan et al. cases at k/n 0.5**

The settings were unchanged from the calibration on Z200. The runs are `*_vapAlloy_measured_kn0.5_f32`, logged in
`measured.log` and `measured_T3T6T5T1.log` (`tools/lbm/keyhole_runs/logs/`). Each value is the mean over the second half of the
laser-on time (500 µm of track) ± the standard deviation of the log.

| case | P, v | X-ray depth | depth | error | absorbed | Gan's η (fit) |
|---|---|---|---|---|---|---|
| T1 | 129 W, 0.4 m/s | 85.3 µm | 121.7 ± 5.5 µm | **+43%** | 0.71 | 0.50 |
| T3 | 260 W, 0.6 m/s | 169.4 µm | 199.7 ± 5.4 µm | +18% | 0.84 | 0.57 |
| T5 | 365 W, 0.7 m/s | 257.2 µm | 243.3 ± 6.1 µm | −5% | 0.82 | 0.61 |
| T6 | 468 W, 0.7 m/s | 351.4 µm | 318.0 ± 7.2 µm | −10% | 0.84 | 0.65 |
| T4 | 312.5 W, 0.9 m/s | 171.7 µm | 152.9 ± 3.1 µm | −11% | 0.72 | 0.52 |
| T2 | 209 W, 1.1 m/s | 79.5 µm | 66.6 ± 1.0 µm | −16% | 0.53 | 0.36 |

The rule, fixed before the runs, was ±20%.
- **Five of six cases pass.** T1 fails at +43%.
- **Mean absolute error:** 17% over the six, 12% over the five that pass. For comparison:
  - Gan et al.'s scaling law, fitted to data, gives 16% on 71 Ti-6Al-4V tracks.
  - Zhang et al.'s VOF model with ray tracing gives 20% mean error on Ti-6Al-4V.
- **Pattern:** the error falls with scan speed, from +43% at 0.4 m/s through +18% at 0.6 m/s to
  −5 to −16% at 0.7–1.1 m/s. At 0.7 m/s it also falls with power: Z200 +14% at 200 W (against
  our segmentation), T5 −5%, T6 −10%. Slow, low-power tracks come out too deep.
- **Absorption:** it is everywhere above Gan's fitted η, by 0.14–0.27. Those values are not
  measurements.
- **T1:** the json ends at 1254 µs, after the laser-off time of 1250 µs. The run was stopped by
  hand in the cooling tail, so there is no `_final.npz`. Its depth is steady over the window
  (122 ± 6 µm, no bubbles) and does not settle back.

**A second test of slow tracks: Cook and Ritchie's experiment 10.** Cook and Ritchie (Opt. Laser
Technol. 162 (2023) 109247) cut and etched 11 single tracks on a bare Ti-6Al-4V plate (beam radius
71 µm). Their experiment 10, 120 W at 0.15 m/s, is slower and lower in power than T1, on another
machine, and measured another way.
- **What it measures:** the fusion zone, i.e. how deep metal melted, not the keyhole. The depth
  is 181.2 µm, from the final surface on the track centreline.
- **Case:** `keyhole_ti64.py C10` (also C5, C6 and C11, their other keyhole-mode tracks).
- **Settings:** the measured set, alloy vapour, k/n 0.5 and 2.5 µm, all unchanged.
- **GPU group:** `cook`; `COOK_CASES` picks the cases.
- **Comparison:** `tools/lbm/fusion_zone_check.py` reads the run's peak temperatures (`_final.npz`).
  In each cross-section from mid-track to 2 r₀ before the end it measures the depth from the final
  surface to the deepest melted cell (liquidus 1933 K; Cook used 1928 K). It also reports the
  width and the HAZ (1280 K), and whether the depth is level across the window.
- **Verdict, fixed before the run:** the mean fusion depth within ±20% (145–217 µm). If the depth
  still changes by more than 5% across the window, the verdict is provisional.
- **Figure:** `docs/figures/cook_c10_check.svg`.

Cook and Ritchie's own model absorbs a constant fraction at each reflection, with no Fresnel angle
dependence. It needs 0.27 ± 0.03 in conduction mode and under-predicts the keyhole-mode tracks.

**C10 on the GPU** (`C10_dx2.5um_sTx_vapAlloy_measured_kn0.5_f32`, 11.9 M cells, 343,334 steps in
13.8 h; mass error 2e-8, energy residual 7e-5; `fusion_C10_kn0.5.json`). 43 sections at
x = 402–510 µm:

| | run | measured | error |
|---|---|---|---|
| fusion depth, from the final surface | 156.2 ± 3.6 µm | 181.2 µm | −14%, **pass** |
| fusion depth, below the original plate | 193.2 µm | — | (+7% against 181.2) |
| fusion width | 254.0 ± 4.8 µm | 235.6 µm | +8% |
| HAZ depth (1280 K), from the final surface | 193.2 ± 3.6 µm | 204.0 µm | −5% |
| HAZ width | 404.9 ± 12.8 µm | 305.1 µm | +33% |

- **Steady:** the depth changes by −0.4 µm across the window.
- **Keyhole:** over the second half of the track it is 154 ± 21 µm deep (85–186), and the run
  absorbs 0.648 ± 0.038. Molten metal reaches about 40 µm below the keyhole's mean depth. 175
  bubbles form; none freezes into a pore.
- **The final surface is a trench, 37 µm below the plate in the window.** The melt carried metal
  backwards: over the first half of the track the surface ends above the plate, over the second
  half below it, with the total metal unchanged. A track long enough to reach a steady surface
  would be nearly level, so the measured depth of a long track falls between the two rows above,
  −14% and +7%. Cook and Ritchie's track length was not recorded here. Both pass.
- **The HAZ is too wide at the surface (+33%) but about right in depth.** It is not a verdict, and
  the cause is not known. The trench's edges, light reflected onto the surface beside the track,
  or the 1280 K threshold for what etches as HAZ could each contribute.
- **A spatter drop in flight broke one section** in the first comparison: the script took the
  drop as the surface and gave a 290 µm depth there (mean 159.3 ± 20.5 µm, "not steady"). It now
  counts only metal connected to the plate; the test has a drop in it.

**What C10 says about T1.** On a track slower than T1 and at a similar power, the solver's fusion
depth passes. So slow tracks are not too deep as a rule. With the stationary spot (depth within
±20%, absorption right in a deep keyhole), T1's +43% looks specific to that case or its
measurement, not a bias of the solver at low speed. The keyhole forming too early (spot) remains.

**Next.** The k/n 1 runs of T2, T4 and Z200 give the sensitivity.

**A test of deep keyholes: NIST's stationary spot.** The depth errors run from too deep on
slow, low-power tracks (T1 at 0.4 m/s +43%, T3 at 0.6 m/s +18%, Z200 at 200 W +14%) to too
shallow on fast ones (T4 −11%, T2 −16%), with T5 and T6 (0.7 m/s, 365–468 W) slightly shallow.
One reading: at k/n 0.5 the ray tracer absorbs too much in a keyhole that dwells long on one
spot (T1 absorbs 0.71, T3 0.84). Z200, the calibration case, is
shallow (64 µm). The only absorptance measured with a deep keyhole is NIST's stationary spot
(102 W for 2.0 ms, r₀ 61.25 µm):
- **Measured:** 0.652 ± 0.063 at 1.5–2.0 ms, with a 116 ± 25 µm keyhole in our segmentation of its
  frames. Before the keyhole opens (0–0.7 ms) it is 0.323, the value `--props measured` takes as
  A0, so that window is not a test.
- **Case:** `keyhole_ti64.py NSPOT` (scenario `spot`, `--dwell`): the beam held still on a 500 µm
  square plate 300 µm thick.
- **Settings:** those of the scan runs, with nothing re-tuned (`--props measured --vapour alloy
  --k-over-n 0.5 --surface-T extrapolated`, 2.5 µm, float32).
- **GPU group:** `spot` (`KN=` as in `measured`, default 0.5).
- **Comparison:** `tools/lbm/nist_spot_check.py` compares the run with the windows and writes
  `nist_spot_check_kn0.5.json`.

The verdicts were fixed before the run:
- **Absorption:** the mean absorbed fraction at 1.5–2.0 ms within the measurement's ± 0.063.
- **Depth:** within ±20% of 116 µm.
- **Onset:** the opening time is compared with 0.85 ms but not judged, since the moment of opening
  depends on how the depth is thresholded.

If the spot absorbs well above 0.65 with a keyhole at the measured depth, k/n 0.5 over-absorbs in
deep keyholes, and that explains the trend with speed. If it absorbs about 0.65, the cause of the
trend lies elsewhere, in the flow or the heat.

First look, CPU at 10 µm (six cells per beam radius, so coarse), same settings:

| window | depth: run | depth: measured | absorbed: run | absorbed: measured |
|---|---|---|---|---|
| 0–0.7 ms | 22 µm | — | 0.34 | 0.323 (A0) |
| 0.92–1.48 ms | 77 ± 25 µm (−4%) | 80 ± 24 µm | 0.52 | — |
| 1.5–2.0 ms | 75 ± 34 µm (−36%) | 116 ± 25 µm | 0.50 ± 0.10 | 0.652 ± 0.063 |

- **Collapse cycle:** the keyhole deepens to 116–127 µm, collapses to about 30 µm, with a bubble,
  and re-forms, about every 200–250 µs.
- **Absorption follows the depth:** at 1.5–2.0 ms the run absorbs 0.60 when deeper than 90 µm
  (41% of the time), 0.51 at 50–90 µm and 0.38 when shallower.
- **No over-absorption:** at the measured depth the run absorbs about 0.60, against 0.65 measured.
  At this grid there is no sign of over-absorption at k/n 0.5.
- **Both late-window verdicts fail on the means**, because of the deep collapses. NIST's video also
  swings, from 33 to 151 µm, but around a higher mean.
- **The collapses may be a resolution effect:** the keyhole neck is a few cells wide at 10 µm. The
  2.5 µm GPU run decides.
- **Aspect ratio:** the spot's keyhole is about as deep as the beam is wide (116 against 122.5 µm).
  T3's is about twice as deep. So the spot tests deep keyholes only up to that aspect ratio.

**GPU at 2.5 µm** (`NSPOT_dx2.5um_sTx_vapAlloy_measured_kn0.5_f32`, 210,001 steps in 4.7 h; mass
error 3e-8, energy residual 5e-4; `nist_spot_check_kn0.5.json`):

| window | depth: run | depth: measured | absorbed: run | absorbed: measured |
|---|---|---|---|---|
| 0–0.7 ms | 44 µm | — (flat) | 0.43 ± 0.11 | 0.323 (A0) |
| 0.92–1.48 ms | 95.5 ± 54 µm (+19%, pass) | 80 ± 24 µm | 0.55 ± 0.13 | — |
| 1.5–2.0 ms | 103.5 ± 61 µm (−11%, pass) | 116 ± 25 µm | 0.563 ± 0.128 (−0.089, fail) | 0.652 ± 0.063 |
| onset | 0.30 ms (depth r₀/2), 0.33 ms (absorbed halfway) | — | — | 0.85 ms |

- **Depth passes in both windows.** The mean keyhole depth is right at 2.5 µm (at 10 µm the late
  window was −36%).
- **No over-absorption at k/n 0.5.** At 1.5–2.0 ms the run absorbs 0.66 when deeper than 90 µm
  (54% of the time), against 0.652 measured. It absorbs 0.52 at 50–90 µm (17%) and 0.41 when
  shallower (29%). Depth and absorbed fraction correlate at 0.87.
- **The absorption fails on the mean because the keyhole collapses too often and too far.** Eight
  collapses from above 100 µm to below 40 µm in 0.5 ms (one every ~60 µs; at 10 µm one every
  200–250 µs). Sampled every 20 µs like the camera, the depth spans 6–200 µm, against 33–151 µm
  measured, and is below the camera's 33 µm minimum 14% of the time. 180 bubbles form over the
  run; none freezes into a pore.
- **The keyhole opens much too early:** 0.30 ms against 0.85 ms. Before 0.25 ms the run absorbs
  0.323, as on a flat surface, while the depression grows about 5 µm every 50 µs; at 0.30 ms it is
  31 µm deep and the absorption rises. NIST's absorptance stays at 0.323 until 0.7 ms. So the
  0–0.7 ms window is not flat in the run (0.43). The onset is not converged with the grid: at
  10 µm it was 0.58 ms (depth) and 0.72 ms (absorbed). The onset was compared, not judged.

**What it says about T1.** The spot rules out the first reading above: at k/n 0.5 the ray tracer
does not over-absorb in a keyhole about as deep as the beam is wide. What T1 and the spot share
is a low intensity, near the conduction-to-keyhole transition, and in the spot the depression
forms and deepens too easily there, then collapses too often. A recoil or evaporation that is too
strong just above boiling would do both, and would matter less in the high-power cases, which are
far into keyhole mode. This is a hypothesis, not shown. The ±20% verdicts of the six scan cases
are unchanged.

**Next.** The GPU group `cook` (C10, fusion depth on a slow track; result above):
`WINDOW=1 KN=0.5 bash tools/lbm/run_closed_keyhole_gpu.sh cook`.

**Next after the Ti-6Al-4V validation:** IN625 and the CoCrFeMnNi gyroid at 80 and 300 °C.

## Closed keyholes

A keyhole closes, or opens, in three ways:
1. **It collapses where the laser stops or turns.** This is the end of a track, or a turn
   point.
2. **It collapses while scanning.** An unstable keyhole pinches off bubbles at its tip.
3. **It opens through the part.** In welding terms an LPBF keyhole is "closed" (blind): its
   tip ends in metal. Under a thin, down-facing wall it can reach through into the powder
   below and become "open" (full penetration).

### Why this matters for TPMS lattices

| scan of one layer | hatch vectors | mean vector length | track ends per mm² |
|---|---|---|---|
| CoCrFeMnNi gyroid, 4 heights | 56–95 | 0.33–0.52 mm | 28–44 |
| solid 4 × 4 mm block | 45 | 3.8 mm | 5.7 |

The study's settings are 85 µm hatch, one contour, 0.75 m/s.
* **The lattice has 5–8 times more track ends per area than a solid block.**
* **Most of a gyroid track lies near an end.** Martin et al. found nearly all turn-point pores
  within 200 µm of the turn (below), and the gyroid's vectors are only 0.33–0.52 mm long.

### 1. Closure where the laser stops or turns

**Data.** Martin, Calta, Khairallah et al., Nat. Commun. 10 (2019) 1987, open access.
* **Setup.** Ti-6Al-4V, 50 µm beam, 50–300 W, 0.6–1.0 m/s, single-turn scans with 50 µm
  hatch, imaged by X-ray at 20 kHz.
* **The turn.** The galvanometer mirrors decelerate about 900 µs before the turn and are back
  at speed about 1,200 µs after it. The slow beam overheats the turn: the depression deepens
  (at 50 W, 1 m/s from 32 to 62 µm) and peaks about 100 µs after the turn.
* **The collapse.** As the beam accelerates away, the deep depression collapses and leaves
  argon pores:
  * 87 % of the pores lie within 200 µm of the turn;
  * they formed 200–1,000 µs after it;
  * pores formed at every power.
* **Turn-off.** Switching the laser off at a track end (skywriting) collapses the keyhole the
  same way.
* **The fix.** A power schedule that keeps the depression depth even (100 W, 1 m/s) left no
  pores.

**Tools** (`tools/lbm/keyhole_ti64.py --scenario ...`, `tpmsfem.process.scanpath`):

| scenario | what | builds on |
|---|---|---|
| `track` | straight track, laser off abruptly at the end, the closing keyhole followed for `--cool` | |
| `ramp` | power ramped linearly to zero over the last `--ramp` of the track | `ramp_down` |
| `turn` | galvanometer turn: deceleration 1.1e3 m/s², hatch shift, back at speed; constant power | `turn_point` |
| `turn-ke` | the same turn with the power cut as the beam slows, keeping Gan's keyhole number of the steady track (floor 20 %) | `defects.keyhole_power` |

* **Pores.** The bubble model marks a bubble `frozen` when all the metal around it is below
  the solidus: a pore trapped by solidification.
* **Diagnostics.** After the laser stops, they follow the keyhole where the beam left it.
* **Martin's cases.** M100, M200 and M300 (W, at 1.0 m/s, r₀ 25 µm) run the turn on a 400 µm
  plate: 6.2 M cells at 2.5 µm, 2.7 M at 3.33 µm, 2.1 ms of scanning. M200 drills through
  400 µm at the turn (below): these runs need a deeper plate.
* **Mitigation.** For M200 the constant-Ke schedule lowers the power from 200 W to about
  69 W at the reversal.

**CPU check: abrupt turn-off**
* **Setup.** Case T3 (Ti-6Al-4V, 260 W, 0.6 m/s), 5 µm cells, 120 µs of track, then 150 µs
  with the laser off.
* **Files.** `tools/lbm/keyhole_runs/cpu_check_off/`; figure by
  `tools/lbm/keyhole_figure.py closure`.

![closure](img/keyhole_closure.png)

* **The keyhole closes in about 30 µs.**
  * At turn-off it is 100 µm deep, with a mouth about 90 µm wide.
  * Then: 89 µm at +5 µs, 66 at +11, 32 at +20, 19 at +29.
  * After that a 7–8 µm crater remains and freezes.
  * This is the capillary closing time √(ρR³/σ) ≈ 15 µs for a 45 µm radius, within a factor
    of two.
* **No pore.** The walls and the bottom refill together; no gas is cut off. Mass is conserved
  to 2e-12, and the booked energy residual is 0.6 %.
* **Why no pore here.** Pores need a deep, narrow keyhole whose walls meet above a gas pocket
  before the bottom fills: the deep-keyhole collapse Martin et al. describe. This short track
  stopped at half its steady depth (aspect ratio ~1 to its mouth).
* **The decisive cases run on the GPU.**
  * T3 at its steady depth (169 µm, aspect 3.6) after a 300 µm track, abrupt and ramped.
  * Martin's turns: the turn drives the keyhole into the deep regime.
  * The prediction: abrupt turn-off and constant-power turns trap pores, the ramp and the
    constant-Ke turn do not.

**GPU runs: T3 at its steady depth, abrupt and ramped**
* **Setup.**
  * Case T3, 3.33 µm cells (1.8 M cells), 13 ns steps.
  * A 300 µm track, then 200 µs with the laser off.
  * The ramp lowers the power linearly to zero over the last 100 µm of track (167 µs).
  * `tools/lbm/run_closed_keyhole_gpu.sh`, with the fused CUDA kernels.
  * 43–47 min per case on an RTX 4070 SUPER (36 MLUPS, float64).
* **Files.**
  * Results: `tools/lbm/keyhole_runs/T3_dx3.33um*` and `T3_ramp_dx3.33um*`.
  * Figure: `tools/lbm/keyhole_figure.py closure --out docs/img/keyhole_closure_gpu.png --times 0,10,30,100 <runs>`.
  * ParaView: `tools/lbm/keyhole_to_vtk.py <run>.json` writes the centreline sections as a time series and the 3-D end state.
  * 3-D movies: run with `--snapshots 10` (the GPU batch does by default; `SNAP=0` turns it off) to save the whole domain every 10 µs. `keyhole_to_vtk.py <run>.json --parts 3d` writes `<tag>_3d.pvd` (compressed). `pvpython tools/lbm/paraview_keyhole_3d.py <tag>_3d.pvd --movie <tag>.avi` cuts the domain along the track, keeps the metal (plate, powder, melt) and colours it by temperature in kelvin (300–4000 K, Cool to Warm, white background), with the text "Grid … Time … N closed gas pockets (hollows)". `--view side` (default) looks square on at the cut face with the laser moving left to right; `--view oblique` from above in perspective; `--frame N` writes one frame. Without a display: `xvfb-run -a pvpython …`. It also runs from the ParaView GUI: View > Python Shell > Run Script.
  * A powder layer on the plate: `keyhole_ti64.py … --powder-layer 40e-6 [--seed N]` (Ti-6Al-4V powder, 15–45 µm; results go to `*_powder40um_k2*`; depths stay measured from the plate surface).
  * Powder conduction (`--powder-k`, default 0.02):
    * **The problem.** On the grid, touching particles share whole cell faces of solid metal,
      so the voxelised bed conducted 0.35 of the solid at 2.5 µm (0.51 at 5 µm). A loose
      powder in argon conducts of order 0.01–0.05.
    * **Effect on the earlier runs.** In the T6 powder runs (`*_powder40um_f32`, before the
      fix), heat leaked sideways through the bed. Powder melted 280–300 µm wide, as far as the
      side walls.
    * **The fix.** Faces between different particles, and between a particle and the plate,
      now conduct through a contact factor until the cell reaches the solidus.
    * **The factor.** It is calibrated per run, so the bed conducts `--powder-k` × the solid
      (`FreeSurfaceMeltPool.set_powder`, `powder.contact_factor`). It is about 0.008 at
      2.5 µm, printed at the start and stored in the run's JSON.
    * **Old behaviour.** `--powder-k 0` (file names without `_k`).
  * If ParaView reports "not well-formed (invalid token)" on opening the files, export with `--base64`. Builds whose VTK is older than 9.3 but use the system XML parser expat 2.6 or newer (Ubuntu 24.04's ParaView 5.11) cannot read raw appended data in files over 4 kB, their own included; base64 is a third larger and read by every version.

![closure on the GPU](img/keyhole_closure_gpu.png)

| | abrupt turn-off | 100 µm ramp |
|---|---|---|
| keyhole, second half of the track | 140 µm (128–153), absorbed 0.68 | as abrupt until the ramp |
| depth when the power reaches zero | 132 µm | 11 µm (conduction mode, absorbed 0.26) |
| bubbles pinched off | 42, 58–86 µs after turn-off | 5, while still deep (before −130 µs) |
| reopened to the gas / refilled | 28 / 14 | 4 / 1 |
| pores at the end | **0** | **0** |
| end crater | **56 µm deep** (56–90 µm over 6 runs, see below) | 11 µm |
| mass error, energy residual | 6e-12, 0.35 % | 6e-12, 0.18 % |

* **The steady keyhole.**
  * It is 17 % shallower than the X-ray value: 140 µm against 169 µm.
  * It absorbs a little more than Gan's 0.57: 0.68.
  * 3.33 µm cells put 29 cells across the beam. The 2.5 µm runs of the validation table are
    the reference for the depth.
* **Abrupt turn-off: a slow, partial closure.**
  * The keyhole falls from 132 µm to 121, 100, 79 and 56 µm at +10, +20, +50 and +100 µs,
    and then freezes as a 56 µm crater at the track end.
  * The CPU check's 100 µm keyhole closed to 7 µm in 30 µs. This deep one does not close: the
    melt behind it solidifies first.
  * Between +58 and +86 µs the closing tip pinches off 42 small bubbles (d_eq ≤ 10 µm, 38–73 µm
    below the surface). Two thirds of them reopen to the crater, and the others are refilled
    by the melt.
  * One was marked frozen at +85 µs (walls at 1,595 °C, just below the solidus) and was gone
    1 µs later.
* **Ramp: the keyhole unwinds.**
  * The depth follows the power down: 75 µm at −100 µs, 41 µm at −75 µs, and conduction mode
    (10 µm) from −50 µs, at about 30 % power.
  * Nothing deep is left to collapse, and the end crater is 11 µm.
  * The ramp's 5 bubbles pinched off while the keyhole was still deep: 4 at −324 to −322 µs on
    the steady track, 1 at −132 µs early in the ramp. 4 of them reopened.
* **Against the prediction.**
  * The ramp behaves as predicted.
  * The abrupt turn-off **did not trap a pore at 3.33 µm**. It does leave a deep end crater,
    a defect of its own: the next layer's powder has to fill it.
  * The pinched-off bubbles are 2–3 cells across. Surface tension and the gas pressure in them
    are not resolved, so this resolution cannot settle whether they survive. That question
    needs the tip at 2.5 µm or finer.
* **Reproducibility.** Rerunning both cases reproduces the depth to 1e-10 µm and every
  bubble event: the code is deterministic.
* **But the crater is a chaotic outcome.** Six runs of the abrupt case, three in float64 and
  three in float32, two of each started with a 1e-6 perturbation of the melt's lattice
  populations, leave end craters of 56, 57, 67, 85, 89 and 90 µm (mean 74, std 15 µm). The
  steady keyhole agrees to a few µm in all six (133–140 µm), the depth 30 µs after the turn-off
  to 10 µm (98–108 µm), and none traps a pore. How much melt flows back before the keyhole's
  walls freeze is decided in the last tens of µs and is not repeatable: the crater depth is a
  distribution (56–90 µm at these settings), not a single number.

![float32 / float64 ensemble and the window speed](img/keyhole_ensemble.png)

(`python tools/lbm/ensemble_figure.py`)

**GPU run: Martin's M200 turn (partial)**
* **Setup.**
  * 200 W, 1.0 m/s, r₀ 25 µm, constant power. Ke 19.9, above Gan's pore threshold of ~16.
  * 100 µs at full speed, deceleration at 1.1e3 m/s² to the turn at t = 1,001 µs, a 50 µm
    hatch step, then back at speed.
  * 3.33 µm cells, a 400 µm plate: 2.65 M cells, 5.4 s of wall time per µs.
* **Status.**
  * Stopped by request at 1,102 µs: 101 µs after the turn, out of ~2,300 µs.
  * It has not reached the collapse as the beam speeds away, which Martin et al. saw
    200–1,000 µs after the turn.
  * The checkpoint is not in the repository: restarting the same command reruns from the
    start. The depth log and the centreline sections are in
    `tools/lbm/keyhole_runs/M200_turn_dx3.33um*` (`finished: false`).

![M200 turn](img/keyhole_turn_gpu.png)

| beam | time from the turn | keyhole depth, mean (range) | absorbed |
|---|---|---|---|
| full speed | −1,000 to −900 µs | 75 µm (rising to 99) | 0.67 |
| decelerating | −900 to −700 µs | 102 µm (92–113) | 0.69 |
| | −700 to −500 µs | 130 µm (109–157) | 0.72 |
| | −500 to −300 µs | 173 µm (142–209) | 0.81 |
| | −300 to −100 µs | 236 µm (183–282) | 0.89 |
| slowest, at the turn | −100 to 0 µs | 293 µm (120–350) | 0.90 |
| reversing | 0 to +100 µs | 345 µm (162–**398**) | 0.80 |

* **The turn drills the keyhole.**
  * As the beam slows at constant power, the keyhole deepens from 100 µm to ~300 µm at the
    turn, and absorbs up to 0.95 of the power by multiple reflection.
  * This is the deepening Martin et al. imaged. Here it is 3–4 times the full-speed depth.
* **It is violently unstable around the turn.**
  * In the last 100 µs before the turn, the depth swings between 120 and 350 µm.
  * 154 bubbles pinched off over the run, 77 of them reopened. The largest are tens of
    microns across, up to d_eq 110 µm: the keyhole walls meeting across a deep pocket, which
    reopens.
  * In the sections, pockets cut off at the bottom (c) and halfway down (d) are refilled or
    reconnected within tens of microseconds.
* **The plate is too thin for this case.**
  * At +88 µs the keyhole reaches 398 µm, the bottom of the 400 µm plate, where the cold
    bottom wall stops it.
  * The one bubble marked a frozen pore so far sat there (352 µm deep, walls at 1,272 °C, at
    +1 µs), and it was gone in the next log line.
  * The 400 µm default was taken from Martin's 500 µm plates. The run says the keyhole
    reaches beyond it.
* **Pores so far: none.**
  * At +101 µs no bubble is left.
  * A pocket that looks closed in section (e) is still joined to the keyhole outside the
    plane; the bubble model works in 3-D.
* **Still to do.**
  * Rerun on a 700 µm plate (`--plate 700e-6`, ~4.4 M cells, ~6 h) through the full
    departure and cooling.
  * The constant-Ke turn, and M100 and M300.


**Precision: can the remaining runs use float32?**
* **Why.** GeForce cards (the RTX 4070 SUPER here) run float64 at 1/64 of their float32 rate,
  and the runs so far used float64. The fused CUDA kernels also compile for float32, and on the
  3-D phase field float32 was 46× faster. If float32 reproduces the float64 results, the
  remaining batch can run several times faster on the same card, with no rented GPU.
* **How.** `--dtype float32` on `keyhole_ti64.py` and `keyhole_overhang.py`; results go to
  `*_f32*` files. `--profile N` times N steps and prints where each step's time goes (lattice
  kernel, heat, surface terms, ray tracer, bubbles). `bash tools/lbm/run_closed_keyhole_gpu.sh
  precision` profiles M200 in both precisions, reruns T3 abrupt and ramped in float32, and
  compares them with the float64 runs (`tools/lbm/compare_precision.py`).
* **The test.** A keyhole is chaotic, so time series are not compared point by point. float32
  passes if:
  * the steady depth is within 5 %;
  * the depths after the turn-off and the end crater are within 10 µm or 15 %;
  * the absorbed fraction is within 0.03;
  * the number of pores is the same;
  * mass is conserved to 1e-5 and the booked energy residual stays below 1 %.
* **Speed (L4, M200, 4.4 M cells).** 87 ms per step in float32 against 187 ms in float64 (50
  against 23 MLUPS): the lattice step 2.2× faster, the heat step 8×.
* **First float32 batch: a mass drift, and its fix.** The turn and overhang runs on the L4
  gained mass steadily, 2.6e-8 per step at every power (+0.44 % over a 2.3 ms turn run, against
  1e-11 in float64). The cause is the storage of the populations: at rest f_i = w_i (1/3, 1/18,
  1/36) and the physics is the deviation from it (1e-6 to 1e-3), which float32 resolves only
  to ~3e-8 near 1/3; the rounding of every collision leans one way. The populations are now
  stored as f_i − w_i in float32 (Lehmann et al., Phys. Rev. E 106, 015308, 2022): the same
  method (streaming, bounce-back, the gas-side rebuild, the mass exchange and the collision are
  unchanged in that form; the density is 1 + Σ f), with the full 7 digits on the physics.
  float64 is unchanged. On a small keyhole on the CPU the drift drops from 2.8e-8 to 1e-11 per
  step; the test keyhole's mass error from 1.3e-5 to 5e-9, its depth equal to float64's (24.9
  µm). The CUDA kernel was checked against the CPU version (compiled as C++, one step agrees
  to float32 rounding). Checkpoints record the storage, so older ones still load.
* **The GPU check (L4, T3).**
  * Mass error −3e-8 in float32 (−4.4e-3 before the fix).
  * The ramped case passes every check. The abrupt case passes everything up to 30 µs after
    the turn-off; the single float32 run's crater (85 µm) failed against the single float64
    run (56 µm).
  * Ensemble: float64 by itself spans 56–89 µm (runs perturbed by 1e-6), and every float32
    value of three runs falls inside that range (67–90 µm), as do the steady depth, the
    absorption, the depths after the turn-off, the pores (0) and the energy residual
    (`compare_precision.py --ensemble`: PASS). **float32 is used for the remaining runs.**
* **Speed on the L4 (M200, 5.6 M cells, float32, first 300 steps).** 119 ms per step (47
  MLUPS) on the whole domain; 36 ms (155 MLUPS, 3.3×) with `--window`. Early in the run the
  melt is small; near the turn the box grows, so over a whole turn run expect 2–3×.
* **Correction.** An earlier CPU check of float32 here (mass error 4e-7) was not a float32
  test: the CPU array version mixed in float64 constants, which silently promoted most of the
  arithmetic to float64. It now computes in the array's precision, and reproduces the GPU drift
  when the populations are stored whole.

### Active window: the flow only around the melt

`--window` on `keyhole_ti64.py` and `keyhole_overhang.py` (`WINDOW=1` in the GPU batch;
`FreeSurfaceMeltPool.window = True`).

* **What it does.** The surface terms, the solid/liquid coupling and the lattice step run in a
  box around the hot metal (within 150 °C of the solidus) and the beam spot (1.5 radii), from
  6 cells below the deepest hot cell to the top of the domain, plus 6 cells of margin. The
  heat step, the ray tracer, the bubbles and the surface losses still cover the whole domain.
  Outside the box the metal is solid (Darcy-damped: it does not move in the full model either)
  and the gas is empty. With nothing hot and the laser off the flow step is skipped.
* **Why it pays.** On the L4 a float32 M200 step is 87 ms: 76 ms of it is the flow part (the
  fused lattice kernel is only ~3 ms; the rest are whole-domain array passes for the interface
  bookkeeping and the surface terms), 11 ms the heat, rays and bubbles. The flow part scales
  with the box.
* **Conservation.** The box is surrounded by a 4-cell halo that is a wall for the step (gas
  included), and only the inside is written back; liquid cells left touching gas at the box
  edge are restored to interface cells. Mass and energy are conserved to 1e-13 (also with the
  box changing size every 25 steps).
* **Agreement with the full run.** T3 at 6 µm, 240 µm track: keyhole depth 110.1 ± 6.8 against
  109.8 ± 5.7 µm, melted volume and absorbed energy within 2 %. Cell by cell the runs differ:
  this melt flow is sensitive (perturbing the full run's populations by 1e-6 changes the melted
  volume of a small test case by a quarter), so only statistics compare.
* **Speed.** On that small 6 µm check only 1.1× (the box is nearly the whole 57 × 25 × 34
  domain). For the production runs, the box share from the saved sections is about 0.5 for T3
  and 0.4 for M200 (taking the full width in y, an upper bound): about 1.8× and 2.1× on the
  L4 profile. To be measured on the GPU (`--profile` times the window parts).

### Keyhole oscillations and pinch-offs

`tools/lbm/keyhole_spectrum.py RUN.json ... --out docs/img/keyhole_spectrum.png` (the
function: `tpmsfem.process.keyhole.depth_spectrum`).

* **What it measures.** The spectrum of the keyhole depth (logged every 1 µs) and how many gas
  pockets pinch off, per window:
  * **steady:** the beam at full speed, second half of that stretch;
  * **turn:** the beam below 90 % of full speed (deceleration, reversal, acceleration). The
    keyhole deepens and recovers over ~1.5 ms there, so the fluctuations about a 100 µs
    Gaussian running mean are analysed (slow trend removed; above ~3 kHz kept).
* **Pinch-offs.** Gas pockets followed from one log entry to the next by their centroids. A
  pinch-off is a pocket of at least 10 µm, living at least 5 µs, whose walls reached the
  solidus. (`bubbles_formed` in the logs counts every closed gas region the labelling saw,
  one-cell specks and powder voids included, and is not a pinch-off count.)
* **Resolution.** 1 / window length: 4–7 kHz for the steady windows of these runs. Resolving
  the 1–10 kHz band X-ray studies report needs millisecond-long tracks.

| run | window | t [µs] | Δf [kHz] | mean depth [µm] | rms [µm] | peak [kHz] | 1–10 kHz | 10–50 kHz | > 50 kHz | pinch-offs (lived ≥ 50 µs) |
|---|---|---|---|---|---|---|---|---|---|---|
| T3 | steady | 250–499 | 4.0 | 140 | 4 | 8 | 0.37 | 0.35 | 0.28 | 0 (0) |
| M100 turn | steady | 1955–2099 | 6.9 | 29 | 4 | 48 | 0.03 | 0.23 | 0.74 | 0 (0) |
| M100 turn | turn | 191–1810 | 0.6 | 103 | 22 | 31 | 0.02 | 0.39 | 0.59 | 17 (1) |
| M200 turn | steady | 1955–2099 | 6.9 | 106 | 6 | 124 | 0.40 | 0.11 | 0.49 | 1 (1) |
| M200 turn | turn | 191–1810 | 0.6 | 273 | 58 | 11 | 0.08 | 0.55 | 0.36 | 36 (3) |
| M300 turn | steady | 1955–2099 | 6.9 | 160 | 11 | 21 | 0.25 | 0.35 | 0.40 | 1 (1) |
| M300 turn | turn | 191–1810 | 0.6 | 399 | 74 | 9 | 0.15 | 0.50 | 0.34 | 25 (3) |
| M200, constant Ke | steady | 1955–2099 | 6.9 | 108 | 6 | 14 | 0.51 | 0.20 | 0.29 | 0 (0) |
| M200, constant Ke | turn | 191–1810 | 0.6 | 135 | 18 | 52 | 0.06 | 0.22 | 0.71 | 13 (1) |
| overhang, 150 µm slab | steady | 200–399 | 5.0 | 109 | 2 | 15 | 0.14 | 0.63 | 0.23 | 0 (0) |

![keyhole spectra](img/keyhole_spectrum.png)

* **Reading.**
  * At full speed the keyholes are stable: rms 2–11 µm, the power spread from a few kHz
    upward, no pinch-offs (one in M200 and M300, which still carry the turn's melt).
  * Through the turn the deep M200 and M300 keyholes oscillate by 58–74 µm rms with peaks at
    9–11 kHz, the upper end of the range X-ray studies report for unstable keyholes, and
    25–36 pockets pinch off; 3 of them live 50 µs or more.
  * The constant-Ke power schedule cuts the fluctuation to 18 µm rms and the pinch-offs to 13.
  * The power above 50 kHz is largely the depth metric itself (one-cell steps of 3.33 µm,
    sampled every 1 µs), not physics.
* **Caveats.** The turn runs are the first float32 batch (before the wall and mass-drift
  fixes; see above) at r₀/7.5 resolution. The numbers are a first look, to be redone with
  the rerun batch.

### 2. Collapse while scanning

* **Which runs.** In the steady X-ray cases, T5 (Ke 15) and T6 (Ke 21) straddle Gan's pore
  threshold, Ke ≈ 16.
* **What is recorded.** The run log records every bubble: when it pinches off, its size, its
  depth, and whether it freezes in.
* **What is compared.** `tools/lbm/keyhole_figure.py` reports bubbles formed, released and
  frozen per run, to compare with the Ke 16 and 30 thresholds. Pores per millimetre of track
  against Ke is the stage-1 prediction made dynamic.
* **No CPU check.** At 5 µm a Ke above 16 keyhole is not resolved: its tip is a few cells
  wide.

### 3. Open or closed: the keyhole under a down-facing wall

**Map** (`benchmarks/literature/keyhole_penetration.py`, about 2 min).
* **Setup.** The graded gyroid of the study (4 mm cell, walls 0.2 → 0.6 mm) is sliced into
  30 µm layers at 16 heights through one unit cell.
* **Solid below.** For every scanned point, the solid below the layer is the distance down to
  the first point outside the sheet (5 µm steps).
* **Break-through criterion.** The keyhole reaches the powder where its depth below the powder
  top exceeds the layer plus that solid. The depth is Gan's mean, or its deepest excursion
  (mean + r₀Δe*/2).

![penetration](img/keyhole_penetration.png)

| settings | Ke | keyhole depth (deepest) | scanned area where the keyhole reaches powder (deepest) |
|---|---|---|---|
| r₀ 35 µm, part 80 °C (study) | 14.8 | 187 µm (251) | **22.8 %** (31.7 %) |
| r₀ 35 µm, 300 °C | 18.8 | 244 µm (322) | 30.4 % (40.5 %) |
| r₀ 45 µm, 80 °C | 8.3 | 125 µm (175) | 14.2 % (20.8 %) |
| r₀ 45 µm, 300 °C | 11.0 | 173 µm (237) | 20.8 % (29.8 %) |
| conduction pool, 54 µm (§7) | | | 5.0 % |
| scanned directly over powder | | | 3.0 % |

* **Area affected.** At the study settings the keyhole opens into the powder under nearly a
  quarter of every layer, and under a third at its deepest. A conduction pool would reach the
  powder under 5 %. These are the down-facing sides of the walls (orange in panels a, b).
  The share swings between 18 and 27 % with height.
* **Thin walls are worst.** At r₀ 35 µm and 80 °C the share is:

  | wall | share (mean depth) | share (deepest excursion) |
  |---|---|---|
  | 0.2–0.3 mm | 37 % | 50 % |
  | 0.3–0.4 mm | 26 % | 36 % |
  | 0.4–0.5 mm | 20 % | 28 % |
  | 0.5–0.6 mm | 17 % | 23 % |

* **Heat accumulation and spot size move it.** A hotter part (300 °C) raises the share to 30 %.
  The larger 45 µm spot lowers it to 14 %.
* **What an open keyhole does.** It melts into the powder (dross, sagging of down-skin
  surfaces), and its gas connects to the powder bed. The flow case below checks what happens
  at the break-through.

**Flow case** (`tools/lbm/keyhole_overhang.py`).
* **Geometry.** A CoCrFeMnNi slab over a rained powder bed (120 µm, d50 30 µm) on a 30 µm base
  plate.
* **Scan.** 200 W, 0.75 m/s, r₀ 35 µm on the bare slab top.
* **Physics** as in the Ti-6Al-4V runs, with assumed Fe–Ni–Cr-type melt properties: σ 1.8 N/m,
  dσ/dT −1.1e-4 N/(m K), μ 5 mPa s. Recoil and evaporation are those of Mn at 20 at%, as in the
  gyroid study.
* **Gas in the powder.** It is open to the chamber through the bed (gas reaching the side faces
  is ambient), so only pockets enclosed by the melt count as bubbles.
* **Outputs.**
  * the break-through (`open_below`: the keyhole's gas reaches under the slab);
  * the pores and whether they freeze in;
  * the powder melted under the slab (dross volume and depth).
* **Cases.** Slabs of 90, 150 and 250 µm bracket open, intermittent and closed: 3–4 M cells at
  2.5 µm, 400 µs of scanning.

**CPU check: a 90 µm slab**
* **Setup.** 5 µm cells, a 100 µm track, 80 µm of powder (101 particles, packing 0.46);
  20 min on four cores.
* **Files.** `tools/lbm/keyhole_runs/cpu_check_overhang/`; figure by
  `tools/lbm/keyhole_figure.py overhang`.

![open keyhole](img/keyhole_overhang.png)

* **The keyhole breaks through.** It deepens inside the slab, closed, until it passes the
  slab's underside at 92 µs (103 µm deep). Its gas then joins the gas of the powder bed.
* **It stays open, but unsteadily.** The connection flickers between tens and ~10⁴ gas cells,
  as melt runs into the powder and seals it again. The keyhole is held at 100–110 µm, with
  spikes to 137 µm.
* **Dross.** Melt sags into the powder below the slab: 240,000 µm³ of melted powder, reaching
  60 µm down, under a 100 µm track.
* **Conservation and pores.** Mass to 7e-13; booked energy residual 0.4 %. No pore froze in:
  sealed voids between cold particles are not counted, only bubbles whose walls were molten
  (`pore`).
* **Agreement with the map.** It predicted break-through where the keyhole (mean 187 µm by
  Gan's law) exceeds the solid below. Here the keyhole never reached its free depth: the slab
  bottom stopped it, and the melt went into the powder instead.
