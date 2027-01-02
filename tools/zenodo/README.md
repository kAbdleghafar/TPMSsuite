# TPMSsuite: stored results of melt-flow, printing and microstructure simulations

Result files of [TPMSsuite](https://github.com/kAbdleghafar/TPMSsuite) (software DOI, all versions:
[10.5281/zenodo.24789446](https://doi.org/10.5281/zenodo.24789446)) that are too large for its repository. **Everything here is
simulated.** Measured values appear only as reference numbers inside some `.json` files.

| File | Size | Contents |
|---|---|---|
| `keyhole_runs.zip` | 1.23 GB, 162 files | Laser tracks and spots on Ti-6Al-4V: melt flow with a free surface and a ray-traced laser |
| `printed_gyroids.zip` | 133 MB, 26 files | Five Ti-6Al-4V gyroids printed layer by layer, their residual stress and compression |
| `literature_fields.zip` | 22 MB, 2 files | Residual stress of a CoCrFeMnNi gyroid; 3-D phase-field result for IN625 |
| `keyhole_runs.csv` | 4 kB | One line per keyhole run: settings, whether it finished, keyhole depth |
| `MANIFEST.sha256` | 23 kB | Checksum of every file inside the archives |

## Use

Unpack the archives in the root folder of the repository; the paths inside them are those of the repository. Check the files there with
`sha256sum -c MANIFEST.sha256` or `python tools/zenodo/pack.py --check`. `.npz` files open with `numpy.load`, `.json` files are text.

## keyhole_runs.zip

Made by `tools/lbm/keyhole_ti64.py`; method and results are described in `docs/keyhole.md`. Names read: case, scenario, cell size,
options (`sTx` surface temperature extrapolated to the surface, `vapAlloy` vapour of the alloy instead of pure titanium, `measured`
measured liquid properties, `kn0.5` ratio k/n of the absorbing surface, `f32` single precision). Each run has up to three files:

* `NAME.json`: settings and a log over time (depth, opening, absorbed share, bubbles, temperatures). SI units.
* `NAME_sections.npz`: the section along the track over time. `t` [s]; `fill`, metal share of each cell (0 to 1); `T` [°C], empty (NaN) outside
  the metal. Turn runs also hold the return pass (`fill_return`, `T_return`). `stride`: every how many-th log line was stored.
* `NAME_final.npz`: the whole volume at the end. `flag` (0 gas, 1 surface cell, 2 metal, 3 fixed wall), `fill`, `T_peak` [°C], the highest
  temperature each cell reached.

Cases: T1 to T6 are tracks of Cunningham et al. (Science 363, 2019) as compiled by Gan et al. (2021); M100 to M300 turn points after Martin et al.
(Nat. Commun. 10, 2019); C10 experiment 10 of Cook and Ritchie (2023); NSPOT the stationary spot of NIST data set mds2-2525;
N196 and Z200 NIST's scan from the same data set.
The subfolders hold coarse checks and small test problems.

**Read before use**

* **Only the runs ending in `_vapAlloy_measured_kn0.5_f32` have the final settings.** The others are earlier steps and give keyholes that are too shallow:
  by the rule fixed beforehand (every depth within 20 %) those of T1 to T6 failed (`keyhole_validation_verdict.json`).
* The ratio k/n of 0.5 was chosen on Z200, so Z200 is not a test of the model.
* With the final settings five of the six tracks are within 20 % of the measured depth. **T1 is 43 % too deep.** The absorbed share of NSPOT misses its
  measured window, and its keyhole opens too early.
* Four runs did not reach their end (`finished` is `no` in `keyhole_runs.csv`) and have no `_final.npz`.
* `depth_um` in `keyhole_runs.csv` is the mean over the second half of the time the laser is on, given for straight tracks only. `xray_depth_um` is the
  measured value stored with the run. An empty `precision` means double precision; other empty fields mean the default of that time.

## printed_gyroids.zip

Made by `tools/lbm/print_gyroid_powderbed.py`, described in `docs/powder_bed_print.md`. Ti-6Al-4V sheet gyroids of 2 x 2 x 2 cells, nominally 30 % dense,
50 µm layers, 210 W, 10 µm cells. The laser heats and melts the powder; the melt does not flow.

| Folder | Cell | Laser speed | Absorbed share | What it is |
|---|---|---|---|---|
| `gyroid_contour` | 1.0 mm | 1.5 m/s | 0.38 | scan with an outline |
| `gyroid_comp` | 1.0 mm | 1.5 m/s | 0.38 | tracks set in by the melt width |
| `gyroid_cal` | 1.2 mm | 1.5 m/s | 0.68 | track size calibrated |
| `gyroid_cal_a50` | 1.2 mm | 1.5 m/s | 0.50 | the same with less heat, print only |
| `gyroid_v10` | 1.2 mm | 1.0 m/s | 0.55 | laser speed chosen for this design |

* `gyroid_printed.npz`: `solid_cad` and `solid_printed` (design and print), `build_state` (0 gas, 1 loose powder, 2 fused), `build_Tpeak` [°C], `dx_um`.
* `gyroid_residual_stress.npz`: stresses `sigma_*` [MPa] and displacement [µm] on the build plate, cell size `h_fem_mm`.
* `gyroid_mech_fields.npz`: von Mises stress `*_vm` [MPa] and plastic strain `*_ep` after compression of the design (`cad`), the print (`ab`) and the print with
  residual stress (`ab_rs`).
* `.json` files: settings and results in numbers.

None of these parts has been printed or measured. The shrinkage behind the residual stress is assumed.

## literature_fields.zip

* `cantor_gyroid_residual.npz` (`benchmarks/literature/cantor_gyroid_residual.py`): stress, elastic and plastic strain and displacement of a CoCrFeMnNi gyroid on the
  plate and after removal.
* `pf3d_in625_eds_3d_W10.npz` (`benchmarks/literature/pf3d_in625_eds.py`): composition of five elements between the solidification cells of IN625, and the same as an
  electron microscope would see it.
