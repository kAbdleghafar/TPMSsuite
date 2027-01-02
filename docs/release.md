# Releasing and archiving TPMSsuite

A release is a tagged version of the code archived on Zenodo, which gives it a DOI. The paper
cites that DOI, so readers get exactly the code that produced its numbers.

## Once: connect Zenodo to GitHub (owner only)

1. Sign in at zenodo.org with the GitHub account that owns the repository.
2. Open *GitHub* in the Zenodo account menu and switch **TPMSsuite** on.

Zenodo only archives releases published *after* this switch, so do it before step 5 below.

## Each release

1. **Freeze the results.** Every number in the paper comes from
   `benchmarks/literature/reproduce_v1.sh` (CPU parts) and, if it passed its rule
   (`docs/keyhole.md`, "Pass rule"), the GPU keyhole batch. Rerun what changed since the last run.
2. **Tests pass** on GitHub Actions (CPU) and, for GPU code, `pytest -q` on a GPU machine.
3. **Bump the version** in `pyproject.toml` and `src/tpmsfem/__init__.py`, and set `version`
   and `date-released` in `CITATION.cff`.
4. **Merge into `main`** (no force-push).
5. **Publish a GitHub release** (Releases → Draft a new release), creating the tag `vX.Y.Z` on
   `main` as it publishes. Zenodo archives it within minutes. (Claude Code cloud sessions cannot
   push tags or create releases; the owner does this step.)
6. **Record the DOI.** Zenodo gives two: the *concept* DOI (all versions) and the *version* DOI
   (this release). Cite the version DOI in the paper; add the concept DOI to `CITATION.cff`
   (`doi:`) and a badge to the README.

## Released versions

| version | date | version DOI | concept DOI (all versions) |
|---|---|---|---|
| 1.0.0 | 2026-12-03 | [10.5281/zenodo.24789447](https://doi.org/10.5281/zenodo.24789447) | [10.5281/zenodo.24789446](https://doi.org/10.5281/zenodo.24789446) |
| 1.0.1 | 2026-12-03 | [10.5281/zenodo.24792745](https://doi.org/10.5281/zenodo.24792745) | same |
| 1.1.0 | 2026-12-09 | [10.5281/zenodo.25024521](https://doi.org/10.5281/zenodo.25024521) | same |
| 1.1.1 | 2026-12-22 | [10.5281/zenodo.25526516](https://doi.org/10.5281/zenodo.25526516) | same |

1.0.1 is the version the v1.0 paper cites. Against 1.0.0 it adds, without changing any result:
the flat-melt absorptivity sensitivity in `keyhole_maps.py` (the Al6061 numbers quoted in the
paper), figure PDFs without a creation date (so a rerun gives identical files), and the DOI
records.

1.1.0 is the version the v1.1 paper cites. It adds the free-surface flow solver's keyhole
validation (below) and changes no v1.0 result. It was merged into `main` by pull request 6 and
tagged `v1.1.0` on the merge commit (`d5eacf7`).

1.1.1 is a maintenance release and changes no v1.1 result. It was merged by pull request 7 and
tagged `v1.1.1` on the merge commit (`8f97278`). Against 1.1.0:

* **Gmsh 5 works.** Gmsh 5.0.0 writes MSH 4.2 by default, which meshio 5.3.5 cannot read, so
  meshing through Gmsh failed on a fresh install of 1.1.0 (workaround there:
  `pip install "gmsh<5"`). Meshes are now written in MSH 4.1.
* **Melt-pool time step.** Under a tight, powerful beam the evaporation term made the surface
  temperature oscillate at the old step. `MeltPoolModel` now shortens the step (`loss_limit`) and
  warns when the temperature reaches the end of the property table. The AM-Bench tracks keep their
  step. The porosity benchmark keeps the 1.1.0 step so its published numbers reproduce; rerun at a
  quarter of the step, its 13 conditions keep their regime ([porosity_maps.md](porosity_maps.md)).
* **Porosity count stated in full.** Of the 12 of 13 conditions counted as matching, 200 W at
  1.5 m/s sits at the limit (criterion 1.03, unfused fraction 0.19 %). By the criterion alone the
  count is 11 of 13.
* **New code-to-code check** (not a validation) of heat build-up between tracks against Holla et
  al. 2026: `holla_2026_tracks.py`, [process_models.md](process_models.md).

1.1.2 collects the work since 1.1.1. It changes no published v1.0 or v1.1 result: with the old options the heat, melt-pool and
melt-flow solvers give bit-identical fields to 1.1.1 on small test cases. The new parts are **not** covered by the papers. What they can and cannot do:

| New part | Checked against | Open |
|---|---|---|
| Explicit solver for large shape changes, with fracture and contact ([large_strain.md](large_strain.md)) | theory (pulled bar, 0.15 %); a second, independent solver (bars, cylinders, printed gyroid) | the compressed lattice of Li et al.: peak 14 % too low, collapse about 2 points of squeeze late; fracture still depends on the voxel size |
| Printing a gyroid from a powder bed, its residual stress and compression ([powder_bed_print.md](powder_bed_print.md)) | its track width is fitted to measured tracks; three printed 316L gyroids of others: the overlap with the CT slices is 68–83 %, with a track size taken from the melt-flow solver | no Ti-6Al-4V print has been measured; the melt does not flow in this model; the shrinkage behind the stress is assumed |
| Melt-flow solver: powder spreading, beam shape, tilt and focus, loss of aluminium, evaporated mass, 316L, faster GPU kernels ([freesurface_lbm.md](freesurface_lbm.md)) | tests of each part; measured single tracks of Ti-6Al-4V and 316L | the two 316L tracks on a bare plate come out 17 and 63 % too wide and a third too shallow |
| FCC to HCP transformation coupled to the stress, down to single grains (process_models.md §7.8–§7.11) | the curves it was fitted to; published compression bars | the grain model shows less HCP in compression than in tension, as measured, but overstates the difference about twofold at 20 % strain |

**Martensite**

* **HCP results corrected.** The Fe50Mn30Co10Cr10 kinetics of earlier releases missed a measured
  point, and the hardening came from an engineering stress. The HCP fractions in the gyroid rise
  from 2.2–3.5 % to 3.7–5.3 % at 5 % compression (process_models.md §7.8). `femncocr_lpbf` still
  gives the old law; use `femncocr_lpbf_two_point`.
* **New: `tpmsfem.fem.transformation`.** Volume change, stress-state-dependent kinetics and
  hardening of a strain-induced transformation, coupled to the stresses.
* **New: `SolidModel.set_initial_stress`** starts a model from a given residual stress; used for
  HCP in the as-built gyroid (process_models.md §7.9).
* **New: `tpmsfem.fem.crystal`** (Level 2): crystal plasticity with slip and HCP variants per grain, calibrated on
  LPBF Fe50Mn30Co10Cr10 and used in one hinge of the gyroid (process_models.md §7.10). It suggests that Level 1b
  overestimates HCP in the hinges by a factor of up to 1.6–1.9; published compression bars suggest less (§7.11).
* **Multigrid:** a coarse matrix that is exactly singular (cut-outs with every cut face driven) no longer stops the solver.
* **New: `tools/paraview/lattice_field_view.py`** renders fields on the exact lattice surface.

**From an external audit**

* **Installs.** `[gpu]` now brings numba (the keyhole ray tracer needs it), and there are new
  `[process]` and `[all]` extras. Missing optional packages are named in the error message, and the
  multigrid solver works without pyamg. Python 3.10 works everywhere, tools included.
* **Command line.** `tpmsfem compare` accepts its options and `--help`; `tpmsfem --version` is new.
* **Clear errors** instead of crashes: an empty alloy vapour, a lattice with neither density nor
  level, a 3-2-1 support on nodes in one line, an empty image export.
* **Files.** No temporary folders left behind by the meshers; benchmark caches and downloads are
  written in one step; reading a flow-solver checkpoint can no longer run code.
* **Import** no longer starts CUDA; the backend is chosen when first used.

**Files**

* The large result fields (1.3 GB) have moved to a Zenodo data record, see "Large result files" below. The download of this release is
  correspondingly smaller.
* The batch logs are in `tools/lbm/keyhole_runs/logs/` and no longer name the computer's user.

The 1.0.0 release was first published before Zenodo had picked up the renamed repository and was
not archived; it was deleted and published again from the same tag (same commit, `59eb1dd`).

## Large result files

The fields (`.npz`, 1.3 GB) of the keyhole runs, the printed gyroids and two literature cases are in a Zenodo data record of their own,
[10.5281/zenodo.25908563](https://doi.org/10.5281/zenodo.25908563); `tools/zenodo/README.md` says what they hold. The `.json` files with the numbers are in the record and in the
repository. To get the fields:

```bash
python tools/zenodo/stored.py gyroid_v10
```

fetches the missing files with `gyroid_v10` in their path and checks them; without a text it lists all files, with `--all` it gets everything.
Git ignores the fetched files. A script that needs one of them stops and prints the command. Releases up to 1.1.1 hold the keyhole runs themselves.

New large files: a *new version* of the record, built as described in `tools/zenodo/UPLOAD.md`.

## What the v1.0 release contains

Only the validated calculations are claimed in the paper; the rest of the code ships but is
described as under development:

| claimed in v1.0 | script |
|---|---|
| graded gyroid stiffness (Van Viet et al. 2025) | `van_viet_elrich_2025.py` |
| periodic-cell stiffness (Ahmed et al. 2022, Table 3 literature fits) | `ahmed_barsoum_2022.py --config periodic` |
| AM-Bench 2018 bridge residual stress and distortion | `nist_ambench2018_tm.py` |
| AM-Bench 2018-02 melt pools | `nist_ambench2018_tracks.py` |
| keyhole depth against 87 X-ray tracks | `keyhole_maps.py` |
| porosity regime maps (Locatelli et al. 2026) | `porosity_maps.py` |

Not claimed: the free-surface flow solver failed its pre-registered rule on the bare-plate
X-ray cases (keyhole 19-58 % too shallow; `docs/keyhole.md`, "Verdict: FAIL"). It ships as under
development and gets its own rule in v1.1.

## What the v1.1 release adds

Everything claimed in v1.0, unchanged, plus one validated calculation:

| claimed in v1.1 | script |
|---|---|
| keyhole depth by the free-surface flow solver: six X-ray Ti-6Al-4V tracks of Gan et al., 5 of 6 within the ±20 % rule (T1 +43 %), mean absolute error 17 %; one optical ratio (k/n = 0.5) calibrated on NIST's absorptance scan | `tools/lbm/run_closed_keyhole_gpu.sh measured` (`KN=0.5`), `keyhole_figure.py validate` |
| two further checks with the same settings: NIST's stationary spot (depth +19 % / −11 %, mean absorption fails, keyhole opens early) and Cook and Ritchie's slow track C10 (fusion depth −14 %) | groups `spot` and `cook`, `nist_spot_check.py`, `fusion_zone_check.py` |

Settings: 2.5 µm cells, float32, `--props measured --vapour alloy --k-over-n 0.5
--surface-T extrapolated` ([keyhole.md](keyhole.md), "Validation: all six Gan et al. cases at
k/n 0.5"). The runs are stored in `tools/lbm/keyhole_runs/`, so `reproduce_v1.sh` reports them
without a GPU; `reproduce_v1.sh keyhole` reruns them.

Also new: the sourced Ti-6Al-4V property set and alloy vapour pressure, the extrapolated surface
temperature for evaporation and recoil, the v1.1 diagnosis steps (keyhole.md), and the IMMI-format
figures with output snapshots (`immi_snapshots.py`, `immi_figures.py`; pyvista for the 3-D renders,
`pip install .[render]`).

Not claimed: the keyhole porosity (bubbles that freeze into pores) and the flow solver on powder.
