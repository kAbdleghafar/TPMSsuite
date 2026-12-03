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
3. **Bump the version** in `pyproject.toml` (`1.0.0` for the paper) and add `version` and
   `date-released` to `CITATION.cff`.
4. **Merge into `main`** (no force-push) and tag it: `git tag -a v1.0.0 -m "TPMSsuite 1.0.0"`, then
   `git push origin v1.0.0`.
5. **Publish a GitHub release** from the tag (Releases → Draft a new release → v1.0.0). Zenodo
   archives it within minutes.
6. **Record the DOI.** Zenodo gives two: the *concept* DOI (all versions) and the *version* DOI
   (this release). Cite the version DOI in the paper; add the concept DOI to `CITATION.cff`
   (`doi:`) and a badge to the README.

## Released versions

| version | date | version DOI | concept DOI (all versions) |
|---|---|---|---|
| 1.0.0 | 2026-12-03 | [10.5281/zenodo.24789447](https://doi.org/10.5281/zenodo.24789447) | [10.5281/zenodo.24789446](https://doi.org/10.5281/zenodo.24789446) |

The 1.0.0 release was first published before Zenodo had picked up the renamed repository and was
not archived; it was deleted and published again from the same tag (same commit, `59eb1dd`).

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
