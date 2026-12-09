#!/usr/bin/env bash
# Reproduces the validated results of the TPMSsuite v1.0 paper, and only those. Resumable:
# finished cases are cached in results/literature/. Run from anywhere:
#     bash benchmarks/literature/reproduce_v1.sh            # all CPU parts, about 4-6 h on 4 cores
#     bash benchmarks/literature/reproduce_v1.sh keyhole    # the GPU flow-solver batch as well
# The AM-Bench 2018 part geometry is downloaded from NIST on first use.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
mkdir -p results/literature
L=benchmarks/literature

echo "== 1. Graded gyroid stiffness (Van Viet, Zaki & El-Rich 2025)"
$PY $L/van_viet_elrich_2025.py

echo "== 2. Periodic-cell stiffness (Ahmed, Barsoum & Abu Al-Rub 2022, Table 3 literature fits)"
OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} $PY $L/ahmed_barsoum_2022.py --config periodic
$PY $L/ahmed_barsoum_2022.py --report

echo "== 3. AM-Bench 2018 IN625 bridge: residual stress and distortion, no calibration"
$PY $L/nist_ambench2018_tm.py --tag base
$PY $L/nist_ambench2018_tm.py --report

echo "== 4. AM-Bench 2018-02 single tracks: melt-pool width, depth, length"
$PY $L/nist_ambench2018_tracks.py --calibrate
$PY $L/nist_ambench2018_tracks.py --predict
$PY $L/nist_ambench2018_tracks.py --report

echo "== 5. Keyhole depth against 87 X-ray tracks (Gan et al. 2021)"
$PY $L/keyhole_maps.py

echo "== 6. Porosity regime maps against Locatelli et al. 2026 (IN625)"
$PY $L/porosity_maps.py run IN625 30
$PY $L/porosity_maps.py run IN625 40          # spot-size sensitivity (the 40 um radius misses the keyhole cases)
$PY $L/porosity_maps.py figure

echo "== Output snapshots for Figs. 2-6 (stored; --force recomputes; the 3-D renders need pyvista)"
$PY $L/immi_snapshots.py

echo "== Figures 1-7 of the paper, IMMI format (docs/img/immi/)"
$PY $L/immi_figures.py

if [ "${1:-}" = "keyhole" ]; then
  echo "== 7. Free-surface flow solver, bare-plate X-ray cases T1-T6 (GPU, about a day)"
  WINDOW=1 JOBS=${JOBS:-3} bash tools/lbm/run_closed_keyhole_gpu.sh validate
  $PY tools/lbm/keyhole_figure.py validate tools/lbm/keyhole_runs/T[1-6]_dx2.5um_f32.json
fi
echo "done: tables are printed above; figures are in docs/img/ and docs/img/immi/"
