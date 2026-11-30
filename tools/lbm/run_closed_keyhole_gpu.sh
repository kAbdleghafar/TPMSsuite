#!/usr/bin/env bash
# Closed-keyhole production runs on a CUDA GPU (CuPy with the fused CUDA kernels for the flow,
# numba for the rays). Each run checkpoints every CKPT minutes (default 10). After an
# interruption, rerun the same command: finished cases are skipped and the interrupted one
# resumes from its last checkpoint. Results go to tools/lbm/keyhole_runs/; the closure figure is
# drawn at the end.
#
#   bash tools/lbm/run_closed_keyhole_gpu.sh                 # everything below, at DX (default 3.33 um)
#   DX=2.5e-6 bash tools/lbm/run_closed_keyhole_gpu.sh turn  # one group at 2.5 um
#   PYTHON=.venv/Scripts/python bash tools/lbm/run_closed_keyhole_gpu.sh   # a specific interpreter
#   bash tools/lbm/run_closed_keyhole_gpu.sh precision                     # is float32 good enough?
#   DTYPE=float32 bash tools/lbm/run_closed_keyhole_gpu.sh turn overhang   # then the rest in float32
#   SNAP=0 bash tools/lbm/run_closed_keyhole_gpu.sh                         # no 3-D snapshots
#   WINDOW=1 DTYPE=float32 bash tools/lbm/run_closed_keyhole_gpu.sh turn     # flow only around the melt
#   REDO=1 WINDOW=1 DTYPE=float32 bash tools/lbm/run_closed_keyhole_gpu.sh turn   # rerun finished cases
#   WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh validate   # X-ray validation (2.5 um, float32, ~1 day)
#
# 3-D snapshots for ParaView movies: every SNAP us (default 10; about 2-3 GB per turn run, 0.2 GB
# per overhang run) in keyhole_runs/<tag>_snap/. Then:
#   python tools/lbm/keyhole_to_vtk.py tools/lbm/keyhole_runs/<tag>.json --parts 3d
#   pvpython tools/lbm/paraview_keyhole_3d.py tools/lbm/keyhole_runs/<tag>_3d.pvd --movie <tag>.avi
#
# Groups:
#   off      Ti-6Al-4V T3 track, laser off abruptly at the end vs ramped down over 100 um
#   turn     Martin et al. (2019) turn points: M200 at constant power and with the
#            constant-keyhole-number power schedule first, then M100 and M300
#   overhang CoCrFeMnNi slab over powder at the gyroid settings: 90, 150, 250 um slabs
#   ensemble T3 abrupt, 2 perturbed runs per precision, judged as ensembles (compare_precision --ensemble)
#   window   M200 float32 profiled without and with the active window
#   validate the X-ray validation: Ti-6Al-4V T1-T6 single tracks on bare plate at 2.5 um, in a box
#            with clear margins (300 um before the start, 150 um of gas, side walls at least
#            ~100 um beyond the melt pool), float32 and no 3-D snapshots unless DX / DTYPE / SNAP are
#            given; then keyhole_figure.py validate draws docs/img/keyhole_validation.png
#            (depth, absorptivity, front wall against the measurements) and prints the table
#   precision  timing breakdown (300 steps of M200, float64 and float32), then T3 abrupt and
#            ramped in float32, compared with the float64 runs (compare_precision.py): PASS means
#            the remaining runs can use DTYPE=float32 (float32 results go to *_f32* files)
set -euo pipefail
cd "$(dirname "$0")/../.."
export TPMSFEM_BACKEND=cupy
USER_DX=${DX:-}; USER_DTYPE=${DTYPE:-}; USER_SNAP=${SNAP:-}   # what the caller set (validate has its own defaults)
DX=${DX:-3.33e-6}
CKPT=${CKPT:-10}
DTYPE=${DTYPE:-float64}
SNAP=${SNAP:-10}
WFLAG=""
[ "${WINDOW:-0}" = 1 ] && WFLAG="--window"     # WINDOW=1: the flow only around the melt (~2x faster)
[ "${REDO:-0}" = 1 ] && WFLAG="$WFLAG --redo"  # REDO=1: rerun cases that already finished
PY=${PYTHON:-python}
SETS=("$@")
[ ${#SETS[@]} -eq 0 ] && SETS=(off turn overhang)
for g in "${SETS[@]}"; do
  case "$g" in
    off)
      "$PY" tools/lbm/keyhole_ti64.py T3 --dx "$DX" --track 300e-6 --cool 200e-6 --checkpoint "$CKPT" --dtype "$DTYPE" --snapshots "$SNAP" $WFLAG
      "$PY" tools/lbm/keyhole_ti64.py T3 --dx "$DX" --track 300e-6 --cool 200e-6 --scenario ramp --ramp 100e-6 --checkpoint "$CKPT" --dtype "$DTYPE" --snapshots "$SNAP" $WFLAG
      ;;
    turn)
      # 700 um plates: at 400 um the M200 keyhole reached the bottom wall 88 us after the turn
      "$PY" tools/lbm/keyhole_ti64.py M200 --dx "$DX" --scenario turn --plate 700e-6 --cool 200e-6 --checkpoint "$CKPT" --dtype "$DTYPE" --snapshots "$SNAP" $WFLAG
      "$PY" tools/lbm/keyhole_ti64.py M200 --dx "$DX" --scenario turn-ke --plate 700e-6 --cool 200e-6 --checkpoint "$CKPT" --dtype "$DTYPE" --snapshots "$SNAP" $WFLAG
      "$PY" tools/lbm/keyhole_ti64.py M100 --dx "$DX" --scenario turn --plate 700e-6 --cool 200e-6 --checkpoint "$CKPT" --dtype "$DTYPE" --snapshots "$SNAP" $WFLAG
      # M300: 1000 um plate (at 700 um its keyhole reached the bottom)
      "$PY" tools/lbm/keyhole_ti64.py M300 --dx "$DX" --scenario turn --plate 1000e-6 --cool 200e-6 --checkpoint "$CKPT" --dtype "$DTYPE" --snapshots "$SNAP" $WFLAG
      ;;
    overhang)
      for t in 90e-6 150e-6 250e-6; do "$PY" tools/lbm/keyhole_overhang.py --slab "$t" --dx "$DX" --checkpoint "$CKPT" --dtype "$DTYPE" --snapshots "$SNAP" $WFLAG; done
      ;;
    validate)
      # case:half-width [m]. Order: T3 (compare with the 3.33 um runs), T6 (the largest gap so far:
      # 229 um with powder against 351 um on bare plate), then the rest.
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      VRUNS=()
      for cw in T3:200e-6 T6:250e-6 T5:250e-6 T4:200e-6 T1:150e-6 T2:150e-6; do
        c=${cw%%:*}; hw=${cw#*:}
        "$PY" tools/lbm/keyhole_ti64.py "$c" --dx "$VDX" --lead 300e-6 --gas 150e-6 --half-width "$hw" \
          --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" $WFLAG
        sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
        VRUNS+=("tools/lbm/keyhole_runs/${c}_dx$(python3 -c "print(f'{$VDX * 1e6:g}')")um${sfx}.json")
        "$PY" tools/lbm/keyhole_figure.py validate "${VRUNS[@]}" || true   # updated after every case
      done
      ;;
    precision)
      for d in float64 float32; do
        "$PY" tools/lbm/keyhole_ti64.py M200 --dx "$DX" --scenario turn --plate 700e-6 --dtype "$d" --profile 300
      done
      "$PY" tools/lbm/keyhole_ti64.py T3 --dx "$DX" --track 300e-6 --cool 200e-6 --checkpoint "$CKPT" --dtype float32
      "$PY" tools/lbm/keyhole_ti64.py T3 --dx "$DX" --track 300e-6 --cool 200e-6 --scenario ramp --ramp 100e-6 --checkpoint "$CKPT" --dtype float32
      "$PY" tools/lbm/compare_precision.py --all tools/lbm/keyhole_runs || true
      ;;
    ensemble)
      # is the abrupt turn-off crater a float32 error or chaos? T3 abrupt with tiny seeded
      # perturbations, two runs per precision (the window off: a pure precision test)
      for s in 2 3; do
        for d in float64 float32; do
          "$PY" tools/lbm/keyhole_ti64.py T3 --dx "$DX" --track 300e-6 --cool 200e-6 --checkpoint "$CKPT" --dtype "$d" --perturb 1e-6 --seed "$s"
        done
      done
      "$PY" tools/lbm/compare_precision.py --ensemble tools/lbm/keyhole_runs/T3_dx$(python3 -c "print(f'{$DX * 1e6:g}')")um || true
      ;;
    window)
      # the speed of the active window: M200 profiled without and with it (float32)
      "$PY" tools/lbm/keyhole_ti64.py M200 --dx "$DX" --scenario turn --plate 700e-6 --dtype float32 --profile 300
      "$PY" tools/lbm/keyhole_ti64.py M200 --dx "$DX" --scenario turn --plate 700e-6 --dtype float32 --profile 300 --window
      ;;
    *) echo "unknown group $g"; exit 1 ;;
  esac
done
"$PY" tools/lbm/keyhole_figure.py closure tools/lbm/keyhole_runs/T3_dx*um.json tools/lbm/keyhole_runs/T3_ramp_dx*um.json \
  tools/lbm/keyhole_runs/M*_turn*_dx*um.json || true
