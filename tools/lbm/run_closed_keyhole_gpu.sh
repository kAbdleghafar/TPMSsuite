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
#   JOBS=3 WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh validate   # 3 cases at once on the GPU
#   WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh surfaceT   # v1.1 diagnosis 2a: T2, T4 (~6-8 h)
#   WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh order2     # v1.1 diagnosis 2b: T2, T4 (~6-8 h)
#   SURFACE_T=extrapolated WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh order2   # 2a and 2b together
#   WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh grid       # v1.1 grid check: T2 at 1.67 um (~5-6 h)
#   bash tools/lbm/run_closed_keyhole_gpu.sh drill               # v1.1 drilling check, finer cells (< 1 h)
#   WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh sigmaT     # v1.1 diagnosis 2e: T2, T4 with sigma(T) (~6-8 h)
#   WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh jets       # v1.1 diagnosis 2g: T2, T4 with vapour jets (~3 h)
#   WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh vapour     # v1.1 diagnosis 2h: T2, T4 with the alloy vapour (~3 h)
#   PROPS=mohr2020 WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh vapour   # ... and the measured liquid properties
#   WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh nist       # NIST/Zhang Z200: absorptance 0.495, depth 55 um, 2 runs (~3 h)
#   WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh measured   # T2, T4, Z200 with the measured property set + alloy vapour (~5 h)
#   WINDOW=1 KN=0.5 bash tools/lbm/run_closed_keyhole_gpu.sh measured   # the same with k/n = 0.5 (optics sensitivity)
#   WINDOW=1 KN=0.5 bash tools/lbm/run_closed_keyhole_gpu.sh spot   # NIST stationary spot, 102 W 2 ms: absorptance 0.65 in a deep keyhole
#   WINDOW=1 KN=0.5 bash tools/lbm/run_closed_keyhole_gpu.sh cook   # Cook & Ritchie C10, 120 W 0.15 m/s: fusion depth 181 um (~12-16 h)
#   SIGMA_T=1 WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh grid   # T2 at 1.67 um with sigma(T) (~5-6 h)
#   LANDING_BASE=1 WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh grid   # also T2 at 2.5 um again (~+1 h)
#   DRILL_SIGMA_T=1 DRILL_DX="1.67e-6 1.25e-6" bash tools/lbm/run_closed_keyhole_gpu.sh drill   # 2e drilling, finer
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
#   surfaceT v1.1 diagnosis, step 2a (docs/keyhole.md): T2 and T4 (SURFACE_CASES to change) as in
#            validate, with evaporation and recoil reading the surface temperature extrapolated to
#            the interface (--surface-T extrapolated, files *_sTx*); then keyhole_figure.py compare
#            against the validation runs (keyhole_runs/surfaceT_comparison.json). A diagnosis on
#            cases already used, not a validation
#   order2   v1.1 diagnosis, step 2b: the same cases with the enthalpy carried by the melt at second
#            order (--h-order 2, files *_h2*), the surface temperature as SURFACE_T (default cell;
#            extrapolated: files *_sTx_h2*); compared with the validation runs in
#            keyhole_runs/order2_comparison.json (order2_sTx_comparison.json)
#   grid     v1.1 grid check: T2 (GRID_CASES to change) at 1.67 um (GRID_DX), float32, in the
#            validation box, surface temperature as SURFACE_T (default extrapolated), SIGMA_T=1 with
#            the capillary sigma(T) (files *_sigT*); compared with the same case at 2.5 um in
#            keyhole_runs/grid_comparison.json. About 25 M cells for T2. LANDING_BASE=1 first
#            reruns the case at 2.5 um (files *_landing*), logging where the absorbed power lands
#            (runs before that logging have none), and compares it with the fine run too
#   drill    v1.1 front-wall drilling check (keyhole_drill_check.py): a stationary top-hat beam,
#            20 GW/m^2 absorbed (DRILL_I), drills a plate at 2.5, 1.67, 1.25 and 0.833 um (DRILL_DX),
#            float64 unless DTYPE is given; results and drill_summary.json in keyhole_runs/drill_gpu/
#            (the CPU runs are in keyhole_runs/drill/). DRILL_SIGMA_T=1: with the capillary sigma(T)
#            (--sigma-T, files *_sigT*)
#   sigmaT   v1.1 diagnosis, step 2e: T2 and T4 (SURFACE_CASES to change) as in surfaceT (extrapolated
#            surface temperature), with the capillary pressure at the temperature-dependent surface
#            tension (--sigma-T, files *_sTx_sigT*); compared with the surfaceT runs in
#            keyhole_runs/sigmaT_comparison.json. A diagnosis on cases already used, not a validation
#   jets     v1.1 diagnosis, step 2g: T2 and T4 (SURFACE_CASES to change) as in surfaceT, with the
#            vapour of each hot wall pushing the wall it reaches (--jets JET_FACTOR, default 1: the
#            upper bound; files *_sTx_jet<F>*); compared with the surfaceT runs, and with the
#            *_landing* rerun where there is one, in keyhole_runs/jets_comparison.json
#   vapour   v1.1 diagnosis, step 2h: T2 and T4 (SURFACE_CASES to change) as in surfaceT, with the
#            recoil and evaporation of the alloy's vapour (Ti, Al and V by Raoult's law, --vapour alloy;
#            GAMMA_AL the Al activity, default 1; PROPS=mohr2020 adds the measured liquid properties;
#            files *_sTx_vapAlloy*); compared with the surfaceT runs in keyhole_runs/vapour_comparison.json
#   nist     absorptance and depth check, case Z200 (200 W, 0.7 m/s, r0 60 um): NIST mds2-2525's scan,
#            measured absorptance 0.495 +/- 0.019 and X-ray keyhole depth 55 +/- 5 um (Zhang et al.
#            2025); with the v1.0 vapour and with --vapour alloy, extrapolated surface temperature
#   measured all the new material data together: --props measured (Mohr 2020 liquid rho, c_p, k,
#            sigma(T), viscosity; NIST flat-surface absorptivity 0.32) and --vapour alloy, for
#            MEASURED_CASES (default T2, T4, Z200; the validation added T1:150e-6 T3:200e-6 T5:250e-6
#            T6:250e-6), extrapolated surface temperature; KN sets the
#            ray tracer's k/n (default 1); compared with the surfaceT runs (T2, T4) and the
#            nist v1.0 run (Z200) in keyhole_runs/measured_comparison.json
#   spot     NIST mds2-2525's stationary spot (case NSPOT: 102 W for 2.0 ms, r0 61.25 um, a 500 um
#            square plate 300 um thick) with the measured set as in measured (KN default 0.5, the
#            calibrated k/n); tools/lbm/nist_spot_check.py compares it with the measured absorptance
#            (0.652 +/- 0.063 at 1.5-2.0 ms) and X-ray depth (116 +/- 25 um) in
#            keyhole_runs/nist_spot_check<kn>.json. 2.1 ms of physical time: about twice T3
#   cook     fusion-zone check on Cook and Ritchie 2023's keyhole-mode tracks (COOK_CASES, default
#            C10: 120 W, 0.15 m/s, r0 71 um, fusion depth 181 um from the final surface), measured
#            set as in measured (KN default 0.5); tools/lbm/fusion_zone_check.py reads the peak
#            temperatures of the finished run and writes keyhole_runs/fusion_<case><kn>.json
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
      # JOBS=N runs N cases at once on the one GPU (default 1). One case keeps a Python process
      # on one CPU core busy launching kernels and leaves the GPU idle part of the time, so 2-3 at
      # once finish the batch sooner (each case is slower). Needs N free CPU cores and the GPU
      # memory of the N largest cases (float32, about 0.32 GB per million cells: T6 7.5 GB, T5 6.1,
      # T3/T4 3.9, T1/T2 2.4). With JOBS > 1 each case logs to keyhole_runs/<case>_validate.log.
      # Resuming from a checkpoint can peak above 100 GB of host RAM: use JOBS=1 then.
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      JOBS=${JOBS:-1}
      mkdir -p tools/lbm/keyhole_runs
      sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
      um=$(python3 -c "print(f'{$VDX * 1e6:g}')")
      VRUNS=()
      for cw in T3:200e-6 T6:250e-6 T5:250e-6 T4:200e-6 T1:150e-6 T2:150e-6; do
        c=${cw%%:*}; hw=${cw#*:}
        cmd=("$PY" tools/lbm/keyhole_ti64.py "$c" --dx "$VDX" --lead 300e-6 --gas 150e-6 --half-width "$hw"
             --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" $WFLAG)
        VRUNS+=("tools/lbm/keyhole_runs/${c}_dx${um}um${sfx}.json")
        if [ "$JOBS" -le 1 ]; then
          "${cmd[@]}" || echo "validate: $c failed (exit $?)"
          "$PY" tools/lbm/keyhole_figure.py validate "${VRUNS[@]}" || true   # updated after every case
        else
          while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done
          echo "validate: starting $c ($(date -u +%H:%M:%S) UTC), log tools/lbm/keyhole_runs/${c}_validate.log"
          ( "${cmd[@]}" > "tools/lbm/keyhole_runs/${c}_validate.log" 2>&1 \
              && echo "validate: $c done ($(date -u +%H:%M:%S) UTC)" \
              || echo "validate: $c FAILED, see tools/lbm/keyhole_runs/${c}_validate.log" ) &
          sleep 30                               # let each case allocate its GPU memory before the next
        fi
      done
      if [ "$JOBS" -gt 1 ]; then
        wait || true
        "$PY" tools/lbm/keyhole_figure.py validate "${VRUNS[@]}" || true
      fi
      ;;
    surfaceT)
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
      um=$(python3 -c "print(f'{$VDX * 1e6:g}')")
      PAIRS=()
      for cw in ${SURFACE_CASES:-T2:150e-6 T4:200e-6}; do      # case:half-width as in validate
        c=${cw%%:*}; hw=${cw#*:}
        "$PY" tools/lbm/keyhole_ti64.py "$c" --dx "$VDX" --lead 300e-6 --gas 150e-6 --half-width "$hw" \
          --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" --surface-T extrapolated $WFLAG \
          || echo "surfaceT: $c failed (exit $?)"
        PAIRS+=("tools/lbm/keyhole_runs/${c}_dx${um}um${sfx}.json" "tools/lbm/keyhole_runs/${c}_dx${um}um_sTx${sfx}.json")
        "$PY" tools/lbm/keyhole_figure.py compare --out tools/lbm/keyhole_runs/surfaceT_comparison.json "${PAIRS[@]}" || true
      done
      ;;
    order2)
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
      um=$(python3 -c "print(f'{$VDX * 1e6:g}')")
      ST=${SURFACE_T:-cell}; vt="_h2"; cmpf=order2_comparison.json
      [ "$ST" = extrapolated ] && vt="_sTx_h2" && cmpf=order2_sTx_comparison.json
      PAIRS=()
      for cw in ${SURFACE_CASES:-T2:150e-6 T4:200e-6}; do      # case:half-width as in validate
        c=${cw%%:*}; hw=${cw#*:}
        "$PY" tools/lbm/keyhole_ti64.py "$c" --dx "$VDX" --lead 300e-6 --gas 150e-6 --half-width "$hw" \
          --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" --surface-T "$ST" --h-order 2 $WFLAG \
          || echo "order2: $c failed (exit $?)"
        PAIRS+=("tools/lbm/keyhole_runs/${c}_dx${um}um${sfx}.json" "tools/lbm/keyhole_runs/${c}_dx${um}um${vt}${sfx}.json")
        "$PY" tools/lbm/keyhole_figure.py compare --out "tools/lbm/keyhole_runs/$cmpf" "${PAIRS[@]}" || true
      done
      ;;
    grid)
      GDX=${GRID_DX:-1.67e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
      um=$(python3 -c "print(f'{$GDX * 1e6:g}')")
      ST=${SURFACE_T:-extrapolated}; vt=""; [ "$ST" = extrapolated ] && vt="_sTx"
      SF=""; [ "${SIGMA_T:-0}" = 1 ] && SF="--sigma-T" && vt="${vt}_sigT"   # SIGMA_T=1: capillary sigma(T)
      PAIRS=()
      for cw in ${GRID_CASES:-T2:150e-6}; do                  # case:half-width as in validate
        c=${cw%%:*}; hw=${cw#*:}
        if [ "${LANDING_BASE:-0}" = 1 ]; then                 # the 2.5 um run again, with the landing logged
          "$PY" tools/lbm/keyhole_ti64.py "$c" --dx 2.5e-6 --lead 300e-6 --gas 150e-6 --half-width "$hw" \
            --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" --surface-T "$ST" $SF $WFLAG --label landing \
            || echo "grid: $c at 2.5 um (landing) failed (exit $?)"
        fi
        "$PY" tools/lbm/keyhole_ti64.py "$c" --dx "$GDX" --lead 300e-6 --gas 150e-6 --half-width "$hw" \
          --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" --surface-T "$ST" $SF $WFLAG \
          || echo "grid: $c failed (exit $?)"
        PAIRS+=("tools/lbm/keyhole_runs/${c}_dx2.5um${vt}${sfx}.json" "tools/lbm/keyhole_runs/${c}_dx${um}um${vt}${sfx}.json")
        if [ "${LANDING_BASE:-0}" = 1 ]; then
          PAIRS+=("tools/lbm/keyhole_runs/${c}_dx2.5um${vt}_landing${sfx}.json" "tools/lbm/keyhole_runs/${c}_dx${um}um${vt}${sfx}.json")
        fi
        "$PY" tools/lbm/keyhole_figure.py compare --out tools/lbm/keyhole_runs/grid_comparison.json "${PAIRS[@]}" || true
      done
      ;;
    jets)
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
      um=$(python3 -c "print(f'{$VDX * 1e6:g}')")
      JF=${JET_FACTOR:-1}
      jt=$(python3 -c "print(f'{float($JF):g}')")
      PAIRS=()
      for cw in ${SURFACE_CASES:-T2:150e-6 T4:200e-6}; do      # case:half-width as in validate
        c=${cw%%:*}; hw=${cw#*:}
        "$PY" tools/lbm/keyhole_ti64.py "$c" --dx "$VDX" --lead 300e-6 --gas 150e-6 --half-width "$hw" \
          --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" --surface-T extrapolated --jets "$JF" $WFLAG \
          || echo "jets: $c failed (exit $?)"
        new="tools/lbm/keyhole_runs/${c}_dx${um}um_sTx_jet${jt}${sfx}.json"
        PAIRS+=("tools/lbm/keyhole_runs/${c}_dx${um}um_sTx${sfx}.json" "$new")
        land="tools/lbm/keyhole_runs/${c}_dx${um}um_sTx_landing${sfx}.json"
        if [ -f "$land" ]; then PAIRS+=("$land" "$new"); fi
        "$PY" tools/lbm/keyhole_figure.py compare --out tools/lbm/keyhole_runs/jets_comparison.json "${PAIRS[@]}" || true
      done
      ;;
    measured)
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
      um=$(python3 -c "print(f'{$VDX * 1e6:g}')")
      KNV=${KN:-1}
      kt=$(python3 -c "k=float($KNV); print('' if k == 1.0 else f'_kn{k:g}')")
      PAIRS=()
      for cw in ${MEASURED_CASES:-T2:150e-6 T4:200e-6 Z200:200e-6}; do
        c=${cw%%:*}; hw=${cw#*:}
        "$PY" tools/lbm/keyhole_ti64.py "$c" --dx "$VDX" --lead 300e-6 --gas 150e-6 --half-width "$hw" \
          --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" --surface-T extrapolated \
          --props measured --vapour alloy --k-over-n "$KNV" $WFLAG \
          || echo "measured: $c failed (exit $?)"
        PAIRS+=("tools/lbm/keyhole_runs/${c}_dx${um}um_sTx${sfx}.json"
                "tools/lbm/keyhole_runs/${c}_dx${um}um_sTx_vapAlloy_measured${kt}${sfx}.json")
        "$PY" tools/lbm/keyhole_figure.py compare --out tools/lbm/keyhole_runs/measured_comparison.json "${PAIRS[@]}" || true
      done
      ;;
    cook)
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
      um=$(python3 -c "print(f'{$VDX * 1e6:g}')")
      KNV=${KN:-0.5}
      kt=$(python3 -c "k=float($KNV); print('' if k == 1.0 else f'_kn{k:g}')")
      for c in ${COOK_CASES:-C10}; do
        "$PY" tools/lbm/keyhole_ti64.py "$c" --dx "$VDX" --lead 150e-6 --gas 100e-6 --checkpoint "$CKPT" \
          --dtype "$VDT" --snapshots "$VSNAP" --surface-T extrapolated --props measured --vapour alloy \
          --k-over-n "$KNV" $WFLAG || echo "cook: $c failed (exit $?)"
        "$PY" tools/lbm/fusion_zone_check.py "tools/lbm/keyhole_runs/${c}_dx${um}um_sTx_vapAlloy_measured${kt}${sfx}.json" \
          --out "tools/lbm/keyhole_runs/fusion_${c}${kt}.json" || true
      done
      ;;
    spot)
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
      um=$(python3 -c "print(f'{$VDX * 1e6:g}')")
      KNV=${KN:-0.5}
      kt=$(python3 -c "k=float($KNV); print('' if k == 1.0 else f'_kn{k:g}')")
      "$PY" tools/lbm/keyhole_ti64.py NSPOT --dx "$VDX" --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" \
        --surface-T extrapolated --props measured --vapour alloy --k-over-n "$KNV" $WFLAG \
        || echo "spot: NSPOT failed (exit $?)"
      "$PY" tools/lbm/nist_spot_check.py "tools/lbm/keyhole_runs/NSPOT_dx${um}um_sTx_vapAlloy_measured${kt}${sfx}.json" \
        --out "tools/lbm/keyhole_runs/nist_spot_check${kt}.json" || true
      ;;
    nist)
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      for va in ti alloy; do
        "$PY" tools/lbm/keyhole_ti64.py Z200 --dx "$VDX" --lead 300e-6 --gas 150e-6 \
          --half-width 200e-6 --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" --surface-T extrapolated \
          --vapour "$va" $WFLAG || echo "nist: $va failed (exit $?)"
      done
      ;;
    vapour)
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
      um=$(python3 -c "print(f'{$VDX * 1e6:g}')")
      GA=${GAMMA_AL:-1}
      vt=$(python3 -c "g=float($GA); print('_vapAlloy' + ('' if g == 1.0 else f'G{g:g}'))")
      PR=${PROPS:-gan2021}
      pt=""; [ "$PR" != gan2021 ] && pt="_$PR"
      PAIRS=()
      for cw in ${SURFACE_CASES:-T2:150e-6 T4:200e-6}; do      # case:half-width as in validate
        c=${cw%%:*}; hw=${cw#*:}
        "$PY" tools/lbm/keyhole_ti64.py "$c" --dx "$VDX" --lead 300e-6 --gas 150e-6 --half-width "$hw" \
          --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" --surface-T extrapolated \
          --vapour alloy --gamma-al "$GA" --props "$PR" $WFLAG \
          || echo "vapour: $c failed (exit $?)"
        PAIRS+=("tools/lbm/keyhole_runs/${c}_dx${um}um_sTx${sfx}.json"
                "tools/lbm/keyhole_runs/${c}_dx${um}um_sTx${vt}${pt}${sfx}.json")
        "$PY" tools/lbm/keyhole_figure.py compare --out tools/lbm/keyhole_runs/vapour_comparison.json "${PAIRS[@]}" || true
      done
      ;;
    sigmaT)
      VDX=${USER_DX:-2.5e-6}; VDT=${USER_DTYPE:-float32}; VSNAP=${USER_SNAP:-0}
      sfx=""; [ "$VDT" = float32 ] && sfx="_f32"
      um=$(python3 -c "print(f'{$VDX * 1e6:g}')")
      PAIRS=()
      for cw in ${SURFACE_CASES:-T2:150e-6 T4:200e-6}; do      # case:half-width as in validate
        c=${cw%%:*}; hw=${cw#*:}
        "$PY" tools/lbm/keyhole_ti64.py "$c" --dx "$VDX" --lead 300e-6 --gas 150e-6 --half-width "$hw" \
          --checkpoint "$CKPT" --dtype "$VDT" --snapshots "$VSNAP" --surface-T extrapolated --sigma-T $WFLAG \
          || echo "sigmaT: $c failed (exit $?)"
        PAIRS+=("tools/lbm/keyhole_runs/${c}_dx${um}um_sTx${sfx}.json" "tools/lbm/keyhole_runs/${c}_dx${um}um_sTx_sigT${sfx}.json")
        "$PY" tools/lbm/keyhole_figure.py compare --out tools/lbm/keyhole_runs/sigmaT_comparison.json "${PAIRS[@]}" || true
      done
      ;;
    drill)
      DOUT=tools/lbm/keyhole_runs/drill_gpu
      DFLAG=""; [ "${DRILL_SIGMA_T:-0}" = 1 ] && DFLAG="--sigma-T"
      for I in ${DRILL_I:-20e9}; do
        for d in ${DRILL_DX:-2.5e-6 1.67e-6 1.25e-6 0.833e-6}; do
          "$PY" tools/lbm/keyhole_drill_check.py run --dx "$d" --I "$I" --dtype "${USER_DTYPE:-float64}" --out "$DOUT" $DFLAG \
            || echo "drill: dx $d, I $I failed (exit $?)"
          "$PY" tools/lbm/keyhole_drill_check.py table --out "$DOUT" || true
        done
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
