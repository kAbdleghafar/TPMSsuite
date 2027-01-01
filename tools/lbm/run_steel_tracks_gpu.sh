#!/usr/bin/env bash
# Single 316L tracks with the free-surface flow solver, on a CUDA GPU.
#
#   bash tools/lbm/run_steel_tracks_gpu.sh            # all five, in this order; finished ones are skipped
#   bash tools/lbm/run_steel_tracks_gpu.sh G200 N04   # only these
#
# G150, G200, G250: the laser settings of the printed gyroids of Carraturo et al. (SSRN 7540141): 1.2 m/s, 46 um spot,
#   48 um of 10-45 um powder. They give the track width the heat-only printer has to match.
# N04, N06: measured tracks on a bare plate (data/ss316l_bare_tracks.json, 100 um spot). They test the steel properties:
#   measured width and depth 94 x 61 um and 98 x 104 um.
set -eu
cd "$(dirname "$0")/../.."
OUT=${OUT:-steel_tracks}
PYTHON=${PYTHON:-python}
for t in ${*:-G200 N04 G250 N06 G150}; do
  case $t in
    G150|G200|G250) set -- --P "${t#G}" --v 1.2 --r0 23e-6 --layer 48e-6 --dx 4.8e-6 --d-min 10e-6 --d-max 45e-6 ;;
    N04) set -- --bare --P 260 --v 1.47 --r0 50e-6 --length 600e-6 ;;
    N06) set -- --bare --P 440 --v 1.47 --r0 50e-6 --length 600e-6 --plate 200e-6 ;;
    *) echo "unknown track $t" >&2; exit 1 ;;
  esac
  if [ -f "$OUT/$t/wall.json" ]; then echo "$t is done"; continue; fi
  echo "== $t"
  "$PYTHON" tools/lbm/wall_lbm.py --props ss316l --layers 1 "$@" --out "$OUT/$t"
done
