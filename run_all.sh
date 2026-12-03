#!/usr/bin/env bash
set -uo pipefail
cd ~/TPMSsuite
export PYTHON=~/TPMSsuite/.venv/bin/python
# T6 powder k2 finished 2026-12-03 08:40; only validate remains. JOBS=1: a ckpt resume can peak >100 GB host RAM.
JOBS=1 WINDOW=1 bash tools/lbm/run_closed_keyhole_gpu.sh validate 2>&1 | tee validate.log
echo ALL_DONE
