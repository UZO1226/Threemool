#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
for fold in 0 1 2; do for seed in 0 198 {1..6}; do echo "$fold $seed"; done; done | xargs -P8 -n2 "$py" excluded.py train
"$py" excluded.py thresholds
for fold in 0 1 2; do for seed in {113101..113108}; do echo "$fold $seed"; done; done | xargs -P8 -n2 "$py" excluded.py eval
"$py" report_excluded.py
