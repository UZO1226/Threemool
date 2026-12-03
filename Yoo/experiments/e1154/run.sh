#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
for fold in 0 1 2; do
    for fit in {113101..113108}; do echo "$fold $fit"; done
done | xargs -n2 -P8 "$py" neutral.py
"$py" ranks.py
