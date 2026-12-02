#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" flow_cost.py prepare
"$py" flow_cost.py smoke
seq 0 15 | xargs -P16 -n1 "$py" flow_cost.py
for seed in {0..15}; do
    for world in raw refit; do echo "$seed $world"; done
done | xargs -P12 -n2 "$py" measure.py
"$py" measure.py report
