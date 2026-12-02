#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" evaluate_actions.py 0 dev_raw --smoke
for cond in dev_raw dev_refit held; do
    seq 0 15 | xargs -P "${JOBS:-1}" -I@ "$py" evaluate_actions.py @ "$cond"
done
"$py" report.py
