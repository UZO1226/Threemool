#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" masked_policy.py 0 --smoke
seq 0 15 | xargs -P16 -n1 "$py" masked_policy.py
for split in held dev_raw dev_refit; do
    seq 0 15 | xargs -P16 -I@ "$py" evaluate.py @ "$split"
done
"$py" report.py
