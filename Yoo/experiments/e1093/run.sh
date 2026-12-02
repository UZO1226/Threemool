#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
workers=${JOBS:-1}
"$py" five_inputs.py 0 --smoke
seq 0 15 | xargs -P "$workers" -n1 "$py" five_inputs.py
for c in held dev_raw; do
    seq 24401 24408 | xargs -P "$workers" -n1 "$py" evaluate_five.py bank "$c"
done
for c in held dev_raw dev_refit; do
    seq 0 15 | xargs -P "$workers" -n1 "$py" evaluate_five.py policy "$c"
done
"$py" report.py
