#!/usr/bin/env bash
set -euo pipefail
r=${1:?results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
nice -n 19 "$py" -u "$exp/reference_input.py" "$r" 10 --probe
for seed in 10 11 12 13 14; do
    nice -n 19 "$py" -u "$exp/reference_input.py" "$r" "$seed"
    nice -n 19 "$py" -u "$exp/summary_reference.py" "$r" --seed "$seed"
done
nice -n 19 "$py" -u "$exp/summary_reference.py" "$r"
