#!/usr/bin/env bash
set -euo pipefail
r=${1:?results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
out=$r/e283_water_feedback
mkdir -p "$out/log"
nice -n 19 "$py" -u "$exp/feedback.py" "$r" 10 --probe
for seed in 10 11 12 13 14; do
    nice -n 19 "$py" -u "$exp/feedback.py" "$r" "$seed"
done
nice -n 19 "$py" -u "$exp/summary.py" "$r"
nice -n 19 "$py" -u "$exp/reference_balance.py" "$r" "$out/reference_balance.csv"
