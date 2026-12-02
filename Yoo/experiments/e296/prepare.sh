#!/usr/bin/env bash
set -euo pipefail
r=${1:?results root}
shift
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
if (($# == 0)); then set -- 10 11 12 13 14; fi
for seed in "$@"; do
    nice -n 19 "$py" -u "$exp/branches.py" "$r" "$seed" --probe
    nice -n 19 "$py" -u "$exp/verify_value.py" "$r" "$seed"
    nice -n 19 "$py" -u "$exp/branches.py" "$r" "$seed"
    nice -n 19 "$py" -u "$exp/terminal_value.py" "$r" "$seed"
done
