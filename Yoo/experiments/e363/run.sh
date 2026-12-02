#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
shift
seeds=("$@")
if (( ${#seeds[@]} == 0 )); then seeds=(10 11 12 13 14); fi
for seed in "${seeds[@]}"; do
    nice -n 19 "$py" -u "$exp/recovery_only.py" "$root" "$seed"
done
