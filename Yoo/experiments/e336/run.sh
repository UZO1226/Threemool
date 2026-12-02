#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
shift
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$root/e336_state_crossover/log"
if [[ $# == 0 ]]; then set -- 10 11 12 13 14; fi
for seed in "$@"; do
    nice -n 19 "$py" -u "$exp/crossover.py" "$root" --seed "$seed" > "$root/e336_state_crossover/log/s$seed.log" 2>&1
done
