#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
log="$root/e327_consecutive/log"
mkdir -p "$log"
for seed in 10 11 12 13 14; do
    for stage in fit check; do
        nice -n 19 "$py" -u "$exp/consecutive.py" "$root" "$stage" --seed "$seed" > "$log/${stage}_s${seed}.log" 2>&1
    done
done
nice -n 19 "$py" -u "$exp/consecutive.py" "$root" report
