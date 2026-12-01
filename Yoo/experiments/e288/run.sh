#!/usr/bin/env bash
set -euo pipefail
r=${1:?results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
nice -n 19 "$py" -u "$exp/run_allocation.py" "$r" 10 --probe
mkdir -p "$r/e288_profile_allocation/log"
run_seed() {
    local seed=$1
    nice -n 19 "$py" -u "$exp/run_allocation.py" "$r" "$seed" &&
        nice -n 19 "$py" -u "$exp/score_allocation.py" "$r" --seed "$seed"
}
export r exp py
export -f run_seed
printf '%s\n' 10 11 12 13 14 | xargs -P "${YOO_ALLOCATION_JOBS:-2}" -n 1 bash -c '
    run_seed "$1" > "$r/e288_profile_allocation/log/seed_$1.log" 2>&1
' _
nice -n 19 "$py" -u "$exp/score_allocation.py" "$r"
