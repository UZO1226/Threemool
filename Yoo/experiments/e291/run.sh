#!/usr/bin/env bash
set -euo pipefail
r=${1:?results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$r/e291_common_schedule/log"
nice -n 19 "$py" -u "$exp/run_common.py" "$r" 10 --phase probe
run_seed() {
    local phase=$1 seed=$2
    nice -n 19 "$py" -u "$exp/run_common.py" "$r" "$seed" --phase "$phase" --wait
}
export -f run_seed
export r exp py
for phase in causal full; do
    printf '%s\n' 10 11 12 13 14 | xargs -P "${YOO_COMMON_JOBS:-2}" -n 1 bash -c '
        run_seed "$1" "$2" > "$r/e291_common_schedule/log/${1}_${2}.log" 2>&1
    ' _ "$phase"
done
nice -n 19 "$py" -u "$exp/verify_common.py" "$r"
