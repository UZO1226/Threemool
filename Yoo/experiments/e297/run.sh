#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
log="$root/e297_schedule_difference/log"
mkdir -p "$log"
nice -n 19 "$py" -u "$exp/pair_fit.py" "$root" 10 --probe > "$log/probe.log" 2>&1
nice -n 19 "$py" -u "$exp/verify_first.py" "$root" >> "$log/probe.log" 2>&1
export root exp py log
printf '%s\n' 10 11 12 13 14 | xargs -P 2 -n 1 bash -c '
    set -e
    seed=$1
    {
        nice -n 19 "$py" -u "$exp/pair_fit.py" "$root" "$seed"
        nice -n 19 "$py" -u "$exp/verify_objective.py" "$root" "$seed"
        for stage in fit check; do
            nice -n 19 "$py" -u "$exp/run_pair.py" "$root" "$seed" "$stage"
        done
    } > "$log/seed_$seed.log" 2>&1
' _
nice -n 19 "$py" -u "$exp/historical_results.py" "$root"
