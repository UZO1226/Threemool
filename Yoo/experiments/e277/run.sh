#!/usr/bin/env bash
set -eu
source_dir=${1:?Provide the e272 results folder}
paired=${2:?Provide the e276 results folder}
out=${3:?Provide the e277 results folder}
upstream_pid=${4:-}
exp=$(cd "$(dirname "$0")" && pwd)
r=/home/jio/fcsrl_src/results
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$out/log"
wait_for_input() {
    while ! test -s "$1"; do
        if test -z "$upstream_pid" || ! kill -0 "$upstream_pid" 2>/dev/null; then
            echo "Waiting for the e276 input $1 requires a live upstream process." >&2
            return 1
        fi
        sleep 15
    done
}
seeds=(10 11 12 13 14)
if test "$#" -ge 5; then
    case "$5" in 10|11|12|13|14) seeds=("$5");; *) exit 2;; esac
fi
for seed in "${seeds[@]}"; do
    if test -s "$out/s$seed/metrics.csv"; then continue; fi
    wait_for_input "$paired/s$seed/fit.npz"
    if ! test -s "$out/s$seed/fit.npz"; then
        nice -n 19 "$py" -u "$exp/fit.py" fit "$source_dir" "$paired" "$out" "$seed" >"$out/log/fit_$seed.log" 2>&1
    fi
    wait_for_input "$paired/s$seed/remaining/direction.npz"
    nice -n 19 "$py" -u "$exp/fit.py" learn "$source_dir" "$paired" "$out" "$seed" >"$out/log/learn_$seed.log" 2>&1
    wait_for_input "$paired/s$seed/metrics.csv"
    nice -n 19 "$py" -u "$exp/fit.py" evaluate "$source_dir" "$paired" "$out" "$seed" >"$out/log/evaluate_$seed.log" 2>&1
    echo "seed $seed evaluated"
done
if test "${#seeds[@]}" -eq 5; then
    "$py" "$exp/report.py" "$source_dir" "$paired" "$out"
fi
