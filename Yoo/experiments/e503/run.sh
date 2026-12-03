#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
script=$(dirname "$0")/delivery.py
for group in '10 11' '12 13' '14'; do
    pids=()
    for seed in $group; do
        nice -n 19 "$runner" -u "$script" "$root" --seed "$seed" &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if (( failed )); then exit 1; fi
done
"$runner" "$script" "$root"
"$runner" "$(dirname "$0")/verify_results.py" "$root"
