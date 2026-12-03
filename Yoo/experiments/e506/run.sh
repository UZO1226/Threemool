#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
here=$(dirname "$0")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
run_seed() {
    nice -n 19 "$runner" -u "$here/extend_history.py" "$root" --seed "$1" || return 1
    if [[ "$1" == 10 ]]; then
        nice -n 19 "$runner" -u "$here/rescue.py" "$root" --seed "$1" --pilot || return 1
    fi
    nice -n 19 "$runner" -u "$here/rescue.py" "$root" --seed "$1"
}
for group in '10 11' '12 13' '14'; do
    pids=()
    for seed in $group; do run_seed "$seed" & pids+=("$!"); done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if (( failed )); then exit 1; fi
done
"$runner" "$here/rescue.py" "$root"
"$runner" "$here/verify_results.py" "$root"
