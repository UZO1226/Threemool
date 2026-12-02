#!/usr/bin/env bash
set -eu
results=${1:?supply the results directory}
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
here=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
run_seed() {
    nice -n 19 "$runner" -u "$here/collect.py" "$results" "$1" &&
    nice -n 19 "$runner" -u "$here/evaluate.py" "$results" --seed "$1"
}
for group in '10 11' '12 13' '14'; do
    workers=()
    for seed in $group; do
        run_seed "$seed" &
        workers+=("$!")
    done
    failed=0
    for worker in "${workers[@]}"; do
        wait "$worker" || failed=1
    done
    if (( failed )); then exit 1; fi
done
nice -n 19 "$runner" "$here/evaluate.py" "$results"
