#!/usr/bin/env bash
set -eu
exp_root=${1:?supply the results directory}
exp_py=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
exp_here=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$exp_root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
run_seed() {
    nice -n 19 "$exp_py" -u "$exp_here/branches.py" "$exp_root" "$1" &&
    nice -n 19 "$exp_py" -u "$exp_here/price.py" "$exp_root" --seed "$1"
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
nice -n 19 "$exp_py" "$exp_here/price.py" "$exp_root"
