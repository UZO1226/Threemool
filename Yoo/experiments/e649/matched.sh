#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
shift
here=$(dirname "$0")
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
if [ "$#" -gt 0 ]; then
    nice -n 19 "$runner" "$here/random_duration.py" "$root" "$@"
    exit
fi
for group in '11 10' '12 13' '14'; do
    jobs=()
    for seed in $group; do
        nice -n 19 "$runner" "$here/random_duration.py" "$root" --seed "$seed" &
        jobs+=($!)
    done
    failed=0
    for job in "${jobs[@]}"; do
        wait "$job" || failed=1
    done
    if (( failed )); then exit 1; fi
done
nice -n 19 "$runner" "$here/random_duration.py" "$root"
