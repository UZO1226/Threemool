#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
shift
here=$(dirname "$0")
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${1:-} == policy ]]; then
    shift
    exec nice -n 19 "$runner" "$here/replan.py" "$root" "$@"
fi
if (( $# )); then
    exec nice -n 19 "$runner" "$here/history.py" "$root" "$@"
fi
for seed in 10 11 12 13 14; do
    for world in raw refit; do
        nice -n 19 "$runner" "$here/history.py" "$root" --seed "$seed" --world "$world"
    done
    nice -n 19 "$runner" "$here/replan.py" "$root" --seed "$seed"
done
"$runner" "$here/replan.py" "$root"
