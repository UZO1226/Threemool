#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
shift
here=$(dirname "$0")
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${1:-} == first-bound ]]; then
    shift
    exec nice -n 19 "$runner" "$here/first_bound.py" "$root" "$@"
fi
if (( $# )); then
    exec nice -n 19 "$runner" "$here/splits.py" "$root" "$@"
fi
for seed in 10 11 12 13 14; do
    nice -n 19 "$runner" "$here/splits.py" "$root" --seed "$seed"
    nice -n 19 "$runner" "$here/first_bound.py" "$root" "$seed"
done
"$runner" "$here/first_bound.py" "$root"
"$runner" "$here/splits.py" "$root"
