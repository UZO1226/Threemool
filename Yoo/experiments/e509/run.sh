#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
here=$(dirname "$0")
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
for seed in 10 11 12 13 14; do
    bash "$here/run_one.sh" "$root" --seed "$seed"
done
bash "$here/run_one.sh" "$root"
OPENBLAS_NUM_THREADS=1 "$runner" "$here/verify_results.py" "$root"
