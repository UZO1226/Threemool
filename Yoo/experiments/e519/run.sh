#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
here=$(dirname "$0")
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
for seed in 10 11 12 13 14; do
    nice -n 19 "$runner" -u "$here/../e506/extend_history.py" "$root" --seed "$seed"
    bash "$here/run_one.sh" "$root" --seed "$seed"
    nice -n 19 "$runner" -u "$here/bound.py" "$root" --seed "$seed"
done
"$runner" "$here/bound.py" "$root"
