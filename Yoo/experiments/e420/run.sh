#!/usr/bin/env bash
set -eu
results=${1:?supply the results directory}
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
here=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
for seed in 10 11 12 13 14; do
    nice -n 19 "$runner" -u "$here/controller.py" "$results" --seed "$seed"
done
nice -n 19 "$runner" "$here/controller.py" "$results"
nice -n 19 "$runner" "$here/verify_replays.py" "$results"
