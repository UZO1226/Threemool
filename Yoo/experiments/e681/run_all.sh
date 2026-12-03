#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
here=$(dirname "$0")
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
bash "$here/run.sh" "$root" --seed 11 --pilot
seq 10 14 | xargs -n 1 -P 3 bash "$here/run.sh" "$root" --seed
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
nice -n 19 "$runner" -u "$here/report.py" "$root"
