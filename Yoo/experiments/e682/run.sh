#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
shift
here=$(dirname "$0")
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
nice -n 19 "$runner" -u "$here/route.py" "$root" "$@"
if [ "$#" -eq 0 ]; then
    nice -n 19 "$runner" -u "$here/verify.py" "$root"
    nice -n 19 "$runner" -u "$here/recovery_bound.py" "$root"
    nice -n 19 "$runner" -u "$here/first_change.py" "$root"
fi
