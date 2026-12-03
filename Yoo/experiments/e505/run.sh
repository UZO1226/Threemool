#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
nice -n 19 "$runner" -u "$(dirname "$0")/capacity.py" "$root" "${@:2}"
if [[ "$#" == 1 ]]; then
    "$runner" "$(dirname "$0")/verify_witness.py" "$root"
fi
