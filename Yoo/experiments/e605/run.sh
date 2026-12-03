#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
shift
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
exec nice -n 19 "${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}" "$(dirname "$0")/neighbors.py" "$root" "$@"
