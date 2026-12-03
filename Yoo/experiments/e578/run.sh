#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
exec "${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}" "$(dirname "$0")/attribution.py" "$root" "${@:2}"
