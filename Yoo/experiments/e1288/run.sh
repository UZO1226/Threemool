#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="../e30:../../code/wwtp:/home/jio/fcsrl_src/FCSRL"
exec /home/jio/fcsrl_src/.venv/bin/python "$@"
