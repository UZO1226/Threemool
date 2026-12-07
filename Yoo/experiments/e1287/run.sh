#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
if [[ "$1" == prepare_inputs.py ]]; then
    export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
    exec /home/jio/fcsrl_src/.venv-skl191/bin/python "$@"
fi
export PYTHONPATH="../e30:../../code/wwtp:/home/jio/fcsrl_src/FCSRL"
exec /home/jio/fcsrl_src/.venv/bin/python "$@"
