#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" history_probe.py
"$py" report.py
