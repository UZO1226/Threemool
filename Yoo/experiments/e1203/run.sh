#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps
cd "$(dirname "$0")"
/home/jio/fcsrl_src/.venv-skl191/bin/python forecast.py
