#!/usr/bin/env bash
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
root=${RESULTS_ROOT:-/home/jio/fcsrl_src/results}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"${PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}" "$dir/experiment.py" --inputs "$root/e1098/daily.npz" --output "$root/e1099" "$@"
