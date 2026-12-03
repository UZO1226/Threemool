#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" smooth.py --smoke
seq 0 7 | xargs -P4 -n1 "$py" smooth.py
"$py" score.py
