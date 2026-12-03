#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" mixture.py calibrate
"$py" mixture.py evaluate
"$py" verify.py
