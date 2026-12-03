#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" carry.py 0
printf '%s\n' 198 1 2 3 4 5 6 | xargs -P4 -n1 "$py" carry.py
"$py" report.py
"$py" verify.py
