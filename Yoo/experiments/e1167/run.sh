#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" recal.py freeze
"$py" recal.py 113101
seq 113102 113108 | xargs -P4 -n1 "$py" recal.py
"$py" report_cal.py
"$py" verify.py
