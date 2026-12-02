#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
if ! test -s /home/jio/fcsrl_src/results/e1112/train.npz; then "$py" paired_data.py; fi
seq 0 31 | xargs -P8 -n1 "$py" supervised.py
"$py" report.py
