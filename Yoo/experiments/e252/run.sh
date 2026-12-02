#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" trial.py prepare
"$py" trial.py smoke
"$py" evaluate.py smoke
seq 0 15 | xargs -n1 -P12 "$py" trial.py
seq 0 15 | xargs -n1 -P6 "$py" evaluate.py
"$py" evaluate.py report
seq 24401 24408 | xargs -n1 -P3 "$py" category.py
"$py" category.py report
