#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" sweep.py train 24401 --smoke
for split in train held; do seq 24401 24408 | xargs -P8 -n1 "$py" sweep.py "$split"; done
"$py" report.py select
for split in dev_raw dev_refit; do seq 24401 24408 | xargs -P8 -n1 "$py" sweep.py "$split"; done
"$py" report.py summarize
