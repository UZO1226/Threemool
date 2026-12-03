#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" placebo.py calibrate
for group in {0..4}; do for fit in {113101..113108}; do echo "$group $fit"; done; done | xargs -P8 -n2 "$py" placebo.py
"$py" summarize.py
"$py" schedule_summary.py
