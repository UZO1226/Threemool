#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" lookahead.py train 0
printf '%s\n' 198 1 2 3 4 5 6 | xargs -P4 -n1 "$py" lookahead.py train
"$py" lookahead.py cutoffs
seq 113101 113108 | xargs -P4 -n1 "$py" lookahead.py eval
"$py" assess.py
