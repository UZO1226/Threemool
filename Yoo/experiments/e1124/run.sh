#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" replay_cross.py A 0 --smoke
"$py" replay_cross.py B 0 --smoke
for family in A B; do
    printf '%s\n' 0 198 1 2 3 4 5 6 | xargs -P4 -n1 "$py" replay_cross.py "$family"
done
"$py" assess.py
