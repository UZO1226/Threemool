#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" compare_rules.py select
for world in raw refit; do
    for draw in {24401..24408}; do echo "$world $draw"; done
done | xargs -P8 -n2 "$py" compare_rules.py replay
"$py" compare_rules.py report
