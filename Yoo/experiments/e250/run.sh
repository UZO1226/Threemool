#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" policies.py smoke
seq 0 15 | xargs -n1 -P8 "$py" policies.py train
"$py" policies.py select
for draw in -1 {24401..24408}; do
    for world in raw refit; do echo "$world $draw"; done
done | xargs -n2 -P8 "$py" policies.py evaluate
"$py" policies.py report
