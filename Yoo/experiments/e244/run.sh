#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
for world in raw refit; do
  for phase in 0 1 -1; do
    for gate in 1 0; do echo "$world $gate $phase"; done
  done
done | xargs -P6 -n3 "$py" timing.py
"$py" report.py
