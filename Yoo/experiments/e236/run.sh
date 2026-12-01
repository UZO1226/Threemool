#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
for world in raw refit; do
  for rule in neutral low03x08 low03x09 low05x08 low05x09 high05x09; do echo "$world $rule"; done
done | xargs -n2 -P4 "$py" rules.py
"$py" summarize.py
