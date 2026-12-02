#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" compensation.py prepare
for rule in neutral rule03 rule20; do echo "$rule -1"; done | xargs -P3 -n2 "$py" compensation.py eval
jobs() {
  for seed in {24..31}; do for arm in allow cut; do echo "$arm $seed"; done; done
}
jobs | xargs -P8 -n2 "$py" compensation.py train
jobs | xargs -P8 -n2 "$py" compensation.py eval
"$py" summarize.py
