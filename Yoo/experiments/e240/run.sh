#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
for arm in neutral rule03 rule05 rule10 rule20; do echo "$arm -1"; done | xargs -P4 -n2 "$py" replay.py
for seed in {8..15}; do for arm in full frozen; do echo "$arm $seed"; done; done | xargs -P4 -n2 "$py" replay.py
"$py" report.py
