#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" input_trial.py prepare
jobs() {
  for seed in {16..23}; do for mode in all nh4; do echo "$mode $seed"; done; done
}
jobs | xargs -P8 -n2 "$py" input_trial.py train
{ echo 'rule -1'; jobs; } | xargs -P8 -n2 "$py" input_trial.py evaluate
"$py" summarize.py
