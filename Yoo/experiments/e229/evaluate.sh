#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
root=/home/jio/fcsrl_src/results
r="$root/yoo-fcsrl-review-loop/round-0065"
mkdir -p "$r"
exec 9>"$r/eval.lock"
flock -n 9 || exit 32
printf '%s\n' raw refit | xargs -n 1 -P 2 "$py" Yoo/experiments/e229/evaluate.py
"$py" Yoo/experiments/e229/evaluate.py summary
