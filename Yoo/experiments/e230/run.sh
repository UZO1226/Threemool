#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
r=/home/jio/fcsrl_src/results/yoo-fcsrl-review-loop/round-0066
mkdir -p "$r"
exec 9>"$r/run.lock"
flock -n 9 || exit 32
script=Yoo/experiments/e230/comparison.py
"$py" "$script" prepare
for stage in train assess; do
    seq 0 3 | xargs -n 1 -P 4 "$py" "$script" "$stage"
done
