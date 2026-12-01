#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
r=/home/jio/fcsrl_src/results/yoo-fcsrl-review-loop/round-0067
mkdir -p "$r"
exec 9>"$r/run.lock"
flock -n 9 || exit 32
for split in dev train; do
    for w in raw refit; do
        for mode in feedback record; do echo "$w $split $mode"; done
    done
done | xargs -n 3 -P 4 "$py" Yoo/experiments/e231/replay.py
