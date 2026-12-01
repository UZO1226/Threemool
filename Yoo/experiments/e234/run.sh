#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
r=/home/jio/fcsrl_src/results/yoo-fcsrl-review-loop/round-0070
exec 9>"$r/run.lock"
flock -n 9 || exit 32
script=Yoo/experiments/e234/run.py
"$py" "$script" prepare
for job in train evaluate; do
    for seed in {8..15}; do
        for arm in full frozen ppo; do echo "$arm $seed"; done
    done | xargs -P 4 -n 2 "$py" "$script" "$job"
done
