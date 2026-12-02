#!/usr/bin/env bash
# Run with the pinned e252 environment and cached DARROW source artifacts.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
parallel_jobs=${JOBS:-1}
"$py" category_train.py 0 --smoke
seq 0 15 | xargs -P "$parallel_jobs" -n1 "$py" category_train.py
"$py" measure.py decode
for split in held dev_raw dev_refit; do
    seq 24401 24408 | xargs -P "$parallel_jobs" -n1 "$py" measure.py bank "$split"
    "$py" measure.py scores "$split"
done
"$py" measure.py report
