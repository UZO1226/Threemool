#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" crossed.py A 0 --smoke
for seed in 0 198 1 2 3 4 5 6; do
    for variant in A B; do echo "$variant $seed"; done
done | xargs -P6 -n2 "$py" crossed.py
"$py" report.py
