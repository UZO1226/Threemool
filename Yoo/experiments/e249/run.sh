#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
for draw in -1 {24401..24408}; do
    for world in raw refit; do
        for split in train dev; do echo "$world $split $draw"; done
    done
done | xargs -P8 -n3 "$py" data.py
for seed in {0..7}; do
    for world in raw refit; do echo "$world $seed"; done
done | xargs -P8 -n2 "$py" probe.py
"$py" report.py
"$py" effects.py
