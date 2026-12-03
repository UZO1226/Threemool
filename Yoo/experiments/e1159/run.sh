#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" resolution.py calibrate
for group in 3 4; do
    for fit in {113101..113108}; do echo "$group $fit"; done
done | xargs -P4 -n2 "$py" resolution.py run
"$py" resolution.py report
"$py" resolution.py verify
