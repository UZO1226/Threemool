#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" allocation.py smoke
printf '%s\n' held dev_raw | xargs -P2 -n1 "$py" allocation.py
"$py" allocation.py report
