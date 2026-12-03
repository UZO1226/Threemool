#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" allocate.py --smoke
"$py" allocate.py
