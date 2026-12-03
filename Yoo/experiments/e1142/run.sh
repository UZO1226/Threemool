#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
case "${1:-all}" in
    calibrate|evaluate) "$py" calibration_source.py "$1" ;;
    all) "$py" calibration_source.py calibrate && "$py" calibration_source.py evaluate ;;
    *) exit 2 ;;
esac
