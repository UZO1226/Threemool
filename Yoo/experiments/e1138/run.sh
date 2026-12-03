#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
case "${1:-all}" in
  all|freeze) "$py" recalibrate.py freeze ;;
  eval) ;;
  *) exit 2 ;;
esac
if [[ "${1:-all}" != freeze ]]; then
  "$py" recalibrate.py eval 113101
  seq 113102 113108 | xargs -P7 -n1 "$py" recalibrate.py eval
  "$py" assess.py
fi
