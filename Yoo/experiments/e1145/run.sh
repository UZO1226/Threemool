#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
case "${1:-all}" in
  smoke) "$py" forecast.py smoke ;;
  calibrate) printf '%s\n' 0 198 1 2 3 4 5 6 | xargs -P8 -n1 "$py" forecast.py calibrate && "$py" forecast.py thresholds ;;
  replay) seq 113101 113108 | xargs -P8 -n1 "$py" forecast.py evaluate ;;
  assess) "$py" summarize.py ;;
  all) bash run.sh smoke && bash run.sh calibrate && bash run.sh replay && bash run.sh assess ;;
  *) exit 2 ;;
esac
