#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
case "${1:-all}" in
  smoke) "$py" controls.py 113101 --smoke ;;
  controls) seq 113101 113108 | xargs -P4 -n1 "$py" controls.py ;;
  evaluate) "$py" evaluate.py ;;
  all) bash run.sh smoke && bash run.sh controls && bash run.sh evaluate ;;
  *) exit 2 ;;
esac
