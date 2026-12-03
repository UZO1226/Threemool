#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
case "${1:-all}" in
    train|all)
        (cd /home/jio/fcsrl_src/results/e1135 && sha256sum -c "$OLDPWD/../e1135/raw.sha256")
        printf '%s\n' 0 198 1 2 3 4 5 6 | xargs -P8 -n1 "$py" inflow.py train
        "$py" inflow.py freeze ;;
    eval) ;;
    *) exit 2 ;;
esac
if [[ "${1:-all}" != train ]]; then
    seq 113101 113108 | xargs -P8 -n1 "$py" inflow.py eval
    "$py" assess.py
fi
