#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
run_set() {
 for draw in "$@"; do
   for w in raw refit; do for s in train dev; do echo "$w $s $draw"; done; done
 done | xargs -P6 -n3 "$py" planner.py
}
run_set -1
passed=$("$py" report.py clean)
echo "clean $passed/4"
if (( passed >= 3 )); then
 run_set {24401..24408}
 "$py" report.py jitter
fi
