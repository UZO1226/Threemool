#!/usr/bin/env bash
set -euo pipefail
r=${1:?results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$r/e295_three_hour_inflow/log"
nice -n 19 "$py" -u "$exp/score_update.py" "$r" --probe
export r exp py
printf '%s\n' 10 11 12 13 14 | xargs -P 5 -n 1 bash -c '
    set -e
    { nice -n 19 "$py" -u "$exp/inflow_update.py" "$r" "$1" --wait
      nice -n 19 "$py" -u "$exp/score_update.py" "$r" --seed "$1" --wait
    } > "$r/e295_three_hour_inflow/log/seed_$1.log" 2>&1
' _
nice -n 19 "$py" -u "$exp/score_update.py" "$r"
