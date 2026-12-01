#!/usr/bin/env bash
set -euo pipefail
r=${1:?results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$r/e293_initial_state_scenarios/log"
nice -n 19 "$py" "$exp/verify_inputs.py" "$r/e139/main/prefix108/prepared/data.pkl"
nice -n 19 "$py" -u "$exp/run_scenarios.py" "$r" 10 --probe
export r exp py
printf '%s\n' 10 11 12 13 14 | xargs -P "${YOO_SCENARIO_JOBS:-3}" -n 1 bash -c '
    set -e
    { nice -n 19 "$py" -u "$exp/run_scenarios.py" "$r" "$1"
      nice -n 19 "$py" -u "$exp/score_scenarios.py" "$r" --seed "$1"
    } > "$r/e293_initial_state_scenarios/log/seed_$1.log" 2>&1
' _
nice -n 19 "$py" -u "$exp/score_scenarios.py" "$r"
