#!/usr/bin/env bash
set -euo pipefail
r=${1:?results root}
shift
if (($# == 0)); then set -- fit check early late; fi
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export r exp py
for stage in "$@"; do
    nice -n 19 "$py" -u "$exp/forecast_audit.py" "$r" --stage "$stage" --wait
    seeds=(10 11 12 13 14)
    nice -n 19 "$py" -u "$exp/proposed_schedules.py" "$r" "$stage" "${seeds[@]}"
    nice -n 19 "$py" -u "$exp/proposed_schedules.py" "$r" "$stage" "${seeds[@]}" --report
    nice -n 19 "$py" -u "$exp/period_proposals.py" "$r" "$stage" "${seeds[@]}"
    export stage
    printf '%s\n' 10 11 12 13 14 | xargs -P 2 -n1 bash -c '
        exec nice -n 19 "$py" -u "$exp/replay_air_forecast.py" "$r" --seed "$1" --stage "$stage"
    ' _
    nice -n 19 "$py" -u "$exp/report_air_forecast.py" "$r" --stage "$stage"
done
