#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
seed=${2:?policy seed}
stage=${3:?fit, check, early or late}
exp=$(cd "$(dirname "$0")" && pwd)
out="$root/e296_terminal_value"
source_dir="$root/e293_initial_state_scenarios/s$seed/$stage"
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
case "$seed" in 10|11|12|13|14) ;; *) exit 2 ;; esac
case "$stage" in fit|check|early|late) ;; *) exit 2 ;; esac
for world in raw refit; do
    while [[ ! -f "$out/s$seed/models/$world/external.npz" || ! -f "$source_dir/$world/current_start.npz" ]]; do
        sleep 15
    done
done
# Share one additional operating worker. Waiting for input files uses no worker slot.
exec 9>"$out/.stage_worker.lock"
flock 9
nice -n 19 "$py" -u "$exp/run_terminal.py" "$root" "$seed" --stages "$stage"
nice -n 19 "$py" -u "$exp/stage_outcomes.py" "$root" "$seed" "$stage"
if [[ "$stage" == fit || "$stage" == check ]]; then
    nice -n 19 "$py" -u "$exp/schedule_loss.py" "$root" "$seed" "$stage"
fi
