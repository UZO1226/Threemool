#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
phase=${2:?probe, historical or development}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
case "$phase" in
    probe) exec nice -n 19 "$py" -u "$exp/verify_weights.py" --root "$root" ;;
    historical) stages="fit check" ;;
    development) stages="early late" ;;
    *) exit 2 ;;
esac
log="$root/e298_decision_weights/log"
mkdir -p "$log"
export stages py exp root log phase
printf '%s\n' 10 11 12 13 14 | xargs -P 2 -n 1 bash -c '
    set -e
    for stage in $stages; do
        nice -n 19 "$py" -u "$exp/run_days.py" "$root" "$stage" "$1"
    done > "$log/${phase}_s$1.log" 2>&1
' _
if [[ "$phase" == historical ]]; then
    exec nice -n 19 "$py" -u "$exp/results.py" "$root" --historical
fi
exec nice -n 19 "$py" -u "$exp/results.py" "$root"
