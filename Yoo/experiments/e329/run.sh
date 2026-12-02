#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
phase=${2:-historical}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
case "$phase" in
    historical) stages='fit check' ;;
    development) stages='early late' ;;
    *) exit 2 ;;
esac
log="$root/e329_repeat_transfer/log"
mkdir -p "$log"
for seed in 10 11 12 13 14; do
    for stage in $stages; do
        nice -n 19 "$py" -u "$exp/transfer.py" "$root" "$stage" --seed "$seed" > "$log/${stage}_s${seed}.log" 2>&1
    done
done
nice -n 19 "$py" -u "$exp/transfer.py" "$root" "$phase"
if [[ "$phase" == historical ]]; then
    if "$py" - "$root/e329_repeat_transfer/historical_by_seed.csv" <<'PY'
import csv
import sys
with open(sys.argv[1]) as f:
    passed=sum(r["all_periods"]=="True" for r in csv.DictReader(f) if r["method"]=="rule002")
raise SystemExit(0 if passed>=4 else 1)
PY
    then
        exec bash "$exp/run.sh" "$root" development
    fi
fi
