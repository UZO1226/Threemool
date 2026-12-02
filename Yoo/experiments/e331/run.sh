#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
phase=${2:-all}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
log="$root/e331_crossed_transfer/log"
mkdir -p "$log"
case "$phase" in
    all) nice -n 19 "$py" -u "$exp/crossed.py" "$root" feedback > "$log/feedback.log" 2>&1 ;;
    fcsrl) ;;
    *) exit 2 ;;
esac
for seed in 10 11 12 13 14; do
    nice -n 19 "$py" -u "$exp/crossed.py" "$root" fcsrl --seed "$seed" > "$log/s$seed.log" 2>&1
done
nice -n 19 "$py" -u "$exp/crossed.py" "$root" report
