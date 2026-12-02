#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
phase=${2:?fixed or learned}
case "$phase" in fixed|learned) ;; *) exit 2;; esac
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
log="$root/e325_overnight/log"
mkdir -p "$log"
export root exp py log phase
printf '%s\n' 10 11 12 13 14 | xargs -P 1 -n 1 bash -c '
    exec nice -n 19 "$py" -u "$exp/overnight.py" "$root" "$phase" --seed "$1" > "$log/${phase}_s$1.log" 2>&1
' _
if [ "$phase" = learned ]; then
    exec nice -n 19 "$py" -u "$exp/overnight.py" "$root" report
fi
