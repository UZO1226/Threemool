#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
phase=${2:?historical or development}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
case "$phase" in
  historical) stages="fit check"; report=historical ;;
  development) stages="early late"; report=all ;;
  *) exit 2 ;;
esac
log="$root/e326_joint_horizons/log"
mkdir -p "$log"
export root stages py exp phase log
printf '%s\n' 10 11 12 13 14 | xargs -P 2 -n 1 bash -c '
  set -e
  if [ "$phase" = historical ]; then
    nice -n 19 "$py" -u "$exp/training.py" "$root" --seed "$1" > "$log/training_s$1.log" 2>&1
  fi
  for stage in $stages; do
    nice -n 19 "$py" -u "$exp/control_horizons.py" "$root" operate --stage "$stage" --seed "$1"
  done > "$log/${phase}_s$1.log" 2>&1
' _
nice -n 19 "$py" -u "$exp/control_horizons.py" "$root" "$report"
