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
"$py" - "$root/e317_portfolio/bound_verdict.csv" <<'PYCHECK'
import sys
import pandas as pd
bounds = pd.read_csv(sys.argv[1])
assert sorted(bounds.seed) == list(range(10, 15)) and bounds.positive.eq(True).sum() >= 4
PYCHECK
nice -n 19 "$py" "$exp/verify_router.py"
log="$root/e317_portfolio/log"
mkdir -p "$log"
export root stages py exp phase log
printf '%s\n' 10 11 12 13 14 | xargs -P 2 -n 1 bash -c '
  set -e
  for stage in $stages; do
    nice -n 19 "$py" -u "$exp/run_router.py" "$root" operate --stage "$stage" --seed "$1"
  done > "$log/${phase}_s$1.log" 2>&1
' _
nice -n 19 "$py" -u "$exp/run_router.py" "$root" "$report"
