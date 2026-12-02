#!/usr/bin/env bash
set -euo pipefail
root=${1:?results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
log="$root/e305_profile_opportunity/log"
mkdir -p "$log"
export root exp py log
printf '%s\n' 10 11 12 13 14 | xargs -P 2 -n 1 bash -c '
    exec nice -n 19 "$py" -u "$exp/profile_space.py" "$root" --seed "$1" > "$log/s$1.log" 2>&1
' _
exec nice -n 19 "$py" -u "$exp/profile_space.py" "$root"
