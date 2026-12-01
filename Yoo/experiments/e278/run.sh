#!/usr/bin/env bash
set -euo pipefail
source_dir=${1:?e272 results folder}
prior=${2:?e277 results folder}
out=${3:?e278 output folder}
seeds=(10 11 12 13 14)
if [[ $# == 4 ]]; then
    case "$4" in 10|11|12|13|14) seeds=("$4");; *) exit 2;; esac
fi
r=/home/jio/fcsrl_src/results
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
exp=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$out/log"
for seed in "${seeds[@]}"; do
    nice -n 19 "$py" -u "$exp/search.py" "$source_dir" "$prior" "$out" "$seed" >>"$out/log/search_$seed.log" 2>&1
    nice -n 19 "$py" -u "$exp/report.py" "$prior" "$out" --seed "$seed"
done
if [[ $# == 3 ]]; then
    nice -n 19 "$py" -u "$exp/report.py" "$prior" "$out"
fi
