#!/usr/bin/env bash
set -euo pipefail
r=${1:?Results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
out=$r/e281_flow_memory
mkdir -p "$out/log"
nice -n 19 "$py" "$exp/report.py" "$out" --toy
if [[ ${2:-} == probe ]]; then
    nice -n 19 "$py" -u "$exp/memory.py" "$out" 10 --probe
    exit
fi
seeds=(10 11 12 13 14)
if [[ $# == 2 ]]; then
    case "$2" in 10|11|12|13|14) seeds=("$2");; *) exit 2;; esac
fi
for seed in "${seeds[@]}"; do
    nice -n 19 "$py" -u "$exp/memory.py" "$out" "$seed" >>"$out/log/run_$seed.log" 2>&1
    nice -n 19 "$py" -u "$exp/report.py" "$out" --seed "$seed"
done
if [[ $# == 1 ]]; then
    nice -n 19 "$py" "$exp/report.py" "$out"
fi
