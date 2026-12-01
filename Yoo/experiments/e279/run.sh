#!/usr/bin/env bash
set -euo pipefail
r=${1:?Results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
pool=$r/e278_whole_policy
out=$r/e279_combined
mkdir -p "$out/log"
seeds=(10 11 12 13 14)
if [[ $# == 2 ]]; then
    case "$2" in 10|11|12|13|14) seeds=("$2");; *) exit 2;; esac
fi
for seed in "${seeds[@]}"; do
    nice -n 19 "$py" -u "$exp/synthesis.py" "$r/e272_actor_gradient" "$pool" "$r/e277_mean" "$out" "$seed" >>"$out/log/run_$seed.log" 2>&1
    nice -n 19 "$py" -u "$exp/audit.py" "$pool" "$out" --seed "$seed"
done
if [[ $# == 1 ]]; then
    nice -n 19 "$py" "$exp/audit.py" "$pool" "$out"
fi
