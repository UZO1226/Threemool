#!/usr/bin/env bash
set -eu
source_dir=${1:?Provide the e272 results folder}
out=${2:?Provide the e276 output folder}
r=/home/jio/fcsrl_src/results
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
exp=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$out/log"
for seed in 10 11 12 13 14; do
    nice -n 19 "$py" -u "$exp/branches.py" "$source_dir" "$out" "$seed" >"$out/log/branches_$seed.log" 2>&1
    nice -n 19 "$py" -u "$exp/replay_states.py" "$r" "$out" "$seed" >"$out/log/replay_$seed.log" 2>&1
    for stage in learn evaluate; do
        nice -n 19 "$py" -u "$exp/update_pair.py" "$stage" "$source_dir" "$out" "$seed" >"$out/log/${stage}_$seed.log" 2>&1
    done
done
"$py" "$exp/report.py" "$source_dir" "$out"
