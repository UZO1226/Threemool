#!/usr/bin/env bash
set -eu
sample=${1:?Provide the e272 output folder}
out=${2:?Provide the e273 output folder}
r=/home/jio/fcsrl_src/results
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
exp=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$out/log"
for seed in 10 11 12 13 14; do
    for stage in learn evaluate; do
        nice -n 19 "$py" "$exp/occupancy.py" "$stage" "$sample" "$out" "$seed" >"$out/log/${stage}_$seed.log" 2>&1
    done
done
"$py" "$exp/report.py" "$sample" "$out"
