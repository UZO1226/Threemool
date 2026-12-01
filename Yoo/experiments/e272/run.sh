#!/usr/bin/env bash
set -eu
out=${1:?Provide the e272 output folder}
r=/home/jio/fcsrl_src/results
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
exp=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$out/log"
"$py" "$exp/update.py" toy "$out" 10
seq 10 14 | xargs -P2 -I{} bash -c '
    set -eu
    py=$1
    exp=$2
    out=$3
    seed=$4
    for stage in learn evaluate; do
        nice -n 19 "$py" "$exp/update.py" "$stage" "$out" "$seed" >"$out/log/${stage}_$seed.log" 2>&1
    done
' _ "$py" "$exp" "$out" '{}'
"$py" "$exp/report.py" "$out"
