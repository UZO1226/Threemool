#!/usr/bin/env bash
set -eu
out=${1:?Provide the e272 output folder}
r=/home/jio/fcsrl_src/results
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
exp=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$out/log"
nice -n 19 "$py" "$exp/score_samples.py" probe "$out" 10
seq 10 14 | xargs -P2 -I{} bash -c '
    set -eu
    nice -n 15 "$1" "$2/score_samples.py" collect "$3" "$4" >"$3/log/sample_$4.log" 2>&1
' _ "$py" "$exp" "$out" '{}'
