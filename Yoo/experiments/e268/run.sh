#!/usr/bin/env bash
set -eu
previous=${1:?Provide the completed PCA study directory}
out=${2:?Provide the PLS study output directory}
root=/home/jio/fcsrl_src/results
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
exp=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$out/log"
nice -n 19 "$py" "$exp/water_head.py" probe "$previous" "$out" 10
for stage in learn evaluate; do
    seq 10 14 | xargs -P2 -I{} bash -c '
        nice -n 15 "$1" "$2/water_head.py" "$3" "$4" "$5" "$6" >"$5/log/${3}_s$6.log" 2>&1
    ' _ "$py" "$exp" "$stage" "$previous" "$out" '{}'
done
"$py" "$exp/water_head.py" report "$previous" "$out"
