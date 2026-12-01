#!/usr/bin/env bash
set -eu
out=${1:?Provide the e264 output directory}
exp=$(cd "$(dirname "$0")" && pwd)
root=/home/jio/fcsrl_src/results
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
mkdir -p "$out/log"
"$py" "$exp/head.py" probe "$out" 10
for stage in learn evaluate; do
    seq 10 14 | xargs -P2 -I{} bash -c '
        set -eu
        stage=$1
        seed=$2
        out=$3
        case "$stage" in
            learn) finished=weights.csv ;;
            evaluate) finished=metrics.csv ;;
        esac
        if test -s "$out/s$seed/$finished"; then exit 0; fi
        nice -n 15 "$4" "$5/head.py" "$stage" "$out" "$seed" >"$out/log/${stage}_s$seed.log" 2>&1
    ' _ "$stage" '{}' "$out" "$py" "$exp"
done
"$py" "$exp/report.py" "$out"
