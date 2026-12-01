#!/usr/bin/env bash
set -eu
previous=${1:?Provide the e264 output directory}
out=${2:?Provide the e265 output directory}
exp=$(cd "$(dirname "$0")" && pwd)
root=/home/jio/fcsrl_src/results
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$out/log"
"$py" "$exp/poll.py" check "$previous" "$out"
for stage in learn evaluate; do
    case "$stage" in
        learn) finished=weights.csv ;;
        evaluate) finished=metrics.csv ;;
    esac
    for seed in 10 11 12 13 14; do
        if test -s "$out/s$seed/$finished"; then continue; fi
        if test "$stage" = learn && ! test -s "$previous/s$seed/$finished"; then
            # A live upstream job may be supplied when running the two designs together.
            while test -n "${E264_RUN_PID:-}" && kill -0 "$E264_RUN_PID" 2>/dev/null && ! test -s "$previous/s$seed/$finished"; do
                sleep 30
            done
            test -s "$previous/s$seed/$finished" || { echo "Missing e264 output for $stage, seed $seed" >&2; exit 1; }
        fi
        nice -n 19 "$py" "$exp/poll.py" "$stage" "$previous" "$out" "$seed" >"$out/log/${stage}_s$seed.log" 2>&1
    done
done
for seed in 10 11 12 13 14; do
    while test -n "${E264_RUN_PID:-}" && kill -0 "$E264_RUN_PID" 2>/dev/null && ! test -s "$previous/s$seed/metrics.csv"; do
        sleep 30
    done
    test -s "$previous/s$seed/metrics.csv"
done
"$py" "$exp/poll.py" report "$previous" "$out"
"$py" "$exp/audit.py" "$out"
