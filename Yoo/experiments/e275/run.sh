#!/usr/bin/env bash
set -eu
stage=${1:?Choose shadow, learn, or evaluate}
source_dir=${2:?Provide the e272 output folder}
out=${3:?Provide the e275 output folder}
r=/home/jio/fcsrl_src/results
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
exp=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$out/log"
case "$stage" in
    shadow) cmd=("$py" "$exp/shadow.py") ;;
    learn|evaluate) cmd=("$py" "$exp/update_score.py" "$stage") ;;
    *) exit 2 ;;
esac
for seed in 10 11 12 13 14; do
    nice -n 19 "${cmd[@]}" "$source_dir" "$out" "$seed" >"$out/log/${stage}_$seed.log" 2>&1
done
if test "$stage" = evaluate; then
    "$py" "$exp/report.py" "$source_dir" "$out"
fi
