#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
here=$(dirname "$0")
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
bash "$here/run.sh" "$root" --seed 11 --pilot
for seed in 10 12; do
    bash "$here/run.sh" "$root" --seed "$seed" &
    worker=$!
    other=$((seed+1))
    status=0
    bash "$here/run.sh" "$root" --seed "$other" || status=$?
    wait "$worker" || status=$?
    if [ "$status" -ne 0 ]; then exit "$status"; fi
done
bash "$here/run.sh" "$root" --seed 14
"$runner" "$here/report.py" "$root"
