#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
script=$(dirname "$0")/matched.py
for seed in 10 11 12 13 14; do
    while ! test -s "$root/e441_revise_after_first_flow/s$seed/choices.csv"; do
        if test -z "${E441_RUNNER_PID:-}" || ! kill -0 "$E441_RUNNER_PID"; then
            echo "Missing e441 trajectories for seed $seed" >&2
            exit 1
        fi
        sleep 8
    done
    nice -n 19 "$runner" "$script" "$root" --seed "$seed"
done
"$runner" "$script" "$root"
