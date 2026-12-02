#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
script=$(dirname "$0")/repair.py
for seed in 10 11 12 13 14; do
    while ! test -s "$root/e444_two_sensor_flow/s$seed/choices.csv"; do
        if test -z "${E444_RUNNER_PID:-}" || ! kill -0 "$E444_RUNNER_PID"; then
            echo "Missing e444 trajectories for seed $seed" >&2
            exit 1
        fi
        sleep 8
    done
    nice -n 19 "$runner" "$script" "$root" --seed "$seed"
done
"$runner" "$script" "$root"
