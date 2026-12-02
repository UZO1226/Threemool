#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
script=$(dirname "$0")/oracle.py
for seed in 10 11 12 13 14; do
    while ! test -s "$root/e449_projected_flow_costs/s$seed/cost_error.csv"; do
        if test -z "${E449_RUNNER_PID:-}" || ! kill -0 "$E449_RUNNER_PID"; then
            echo "Missing e449 results for seed $seed" >&2
            exit 1
        fi
        sleep 5
    done
    nice -n 19 "$runner" "$script" "$root" --seed "$seed"
done
"$runner" "$script" "$root"
