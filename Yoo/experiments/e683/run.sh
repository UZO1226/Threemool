#!/usr/bin/env bash
set -eu
root=${1:?supply the results directory}
shift
here=$(dirname "$0")
runner=${EXPERIMENT_PYTHON:-/home/jio/fcsrl_src/.venv-skl191/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
    --live) shift; exec nice -n 19 "$runner" -u "$here/live.py" "$root" "$@" ;;
    --check-information) shift; exec nice -n 19 "$runner" -u "$here/check_information.py" "$root" "$@" ;;
esac
nice -n 19 "$runner" -u "$here/retrain.py" "$root" "$@"
if [ "$#" -eq 0 ]; then
    nice -n 19 "$runner" -u "$here/live.py" "$root" --mode requested
    nice -n 19 "$runner" -u "$here/../e682/recovery_bound.py" "$root" --decisions-dir "$here"
fi
