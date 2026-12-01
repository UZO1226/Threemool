#!/usr/bin/env bash
set -euo pipefail
r=${1:?Results root}
exp=$(cd "$(dirname "$0")" && pwd)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
for world in raw refit; do
    nice -n 19 "$py" -u "$exp/prepare.py" "$r" "$world"
done
for phase in historical development; do
    stages=(fit check)
    if [[ "$phase" == development ]]; then stages=(early late); fi
    for seed in 13 10; do
        for world in raw refit; do
            nice -n 19 "$py" -u "$exp/response.py" "$r" "$seed" "$world" --stages "${stages[@]}"
        done
    done
done
nice -n 19 "$py" -u "$exp/summarize.py" "$r"
nice -n 19 "$py" -u "$exp/focal.py" "$r"
