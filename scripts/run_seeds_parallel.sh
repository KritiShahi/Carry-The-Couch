#!/usr/bin/env bash
# Train several seeds at the same time, one process per seed.
#   scripts/run_seeds_parallel.sh [config] [seeds...]
#   e.g. scripts/run_seeds_parallel.sh configs/mappo_l1l2.json 0 1 2
# Each seed writes runs/<run_name>_s<seed>/ and checkpoints/<run_name>_s<seed>/, with its stdout in
# runs/<run_name>_s<seed>/train.log. Set "num_threads" in the config so that
# (number of seeds x num_threads) <= CPU cores (this machine: 10 cores -> 3 seeds x 3 threads).
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/mappo_l1l2.json}"
shift || true
if [ $# -gt 0 ]; then SEEDS=("$@"); else SEEDS=(0 1 2); fi
RUN_NAME="$(.venv/bin/python -c "import json; print(json.load(open('$CONFIG'))['run_name'])")"

pids=()
for s in "${SEEDS[@]}"; do
  run_id="${RUN_NAME}_s${s}"
  mkdir -p "runs/${run_id}"
  echo "starting seed ${s} -> runs/${run_id}/train.log"
  .venv/bin/python -u -m src.training.train --config "$CONFIG" --seed "$s" --run_id "$run_id" \
      > "runs/${run_id}/train.log" 2>&1 &
  pids+=($!)
done

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "seed ${SEEDS[$i]} finished"; else echo "seed ${SEEDS[$i]} FAILED"; status=1; fi
done
exit $status
