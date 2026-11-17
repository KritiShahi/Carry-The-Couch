#!/usr/bin/env bash
# Re-run a training run from its saved resolved config: scripts/reproduce.sh <run_id>
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_ID="$1"
SRC="runs/${RUN_ID}/config.json"
[ -f "$SRC" ] || { echo "no such run: $SRC"; exit 1; }
TMP="$(mktemp)"
.venv/bin/python -c "import json,sys; json.dump(json.load(open('$SRC'))['config'], open('$TMP','w'))"
.venv/bin/python -m src.training.train --config "$TMP" --run_id "${RUN_ID}_repro"
