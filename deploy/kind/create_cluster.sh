#!/usr/bin/env bash
# Create the kind cluster from cluster.yaml with this project's absolute path filled in.
#   deploy/kind/create_cluster.sh
set -euo pipefail
project="$(cd "$(dirname "$0")/../.." && pwd)"
for d in models data/replays; do
  [ -d "$project/$d" ] || { echo "missing folder: $project/$d" >&2; exit 1; }
done
[ -f "$project/models/v16_s0_serving.pt" ] || {
  echo "models/v16_s0_serving.pt is missing; create it with: .venv/bin/python -m service.simcore.cli export" >&2; exit 1; }
config="$(mktemp)"
trap 'rm -f "$config"' EXIT
sed "s|__PROJECT__|$project|g" "$project/deploy/kind/cluster.yaml" > "$config"
kind create cluster --config "$config"
