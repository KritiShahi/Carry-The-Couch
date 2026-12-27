#!/usr/bin/env bash
# Write frontend/src/api-types.ts from the API's own description (FastAPI's OpenAPI schema).
#   scripts/api_types.sh           after changing a model or endpoint of the API
#   scripts/api_types.sh --check   fail if the file is out of date (part of `make ci`)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-.venv/bin/python}
OUT=frontend/src/api-types.ts
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

"$PY" -c 'import json; from service.api.app import create_app; print(json.dumps(create_app(migrate=False).openapi()))' >"$TMP/openapi.json"
frontend/node_modules/.bin/openapi-typescript "$TMP/openapi.json" -o "$TMP/api-types.ts" >"$TMP/log" 2>&1 || { cat "$TMP/log"; exit 1; }

if [ "${1:-}" = --check ]; then
    diff -u "$OUT" "$TMP/api-types.ts" || { echo "$OUT is out of date: run scripts/api_types.sh"; exit 1; }
    echo "$OUT matches the API"
else
    cp "$TMP/api-types.ts" "$OUT"
    echo "wrote $OUT"
fi
