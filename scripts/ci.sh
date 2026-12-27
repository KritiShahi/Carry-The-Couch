#!/usr/bin/env bash
# Every check of the project, in one command: `make ci`. It keeps going after a failure and ends with a summary.
#   exit 0  everything passed
#   exit 1  a check failed
#   exit 2  nothing failed, but some tests were skipped (usually because Docker is not running)
# PYTHON=python scripts/ci.sh uses another Python than .venv. CI_JOBS=2 changes the number of parallel test processes.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-.venv/bin/python}
JOBS=${CI_JOBS:-4}
CHART=deploy/helm/sim-platform
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
SUMMARY=()
FAILED=0
SKIPPED=0

# check NAME COMMAND...: run one check and remember how it ended
check() {
    local name=$1 start=$SECONDS result=ok
    shift
    printf '\n=== %s\n' "$name"
    "$@" || { result=FAILED; FAILED=1; }
    SUMMARY+=("$(printf '%-7s %-22s %4ss' "$result" "$name" $((SECONDS - start)))")
}

# tests REPORT ARGS...: run pytest and count its skipped tests
tests() {
    local report="$TMP/$1.xml" status=0 n
    shift
    "$PY" -m pytest -q -rs -p no:cacheprovider --junitxml="$report" "$@" || status=$?
    n=$("$PY" -c 'import sys, xml.etree.ElementTree as e
print(sum(int(s.get("skipped")) for s in e.parse(sys.argv[1]).iter("testsuite")))' "$report") || return 1
    SKIPPED=$((SKIPPED + n))
    return $status
}

lint() { "$PY" -m ruff check --no-cache service tests; }

# The service tests need the serving model, which git leaves out. An existing one is never overwritten.
model() {
    if [ -f models/v16_s0_serving.pt ]; then echo "models/v16_s0_serving.pt is there"
    else "$PY" -m service.simcore.cli export; fi
}

# One PyTorch thread per process, so the parallel processes don't compete for the same cores.
project_tests() { OMP_NUM_THREADS=1 tests project -n "$JOBS" --dist worksteal "${PROJECT[@]}"; }

# One process: these share one PostgreSQL, one Valkey and one Ray.
service_tests() { tests service "${SERVICE[@]}"; }

frontend() (
    cd frontend || exit 1
    # Reinstall only when the lock file changed since the last install.
    if [ ! node_modules/.package-lock.json -nt package-lock.json ]; then npm ci || exit 1; fi
    npm run lint && ../scripts/api_types.sh --check && npm test && npm run build
)

# The whole service in a real browser. Needs the page built by the check above.
browser_test() {
    (cd frontend && npx playwright install --only-shell chromium) || return 1     # does nothing if it is there already
    tests browser tests/test_page_browser.py
}

chart() {
    helm lint --strict "$CHART" || return 1
    helm template couch "$CHART" >"$TMP/plain.yaml" || return 1
    helm template couch "$CHART" --api-versions monitoring.coreos.com/v1 >"$TMP/monitoring.yaml" || return 1
    # The monitors may only appear on a cluster that has Prometheus, or `make deploy` fails without it.
    if grep -qE '^kind: (Service|Pod)Monitor' "$TMP/plain.yaml"; then
        echo "the chart renders monitors without Prometheus"; return 1
    fi
    grep -qE '^kind: ServiceMonitor' "$TMP/monitoring.yaml" || { echo "the chart renders no monitors"; return 1; }
    echo "rendered: $(grep -c '^kind:' "$TMP/plain.yaml") objects, $(grep -c '^kind:' "$TMP/monitoring.yaml") with monitoring"
}

missing=0
for tool in node npm helm; do
    command -v "$tool" >/dev/null || { echo "$tool is not installed"; missing=1; }
done
"$PY" -c 'import pytest, ruff, xdist, ray, fastapi, testcontainers' || {
    echo "Python packages are missing: $PY -m pip install -r requirements.txt -r requirements-service.txt"; missing=1; }
[ $missing = 0 ] || exit 1

PROJECT=()
SERVICE=()
for f in tests/test_*.py; do
    case $f in
        tests/test_page_browser.py) ;;      # its own check, after the page is built
        tests/test_service_*|tests/test_simcore.py) SERVICE+=("$f") ;;
        *) PROJECT+=("$f") ;;
    esac
done

check "lint" lint
check "serving model" model
check "project tests" project_tests
check "service tests" service_tests
check "frontend" frontend
check "browser test" browser_test
check "chart" chart

printf '\n=== Summary\n'
printf '%s\n' "${SUMMARY[@]}"
if [ $FAILED = 1 ]; then echo "CI FAILED"; exit 1; fi
if [ $SKIPPED -gt 0 ]; then
    echo "CI INCOMPLETE: $SKIPPED tests were skipped (reasons above). Is Docker running?"
    exit 2
fi
echo "CI PASSED"
