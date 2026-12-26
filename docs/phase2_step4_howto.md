# Phase 2 Step 4: all checks in one command

Step 4 of Phase 2 in [production_plan_simulation_quick.md](production_plan_simulation_quick.md). `make ci` runs every
check of the project on this Mac. It doesn't touch the kind cluster.

| Check | What it does |
|---|---|
| lint | `ruff` on `service/` and `tests/`: unused imports and variables, undefined names. No style rules ([ruff.toml](../ruff.toml)) |
| serving model | Creates `models/v16_s0_serving.pt` if it is missing. An existing one is never overwritten |
| project tests | Bodies, layouts, physics and training, on 4 processes |
| service tests | Simulation core, API, job store and dispatcher. They start their own PostgreSQL and Valkey containers and remove them afterwards |
| frontend | ESLint, page types up to date with the API, playback tests, type check and build |
| browser test | The whole service in a real browser: submit a job, see it move, see the result. Starts its own containers and Ray |
| chart | `helm lint`, then renders the chart with and without monitoring |

It keeps going after a failure and ends with a summary:

| Last line | Exit code | Meaning |
|---|---|---|
| `CI PASSED` | 0 | Everything ran and passed |
| `CI FAILED` | 1 | The summary shows which check. Its messages are further up |
| `CI INCOMPLETE` | 2 | Nothing failed, but some tests were skipped, usually because Docker is off |

The script is [scripts/ci.sh](../scripts/ci.sh).

GitHub runs the same checks on every pull request ([ci.yml](../.github/workflows/ci.yml)). Publishing the images is not
included yet.

## 0. Before you start

- Docker is running. If memory is short, pause the cluster first:
  `docker stop couch-control-plane couch-worker couch-worker2`.
- Node 24 or newer (`node -v`).
- The project's Python packages are up to date. This adds `ruff` and `pytest-xdist`:

```bash
.venv/bin/pip install -r requirements-service.txt
```

To record the run as proof (type `exit` at the end):

```bash
script -t 0 docs/proof/phase2_step4_$(date +%Y-%m-%d).log
```

## 1. Checks

**Check 1: everything passes.** Takes about 3 minutes, plus the database and dispatcher tests. Expect seven lines with
`ok`, then `CI PASSED`.

```bash
make ci
```

**Check 2: a mistake is caught.** Add a file with an unused import, run the checks, then remove the file:

```bash
echo "import json" > service/planted_mistake.py
```

```bash
make ci
```

```bash
rm service/planted_mistake.py
```

Expect `FAILED  lint` and `CI FAILED`. The other checks still run.

**Check 3: a fresh copy installs.** `setup_env.sh` used to stop at an invalid line in `requirements.txt`. This tries it
in a new folder, which needs about 1 GB until you delete it:

```bash
mkdir -p /tmp/couch-fresh && cp requirements.txt setup_env.sh /tmp/couch-fresh/ && (cd /tmp/couch-fresh && ./setup_env.sh)
```

Expect `=== Environment Setup Complete ===` with a version for each package. Then:

```bash
rm -r /tmp/couch-fresh
```

**Check 4: all three images build.** The first build can take several minutes and a few GB (`df -h /`). It doesn't
change the images already in the cluster.

```bash
make ci-images
```

**Step 4 is done when all four checks pass.** Type `exit` to end the recording.

## If something fails

| You see | Likely cause |
|---|---|
| `Python packages are missing` | Run the `pip install` command it prints |
| `CI INCOMPLETE` | Docker is off, or was still starting: start it and run `make ci` again |
| `FAILED  serving model` | `checkpoints/mappo_mix_v16_s0/latest.pt` is missing |
| `FAILED  service tests` while the cluster is running | Possibly not enough memory: pause the cluster (section 0) and try again |
| The Mac slows down | Use fewer processes: `CI_JOBS=2 make ci` |
