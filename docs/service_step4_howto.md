# Simulation service: running everything in containers (Phase 1 Step 4)

Step 4 of [production_plan_simulation_quick.md](production_plan_simulation_quick.md). One command starts the whole
service from [compose.yaml](../compose.yaml).

| Container | Image | What it does |
|---|---|---|
| `postgres` | `postgres:17` | jobs and the queue |
| `valkey` | `valkey/valkey:8` | live frames |
| `ray-head` | `couch-ray-sim` ([Dockerfile](../service/dispatcher/Dockerfile)) | runs the simulations, one CPU each |
| `dispatcher` | `couch-ray-sim` | moves jobs from the queue to Ray; joins Ray with 0 CPUs, so it never runs a simulation |
| `api` | `couch-api` ([Dockerfile](../service/api/Dockerfile)) | FastAPI, without torch or Ray |
| `frontend` | `couch-frontend` ([Dockerfile](../frontend/Dockerfile)) | nginx: the page, and `/api` forwarded to the API |

Only the page is reachable from the Mac, at http://localhost:8080. `models/` is mounted read-only at `/data/models`,
and replays are written to `data/replays/` as before.

## Before the first start

- Stop the API and the dispatcher if they run in a terminal (Ctrl-C). Otherwise two dispatchers share the queue.
- `models/v16_s0_serving.pt` must exist. If not: `.venv/bin/python -m service.simcore.cli export`.
- The images need several GB of disk. Ray's base image alone is about 0.9 GB to download.

## Run it

```bash
docker compose up --build -d
```

```bash
docker compose ps
```

```bash
docker compose logs -f dispatcher
```

It is ready when the log says `dispatcher ... ready: up to 4 jobs at once`. Then open http://localhost:8080.

## The Phase 1 check

Start a run in the browser, then submit five more while it plays. All must end as `succeeded`.

```bash
for i in 1 2 3 4 5; do curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost:8080/api/jobs -H 'content-type: application/json' -d '{"layout":4,"team_size":8,"episodes":10}'; done
```

```bash
curl -s 'localhost:8080/api/jobs?limit=6' | python3 -c 'import sys,json; [print(j["id"][:8], j["status"], j["error"] or "") for j in json.load(sys.stdin)["jobs"]]'
```

## Stop it

```bash
docker compose down
```

This keeps the jobs and the replays. `docker compose down -v` would delete the job database.

## Settings

- **Simulations at once:** `SIM_CPUS=6 docker compose up -d` (default 4). Leave a few CPUs for the other containers.
- **Other settings:** the variables in [service_step2_howto.md](service_step2_howto.md#settings-environment-variables)
  go under `environment:` of the `dispatcher` or the `api`.
- **After a code change:** run `docker compose up --build -d` again. Only the changed layers are rebuilt.
- **Developing without containers:** [compose.dev.yaml](../compose.dev.yaml) still starts only PostgreSQL and Valkey. It
  uses the same database volume, so run `docker compose down` before switching.
