# Simulation service: running Phase 1 Step 2 (API, queue and Ray, with the I1 reliability features)

Step 2 of [production_plan_simulation_quick.md](production_plan_simulation_quick.md), built together with stage I1
(leases, retries, time limits, cancellation, expiry, migrations, warm actors, replays). The contracts are in
[service/contracts.md](../service/contracts.md).

## What is where

| Path | What |
|---|---|
| `service/api/app.py` | FastAPI: `POST /jobs`, `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, `WS /jobs/{id}/stream`, `/healthz`, `/readyz`, `/metrics` |
| `service/dispatcher/main.py` | Dispatcher: claims jobs, runs them on warm actors, leases, retries, limits, started events |
| `service/dispatcher/actor.py` | `SimulationActor` (Ray, 1 CPU) |
| `service/dispatcher/executor.py` | What the actor does for one job: Valkey messages, keys, replay file, cancel checks |
| `service/jobstore.py` | All SQL for the queue and job states |
| `service/migrations/` | Alembic migrations (`python -m service.migrate`) |
| `service/settings.py` | Settings from environment variables |
| `compose.dev.yaml` | PostgreSQL and Valkey for local development |

## Run it

```bash
.venv/bin/pip install -r requirements-service.txt
```

```bash
docker compose -f compose.dev.yaml up -d
```

```bash
.venv/bin/uvicorn service.api.app:app --port 8000
```

```bash
.venv/bin/python -m service.dispatcher.main
```

Submit a job, then watch it:

```bash
curl -s -X POST localhost:8000/jobs -H 'content-type: application/json' -d '{"layout":4,"team_size":8,"episodes":10}'
```

```bash
curl -s localhost:8000/jobs/<id>
```

```bash
docker compose -f compose.dev.yaml exec valkey valkey-cli PSUBSCRIBE 'job:*'
```

Stop with Ctrl-C (the dispatcher hands its jobs back to the queue), then
`docker compose -f compose.dev.yaml down`.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `postgresql://sim:sim@localhost:5432/sim` | PostgreSQL |
| `VALKEY_URL` | `redis://localhost:6379/0` | Valkey |
| `RAY_ADDRESS` | empty: start a local Ray | Ray cluster to join |
| `SIM_DATA_DIR` | `./data` | replays go to `replays/` under it |
| `SIM_MAX_QUEUE` | 100 | queued jobs before `POST /jobs` answers 429 |
| `SIM_QUEUE_EXPIRY_S` | 600 | queued longer → `expired` |
| `SIM_START_TIMEOUT_S` | 120 | `starting` longer → `failed` |
| `SIM_JOB_TIME_LIMIT_S` | 600 | `running` longer → `failed` |
| `SIM_MAX_ATTEMPTS` | 3 | first try + 2 retries after a crash |
| `SIM_HEARTBEAT_S` / `SIM_LEASE_S` | 10 / 60 | lease renewal and expiry |
| `SIM_MAX_CONCURRENT` | 0: the CPUs in the Ray cluster | jobs at once per dispatcher |
| `SIM_WARM_POOL` | 2 | idle actors kept loaded |
| `SIM_EVENT_GRACE_S` | 2 | how long to wait for a late started event before failing the job |
| `SIM_KEY_TTL_S` | 3600 | how long Valkey keeps start/result/progress keys |
| `SIM_DISPATCHER_METRICS_PORT` | 9101 | dispatcher `/metrics` |

## Tests

```bash
.venv/bin/python -m pytest -q tests/test_service_executor.py tests/test_service_jobstore.py tests/test_service_api.py tests/test_service_dispatcher.py
```

The executor tests need only the serving model. The others start throwaway PostgreSQL and Valkey containers with
Testcontainers and are skipped when Docker is not running. `test_service_dispatcher.py` also starts a local Ray
and takes about a minute.
