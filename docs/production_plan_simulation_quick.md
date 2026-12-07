# Carry the Couch: Simulation-as-a-Service, Quick-Start Plan

This is a reordered version of [production_plan_simulation_service.md](production_plan_simulation_service.md), arranged to get results quickly:

- **Phases 1 and 2** build a thin version of every layer. At the end of Phase 2 the system is deployed on kind with KubeRay, monitored and load-tested.
- **Improvement stages I1–I7** then cover everything else from the full plan's Phases 0–10, one stage at a time. Each stage leaves the system working.

The stack and the target architecture are the same as in the full plan.

| Layer | Choice |
|---|---|
| Frontend | React + TypeScript + Vite |
| Visualization | HTML Canvas + WebSockets |
| Backend | FastAPI + Python |
| Simulation | VMAS + PyTorch + trained MAPPO policy (v16) |
| Distributed execution | Ray Core |
| Kubernetes | kind + KubeRay |
| Job store and queue | PostgreSQL |
| Live state channel | Valkey Pub/Sub |
| Replay and model storage | Local files on a mounted directory |
| Containers | Docker Engine (or compatible) |
| Deployment | Helm + GitHub Actions |
| Load testing | k6 (open-source CLI) |
| Monitoring | Prometheus + Grafana |

```mermaid
flowchart LR
  UI[React + Canvas] --> GW[Gateway]
  GW --> FE[frontend]
  GW --> API[FastAPI]
  API -- insert job --> PG[(PostgreSQL)]
  DISP[dispatcher] -- claim job --> PG
  DISP -- start actor --> W[SimulationActor<br/>Ray workers]
  W -- frames --> VK[(Valkey Pub/Sub)]
  VK --> API -- WebSocket --> UI
  W -- results --> PG
  W -- replays --> FS[[/data mount]]
  K6[k6] --> GW
  MON[Prometheus + Grafana] -. scrape .-> API & DISP & W
```

## Stages at a glance

| Stage | Result |
|---|---|
| **Phase 1** | Whole system working locally with Docker Compose |
| **Phase 2** | Same system on kind + KubeRay, monitored, load-tested, built by CI |
| I1 | Reliable jobs: retries, time limits, cancellation, schema migrations |
| I2 | Complete frontend: episode tiles, reconnect, tests |
| I3 | Platform hardening: secure images, PostgreSQL operator, HTTPS, network rules |
| I4 | Full observability: application metrics, dashboard, alerts, logs |
| I5 | Full CI/CD: chart tests, end-to-end test on kind, releases, rollback |
| I6 | Full load testing and capacity report |
| I7 | Production readiness: shutdown, backups, runbooks, objectives |

**Shortcuts in Phases 1–2,** each removed by a later stage:

| Shortcut in Phases 1–2 | Replaced in |
|---|---|
| Plain `schema.sql`, no migrations | I1 |
| No retries or time limits; a crashed job stays `running` | I1 |
| Single viewer page; reconnecting restarts the view | I2 |
| Images built only for the host CPU; default users | I3 |
| PostgreSQL and Valkey from plain images; plain HTTP; no network rules | I3 |
| One Grafana panel; no alerts | I4 |
| CI runs tests and builds images only | I5 |
| One k6 script | I6 |
| No backups or runbooks | I7 |

---

## Phase 1: Working system on your Mac

**Goal:** a user picks a layout, a team size and a number of episodes in the browser, and watches the run live to the result. Everything runs with Docker Compose.

### Step 1: simulation core and speed test

1. **Create the layout:**
   ```
   service/simcore/     SimulationRunner, policy loader, CLI
   service/api/         FastAPI app
   service/dispatcher/  dispatcher + SimulationActor
   frontend/            Vite + React + TypeScript
   compose.yaml
   ```
2. **Write `SimulationRunner`,** reusing the logic in `scripts/demo3d/record_episodes.py`:
   - Input: `(layout, team_size, episodes, seed)`.
   - Builds one batched VMAS environment with the official settings: 20 kg couch, solid walls, L3 corridor inset, 500 steps (1,000 on L2/L5), private noise σ = 0.05.
   - `run()` yields frame messages and returns the final result.
3. **Load the policy safely:** load v16 s0 once per process with `torch.load(..., weights_only=True)`, and log its fingerprint.
4. **Frame message:**
   ```
   {job_id, seq, t,
    frame: [couch x, y, θ, then x, y, θ per robot],
    episodes_done, successes}
   ```
   One "focus" episode is streamed in full; the others report only status.
5. **Speed test:** time steps per second at N = 2, 6 and 12, at batch sizes 10 and 50. Use the results to set:
   - **Episode limits:** for example 50 for N ≤ 6 and 20 for N > 6.
   - **Playback delay:** how long the browser buffers before playing.

**Check:** `python -m service.simcore.cli --layout 4 --team-size 8 --episodes 10` prints frames and a result.

### Step 2: API, queue and Ray

1. **PostgreSQL table** (`schema.sql`, run at start-up): `jobs(id, status, layout, team_size, episodes, seed, created_at, started_at, finished_at, result jsonb, error)`.
2. **FastAPI endpoints:**
   - `POST /jobs`: validates layout 1–5, team size 2–12 and the episode limit; inserts the job as `queued`.
   - `GET /jobs/{id}`: status and result.
   - `GET /healthz`.
   - `GET /metrics`: request count and queue length, via `prometheus-client`.
3. **Dispatcher** (one process, Ray driver):
   - Loops: claim one queued job with `SELECT … FOR UPDATE SKIP LOCKED LIMIT 1`, mark it `running`.
   - Starts `SimulationActor.options(num_cpus=1).remote(job)`.
   - When the actor finishes, writes the result and status.
4. **`SimulationActor`:** runs `SimulationRunner` and publishes every frame to Valkey channel `job:{id}`.
5. **WebSocket** `WS /jobs/{id}/stream`: subscribes to `job:{id}` and forwards frames.

**Check:** submit a job with curl, see it go `queued → running → succeeded`, and watch frames arrive with `valkey-cli SUBSCRIBE job:*`.

### Step 3: frontend

1. **One page** (Vite + React + TypeScript):
   - A form for layout, team size and episodes.
   - A status line.
   - A Canvas top-down view: arena, walls, couch, robots, goal. Geometry and colours come from the 3D demo's data.
2. **Playback:** buffer frames for the delay from the speed test, then play at 20 frames/s; show success count and result when done.

**Check:** in the browser, L4 with 8 robots and 10 episodes plays smoothly to the result.

### Step 4: containers and Compose

1. **Images:**
   - **`ray-sim`:** `rayproject/ray` with the pinned Ray version, plus CPU-only torch, VMAS and `service/`. Used for the dispatcher and Ray.
   - **`api`:** slim Python with FastAPI, asyncpg and Valkey client.
   - **`frontend`:** Vite build served by nginx.
2. **`compose.yaml`:** PostgreSQL, Valkey, Ray head, dispatcher, api and frontend. The checkpoint folder is mounted read-only at `/data/models`.

**Phase 1 is done when** `docker compose up` brings everything up, and five jobs submitted at once all finish while one of them is watched live.

---

## Phase 2: Kubernetes, monitoring, load test and CI

**Goal:** the same system running on a local multi-node Kubernetes cluster, with Ray scaling its workers, visible in Grafana and load-tested with k6.

### Step 1: kind and KubeRay

1. **Check images on Apple Silicon first.** Build the `ray-sim` image and run the CLI from Phase 1 in it, to catch any Arm problem with Ray or torch before anything else depends on it.
2. **`deploy/kind/cluster.yaml`:**
   - 1 control-plane node and 2 workers.
   - `extraMounts` mapping a host folder (for example `~/sim-data`) to `/data` on every node.
   - `extraPortMappings` for port 80.
3. **KubeRay operator:** install with its Helm chart.
4. **Load images:** `kind load docker-image` the three images.

### Step 2: Helm chart

`deploy/helm/sim-platform`, kept small:

| Template | Contents |
|---|---|
| PostgreSQL | StatefulSet from the official `postgres` image, a PVC, and a Secret for the password |
| Valkey | Deployment from the official `valkey` image |
| API and frontend | Deployments and Services with probes and resource requests |
| RayCluster | In-tree autoscaling on. Head with `num-cpus: 0`. Worker group with `minReplicas: 1` and `maxReplicas` sized to the kind workers. The `/data` hostPath is mounted. |
| Dispatcher | Deployment using the `ray-sim` image, connected to the RayCluster |
| Ingress | Traefik installed by Helm; routes `/` to the frontend and `/api` (with WebSocket) to the api |

Add a `Makefile` with `make cluster`, `make deploy` and `make destroy`.

**Check:** a job submitted at `http://localhost` streams live. Submitting several jobs makes Ray add a worker pod; it removes the pod once idle.

### Step 3: monitoring and the first load test

1. **Monitoring:**
   - Install `kube-prometheus-stack` with defaults.
   - Add a ServiceMonitor for the api's `/metrics` and a PodMonitor for Ray.
   - Import Ray's Grafana dashboards.
   - Add one panel for queue length, running jobs and time to first frame.
2. **k6** (`loadtest/smoke_and_load.js`):
   - Virtual users submit a small job (N = 2–4, 5 episodes), open its WebSocket, and wait for the result.
   - Ramp from 1 to 20 users over 10 minutes.
   - Thresholds: `http_req_failed < 1%`, time to first frame p95 under a target taken from the speed test.

**Check:** under k6 load, Grafana shows the queue growing, Ray adding workers, and jobs finishing.

### Step 4: CI

`.github/workflows/ci.yml`, run on every pull request and on main:
- **Tests:** ruff, the existing project tests, the Phase 1 simcore tests, and a frontend build.
- **Images:** build all three and push them to GitHub Container Registry on main, tagged with the commit SHA.
- **Chart:** `helm lint`.

**Phase 2 is done when:**
- `make cluster deploy` brings up the whole system from scratch.
- Ray adds worker pods under k6 load.
- Grafana shows queue length and time to first frame.
- CI passes on a pull request.

---

## Improvement stages

Each stage builds on Phases 1–2 and leaves the system working. The order puts the stages that protect results first. I3–I5 can be done in any order if needed.

### I1: Reliable jobs and clean contracts

*From the full plan: Phase 0 (contracts, ADRs) and the rest of Phases 2–3.*

1. **Contracts and decisions:**
   - Write `service/contracts.md` and the Pydantic models for the job request, frame and result.
   - Add the policy fingerprint and 95% confidence interval to the result.
   - Record short ADRs in `docs/adr/`: why Ray Core rather than Ray Serve, why PostgreSQL as the queue, why Pub/Sub, why kind.
2. **Schema migrations:**
   - Replace `schema.sql` with Alembic.
   - Add the `job_metrics` table, the `(status, created_at)` index, and the `attempts`, `worker_id` and `heartbeat_at` columns.
3. **Job states:** add `cancelled` and `expired` alongside `queued`, `running`, `succeeded` and `failed`.
4. **Leases and retries:**
   - Running jobs update `heartbeat_at`.
   - A job whose heartbeat is older than 60 s goes back to `queued`, up to 2 attempts, then `failed`.
   - Partial replay files are cleaned up.
5. **Limits:**
   - A time limit per job.
   - Jobs queued longer than X minutes become `expired`.
   - A global queue length limit (HTTP 429 when full).
   - Maximum concurrent jobs in the dispatcher.
6. **Cancellation:** `POST /jobs/{id}/cancel`; actors check for it between steps.
7. **Other API additions:** `GET /jobs?status=…`, `/readyz` (database and Valkey reachable), and a warm pool of actors to cut start-up time.
8. **Replays:** write each job's replay to `/data/replays/{id}.msgpack.zst`.
9. **Tests:**
   - **Simulation core:** determinism (same seed, same frames) and frame shape.
   - **Queue:** two claimers racing for one job (Testcontainers PostgreSQL).
   - **API:** tests with pytest and httpx.

**Done when:**
- Killing a worker pod mid-job leads to a retry.
- Cancelling stops a job within a second.
- A dispatcher restart loses no jobs.

### I2: Complete frontend

*From the full plan: the rest of Phase 4.*

1. **Episode tiles:**
   - Green for success, red for failure, grey for running.
   - Clicking a tile (`POST /jobs/{id}/focus`) switches which episode streams in full.
2. **Job list and results:**
   - A job list with status and queue position.
   - A final results panel.
   - Limits read from `GET /config`.
3. **Reconnect:**
   - On connect, the WebSocket sends the job's current status from PostgreSQL, then live frames.
   - The server sends a ping every 15 s and closes idle connections.
   - Note: Pub/Sub keeps no history, so a late viewer starts from "now". If rewinding is needed, switch to Valkey Streams; the message format stays the same.
4. **Quality:**
   - An API client generated from FastAPI's OpenAPI schema.
   - ESLint and Vitest.
   - One Playwright end-to-end test: submit, see frames, see the result.

**Done when:** reconnecting mid-run resumes the live view, and the Playwright test passes.

### I3: Platform hardening

*From the full plan: the rest of Phases 5 and 6.*

1. **Images:**
   - Built for both Arm and Intel (`linux/arm64`, `linux/amd64`) with Buildx.
   - Non-root users, read-only root filesystems where possible, `.dockerignore`.
   - Trivy scan with no critical issues.
2. **Cluster:**
   - Grow kind to 3 workers.
   - Label nodes: one for system pods, two for Ray workers.
   - Record the CPU and memory given to Docker.
3. **Platform components:**
   - **CloudNativePG** operator and a `Cluster`, replacing the plain PostgreSQL StatefulSet.
   - **Valkey** official chart.
   - **Gateway:** Traefik or Envoy Gateway with Gateway API `HTTPRoute`s.
   - **cert-manager** with a local CA, so the cluster serves HTTPS.
4. **Chart hardening:**
   - api with 2 replicas, an HPA on CPU and a PodDisruptionBudget.
   - Dispatcher run as a `RayJob` (or kept as a Deployment).
   - An init Job that copies v16 to `/data/models/v16/`, plus a PV and PVC.
   - Limits and the policy fingerprint in a ConfigMap.
   - Secrets for the database and Valkey passwords and the Ray token; Sealed Secrets or SOPS if they're kept in Git.
5. **Security:**
   - Ray token auth (`RAY_AUTH_MODE=token`, Ray ≥ 2.52).
   - Ray dashboard reachable only by `kubectl port-forward`.
   - NetworkPolicies: only the gateway reaches the api and frontend; only the api and Ray reach PostgreSQL and Valkey.
6. **Makefile:** add `make platform`.

**Done when:** `make cluster platform deploy` works from scratch in under 15 minutes over HTTPS, and network rules block direct database access from other pods.

### I4: Full observability

*From the full plan: the rest of Phase 7.*

1. **Application metrics:**

   | Metric | Type |
   |---|---|
   | `jobs_submitted_total`, `jobs_finished_total{status}` | Counters |
   | `queue_length`, `running_jobs`, `websocket_connections` | Gauges |
   | `queue_wait_seconds`, `time_to_first_frame_seconds`, `job_duration_seconds` | Histograms |
   | `sim_steps_per_second{team_size}` | Histogram |
   | `frames_published_total`, `frames_dropped_total` | Counters |

2. **Scraping:** the dispatcher's metrics, CloudNativePG metrics and a Valkey exporter.
3. **"Simulation service" dashboard:**
   - Throughput, and queue wait at p50 and p95.
   - Time to first frame, jobs by status, steps per second by team size.
   - Live viewers.
   - CPU and memory per component, and the number of Ray worker pods.
4. **Alerts:**
   - Queue wait p95 above target for 5 minutes.
   - Job failure rate above 5%.
   - Pods restarting.
   - PostgreSQL or Valkey down.
   - `/data` more than 80% full.
5. **Logs:** structured JSON logs carrying `job_id`; read with `stern`; add Loki only if needed.

**Done when:** the dashboard shows a job's full life, and a deliberately broken worker fires an alert.

### I5: Full CI/CD

*From the full plan: the rest of Phase 8.*

1. **Pull-request checks, added to the Phase 2 workflow:**
   - **Python:** mypy.
   - **Frontend:** lint, type check and Vitest.
   - **Helm:** `ct lint` (chart-testing) and kubeconform.
2. **End-to-end test in CI:**
   - `helm/kind-action` creates a kind cluster.
   - The chart is installed with small resource settings.
   - A tiny job (L1, N = 2, 2 episodes) is submitted, and the test asserts frames arrive and the job succeeds.
3. **Releases:**
   - Semantic version tags produce Trivy-scanned images for both CPU types and a packaged Helm chart with the same version.
   - The version and policy fingerprint appear in `/readyz` and in every job result.
4. **Deploy and rollback:**
   - `make deploy TAG=v1.2.0` runs `helm upgrade --install --atomic`; `helm rollback` undoes it.
   - GitHub can't reach a kind cluster on your laptop, so deployment is pulled, not pushed.
   - Optional: Argo CD in the cluster, for automatic deploys from Git.

**Done when:** every pull request runs the end-to-end test, a tag produces a release, and deploy and rollback each take one command.

### I6: Full load testing and capacity report

*From the full plan: the rest of Phase 9.*

1. **Scripts:**
   - **`submit.js`:** submission rate only; checks for HTTP 201 or 429.
   - **`viewers.js`:** WebSocket viewers; measures frame gaps, time to first frame and disconnects.
   - **`mixed.js`:** a realistic mix: 70% small jobs (N = 2–4), 25% medium, 5% large (N = 10–12).
2. **Thresholds:**
   - `http_req_failed < 1%`.
   - Time to first frame p95 under 5 s when a worker is free.
   - Queue wait p95 under 60 s at the target load.
   - Frame gap p95 under 500 ms.
3. **Test types:**
   - Smoke: 1 user.
   - Load: target concurrency for 15 minutes.
   - Stress: ramp until the thresholds break.
   - Soak: target load for 2 hours, watching memory and disk.
4. **Results in Grafana:** send k6 metrics to Prometheus with remote write.
5. **Fair measurement:** run k6 in a container with a CPU limit, because it shares the machine with kind.
6. **Tuning, retesting after each change:**
   - Ray worker `maxReplicas` and actors per pod.
   - Episode limits and the playback delay.
   - PostgreSQL connection pool size and api replicas.
7. **Capacity report** (`docs/capacity_report.md`):
   - Machine specs.
   - Maximum concurrent jobs and viewers within the thresholds.
   - Episodes per minute by team size.
   - The bottleneck found at each step, and the settings chosen.

**Done when:** all thresholds pass at the target load, the stress test shows the system queueing rather than crashing, and the report is written.

### I7: Production readiness

*From the full plan: Phase 10.*

1. **Reliability:**
   - The api drains WebSockets on shutdown.
   - Actors finish or re-queue their job on SIGTERM.
   - Job submission is idempotent (`Idempotency-Key` header).
2. **Data:**
   - A CronJob deletes replays and job rows older than N days.
   - CloudNativePG backups to `/data/backups`, and one restore tested.
3. **Runbooks** (`docs/runbooks/`):
   - The queue backs up.
   - A worker keeps crashing.
   - The database is down.
   - The disk is full.
   - Deploy and roll back.
   - Rotate the Ray token.
4. **Service objectives:**
   - Availability during test windows.
   - p95 queue wait and p95 time to first frame.
   - Job success rate, excluding policy failures: a failed episode is a result, not an error.
5. **Moving to the cloud later (optional):**
   - The same chart works there. Swap hostPath storage for a cloud storage class, the local CA for a real certificate issuer, and fixed nodes for an autoscaler with spot nodes.
   - Then rerun I6.
