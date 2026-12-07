# Carry the Couch: Simulation-as-a-Service, Phased Production Plan

This plan turns the v16 policy into a simulation service. A user picks a layout (L1–L5), a team size (2–12) and a number of episodes, then watches the robots carry the couch live in the browser. It runs on a local Kubernetes cluster (kind) at zero infrastructure cost and is built and operated like a production system. Load testing with k6 is how capacity is shown.

Each phase ends in something that runs and is tested, so the project is usable at every step.

## Tech stack

| Layer | Choice | Role |
|---|---|---|
| Frontend | React + TypeScript + Vite | Pick team size, episodes and layout; list jobs |
| Visualization | HTML Canvas + WebSockets | Draw the live simulation (top-down view) |
| Backend | FastAPI + Python | Create jobs, serve job status, stream WebSocket updates |
| Simulation | VMAS + PyTorch + trained MAPPO policy (v16) | Run the episodes |
| Distributed execution | Ray Core | Run simulations as Ray actors and tasks across worker pods |
| Kubernetes | kind + KubeRay | Local multi-node Kubernetes; KubeRay manages the Ray cluster |
| Job store and queue | PostgreSQL | Job status, configuration, metrics, queued jobs |
| Live state channel | Valkey Pub/Sub | Live snapshots from workers to the API |
| Replay and model storage | Local files on a mounted directory | Checkpoints, metrics and replay data |
| Containers | Docker Engine (or a compatible runtime) | Runs the kind nodes and the images |
| Deployment | Helm + GitHub Actions | Repeatable deployment and automated checks |
| Load testing | k6 (open-source CLI) | Simulated job submissions and WebSocket viewers |
| Monitoring | Prometheus + Grafana | Resource use, queue time, job performance |

## Target architecture

```mermaid
flowchart LR
  subgraph Browser
    UI[React app<br/>controls + Canvas]
  end
  subgraph kind["kind cluster (1 control plane + 3 workers)"]
    GW[Gateway<br/>Traefik or Envoy Gateway]
    FE[frontend<br/>static files]
    API[api<br/>FastAPI, 2 replicas]
    subgraph Ray["RayCluster (KubeRay)"]
      HEAD[Ray head]
      DISP[dispatcher<br/>long-running Ray job]
      W[SimulationActor pods<br/>VMAS + v16, autoscaled]
    end
    PG[(PostgreSQL<br/>CloudNativePG)]
    VK[(Valkey<br/>Pub/Sub)]
    FS[[Mounted directory<br/>checkpoints, replays]]
    MON[Prometheus + Grafana]
  end
  K6[k6 load tests] --> GW
  UI --> GW --> FE
  GW --> API
  API -- insert job --> PG
  DISP -- claim job --> PG
  DISP -- start actor --> W
  W -- frames --> VK
  VK -- subscribe --> API
  API -- WebSocket --> UI
  W -- results --> PG
  W -- replay, metrics --> FS
  W -. loads v16 .-> FS
  MON -. scrapes .-> API & DISP & HEAD & W & PG
```

**Request flow:**
1. The user submits `{layout, team_size, episodes}`.
2. The API validates it and inserts a `queued` job row in PostgreSQL.
3. The dispatcher claims queued jobs with `SELECT … FOR UPDATE SKIP LOCKED` and starts one `SimulationActor` per job (1 CPU each).
4. When no CPU is free, the actor waits as pending and the Ray autoscaler adds a worker pod.
5. The actor steps all episodes as one batched VMAS environment with v16 loaded locally. It publishes frames to the Valkey channel `job:{id}`.
6. The API subscribes to that channel and forwards frames to the browser's WebSocket.
7. When the job finishes, the actor writes results to PostgreSQL and the replay to the mounted directory.

## Ground rules for every phase

- **Pin versions:** Python, torch, VMAS and Ray are identical in every image. KubeRay must support the chosen Ray version. Use Ray ≥ 2.52 so token authentication is available.
- **Validate inputs at the API:** layout 1–5; team size 2–12 (the code caps teams at 12); episodes capped per team size, with the caps set by the Phase 1 benchmark.
- **Load checkpoints safely:** use `weights_only=True`, or convert the v16 actor to safetensors. The current `load_policy` uses `weights_only=False`, which can run code from a tampered file.
- **Treat kind as single-host:** its "nodes" are containers on one machine. Load-test results measure that machine. The same Helm chart moves to a cloud cluster later without changes to the application.
- **Finish each phase properly:** code reviewed, tests passing in CI, and this document updated.

---

## Phase 0: Foundations (½–1 day)

**Goal:** a repo layout and contracts that every later phase builds on.

1. **Create the service layout** next to the existing code:
   ```
   service/
     simcore/      # simulation library (Phase 1)
     api/          # FastAPI app (Phase 2)
     dispatcher/   # Ray dispatcher + SimulationActor (Phase 3)
   frontend/       # React + TypeScript + Vite (Phase 4)
   deploy/
     kind/         # kind cluster config (Phase 6)
     helm/sim-platform/   # Helm chart (Phase 6)
   loadtest/       # k6 scripts (Phase 9)
   .github/workflows/
   ```
2. **Write the contracts down** (`service/contracts.md`, plus Pydantic models):
   - **Job request:** `{layout: 1-5, team_size: 2-12, episodes: 1-cap}`. The server picks the seed and records it.
   - **Job states:** `queued → running → succeeded | failed | cancelled`, plus `expired` for jobs left in the queue too long.
   - **Frame message:**
     ```
     {job_id, seq, t,
      focus_episode, frame: [couch x, y, θ, then x, y, θ per robot],
      status?: [{episode, state, dist}]}   # status on every 10th message
     ```
   - **Final result:** success rate, 95% CI, mean time to goal, failure counts, and the policy fingerprint (the SHA-256 stored in the checkpoint).
3. **Record the decisions in short ADRs** (`docs/adr/`): why Ray Core and not Ray Serve, why Postgres as the queue, why Pub/Sub, why kind.

**Done when:** the layout exists, the contracts are reviewed, and the Pydantic models have unit tests.

---

## Phase 1: Simulation core as a library (2–3 days)

**Goal:** a clean, tested Python package that runs one job without Ray, Kubernetes or a network.

1. **Extract `SimulationRunner`** from `scripts/demo3d/record_episodes.py`. Its interface:
   - Input: `(layout, team_size, episodes, seed, policy)`.
   - Builds one batched VMAS environment with the official settings: 20 kg couch, solid walls, L3 corridor inset, 500 steps (1,000 on L2/L5), private noise σ = 0.05.
   - `run()` is a generator yielding frame messages and periodic per-episode status, then returns the final result.
2. **Make the policy loader safe:**
   - Load with `weights_only=True`.
   - Check the policy fingerprint at startup.
   - Load once per process, not once per job.
3. **Benchmark steps per second** for N = 2, 4, 6, 8, 10 and 12 at batch sizes 10, 25, 50 and 100, on the target machine inside Docker. Use the results to set:
   - **Episode caps per team size.**
   - **Playback buffer:** how many seconds the browser waits before playing, so playback never stalls.
4. **Tests:**
   - **Determinism:** same seed, same frames.
   - **Frame shape:** 3 + 3N numbers per frame.
   - **Step limits** per layout.
   - **A tiny job** (L1, N = 2, 2 episodes) finishes.
   - **The existing 91 tests** still pass.

**Done when:** `python -m service.simcore.cli --layout 4 --team-size 8 --episodes 10` prints frames and a result, and the benchmark table is in `docs/`.

---

## Phase 2: Backend API and job store (3–4 days)

**Goal:** a FastAPI service that accepts, queues, tracks and cancels jobs, backed by PostgreSQL.

1. **PostgreSQL schema** (Alembic migrations):
   - **`jobs`:** id, status, layout, team_size, episodes, seed, policy_fingerprint, created_at, started_at, finished_at, error, result (JSONB), worker_id, attempts.
   - **`job_metrics`:** per-job timings, including queue wait, time to first frame, steps/s and duration.
   - **Index:** on `(status, created_at)` for the queue.
2. **Endpoints:**
   - `POST /jobs`: validate, insert `queued`, return `{id, status}`. Enforce a global queue length limit (HTTP 429 when full).
   - `GET /jobs/{id}` and `GET /jobs?status=…`: status, progress, result.
   - `POST /jobs/{id}/cancel`.
   - `GET /healthz` (liveness) and `GET /readyz` (readiness: database and Valkey reachable).
   - `GET /metrics`: Prometheus metrics, via `prometheus-client`.
3. **Queue semantics:**
   - The dispatcher (Phase 3) claims jobs with `SELECT … FOR UPDATE SKIP LOCKED LIMIT 1`, so several dispatchers can never take the same job.
   - **Lease and heartbeat:** a running job updates `heartbeat_at`. A job whose heartbeat is older than 60 s goes back to `queued`, up to 2 attempts, then `failed`.
   - **Expiry:** jobs waiting longer than X minutes become `expired`.
4. **Local development:** `docker compose` with PostgreSQL and Valkey for a fast loop, before Kubernetes.
5. **Tests:** API tests with pytest and httpx; queue tests against a real PostgreSQL via Testcontainers, including two claimers racing for one job.

**Done when:** jobs can be created, listed and cancelled; the queue tests pass; and `/metrics` shows request counts and the queue length.

---

## Phase 3: Distributed execution with Ray Core (3–4 days)

**Goal:** jobs actually run on Ray, stream frames, and finish correctly, first with a local Ray instance.

1. **`SimulationActor`** (`@ray.remote(num_cpus=1)`):
   - Loads v16 once.
   - Runs `SimulationRunner` for a job.
   - Publishes each frame to Valkey `PUBLISH job:{id} <msgpack>` and updates the heartbeat.
   - Checks for cancellation between steps.
   - Writes the result to PostgreSQL and the replay to `/data/replays/{id}.msgpack.zst`.
2. **Dispatcher:** a long-running Ray driver that loops:
   1. Claims a queued job.
   2. Starts or reuses an actor (keep a small pool of warm actors to avoid start-up delay).
   3. Watches actor futures and marks jobs `succeeded` or `failed`.
   4. Applies limits: maximum concurrent jobs, and a time limit per job.
3. **Failure handling:**
   - If an actor dies (for example its pod is deleted), the job is retried through the lease mechanism.
   - Partial replay files are cleaned up.
   - The dispatcher can restart and resume, because the queue state lives in PostgreSQL, not in memory.
4. **Run it locally:** `ray start --head` on the laptop, with the API and dispatcher as plain processes. Confirm a job streams frames into Valkey (`valkey-cli SUBSCRIBE job:*`).

**Done when:**
- 10 jobs submitted at once all finish.
- Killing an actor mid-job leads to a retry.
- Cancelling stops a running job within a second.
- Results and replays are written.

---

## Phase 4: Live channel and frontend (4–5 days)

**Goal:** a user picks settings and watches the simulation live in the browser.

1. **WebSocket endpoint** `WS /jobs/{id}/stream` in FastAPI:
   - Subscribes to Valkey `job:{id}` and forwards messages.
   - Sends a heartbeat ping every 15 s and closes idle connections.
   - **Pub/Sub keeps no history:** a client that connects late or reconnects misses earlier frames. On connect, send the current job status from PostgreSQL first, then the live frames. Playback starts from "now".
   - If late viewers or rewinding become requirements, replace Pub/Sub with Valkey Streams. The message format stays the same; only the transport changes.
2. **React + TypeScript + Vite app:**
   - **Job form:** layout, team size and episodes, with limits from `GET /config`.
   - **Job list:** status and queue position.
   - **Live view:** a Canvas top-down renderer of the arena, walls, couch, robots and goal. It reuses the geometry and colours of the 3D demo.
   - **Buffered playback:** frames go into a buffer; playback starts after the Phase 1 buffer delay and runs at 20 frames/s.
   - **Episode tiles:** green for success, red for failure, grey for running. Clicking a tile sends `POST /jobs/{id}/focus` to switch which episode streams in full.
   - **Final results panel** when the job finishes.
3. **Frontend quality:** typed API client (generated from FastAPI's OpenAPI schema), ESLint, Vitest unit tests, and one Playwright end-to-end test (submit a job, see frames, see the result).

**Done when:** in docker compose, a user submits L4, 8 robots, 10 episodes and watches it play smoothly to the result; reconnecting mid-run resumes the live view.

---

## Phase 5: Containers (1–2 days)

**Goal:** small, secure, reproducible images for each component.

1. **Images:**
   - **`ray-sim`:** based on the official `rayproject/ray` image with the pinned Ray version, plus torch (CPU), VMAS and `service/`. One image serves the Ray head, workers and dispatcher.
   - **`api`:** slim Python with FastAPI and drivers; no torch.
   - **`frontend`:** multi-stage build (Vite build, then a static web server such as nginx or Caddy, unprivileged).
2. **Image hygiene:**
   - Non-root user and a read-only root filesystem where possible.
   - `.dockerignore`, no secrets in images.
   - Multi-architecture builds (`linux/arm64` for Apple Silicon, `linux/amd64` for CI and cloud).
3. **A full docker compose stack** (API, Ray head and worker, dispatcher, PostgreSQL, Valkey, frontend) remains the quick development loop.

**Done when:** `docker compose up` runs the whole system from images, and a vulnerability scan (Trivy) shows no critical issues.

---

## Phase 6: Kubernetes on kind with KubeRay (4–5 days)

**Goal:** the same system deployed to a local multi-node Kubernetes cluster with one Helm command.

1. **kind cluster** (`deploy/kind/cluster.yaml`):
   - 1 control-plane node and 3 worker nodes.
   - `extraMounts` mapping a host folder (for example `~/sim-data`) into every node at `/data`, so all pods share checkpoints and replays.
   - `extraPortMappings` for 80/443 to the gateway.
   - Labels on worker nodes: one for system pods, two for Ray workers.
   - Give Docker enough CPU and memory, for example 8 CPUs and 12 GB, and record the numbers; they bound the load-test results.
2. **Platform components** (Helm, pinned versions):
   - **KubeRay operator.**
   - **CloudNativePG operator + a `Cluster`** for PostgreSQL: open source, with backups and failover. Preferred over Bitnami's chart, whose free images changed in 2025.
   - **Valkey** as a StatefulSet (official chart or a small manifest).
   - **Gateway:** Traefik or Envoy Gateway (Gateway API). The community ingress-nginx controller was retired in 2026, so don't start new work on it.
   - **cert-manager** with a local CA, so HTTPS works inside the cluster as in production.
3. **Application Helm chart** (`deploy/helm/sim-platform`):
   - **API:** Deployment (2 replicas) with Service, readiness and liveness probes, resource requests and limits, a HorizontalPodAutoscaler on CPU, and a PodDisruptionBudget.
   - **Frontend:** Deployment and Service.
   - **Ray cluster:** a `RayCluster` with in-tree autoscaling on.
     - Head with `num-cpus: 0`, so it runs no simulations.
     - Worker group with `minReplicas: 1` and `maxReplicas` matched to the kind worker capacity.
     - `RAY_AUTH_MODE=token`, with the token from a Secret.
   - **Dispatcher:** a `RayJob` that targets the RayCluster (`clusterSelector`) and runs as the long-lived driver; or a small Deployment that submits it at start-up.
   - **Storage:** a PersistentVolume and Claim for `/data` (hostPath backed by the kind mount); v16 weights are copied into `/data/models/v16/` by an init Job.
   - **Config and Secrets:** limits and policy fingerprint in a ConfigMap; database and Valkey passwords and the Ray token in Secrets (Sealed Secrets or SOPS if they're kept in Git).
   - **NetworkPolicies:** only the gateway reaches the API and frontend; only the API and Ray reach PostgreSQL and Valkey; the Ray dashboard is reachable only through `kubectl port-forward`.
   - **Routes:** `HTTPRoute` (or IngressRoute) for `/`, `/api`, `/api/jobs/*/stream`.
4. **One-command workflow:** a `Makefile` with `make cluster`, `make platform`, `make deploy TAG=…`, `make destroy`.

**Done when:**
- `make cluster platform deploy` brings everything up from scratch in under 15 minutes.
- A job submitted through `https://sim.localhost` streams live.
- Deleting a Ray worker pod mid-job leads to a retry.
- The Ray autoscaler adds and removes worker pods with load.

---

## Phase 7: Observability (2–3 days)

**Goal:** anyone can see the health and performance of the system at a glance, and get alerted when it degrades.

1. **Install kube-prometheus-stack** (Prometheus, Grafana, Alertmanager, node-exporter, kube-state-metrics).
2. **Scrape targets:**
   - API and dispatcher `/metrics` through ServiceMonitors.
   - Ray metrics through a PodMonitor; Ray's own Grafana dashboards imported.
   - CloudNativePG metrics and a Valkey exporter.
3. **Application metrics:**

   | Metric | Type |
   |---|---|
   | `jobs_submitted_total`, `jobs_finished_total{status}` | Counters |
   | `queue_length`, `running_jobs`, `websocket_connections` | Gauges |
   | `queue_wait_seconds`, `time_to_first_frame_seconds`, `job_duration_seconds` | Histograms |
   | `sim_steps_per_second{team_size}` | Histogram |
   | `frames_published_total`, `frames_dropped_total` | Counters |
4. **Grafana "Simulation service" dashboard:**
   - Throughput, queue length and wait time (p50 and p95).
   - Time to first frame, jobs by status, steps per second by team size.
   - Live viewers.
   - CPU and memory per component, Ray worker pod count.
5. **Alerts:**
   - Queue wait p95 above target for 5 minutes.
   - Job failure rate above 5%.
   - Pods restarting.
   - PostgreSQL or Valkey down.
   - Disk usage of `/data` above 80%.
6. **Logs:**
   - Structured JSON logs carrying the `job_id` throughout.
   - Read with `kubectl logs` or `stern`; add Loki if searching becomes necessary.

**Done when:** the dashboard shows a job's full life (queued, running, finished) and a deliberately broken worker fires an alert.

---

## Phase 8: CI/CD with Helm and GitHub Actions (2–3 days)

**Goal:** every change is checked automatically, and every deployment is versioned and reversible.

1. **Pull-request workflow:**
   - **Python checks:** lint (ruff), type check (mypy) and unit tests, including the existing 91 project tests.
   - **Frontend checks:** lint, type check, Vitest, production build.
   - **Helm checks:** `helm lint` and `ct lint` (chart-testing); a schema check of rendered manifests (kubeconform).
   - **End-to-end check:** create a kind cluster in the GitHub runner (`helm/kind-action`), install the chart with small resource settings, submit a tiny job (L1, 2 robots, 2 episodes), assert frames arrive and the job succeeds.
2. **Main-branch and release workflow:**
   - Build multi-architecture images with Buildx, scan them with Trivy (fail on critical issues), and push to GitHub Container Registry, tagged with the commit SHA and the release version.
   - Package and publish the Helm chart with the same version.
3. **Deploying to the local cluster.** GitHub can't reach a kind cluster on your laptop, so deployment is a pull: `make deploy TAG=v1.2.0` runs `helm upgrade --install --atomic` with the released images. Roll back with `helm rollback`.
   - Optional: install Argo CD in the kind cluster to pull releases from Git automatically (GitOps). This is the same pattern a cloud deployment would use.
4. **Versioning:**
   - Semantic version tags.
   - The policy fingerprint and image tags appear in `/readyz` and in every job result.

**Done when:** a pull request runs all checks including the end-to-end test; a tag produces images and a chart; and deploying and rolling back a release each take a single command.

---

## Phase 9: Load testing with k6 (3–4 days, then ongoing)

**Goal:** measured capacity and tuned settings, backed by repeatable tests.

1. **Scripts** in `loadtest/`, version-controlled:
   - **`submit.js`:** job submissions at a rising rate; checks HTTP 201 or 429 and response time.
   - **`viewers.js`:** WebSocket viewers that connect to running jobs and measure frame gaps, time to first frame and disconnects (k6 WebSocket module).
   - **`mixed.js`:** a realistic mix, for example 70% small jobs (N = 2–4), 25% medium, 5% large (N = 10–12). Each virtual user submits, watches to the end, then waits.
2. **Pass/fail thresholds** in each script:
   - `http_req_failed < 1%`.
   - `time_to_first_frame p95 < 5s` when a worker is free.
   - `queue_wait p95 < 60s` at the target load.
   - `frame_gap p95 < 500ms` during playback.
3. **Test types:** smoke (1 user), load (target concurrency for 15 minutes), stress (ramp until thresholds break) and soak (target load for 2 hours, watching memory and disk).
4. **Results in Grafana:** send k6 metrics to Prometheus with remote write, so load and system behaviour appear on the same dashboard.
5. **Keep k6 from skewing results:** k6 and kind share one machine. Limit k6's CPU (run it in a container with `--cpus`) and record it in the report.
6. **Tune and repeat:** adjust the Ray worker `maxReplicas`, actors per pod, episode caps, Postgres connection pool size, API replicas and the playback buffer. Rerun after each change.
7. **Capacity report** (`docs/capacity_report.md`): machine specs; maximum concurrent jobs and viewers at the thresholds; throughput (episodes per minute) by team size; the bottleneck found at each step; and the settings chosen.

**Done when:** all thresholds pass at the stated target load, the stress test shows where and how the system degrades (queueing, never crashing), and the capacity report is written.

---

## Phase 10: Hardening and production readiness (2–3 days)

**Goal:** close the gaps that separate a working system from an operable one.

1. **Security:**
   - Ray token auth on.
   - Ray dashboard and Jobs API never routed through the gateway.
   - NetworkPolicies enforced.
   - Containers non-root, read-only root filesystem, dropped Linux capabilities.
   - Secrets kept out of Git (or encrypted).
   - Image scanning in CI.
   - Safe checkpoint loading.
2. **Reliability:**
   - Graceful shutdown: the API drains WebSockets, actors finish or re-queue their job on SIGTERM.
   - Idempotent job submission (an `Idempotency-Key` header).
   - Retries with limits.
   - Time limits on every job.
3. **Data lifecycle:**
   - A CronJob deletes replays and job rows older than N days.
   - CloudNativePG backups to `/data/backups`.
   - Restore tested once.
4. **Runbooks** (`docs/runbooks/`): the queue is backing up; a worker keeps crashing; the database is down; disk is full; how to deploy and roll back; how to rotate the Ray token.
5. **Service objectives written down:** availability during test windows, p95 queue wait, p95 time to first frame, job success rate (excluding policy failures, which are results, not errors).
6. **Moving to a cloud cluster later (optional):**
   - Same chart; swap the kind specifics: the hostPath volume becomes a cloud storage class, the local CA a real certificate issuer, fixed nodes a cluster autoscaler with spot nodes.
   - Then rerun Phase 9 to compare.

**Done when:** the readiness checklist below is fully ticked.

---

## Production readiness checklist

- [ ] One command builds the cluster and deploys a tagged release; one command rolls back
- [ ] All pods have resource requests and limits, probes, and run as non-root
- [ ] Ray autoscaling observed in Grafana under load; worker loss leads to job retry, not job loss
- [ ] Queue survives dispatcher restarts (state in PostgreSQL)
- [ ] WebSocket reconnect works; frames delivered with p95 gap below target
- [ ] Dashboards and alerts in place and tested
- [ ] CI runs unit, chart and end-to-end tests on every pull request; images are scanned
- [ ] Load, stress and soak tests pass their thresholds; capacity report published
- [ ] Secrets out of Git; Ray dashboard not exposed; network policies enforced
- [ ] Backups taken and a restore tested; old data cleaned up automatically
- [ ] Runbooks written for the top failure scenarios

## Timeline

About 5–7 weeks for one person working part-time:

| Phases | Weeks | Content |
|---|---|---|
| 0–1 | 1 | Foundations and simulation core |
| 2–3 | 2 | API, queue and Ray execution |
| 4–5 | 3 | Live frontend and containers |
| 6 | 4 | Kubernetes, kind and KubeRay |
| 7–8 | 5 | Observability and CI/CD |
| 9–10 | 6–7 | Load testing, tuning and hardening |
