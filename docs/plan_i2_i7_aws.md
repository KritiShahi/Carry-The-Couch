# Plan: finish I2–I7 and run the service on AWS

Approved on 2026-12-26. It covers the improvement stages of [production_plan_simulation_quick.md](production_plan_simulation_quick.md). "You" is the project owner; "I" is Claude.

**Status**

| Step | State |
|---|---|
| A1. Finish the page | Done, merged on 2026-12-27 |
| A2. Page quality | Done, merged with A1. `make ci` passed with the real service on 2026-12-26 |
| A3 part 1. Images, replay storage, AWS base | Written on 2026-12-27. `make ci` and Docker Compose tried, AWS base created. Images not published yet |
| A3 parts 2 and 3, first AWS session, C | Not started |

**Changed on 2026-12-27:** the AWS work is done together with A3, so nothing is built twice. A3 now has three parts:

1. Images and storage, with B1's `base/` and B2.
2. The chart for kind and AWS, with A4 (CloudNativePG and backups).
3. B1's `session/` and B3 (the EKS cluster and its commands).

Then comes the first AWS session (B4). The steps below keep their original names.

## Context

Phases 1 and 2 and stage I1 are done, and the checks now run on GitHub in `KritiShahi/Carry-The-Couch` (main is at `cea2686`). What is left is I2–I7 of `docs/production_plan_simulation_quick.md`. The goal is a system that is built and run like a production one, on AWS, for testing only.

**Your choices (Dec 26)**

| Topic | Choice |
|---|---|
| AWS | EKS, created for a session and deleted after it. Replaces the Dec 24 choice of one server with kind |
| Database and Valkey | Inside the cluster (CloudNativePG, backed up to S3) |
| Access | Only your IP address. No domain, no invite code, so the browser warns about the certificate |
| Order | Essentials → first AWS session → the rest |

**Approving this plan approves the direction only.** I stop after every step.

## Rules for every step

- One step = one branch and one pull request in your own repo. I show you the change and ask before each push. You open and merge the PR. Nothing goes to the team repo unless you ask.
- You run everything that uses Docker, kind, kubectl or AWS. I write the files and a how-to with the commands, as in Phase 2. I never see AWS keys.
- No planted errors. I4 says "a deliberately broken worker fires an alert"; instead you delete a healthy pod, and I ask before that check.
- `data/replays` and the job databases are never deleted. Any step that touches them starts with a backup and your yes.
- I ask before any background job.

## Milestone A: essentials (on your Mac)

### A1. Finish the page (I2)
Already there: reconnecting, the result card, `GET /jobs`, and per-episode `status` in every 10th frame.
- **Episode tiles:** green, red, grey, from the `status` the frames already carry. Keep `playback.ts` in charge, so tiles match the moment being shown.
- **Click a tile:** new `POST /jobs/{id}/focus`. The API sets a Valkey key; the actor reads it the way it reads the cancel key (`_stop_check` in `executor.py`); `SimulationRunner` switches `self.focus`. Only a running episode can be picked. The choice applies to everyone watching that job.
- **Job list** with queue position (count of queued jobs with an earlier `created_at`, the order `CLAIM_NEXT` uses). Clicking a job opens it.
- **`GET /config`** replaces the copied limits in `frontend/src/types.ts`.
- **Connection pings** every 15 s through uvicorn's own settings; also check that a viewer who leaves while a job is queued is released.

Files: `service/api/app.py`, `service/jobstore.py`, `service/models.py`, `service/settings.py`, `service/dispatcher/executor.py`, `service/simcore/runner.py`, `service/contracts.md`, `frontend/src/*`.

### A2. Page quality (I2)
- API types generated from FastAPI's OpenAPI schema, ESLint, Vitest (moves `playback.test.ts`), and one Playwright test: submit, see frames, see the result.
- Added to `scripts/ci.sh`, so `make ci` and GitHub run the same checks.

### A3. Make the chart run in both places (I3, the parts AWS needs)
- **Values files:** `values.yaml` (common), `values-kind.yaml`, `values-aws.yaml`. The Mac setup keeps working.
- **Model:** packed into the `ray-sim` image at build time (336 KB) with its fingerprint checked. Replaces the hostPath, and the plan's copy Job, so an image version always means the same policy.
- **Replays:** a small `service/replay_store.py`: local folder on the Mac, S3 on AWS. The executor still writes a partial file first and stores only finished replays.
- **Images:** frontend runs as non-root on port 8080, read-only file systems where possible, Trivy scan in CI.
- **HTTPS:** cert-manager with a local CA; Traefik with Gateway API routes. `/metrics` is no longer reachable from outside (today `/api/metrics` is).
- **Valkey password** and network rules (only the gateway reaches the page and API; only the API, dispatcher and Ray reach PostgreSQL and Valkey; Prometheus may scrape).

HTTPS needs port 443 on kind, and kind can only add ports when a cluster is created. So the kind cluster must be recreated once: you dump its database first, and we restore it after. `data/replays` is on your Mac and isn't touched.

### A4. CloudNativePG and backups (I3 and I7)
- Replace `templates/postgres.yaml` with a CloudNativePG `Cluster`. The old PostgreSQL volume stays until you confirm that the jobs were copied over.
- **On the Mac:** a scheduled `pg_dump` to `data/backups`. **On AWS:** CloudNativePG's Barman Cloud plugin to S3. (The plan's "CloudNativePG backups to `/data/backups`" needs object storage, so the Mac uses `pg_dump`.)
- One restore tested on the Mac before AWS.

**A is done when** `make ci` passes, and a job runs over `https://localhost` on the recreated cluster with its old jobs still listed.

## Milestone B: first AWS session

### B0. What you do first
- AWS account with MFA and a named CLI profile (not the root user). Install Terraform.
- Check the **EC2 vCPU quota** in your region; new accounts can be too low, and an increase can take days. Ask for it during Milestone A.
- Set an AWS Budgets alert, for example $20 a month.

### B1. Infrastructure as code: `deploy/aws/` (Terraform)

| Part | Contents | Lifetime |
|---|---|---|
| `base/` | S3 bucket (replays, database backups, Terraform state), ECR image registry, GitHub's permission to push images | Stays; small storage cost |
| `session/` | Network with private nodes, EKS cluster, node limits, pod permissions for S3 | Created and deleted each session |

- **EKS Auto Mode** with ARM (Graviton) nodes: it brings node scaling, disks and the load balancer, so less to install and delete. A hard limit on total vCPUs caps the cost.
- **Load balancer** accepts only your IP address. The Kubernetes API also only accepts your IP.
- Pods get S3 access through AWS roles, with no stored keys.

### B2. Publish images from GitHub (I5)
- On main, the images job also pushes the three ARM images to ECR, tagged with the commit. GitHub logs in with a short-lived token (OIDC). **This changes your earlier "build only, not published".** ECR is private. The plan names GitHub's registry; ECR is simpler from EKS.
- Before this step, confirm that the images job passed on main. I can't see your runs.

### B3. Session commands
- `make aws-up` (cluster, platform parts, service), `make aws-status`, `make aws-down`, `make aws-check` (lists anything left that costs money).
- `aws-down` takes a final backup, removes the load balancer and disks first, then the cluster. If they are not removed first, they can outlive the cluster and keep costing.

### B4. First session (about 4 hours)
1. `make aws-up`; open the page; run a job live.
2. k6 smoke test from your Mac, then the current load test: watch Ray add workers and AWS add nodes.
3. Delete a worker pod (with your yes): the job retries.
4. `make aws-down`, `make aws-check`; then look at the bill the next day.

**B is done when** a job runs on EKS from images built by GitHub, and `aws-check` shows nothing left but `base/`.

## Milestone C: the rest of I3–I7

| Step | Contents |
|---|---|
| **C1. Hardening (I3)** | API with 2 replicas, autoscaling on CPU, disruption budget. Migrations are already safe with several copies (advisory lock in `service/migrate.py`) |
| **C2. Observability (I4)** | Missing metrics: job duration, steps/s by team size, frames sent and missed. Valkey and CloudNativePG metrics. Alertmanager with the five alerts. JSON logs with `job_id`. Extends today's dashboard; no job table, as you decided |
| **C3. CI/CD (I5)** | mypy, chart-testing, kubeconform. A small kind test on every PR. Version tags that produce scanned images and a chart. Version and fingerprint in `/readyz` and results. `make deploy TAG=…` and one-command rollback (Helm 4's `--rollback-on-failure`). Migrations must stay compatible with the previous version |
| **C4. Shutdown and data (I7)** | API closes streams cleanly. Workers hand jobs back on shutdown, without using an attempt. `Idempotency-Key` (new migration). Clean-up of old data **off by default**; on AWS only if you set a number of days |
| **C5. Load tests (I6)** | `submit.js`, `viewers.js`, `mixed.js`, k6 results in Grafana. Run on AWS with k6 on your Mac: load, stress, then the 2-hour soak. `docs/capacity_report.md` |
| **C6. Final session (I7)** | Runbooks and service objectives. Restore the previous session's backup into a new cluster. Roll back a release |

**C is done when** the "Done when" lines of I2–I7 pass, except those changed below.

## What I leave out or change, and why

- **Intel images:** you chose ARM only, and AWS has ARM servers.
- **Third kind worker and node labels:** your Mac has 16 GB of memory. EKS shows real multi-node behaviour.
- **Sealed Secrets:** no secret is stored in Git; the chart creates them.
- **Loki, Argo CD, dispatcher as RayJob:** optional in the plan.
- **Replay playback on the page:** not in I2–I7. Can follow later.
- **HTTPS with a trusted certificate:** needs a domain. Can be added without redoing the rest.

## Cost

Earlier estimate, US East, before tax: **about $2 to $2.50 for a 4-hour session**. It excludes the Auto Mode fee, the network gateway for private nodes, and larger load tests, so expect somewhat more. I'll recalculate from current AWS prices in B1, before you create anything. Leaving the cluster on by mistake costs roughly $12 to $15 a day, hence `aws-check` and the budget alert.

## To confirm while building

- Network rules and load balancer IP limits on EKS Auto Mode (docs not yet read).
- That the Barman plugin works with EKS Pod Identity; its docs describe the older role method (IRSA), which is the fallback.
- EKS, CloudNativePG and plugin versions; the plugin replaces backup support that is being removed from CloudNativePG itself.
- That the PR kind test fits GitHub's 2-CPU, 8 GB machine and your free minutes.
- Disk space: your Mac has 25 GB free, which is tight for new images.

## Small updates to make along the way

- README of the own repo: checks now run on GitHub; later, the AWS part.
- Saved notes: AWS choice (now EKS per session) and CI (no longer local only).
- `.gitignore`: `models/` also hides `src/models/`; change to `/models/` in A1's PR.

## How we check each step

- **Every PR:** `make ci` on your Mac with Docker, and the same checks on GitHub.
- **A1–A2:** new tests for focus, queue position and `/config` next to `tests/test_service_api.py` and `tests/test_simcore.py`; the Playwright test; you try it in the browser.
- **A3–A4:** chart rendered with both values files; on kind: a job over HTTPS, a pod without permission can't reach PostgreSQL, a restored database has the same number of jobs.
- **B–C:** the checks listed there, with logs and screenshots saved in `docs/proof/` as in Phase 2.

## First step after approval

**A1**, in two parts: the API and simulation changes, then the page. You can request the AWS quota at the same time.
