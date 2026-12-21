# Phase 2 Step 2: the whole service on Kubernetes

Step 2 of Phase 2 in [production_plan_simulation_quick.md](production_plan_simulation_quick.md). The service that
Compose runs now runs on the kind cluster from [Step 1](phase2_step1_howto.md), installed as one Helm chart. Ray adds a
worker pod when simulations wait for a CPU and removes it once idle.

| File | What it is |
|---|---|
| [Makefile](../Makefile) | `make cluster`, `make images`, `make deploy`, `make status`, `make undeploy`, `make destroy` |
| [deploy/helm/sim-platform/](../deploy/helm/sim-platform/) | The chart. Settings are in `values.yaml` |
| [deploy/kind/traefik-values.yaml](../deploy/kind/traefik-values.yaml) | Traefik, which sends `http://localhost` to the page and `/api` to the API |

What the chart runs, in namespace `couch`:

| Part | Kubernetes object | Notes |
|---|---|---|
| PostgreSQL | StatefulSet `couch-postgres` with a 1 GB volume | A new, empty job database, separate from Compose's. The password is made at install and kept in a Secret |
| Valkey | Deployment `couch-valkey` | Live frames only, no storage |
| API | Deployment `couch-api` | Health checks on `/healthz` and `/readyz` |
| Page | Deployment `couch-frontend` | |
| Ray | RayCluster `couch-ray`: a head with no CPUs, and 1 to 2 workers with 2 CPUs each | Same image, token and folders as the Step 1 test |
| Dispatcher | Deployment `couch-dispatcher` | Joins Ray as a node with no CPUs, as in Compose. Runs up to 4 jobs at once |
| Ingress | Two Ingresses and a Traefik Middleware | `/api/...` reaches the API without the `/api` prefix, WebSockets included |

Replays are written to this project's `data/replays/`, the same folder Compose uses.

## 0. Before you start

- **The Step 1 cluster is running.** If you paused it, start it again: `docker start couch-control-plane couch-worker couch-worker2`.
- **The Step 1 test Ray cluster is gone.** `kubectl get raycluster` should list nothing.
- **Disk: at least 8 GB free.** This step adds about 3 GB (the API and page images on two workers, PostgreSQL,
  Valkey, Traefik). Clearing the conda, npm and pip caches frees about 13 GB.
- **Docker Desktop memory: 10 GB** (Settings → Resources). All pods together need about 9 GB with both Ray workers.
- **Compose stays down** (`docker compose down`), so the two copies don't compete for memory.
- **The three images exist:** `docker images | grep couch-` lists `couch-ray-sim`, `couch-api` and `couch-frontend`.
  If you changed code since building them, run `docker compose build` first.

To record the run as proof, as in Step 1 (type `exit` at the end):

```bash
mkdir -p docs/proof && script -t 0 docs/proof/phase2_step2_$(date +%Y-%m-%d).log
```

## 1. Install Traefik

Installs Traefik and leaves the cluster and KubeRay as they are (it creates the cluster only if it doesn't exist).

```bash
make cluster
```

## 2. Load the images

Tags `couch-ray-sim`, `couch-api` and `couch-frontend` with the versions the chart uses and loads them onto both
workers. An image that is already there is skipped.

```bash
make images
```

## 3. Install the service

```bash
make deploy
```

```bash
kubectl -n couch get pods -w
```

Wait until every pod is `Running` with all containers ready (for example `1/1`, or `2/2` for the Ray head), then press
Ctrl+C. The first start takes a few minutes, because the nodes download PostgreSQL, Valkey and Traefik. The dispatcher
prints `waiting for the Ray head` until Ray is up; that is expected.

Expect 7 pods: `couch-postgres-0`, `couch-valkey-…`, `couch-api-…`, `couch-frontend-…`, `couch-dispatcher-…`,
`couch-ray-head-…` and one `couch-ray-sim-worker-…`.

## 4. The checks

**Check 1: the dispatcher joined Ray.** Expect `up to 4 jobs at once, 1 warm actors`.

```bash
kubectl -n couch logs deploy/couch-dispatcher | grep ready
```

**Check 2: Ray sees the head, one worker and the dispatcher.** Expect `2.0 CPU` in total: the head and the dispatcher
add none.

```bash
kubectl -n couch exec deploy/couch-dispatcher -- ray status
```

**Check 3: the page works through the Ingress.** First the API, then the page:

```bash
curl -s localhost/api/readyz
```

Open http://localhost, start a run (for example layout 4, 8 agents, 5 episodes) and watch it play live.

**Check 4: Ray adds a worker.** In a second terminal window, watch the Ray worker pods:

```bash
kubectl -n couch get pods -l ray.io/node-type=worker -w
```

In the first window, submit five longer jobs. That is more than the first worker's 2 CPUs can run at once:

```bash
for i in 1 2 3 4 5; do curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost/api/jobs -H 'content-type: application/json' -d '{"layout":4,"team_size":8,"episodes":20}'; done
```

Expect five `201`s, then within about a minute a second `couch-ray-sim-worker-…` pod that becomes `Running`.

**Check 5: every job finishes.** Repeat until there are no `queued`, `starting` or `running` left. All must be
`succeeded`:

```bash
curl -s localhost/api/jobs | python3 -m json.tool | grep '"status"' | sort | uniq -c
```

**Check 6: Ray removes the extra worker.** About a minute after the last job ends, the second worker pod is
`Terminating` in the second window, and one worker is left.

Then record the state, and stop recording:

```bash
make status; date
```

```bash
exit
```

**Step 2 is done when all six checks pass.**

## 5. Stop or remove

| To | Run | What stays |
|---|---|---|
| Pause everything and free memory | `docker stop couch-control-plane couch-worker couch-worker2` | Everything; `docker start …` resumes it |
| Remove the service, keep the cluster | `make undeploy`, then `kubectl -n couch delete pvc data-couch-postgres-0` | The cluster and the images. **The Kubernetes job database is deleted:** `make undeploy` removes its password, so the old volume could not be used again |
| Delete the whole cluster | `make destroy` | Only the project's `models/` and `data/replays/` |

## If something fails

| You see | Likely cause |
|---|---|
| `ErrImageNeverPull` | The image is not on that worker: run `make images` again |
| `ImagePullBackOff` on PostgreSQL, Valkey or Traefik | The nodes could not download it; check the internet connection, then `kubectl -n couch delete pod <name>` |
| A pod stays `Pending` | Not enough memory for Docker: `kubectl -n couch describe pod <name>` shows why. Raise Docker's memory, or set `ray.maxWorkers: 1` in `values.yaml` and run `make deploy` |
| The dispatcher keeps printing `waiting for the Ray head` | `kubectl -n couch get raycluster` and `kubectl -n couch describe pod -l ray.io/node-type=head` |
| `curl localhost/api/readyz` is refused | Traefik is not running: `kubectl -n traefik get pods` |
| Jobs fail with a start timeout during Check 4 | The second worker took more than 2 minutes to start: raise `SIM_START_TIMEOUT_S` in `values.yaml` and run `make deploy` |
| The second worker is never removed | `kubectl -n couch logs <head pod> -c autoscaler | tail -30` and send me the output |
