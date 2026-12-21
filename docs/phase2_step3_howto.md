# Phase 2 Step 3: monitoring and the load test

Step 3 of Phase 2 in [production_plan_simulation_quick.md](production_plan_simulation_quick.md). It adds Prometheus and
Grafana to the cluster from [Step 2](phase2_step2_howto.md), then puts the service under load with k6.

| File | What it is |
|---|---|
| [deploy/kind/monitoring-values.yaml](../deploy/kind/monitoring-values.yaml) | Settings for Prometheus and Grafana, kept small to save memory |
| [monitoring.yaml](../deploy/helm/sim-platform/templates/monitoring.yaml) in the chart | Tells Prometheus to collect from the API, the dispatcher and Ray, and gives Grafana the dashboards |
| [dashboards/](../deploy/helm/sim-platform/dashboards/) in the chart | "Carry the Couch" (ours) and Ray's default dashboard |
| [loadtest/smoke_and_load.js](../loadtest/smoke_and_load.js) | The k6 test |

**What the dashboard measures**

- **Time to first frame:** from submitting a job to the first message a viewer gets, so it includes the queue.
- **Queue wait** and **start delay:** its two parts, to see which one is slow. Retried jobs are left out of the first two.
- Prometheus holds totals, not single jobs. Single jobs stay in PostgreSQL (`GET /jobs`).

Ray's metrics pages ask for Ray's secret token. Prometheus reads it from the Secret the chart already has, so the
protection stays on.

## 0. Before you start

- The Step 2 service is running: `make status`. If you paused the cluster, start it with
  `docker start couch-control-plane couch-worker couch-worker2`.
- No job is running: updating the service restarts Ray.
- k6 is installed: `k6 version` (`brew install k6`).
- **Disk: 12 GB free or more** (`df -h /`). Loading the rebuilt image needs up to 5 GB for a while, and monitoring adds
  about 2 GB.

To record the run as proof (type `exit` at the end). Give every window its own file name:

```bash
script -t 0 docs/proof/phase2_step3_$(date +%Y-%m-%d).log
```

## 1. Measure the memory first

Both Ray workers may use up to 3 GiB each, and monitoring needs about 1 to 1.5 GB more. Submit five jobs:

```bash
for i in 1 2 3 4 5; do curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost/api/jobs -H 'content-type: application/json' -d '{"layout":4,"team_size":8,"episodes":20}'; done
```

About 40 seconds later, while two workers are running:

```bash
kubectl -n couch get pods -l ray.io/node-type=worker; docker stats --no-stream couch-control-plane couch-worker couch-worker2
```

Add up the three `MEM USAGE` values:

| Total | Do this |
|---|---|
| Up to 8 GiB | Carry on |
| More than 8 GiB | Stop. Set `workerMemory: 2Gi` in `deploy/helm/sim-platform/values.yaml`, or give Docker more memory, then measure again |

## 2. Rebuild and load the Ray image

The dispatcher has two new timings, so its image is rebuilt and tagged `:phase2`. The other two images don't change.

```bash
docker compose build ray-head
```

```bash
make images
```

## 3. Install Prometheus and Grafana

```bash
make monitoring
```

It waits until everything is ready, which takes a few minutes the first time.

## 4. Update the service

```bash
make deploy
```

```bash
kubectl -n couch get pods -w
```

This adds the monitors and dashboards, and restarts the dispatcher and the Ray pods with the new image. The dispatcher
may restart once or twice while Ray comes back. Wait until all pods are ready, then press Ctrl+C. The job database is
kept.

## 5. Checks: monitoring

**Check 1: Prometheus collects from every part.** In a second window:

```bash
make prometheus
```

In the first window, list the service's targets:

```bash
curl -s 'localhost:9090/api/v1/targets?state=active' | python3 -c "import json,sys; [print(t['health'], t['scrapePool'], t['lastError']) for t in json.load(sys.stdin)['data']['activeTargets'] if '/couch/' in t['scrapePool']]"
```

Expect six lines, all `up`: the API, the dispatcher, three for the Ray head and one for the Ray worker.

**Check 2: the dashboard follows a job.** In a third window:

```bash
make grafana
```

Open http://localhost:3000/d/carry-the-couch (no login needed), then start a run at http://localhost. "Running jobs" goes
to 1, then back to 0, and the time to first frame appears. Ray's own dashboard is under Dashboards → Default Dashboard.

## 6. Checks: load test

**Check 3: smoke test.** One user, three jobs, one after the other. Expect three `✓` thresholds.

```bash
make smoke
```

**Check 4: load test.** From 1 to 20 users over 10 minutes, then up to 3 minutes for the last jobs. Keep the Mac plugged
in, close heavy apps, and watch the dashboard.

```bash
make load
```

| Limit | Meaning |
|---|---|
| `http_req_failed` under 1% | The API answers |
| `jobs_succeeded` 100% | Every job ends as `succeeded` |
| `time_to_first_frame` p95 under 60 s (5 s in the smoke test) | Users don't wait too long. 4 jobs run at once, so with 20 users most of this is the queue |

The 60 s limit is an estimate from the speed test. If only that one fails, the result is still useful: it shows how
many users this laptop serves within the limit.

**Check 5: Grafana shows the load.** Set the time range to the last 30 minutes and take a screenshot of the dashboard
with the address bar, saved as `docs/proof/phase2_step3_dashboard.png`. It should show the queue growing, Ray workers
going from 1 to 2, and jobs finishing.

**Check 6: back to normal.** About two minutes after the test, one Ray worker is left and nothing was killed for memory:

```bash
date; make status; kubectl get pods -A | grep -E 'OOMKilled|CrashLoop' || echo "no pod in trouble"
```

**Step 3 is done when all six checks pass.** Close Prometheus and Grafana with Ctrl+C, then type `exit` to end the
recording.

The figures describe this laptop: k6, the browser and the cluster share it.

## 7. Remove the monitoring

This frees its memory. Grafana's history is lost; the service keeps running.

```bash
helm uninstall monitoring --namespace monitoring
```

## If something fails

| You see | Likely cause |
|---|---|
| `ErrImageNeverPull` on Ray or the dispatcher | `couch-ray-sim:phase2` is not on that worker: run `make images` |
| Check 1 lists nothing | `make deploy` ran before `make monitoring`: run `make deploy` again |
| A Ray target is `down` with `401` or `403` | Ray refused the token: send me the line |
| `make monitoring` times out | `kubectl -n monitoring get pods`: an image is still downloading, or there is not enough memory |
| A pod is `OOMKilled` | Send me `kubectl -n couch get pods` and the dashboard's "Memory by pod" panel |
| k6 prints `HTTP 429` | The queue is full (100 jobs): other jobs are waiting too |
| "Time to first frame" is empty | No job started in the last 2 minutes, or the dispatcher still runs the old image |
