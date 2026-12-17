# Phase 2 Step 1: kind and KubeRay

Step 1 of Phase 2 in [production_plan_simulation_quick.md](production_plan_simulation_quick.md). It proves that the
`couch-ray-sim` image works in a Kubernetes cluster managed by KubeRay, before Step 2 moves the whole service there.

| File | What it is |
|---|---|
| [deploy/kind/cluster.yaml](../deploy/kind/cluster.yaml) | The cluster: 1 control-plane node, 2 workers, port 80 for Step 2 |
| [deploy/kind/create_cluster.sh](../deploy/kind/create_cluster.sh) | Creates it, with this project's path filled in |
| [deploy/kind/smoke-raycluster.yaml](../deploy/kind/smoke-raycluster.yaml) | A small test Ray cluster: a head with no CPUs and one worker with 2 |
| [deploy/kind/smoke_actor.py](../deploy/kind/smoke_actor.py) | Check 3: starts a `SimulationActor` on the cluster |

Both workers see this project's `models/` (read-only) and `data/replays/` at `/data/models` and `/data/replays`, the
same folders Compose uses. Only the `couch-ray-sim` image is loaded for now; the API and page images follow in Step 2.

## 0. Before you start

- **Disk:** at least 25 GB free. kind keeps a copy of the image on each worker. `docker system df` shows what Docker
  uses; `docker system prune` frees old layers, but read its list before you confirm.
- **Memory:** give Docker Desktop at least 8 GB (Settings → Resources).
- **Stop Compose** (keeps the jobs and replays):

```bash
docker compose down
```

## 1. Install kind and Helm

```bash
brew install kind helm
```

## 2. Create the cluster

```bash
deploy/kind/create_cluster.sh
```

```bash
kubectl get nodes
```

Expect three nodes, `Ready`: `couch-control-plane`, `couch-worker` and `couch-worker2`.

## 3. Install KubeRay

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
```

```bash
helm install kuberay-operator kuberay/kuberay-operator --version 1.8.0 --namespace kuberay-system --create-namespace
```

```bash
kubectl -n kuberay-system rollout status deploy/kuberay-operator
```

## 4. Load the image

The fixed tag matters: Kubernetes would try to download an image tagged `latest` from the internet.

```bash
docker tag couch-ray-sim couch-ray-sim:phase1
```

```bash
kind load docker-image couch-ray-sim:phase1 --name couch --nodes couch-worker,couch-worker2
```

## 5. Start the test Ray cluster

```bash
kubectl apply -f deploy/kind/smoke-raycluster.yaml
```

```bash
kubectl wait --for=condition=Ready pod -l ray.io/cluster=couch-smoke --timeout=300s
```

Keep the pod names for the checks:

```bash
HEAD=$(kubectl get pod -l ray.io/cluster=couch-smoke,ray.io/node-type=head -o name); WORKER=$(kubectl get pod -l ray.io/cluster=couch-smoke,ray.io/node-type=worker -o name); echo $HEAD $WORKER
```

## 6. The checks

**Check 1: the worker joined, with the token on.** Expect 1 worker node and `2.0 CPU` in total.

```bash
kubectl exec $HEAD -- ray status
```

**Check 2: a simulation runs in the worker pod.** The last line is the result, with `"type": "result"`.

```bash
kubectl exec $WORKER -- python -m service.simcore.cli --layout 4 --team-size 8 --episodes 2 --print-every 0 | tail -1
```

**Check 3: a SimulationActor starts and loads v16,** as the dispatcher will use it. Expect `OK` on the last line.

```bash
kubectl exec -i $HEAD -- python - < deploy/kind/smoke_actor.py
```

**Check 4: the replay folder can be written.** Expect `writable`.

```bash
kubectl exec $WORKER -- sh -c 'touch /data/replays/.write-test && rm /data/replays/.write-test && echo writable'
```

**Step 1 is done when all four pass.**

## 7. Clean up

Remove the test Ray cluster. Keep the kind cluster: Step 2 uses it.

```bash
kubectl delete -f deploy/kind/smoke-raycluster.yaml
```

To pause the cluster and free its memory, and to start it again later:

```bash
docker stop couch-control-plane couch-worker couch-worker2
```

```bash
docker start couch-control-plane couch-worker couch-worker2
```

To delete it completely (the project's `models/` and `data/replays/` stay):

```bash
kind delete cluster --name couch
```

## If something fails

| You see | Likely cause |
|---|---|
| `missing folder` or `models/v16_s0_serving.pt is missing` from the script | Create the model: `.venv/bin/python -m service.simcore.cli export` |
| Pod status `ErrImageNeverPull` | Step 4 was skipped, or the image was loaded under another tag |
| Pod stays `Pending` | Not enough CPU or memory for Docker: see `kubectl describe pod <name>` |
| `ray status` reports an authentication error | Send the output of `kubectl describe raycluster couch-smoke` |
| Port 80 already in use when creating the cluster | Something else on the Mac uses port 80; stop it, or change `hostPort` in `cluster.yaml` |
