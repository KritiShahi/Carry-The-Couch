# Phase 2: the simulation service on a local kind cluster with KubeRay. Needs Docker, kind, helm and kubectl.
#   make cluster    create the kind cluster and install KubeRay and Traefik (once)
#   make images     tag the Compose images and load them onto the kind workers
#   make monitoring install Prometheus and Grafana (then `make deploy` adds the monitors and dashboards)
#   make deploy     install or update the service (deploy/helm/sim-platform)
#   make grafana    open Grafana on http://localhost:3000 (Ctrl+C closes it)
#   make prometheus open Prometheus on http://localhost:9090 (Ctrl+C closes it)
#   make smoke      load test with 1 user; make load: 1 to 20 users over 10 minutes. Needs k6
#   make status     show the pods and the Ray cluster
#   make undeploy   remove the service, keep the cluster
#   make destroy    delete the whole cluster (the project's models/ and data/replays/ stay)
# Build the images first with `docker compose build`.
#
# Checks (they don't touch the cluster):
#   make ci         lint, all tests, the frontend build and the chart. Needs .venv, node and helm, and Docker running
#   make ci-images  build all three images
#
# AWS (docs/a3_part1_howto.md). Uses your AWS profile "couch"; needs terraform and the aws command:
#   make aws-base-plan   show the parts that stay between sessions: data bucket, image registry, GitHub's access
#   make aws-base        create or update them, after asking

CLUSTER   := couch
NAMESPACE := couch
RELEASE   := couch
KUBERAY   := 1.8.0
TRAEFIK   := 43.3.0
PROMSTACK := 96.8.2
# image:tag on the cluster, as in deploy/helm/sim-platform/values.yaml
IMAGES    := couch-ray-sim:a3 couch-api:a3 couch-frontend:a3
WORKERS   := $(CLUSTER)-worker,$(CLUSTER)-worker2

.PHONY: cluster images monitoring deploy grafana prometheus smoke load status undeploy destroy ci ci-images aws-base-plan aws-base

cluster:
	@kind get clusters 2>/dev/null | grep -qx $(CLUSTER) || deploy/kind/create_cluster.sh
	helm repo add kuberay https://ray-project.github.io/kuberay-helm/ --force-update
	helm repo add traefik https://traefik.github.io/charts --force-update
	helm upgrade --install kuberay-operator kuberay/kuberay-operator --version $(KUBERAY) \
	  --namespace kuberay-system --create-namespace --wait
	helm upgrade --install traefik traefik/traefik --version $(TRAEFIK) \
	  --namespace traefik --create-namespace -f deploy/kind/traefik-values.yaml --wait

images:
	@for i in $(IMAGES); do docker tag $${i%%:*} $$i && echo "tagged $$i" || exit 1; done
	@for i in $(IMAGES); do kind load docker-image $$i --name $(CLUSTER) --nodes $(WORKERS) || exit 1; done

monitoring:
	helm repo add prometheus-community https://prometheus-community.github.io/helm-charts --force-update
	helm upgrade --install monitoring prometheus-community/kube-prometheus-stack --version $(PROMSTACK) \
	  --namespace monitoring --create-namespace -f deploy/kind/monitoring-values.yaml --wait --timeout 10m

deploy:
	helm upgrade --install $(RELEASE) deploy/helm/sim-platform --namespace $(NAMESPACE) --create-namespace
	@echo "Watch the pods start with: kubectl -n $(NAMESPACE) get pods -w"

grafana:
	@echo "Grafana: http://localhost:3000/d/carry-the-couch  (Ctrl+C closes it)"
	kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80

prometheus:
	@echo "Prometheus: http://localhost:9090/targets  (Ctrl+C closes it)"
	kubectl -n monitoring port-forward svc/monitoring-prometheus 9090:9090

smoke load:
	k6 run --no-usage-report -e MODE=$@ loadtest/smoke_and_load.js

status:
	kubectl -n $(NAMESPACE) get pods -o wide
	kubectl -n $(NAMESPACE) get raycluster

undeploy:
	helm uninstall $(RELEASE) --namespace $(NAMESPACE)

destroy:
	kind delete cluster --name $(CLUSTER)

ci:
	@scripts/ci.sh

ci-images:
	docker compose build

aws-base-plan:
	@deploy/aws/base.sh plan

aws-base:
	@deploy/aws/base.sh apply
