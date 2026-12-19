# Phase 2: the simulation service on a local kind cluster with KubeRay. Needs Docker, kind, helm and kubectl.
#   make cluster    create the kind cluster and install KubeRay and Traefik (once)
#   make images     tag the Compose images as :phase1 and load them onto the kind workers
#   make deploy     install or update the service (deploy/helm/sim-platform)
#   make status     show the pods and the Ray cluster
#   make undeploy   remove the service, keep the cluster
#   make destroy    delete the whole cluster (the project's models/ and data/replays/ stay)
# Build the images first with `docker compose build`.

CLUSTER   := couch
NAMESPACE := couch
RELEASE   := couch
KUBERAY   := 1.8.0
TRAEFIK   := 43.3.0
IMAGES    := couch-ray-sim couch-api couch-frontend
WORKERS   := $(CLUSTER)-worker,$(CLUSTER)-worker2

.PHONY: cluster images deploy status undeploy destroy

cluster:
	@kind get clusters 2>/dev/null | grep -qx $(CLUSTER) || deploy/kind/create_cluster.sh
	helm repo add kuberay https://ray-project.github.io/kuberay-helm/ --force-update
	helm repo add traefik https://traefik.github.io/charts --force-update
	helm upgrade --install kuberay-operator kuberay/kuberay-operator --version $(KUBERAY) \
	  --namespace kuberay-system --create-namespace --wait
	helm upgrade --install traefik traefik/traefik --version $(TRAEFIK) \
	  --namespace traefik --create-namespace -f deploy/kind/traefik-values.yaml --wait

images:
	@for i in $(IMAGES); do docker tag $$i $$i:phase1 && echo "tagged $$i:phase1"; done
	@for i in $(IMAGES); do kind load docker-image $$i:phase1 --name $(CLUSTER) --nodes $(WORKERS); done

deploy:
	helm upgrade --install $(RELEASE) deploy/helm/sim-platform --namespace $(NAMESPACE) --create-namespace
	@echo "Watch the pods start with: kubectl -n $(NAMESPACE) get pods -w"

status:
	kubectl -n $(NAMESPACE) get pods -o wide
	kubectl -n $(NAMESPACE) get raycluster

undeploy:
	helm uninstall $(RELEASE) --namespace $(NAMESPACE)

destroy:
	kind delete cluster --name $(CLUSTER)
