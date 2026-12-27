# syntax=docker/dockerfile:1
# The ray-sim image: Ray, CPU-only torch, VMAS and the simulation code. It runs both the Ray head (or workers) and
# the dispatcher, so every Ray process has the same code and the same policy. Build from the project root:
#   docker build -f service/dispatcher/Dockerfile -t couch-ray-sim .
FROM rayproject/ray:2.61.0-py312 AS code
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 RAY_USAGE_STATS_ENABLED=0
WORKDIR /app
# On its own first: the CPU-only build is much smaller than the default one, and this layer rarely changes.
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY service/requirements/common.txt service/requirements/sim.txt /tmp/requirements/
RUN pip install --no-cache-dir -r /tmp/requirements/sim.txt
COPY src ./src
COPY service ./service
# Ray workers import the code from here.
ENV PYTHONPATH=/app

# The weights-only serving copy of v16 s0, made from the training checkpoint. The build fails if the checkpoint holds
# another policy than this one. The checkpoint itself stays out of the final image.
FROM code AS model
ARG POLICY_FINGERPRINT=c13448dc5d1ef697f2036a657379c54e2240e775065adbe81e239502f10deb99
COPY checkpoints/mappo_mix_v16_s0/latest.pt /tmp/latest.pt
RUN python -m service.simcore.cli export --src /tmp/latest.pt --dst /tmp/model/v16_s0_serving.pt \
    --expect "$POLICY_FINGERPRINT"

FROM code
COPY --from=model /tmp/model ./models
# Fail the build, not the first job, if something the simulation imports is missing.
RUN python -c "import service.dispatcher.main, service.dispatcher.actor, service.simcore.runner, src.training.evaluate"
# Ray looks for its authentication token here. Compose mounts a volume on it, which takes over this folder's owner.
RUN mkdir -p -m 700 /home/ray/.ray
CMD ["python", "-m", "service.dispatcher.main"]
