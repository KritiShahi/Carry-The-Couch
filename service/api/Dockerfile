# syntax=docker/dockerfile:1
# The api image: FastAPI only, no torch and no Ray. Build from the project root:
#   docker build -f service/api/Dockerfile -t couch-api .
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY service/requirements/common.txt service/requirements/api.txt /tmp/requirements/
RUN pip install --no-cache-dir -r /tmp/requirements/api.txt
COPY service ./service
# Fail the build, not the first start, if something the API imports is missing.
RUN python -c "import service.api.app"
# By number, so Kubernetes can tell that it is not root.
RUN useradd --uid 10001 app
USER 10001
# 9102: metrics, for Prometheus only
EXPOSE 8000 9102
# The pings keep quiet live streams open through proxies and load balancers, and find viewers who vanished.
CMD ["uvicorn", "service.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--ws-ping-interval", "15", "--ws-ping-timeout", "20"]
