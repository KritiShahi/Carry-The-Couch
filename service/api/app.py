"""FastAPI app for the simulation service.

    uvicorn service.api.app:app --port 8000

Endpoints (see service/contracts.md):
    POST /jobs                   submit {layout, team_size, episodes[, seed]}; 201, 422 invalid, 429 queue full
    GET  /jobs?status=&limit=    list jobs, newest first
    GET  /jobs/{id}              status, progress and result
    POST /jobs/{id}/cancel       cancel a queued job, or ask a running one to stop; 202, 404, 409
    POST /jobs/{id}/focus        choose which episode of a running job is streamed; 202, 404, 409, 422
    GET  /config                 what a job may ask for: layouts, team sizes, episode limits
    WS   /jobs/{id}/stream       start message, live frames, then the result (or an end message)
    GET  /healthz  /readyz

Prometheus metrics are on a port of their own (SIM_API_METRICS_PORT), not on the API's.
"""
import asyncio
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager
from typing import Optional
from uuid import UUID

import valkey.asyncio as avalkey
from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from prometheus_client import Counter, Gauge, Histogram, start_http_server
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from .. import jobstore as js
from ..migrate import upgrade
from ..models import (TERMINAL, Config, EpisodeCap, FocusRequest, JobList, JobOut, JobRequest, JobStatus,
                      Progress)
from ..settings import (SERVICE, ServiceSettings, cancel_key, channel, focus_key, progress_key, result_key,
                        start_key)
from ..simcore.config import LIMITS

log = logging.getLogger("uvicorn.error")   # the logger uvicorn prints

REQUESTS = Counter("sim_api_requests_total", "HTTP requests", ["method", "route", "status"])
LATENCY = Histogram("sim_api_request_seconds", "HTTP request latency", ["method", "route"])
JOBS = Gauge("sim_jobs", "Jobs in PostgreSQL by status", ["status"])
QUEUE = Gauge("sim_queue_length", "Jobs waiting in the queue")
VIEWERS = Gauge("sim_api_stream_viewers", "Open WebSocket streams")

DB_RECHECK_S = 5.0   # while streaming, also check PostgreSQL this often, in case an end message was missed


def _end_message(row) -> str:
    """The terminal message for a finished job, rebuilt from PostgreSQL once the Valkey key has expired."""
    if row["status"] == JobStatus.succeeded.value and row["result"]:
        return json.dumps(row["result"])
    return json.dumps({"type": "end", "job_id": str(row["id"]), "status": row["status"], "error": row["error"]})


async def _until_gone(ws: WebSocket) -> None:
    """Returns when the viewer leaves. Viewers send nothing, so anything else that arrives is ignored."""
    while (await ws.receive())["type"] != "websocket.disconnect":
        pass


def create_app(settings: ServiceSettings = SERVICE, migrate: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if migrate:
            await asyncio.to_thread(upgrade, settings.database_url)
        app.state.pool = AsyncConnectionPool(settings.database_url, min_size=1, max_size=10, open=False,
                                             kwargs={"autocommit": True, "row_factory": dict_row})
        await app.state.pool.open()
        app.state.vk = avalkey.Valkey.from_url(settings.valkey_url)
        server, counting = None, None
        if settings.api_metrics_port:
            server, _ = start_http_server(settings.api_metrics_port)
            counting = asyncio.create_task(count_jobs())
        try:
            yield
        finally:
            if server is not None:
                counting.cancel()
                await asyncio.gather(counting, return_exceptions=True)
                await asyncio.to_thread(server.shutdown)
                server.server_close()
            await app.state.pool.close()
            await app.state.vk.aclose()

    app = FastAPI(title="Carry the Couch simulation service", lifespan=lifespan)

    async def one(sql: str, params: dict):
        async with app.state.pool.connection() as conn:
            cur = await conn.execute(sql, params)
            return await cur.fetchone()

    async def many(sql: str, params: dict):
        async with app.state.pool.connection() as conn:
            cur = await conn.execute(sql, params)
            return await cur.fetchall()

    async def count_jobs():
        """Keep the job gauges current. While the database can't be reached they show no value, not an old one."""
        reachable = True
        while True:
            try:
                counts = {r["status"]: r["n"] for r in await many(js.COUNT_BY_STATUS, {})}
                reachable = True
            except Exception as e:
                counts = None
                if reachable:
                    log.warning("cannot count jobs for the metrics: %s", type(e).__name__)
                reachable = False
            for s in JobStatus:
                JOBS.labels(s.value).set(float("nan") if counts is None else counts.get(s.value, 0))
            QUEUE.set(float("nan") if counts is None else counts.get("queued", 0))
            await asyncio.sleep(settings.api_metrics_refresh_s)

    async def job_out(row) -> JobOut:
        out = JobOut(**row)
        if out.status not in (JobStatus.queued,):
            raw = await app.state.vk.get(progress_key(row["id"]))
            if raw:
                out.progress = Progress(**json.loads(raw))
        return out

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        route = getattr(request.scope.get("route"), "path", "unmatched")
        REQUESTS.labels(request.method, route, response.status_code).inc()
        LATENCY.labels(request.method, route).observe(time.perf_counter() - t0)
        return response

    # ------------------------------------------------------------------ jobs
    @app.post("/jobs", status_code=201, response_model=JobOut)
    async def submit(req: JobRequest):
        seed = req.seed if req.seed is not None else secrets.randbelow(2**31 - 1)
        row = await one(js.INSERT_JOB, dict(layout=req.layout, team_size=req.team_size, episodes=req.episodes,
                                            seed=seed, max_queue=settings.max_queue))
        if row is None:
            raise HTTPException(429, f"the queue is full ({settings.max_queue} jobs); try again later",
                                headers={"Retry-After": "10"})
        return JobOut(**row)

    @app.get("/jobs", response_model=JobList)
    async def list_jobs(status: Optional[JobStatus] = None, limit: int = Query(50, ge=1, le=500)):
        rows = await many(js.LIST_JOBS, dict(status=status.value if status else None, limit=limit))
        return JobList(jobs=[JobOut(**r) for r in rows])

    @app.get("/jobs/{job_id}", response_model=JobOut)
    async def get_job(job_id: UUID):
        row = await one(js.GET_JOB, dict(id=job_id))
        if row is None:
            raise HTTPException(404, "no such job")
        return await job_out(row)

    @app.post("/jobs/{job_id}/cancel", status_code=202, response_model=JobOut)
    async def cancel(job_id: UUID):
        vk = app.state.vk
        row = await one(js.CANCEL_QUEUED, dict(id=job_id))
        if row is not None:   # never started: done at once; tell any viewer
            msg = json.dumps({"type": "end", "job_id": str(job_id), "status": "cancelled",
                              "error": "cancelled by user"})
            await vk.set(result_key(job_id), msg, ex=settings.key_ttl_s)
            await vk.publish(channel(job_id), msg)
            return JobOut(**row)
        row = await one(js.FLAG_CANCEL, dict(id=job_id))
        if row is not None:   # running: the actor sees this key within 0.2 s and stops
            await vk.set(cancel_key(job_id), "1", ex=settings.key_ttl_s)
            return await job_out(row)
        row = await one(js.GET_JOB, dict(id=job_id))
        if row is None:
            raise HTTPException(404, "no such job")
        raise HTTPException(409, f"job already {row['status']}")

    @app.post("/jobs/{job_id}/focus", status_code=202, response_model=JobOut)
    async def focus(job_id: UUID, req: FocusRequest):
        """Everyone watching the job sees the new episode. The actor ignores an episode that has already ended."""
        row = await one(js.GET_JOB, dict(id=job_id))
        if row is None:
            raise HTTPException(404, "no such job")
        if req.episode >= row["episodes"]:
            raise HTTPException(422, f"this job has {row['episodes']} episodes, numbered from 0")
        if row["status"] != JobStatus.running.value:
            raise HTTPException(409, f"only a running job can switch episodes; this one is {row['status']}")
        await app.state.vk.set(focus_key(job_id), req.episode, ex=settings.key_ttl_s)
        return await job_out(row)

    @app.get("/config", response_model=Config)
    async def config():
        return Config(layouts=list(LIMITS.layouts), min_team=LIMITS.min_team, max_team=LIMITS.max_team,
                      episode_caps=[EpisodeCap(max_team_size=n, max_episodes=cap) for n, cap in LIMITS.episode_caps])

    # ------------------------------------------------------------------ live stream
    @app.websocket("/jobs/{job_id}/stream")
    async def stream(ws: WebSocket, job_id: UUID):
        await ws.accept()
        if await one(js.GET_JOB, dict(id=job_id)) is None:
            await ws.close(code=4404, reason="no such job")
            return
        vk = app.state.vk
        pubsub = vk.pubsub()
        VIEWERS.inc()
        gone = asyncio.create_task(_until_gone(ws))
        try:
            # Subscribe first, then look for a result: whatever the timing, the viewer gets the result either from
            # the key (it was stored before it was published) or from the channel.
            await pubsub.subscribe(channel(job_id))
            start = await vk.get(start_key(job_id))
            final = await vk.get(result_key(job_id))
            if final is None:
                row = await one(js.GET_JOB, dict(id=job_id))
                if JobStatus(row["status"]) in TERMINAL:
                    final = _end_message(row)
            if start:
                await ws.send_text(start.decode())
            if final is not None:
                await ws.send_text(final if isinstance(final, str) else final.decode())
                return
            last_check = time.monotonic()
            while not gone.done():   # a job can wait in the queue for minutes; do not keep a viewer who left
                msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                if msg is not None:
                    text = msg["data"].decode()
                    await ws.send_text(text)
                    if json.loads(text).get("type") in ("result", "end"):
                        return
                elif time.monotonic() - last_check > DB_RECHECK_S:
                    last_check = time.monotonic()
                    final = await vk.get(result_key(job_id))
                    if final is None:
                        row = await one(js.GET_JOB, dict(id=job_id))
                        if JobStatus(row["status"]) in TERMINAL:
                            final = _end_message(row)
                    if final is not None:
                        await ws.send_text(final if isinstance(final, str) else final.decode())
                        return
        except WebSocketDisconnect:
            pass
        finally:
            VIEWERS.dec()
            gone.cancel()
            await pubsub.unsubscribe()
            await pubsub.aclose()
            try:
                await ws.close()
            except (RuntimeError, WebSocketDisconnect):   # already closed
                pass

    # ------------------------------------------------------------------ health
    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/readyz")
    async def readyz(response: Response):
        checks = {}
        try:
            await one("SELECT 1 AS ok", {})
            checks["database"] = "ok"
        except Exception as e:
            checks["database"] = f"error: {type(e).__name__}"
        try:
            await app.state.vk.ping()
            checks["valkey"] = "ok"
        except Exception as e:
            checks["valkey"] = f"error: {type(e).__name__}"
        if any(v != "ok" for v in checks.values()):
            response.status_code = 503
        return checks

    return app


app = create_app()
