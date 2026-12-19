
import os
import time


from fastapi import FastAPI, Request, HTTPException
from contextlib import asynccontextmanager

from app.api.routes import (
    router,
    batcher,
    cache,
    registry,
    cache_enabled,
    request_timeout_ms,
    cached_engine
)
from app.core.metrics import metrics, render_prometheus
from fastapi.responses import PlainTextResponse
from app.core.warmup import warmup_models


warmup_enabled = (
    os.getenv("WARMUP_ENABLED", "false").lower()
    == "true"
)

warmup_runs = int(
    os.getenv("WARMUP_RUNS", "3")
)

if warmup_runs < 1:
    raise ValueError(
        "WARMUP_RUNS must be positive"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):

    if warmup_enabled:

        await warmup_models(
            registry,
            runs=warmup_runs
        )

    await batcher.start()

    try:
        yield

    finally:

        try:

            await cached_engine.drain()

        finally:

            await batcher.stop()
app = FastAPI(
    title="InferenceFlow",
    description="Intelligent ML model inference and serving engine",
    version="0.1.0",
    lifespan=lifespan
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    monitored_paths = {
        "/predict": "baseline",
        "/predict/batch": "batching",
        "/predict/cached": "cached"
    }

    method = monitored_paths.get(request.url.path)

    if method is None or request.method != "POST":
        return await call_next(request)

    start = time.perf_counter()

    metrics.increment("requests_total")
    metrics.increment(f"{method}_requests_total")

    metrics.adjust_gauge("requests_in_flight", 1)

    try:

        response = await call_next(request)

        if response.status_code < 400:

            metrics.increment("requests_successful")
            metrics.increment(
                f"{method}_requests_successful"
            )

        else:

            metrics.increment("requests_failed")
            metrics.increment(
                f"{method}_requests_failed"
            )

            if response.status_code == 503:

                metrics.increment(
                    "requests_overloaded_total"
                )

            elif response.status_code == 504:

                metrics.increment(
                    "requests_deadline_exceeded_total"
                )

            elif response.status_code >= 500:

                metrics.increment(
                    "requests_server_errors_total"
                )

            else:

                metrics.increment(
                    "requests_client_errors_total"
                )

        metrics.increment(
            f"http_status_{response.status_code}_total"
        )

        return response

    except Exception:

        metrics.increment("requests_failed")
        metrics.increment(f"{method}_requests_failed")

        metrics.increment(
            "requests_server_errors_total"
        )

        raise

    finally:

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        metrics.observe(
            "request_latency_ms",
            latency_ms
        )

        metrics.observe(
            f"{method}_request_latency_ms",
            latency_ms
        )

        metrics.adjust_gauge(
            "requests_in_flight", -1
        )


app.include_router(router)


@app.get("/")
def root():

    return {
        "service": "InferenceFlow",
        "status": "running"
    }


@app.get("/health")
async def health():

    worker = batcher.worker_task

    if not batcher.accepting_requests or worker is None or worker.done():
        raise HTTPException(
            status_code=503,
            detail="Inference worker unavailable"
        )

    return {"status": "healthy"}


@app.get("/metrics")
async def get_metrics():

    snapshot = metrics.snapshot()

    snapshot["cache"] = {
        "enabled": cache_enabled,
        **cache.stats()
    }

    snapshot["batcher"] = {
        "queue_depth": batcher.queue.qsize(),
        "max_queue_size": batcher.max_queue_size,
        "max_batch_size": batcher.max_batch_size,
        "max_wait_ms": batcher.max_wait_ms,
        "accepting_requests": batcher.accepting_requests
    }

    snapshot["configuration"] = {
        "request_timeout_ms": request_timeout_ms,
        "warmup_enabled": warmup_enabled,
        "warmup_runs": warmup_runs,
        "cache_enabled": cache_enabled,
        "cache_capacity": cache.capacity
    }

    return snapshot

@app.get("/metrics/prometheus")
async def prometheus_metrics():

    snapshot = await get_metrics()

    return PlainTextResponse(
        content=render_prometheus(snapshot),
        media_type="text/plain; version=0.0.4"
    )
