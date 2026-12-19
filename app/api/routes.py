
import asyncio
import math
import os

from fastapi import APIRouter, HTTPException

from app.core.batcher import (
    DynamicBatcher,
    BatcherOverloadedError
)
from app.core.registry import ModelRegistry
from app.core.engine import InferenceEngine
from app.core.cache import InferenceCache
from app.core.cached_engine import CachedInferenceEngine
from app.core.metrics import metrics

from app.models.sentiment import SentimentModel

from app.schemas.inference import (
    InferenceRequest,
    InferenceResponse
)


router = APIRouter()

registry = ModelRegistry()

registry.register(
    "sentiment",
    SentimentModel()
)

engine = InferenceEngine(registry)

batcher = DynamicBatcher(
    registry,
    max_batch_size=int(
        os.getenv("MAX_BATCH_SIZE", "8")
    ),
    max_wait_ms=float(
        os.getenv("MAX_WAIT_MS", "10.0")
    ),
    max_queue_size=int(
        os.getenv("MAX_QUEUE_SIZE", "128")
    )
)

cache = InferenceCache(
    capacity=int(
        os.getenv("CACHE_CAPACITY", "1024")
    )
)

cache_enabled = (
    os.getenv("CACHE_ENABLED", "true").lower()
    == "true"
)

request_timeout_ms = float(
    os.getenv("REQUEST_TIMEOUT_MS", "30000")
)

if (
    not math.isfinite(request_timeout_ms)
    or request_timeout_ms <= 0
):
    raise ValueError(
        "REQUEST_TIMEOUT_MS must be finite and positive"
    )

cached_engine = CachedInferenceEngine(
    batcher=batcher,
    cache=cache,
    enabled=cache_enabled
)


@router.get("/models")
def list_models():

    return {
        "models": [
            {
                "name": name,
                "loaded": registry.is_loaded(name)
            }
            for name in registry.list_models()
        ]
    }


@router.post(
    "/predict",
    response_model=InferenceResponse
)
def predict(request: InferenceRequest):

    if request.model not in registry.list_models():

        raise HTTPException(
            status_code=404,
            detail=f"Model '{request.model}' not found"
        )

    return engine.infer(request)


@router.post(
    "/predict/batch",
    response_model=InferenceResponse
)
async def predict_batch(request: InferenceRequest):

    if request.model not in registry.list_models():

        raise HTTPException(
            status_code=404,
            detail=f"Model '{request.model}' not found"
        )

    deadline = asyncio.timeout(
        request_timeout_ms / 1000.0
    )

    try:

        async with deadline:
            return await batcher.submit(request)

    except BatcherOverloadedError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error

    except TimeoutError as error:

        if not deadline.expired():
            raise

        metrics.increment(
            "request_timeouts_total"
        )

        metrics.increment(
            "batching_request_timeouts_total"
        )

        raise HTTPException(
            status_code=504,
            detail="Inference request deadline exceeded"
        ) from error


@router.post(
    "/predict/cached",
    response_model=InferenceResponse
)
async def predict_cached(request: InferenceRequest):

    if request.model not in registry.list_models():

        raise HTTPException(
            status_code=404,
            detail=f"Model '{request.model}' not found"
        )

    deadline = asyncio.timeout(
        request_timeout_ms / 1000.0
    )

    try:

        async with deadline:
            return await cached_engine.infer(request)

    except BatcherOverloadedError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error

    except TimeoutError as error:

        if not deadline.expired():
            raise

        metrics.increment(
            "request_timeouts_total"
        )

        metrics.increment(
            "cached_request_timeouts_total"
        )

        raise HTTPException(
            status_code=504,
            detail="Inference request deadline exceeded"
        ) from error


@router.get("/cache/stats")
def cache_stats():

    return {
        "enabled": cache_enabled,
        **cache.stats()
    }
