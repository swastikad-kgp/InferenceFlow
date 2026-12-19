
import asyncio
import time
import uuid

from app.core.cache import (
    InferenceCache,
    CacheKey,
    CacheValue
)
from app.core.batcher import DynamicBatcher
from app.core.metrics import metrics

from app.schemas.inference import (
    InferenceRequest,
    InferenceResponse
)


class CachedInferenceEngine:

    def __init__(
        self,
        batcher: DynamicBatcher,
        cache: InferenceCache,
        enabled: bool = True
    ):

        self.batcher = batcher
        self.cache = cache
        self.enabled = enabled

        self._inflight: dict[
            CacheKey, asyncio.Task[CacheValue]
        ] = {}

    async def _compute_and_cache(
        self,
        key: CacheKey,
        request: InferenceRequest
    ) -> CacheValue:

        try:

            response = await self.batcher.submit(
                request
            )

            result = (
                response.prediction,
                response.confidence
            )

            self.cache.put(key, result)

            return result

        finally:

            self._inflight.pop(key, None)

            metrics.set_gauge(
                "singleflight_active_keys",
                len(self._inflight)
            )

    @staticmethod
    def _observe_task_result(
        task: asyncio.Task
    ) -> None:

        if not task.cancelled():
            task.exception()

    async def infer(
        self,
        request: InferenceRequest
    ) -> InferenceResponse:

        start = time.perf_counter()

        key = (
            request.model,
            request.text
        )

        if not self.enabled:

            response = await self.batcher.submit(
                request
            )

            prediction = response.prediction
            confidence = response.confidence

        else:

            cached = self.cache.get(key)

            if cached is not None:

                prediction, confidence = cached

            else:

                task = self._inflight.get(key)

                if task is None:

                    task = asyncio.create_task(
                        self._compute_and_cache(
                            key,
                            request
                        )
                    )

                    self._inflight[key] = task

                    task.add_done_callback(
                        self._observe_task_result
                    )

                    metrics.increment(
                        "singleflight_leaders_total"
                    )

                    metrics.set_gauge(
                        "singleflight_active_keys",
                        len(self._inflight)
                    )

                else:

                    metrics.increment(
                        "singleflight_followers_total"
                    )

                prediction, confidence = (
                    await asyncio.shield(task)
                )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        return InferenceResponse(
            request_id=str(uuid.uuid4()),
            model=request.model,
            prediction=prediction,
            confidence=confidence,
            latency_ms=latency_ms
        )


    async def drain(self) -> None:

        while self._inflight:

            tasks = list(
                self._inflight.values()
            )

            await asyncio.gather(
                *tasks,
                return_exceptions=True
            )