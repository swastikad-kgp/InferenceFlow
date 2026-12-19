
import asyncio
import unittest

from app.core.cache import InferenceCache
from app.core.cached_engine import CachedInferenceEngine
from app.core.batcher import BatcherOverloadedError

from app.schemas.inference import (
    InferenceRequest,
    InferenceResponse
)


class FakeBatcher:

    def __init__(self):
        self.calls = 0
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.error = None

    async def submit(self, request):

        self.calls += 1
        self.started.set()

        await self.release.wait()

        if self.error is not None:
            raise self.error

        return InferenceResponse(
            request_id="fake-request",
            model=request.model,
            prediction="POSITIVE",
            confidence=0.99,
            latency_ms=0.0
        )


class TestSingleFlight(
    unittest.IsolatedAsyncioTestCase
):

    async def asyncSetUp(self):

        self.batcher = FakeBatcher()

        self.cache = InferenceCache(
            capacity=10
        )

        self.engine = CachedInferenceEngine(
            batcher=self.batcher,
            cache=self.cache,
            enabled=True
        )

        self.request = InferenceRequest(
            model="sentiment",
            text="InferenceFlow is excellent."
        )

    async def test_identical_requests(self):

        tasks = [
            asyncio.create_task(
                self.engine.infer(self.request)
            )
            for _ in range(20)
        ]

        await asyncio.wait_for(
            self.batcher.started.wait(),
            timeout=2
        )

        self.batcher.release.set()

        results = await asyncio.wait_for(
            asyncio.gather(*tasks),
            timeout=2
        )

        self.assertEqual(self.batcher.calls, 1)

        self.assertEqual(len(results), 20)

        self.assertEqual(
            len({r.request_id for r in results}),
            20
        )

        self.assertTrue(
            all(
                r.prediction == "POSITIVE"
                for r in results
            )
        )

        self.assertEqual(
            len(self.engine._inflight), 0
        )

        self.assertEqual(
            self.cache.stats()["size"], 1
        )

    async def test_cache_reuse(self):

        self.batcher.release.set()

        await self.engine.infer(self.request)
        await self.engine.infer(self.request)

        self.assertEqual(self.batcher.calls, 1)

        self.assertEqual(
            self.cache.stats()["hits"], 1
        )

    async def test_distinct_requests(self):

        self.batcher.release.set()

        requests = [
            InferenceRequest(
                model="sentiment",
                text=f"Unique input {i}"
            )
            for i in range(5)
        ]

        await asyncio.gather(*[
            self.engine.infer(request)
            for request in requests
        ])

        self.assertEqual(self.batcher.calls, 5)

        self.assertEqual(
            self.cache.stats()["size"], 5
        )

    async def test_failure_cleanup_and_retry(self):

        self.batcher.error = BatcherOverloadedError(
            "Queue is full"
        )

        tasks = [
            asyncio.create_task(
                self.engine.infer(self.request)
            )
            for _ in range(10)
        ]

        await asyncio.wait_for(
            self.batcher.started.wait(),
            timeout=2
        )

        self.batcher.release.set()

        results = await asyncio.wait_for(
            asyncio.gather(
                *tasks,
                return_exceptions=True
            ),
            timeout=2
        )

        self.assertTrue(
            all(
                isinstance(
                    result,
                    BatcherOverloadedError
                )
                for result in results
            )
        )

        self.assertEqual(self.batcher.calls, 1)

        self.assertEqual(
            len(self.engine._inflight), 0
        )

        self.assertEqual(
            self.cache.stats()["size"], 0
        )

        self.batcher.error = None

        response = await self.engine.infer(
            self.request
        )

        self.assertEqual(
            response.prediction, "POSITIVE"
        )

        self.assertEqual(self.batcher.calls, 2)

    async def test_cancellation_protection(self):

        leader = asyncio.create_task(
            self.engine.infer(self.request)
        )

        await asyncio.wait_for(
            self.batcher.started.wait(),
            timeout=2
        )

        follower = asyncio.create_task(
            self.engine.infer(self.request)
        )

        await asyncio.sleep(0)

        leader.cancel()

        with self.assertRaises(
            asyncio.CancelledError
        ):
            await leader

        self.batcher.release.set()

        result = await asyncio.wait_for(
            follower,
            timeout=2
        )

        self.assertEqual(
            result.prediction, "POSITIVE"
        )

        self.assertEqual(self.batcher.calls, 1)

        self.assertEqual(
            len(self.engine._inflight), 0
        )

    async def test_cache_disabled(self):

        self.engine.enabled = False
        self.batcher.release.set()

        await asyncio.gather(*[
            self.engine.infer(self.request)
            for _ in range(5)
        ])

        self.assertEqual(self.batcher.calls, 5)

        self.assertEqual(
            self.cache.stats()["size"], 0
        )

    
    async def test_graceful_drain(self):

        from unittest.mock import AsyncMock
        from app.core.cache import InferenceCache
        from app.core.cached_engine import CachedInferenceEngine
        from app.schemas.inference import (
            InferenceRequest,
            InferenceResponse
        )

        started = asyncio.Event()
        release = asyncio.Event()

        request = InferenceRequest(
            model="sentiment",
            text="Testing single-flight drainage."
        )

        async def fake_submit(request):

            started.set()

            await release.wait()

            return InferenceResponse(
                request_id="test",
                model=request.model,
                prediction="POSITIVE",
                confidence=0.99,
                latency_ms=0.0
            )

        batcher = AsyncMock()
        batcher.submit.side_effect = fake_submit

        cache = InferenceCache(capacity=10)

        engine = CachedInferenceEngine(
            batcher=batcher,
            cache=cache
        )

        caller = asyncio.create_task(
            engine.infer(request)
        )

        drain_task = None

        try:

            await asyncio.wait_for(
                started.wait(),
                timeout=2
            )

            caller.cancel()

            with self.assertRaises(asyncio.CancelledError):
                await caller

            self.assertEqual(len(engine._inflight), 1)

            drain_task = asyncio.create_task(
                engine.drain()
            )

            await asyncio.sleep(0)

            self.assertFalse(drain_task.done())

            release.set()

            await asyncio.wait_for(
                drain_task,
                timeout=2
            )

            self.assertEqual(len(engine._inflight), 0)

            self.assertEqual(cache.stats()["size"], 1)

            result = await engine.infer(request)

            self.assertEqual(result.prediction, "POSITIVE")

            self.assertEqual(batcher.submit.await_count, 1)

        finally:

            release.set()
            caller.cancel()

            await asyncio.gather(
                caller,
                return_exceptions=True
            )

            if drain_task is not None:

                await asyncio.gather(
                    drain_task,
                    return_exceptions=True
                )

            await asyncio.wait_for(
                engine.drain(),
                timeout=2
            )


if __name__ == "__main__":
    unittest.main()
