
import asyncio
import unittest

from unittest.mock import patch, AsyncMock

from fastapi import HTTPException

from app.api import routes
from app.core.batcher import DynamicBatcher
from app.core.registry import ModelRegistry
from app.core.cache import InferenceCache
from app.core.cached_engine import CachedInferenceEngine
from app.schemas.inference import (
    InferenceRequest,
    InferenceResponse
)


class TestDeadlines(
    unittest.IsolatedAsyncioTestCase
):

    async def asyncSetUp(self):

        self.request = InferenceRequest(
            model="sentiment",
            text="Testing request deadlines."
        )

    async def slow_inference(self, request):

        await asyncio.Event().wait()

    async def test_batch_endpoint_timeout(self):

        with patch.object(
            routes, "request_timeout_ms", 10
        ), patch.object(
            routes.batcher,
            "submit",
            side_effect=self.slow_inference
        ):

            with self.assertRaises(
                HTTPException
            ) as context:

                await routes.predict_batch(
                    self.request
                )

            self.assertEqual(
                context.exception.status_code,
                504
            )

    async def test_cached_endpoint_timeout(self):

        with patch.object(
            routes, "request_timeout_ms", 10
        ), patch.object(
            routes.cached_engine,
            "infer",
            side_effect=self.slow_inference
        ):

            with self.assertRaises(
                HTTPException
            ) as context:

                await routes.predict_cached(
                    self.request
                )

            self.assertEqual(
                context.exception.status_code,
                504
            )

    
    async def test_cancelled_batcher_request(self):

        batcher = DynamicBatcher(
            registry=ModelRegistry()
        )

        worker_release = asyncio.Event()

        async def paused_worker():

            await worker_release.wait()

        with patch.object(
            batcher,
            "_worker",
            side_effect=paused_worker
        ):

            await batcher.start()

        task = None

        try:

            with patch(
                "app.core.batcher.metrics.increment"
            ) as increment:

                task = asyncio.create_task(
                    batcher.submit(self.request)
                )

                await asyncio.sleep(0)

                self.assertEqual(
                    batcher.queue.qsize(), 1
                )

                task.cancel()

                with self.assertRaises(
                    asyncio.CancelledError
                ):
                    await task

                item = batcher.queue.get_nowait()

                try:

                    self.assertTrue(
                        item.future.cancelled()
                    )

                    increment.assert_any_call(
                        "batcher_requests_cancelled"
                    )

                    with patch.object(
                        batcher,
                        "_predict_batch_sync"
                    ) as predict:

                        await batcher._execute_batch(
                            [item]
                        )

                        predict.assert_not_called()

                finally:

                    batcher.queue.task_done()

                await asyncio.wait_for(
                    batcher.queue.join(),
                    timeout=2
                )

        finally:

            if task is not None:

                task.cancel()

                await asyncio.gather(
                    task,
                    return_exceptions=True
                )

            while not batcher.queue.empty():

                item = batcher.queue.get_nowait()

                item.future.cancel()

                batcher.queue.task_done()

            await asyncio.wait_for(
                batcher.stop(),
                timeout=2
            )
    async def test_shared_computation_survives_timeout(self):

        started = asyncio.Event()
        release = asyncio.Event()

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
            cache=cache,
            enabled=True
        )

        async def timed_request():

            async with asyncio.timeout(0.05):

                return await engine.infer(
                    self.request
                )

        leader = asyncio.create_task(
            timed_request()
        )

        try:

            await asyncio.wait_for(
                started.wait(),
                timeout=2
            )

            with self.assertRaises(TimeoutError):
                await leader

            self.assertEqual(
                len(engine._inflight), 1
            )

            follower = asyncio.create_task(
                engine.infer(self.request)
            )

            release.set()

            result = await asyncio.wait_for(
                follower,
                timeout=2
            )

            self.assertEqual(
                result.prediction, "POSITIVE"
            )

            cached = await engine.infer(
                self.request
            )

            self.assertEqual(
                cached.prediction, "POSITIVE"
            )

            self.assertEqual(
                batcher.submit.await_count, 1
            )

            self.assertEqual(
                len(engine._inflight), 0
            )

            self.assertEqual(
                cache.stats()["hits"], 1
            )

        finally:

            release.set()

            await asyncio.gather(
                leader,
                *list(engine._inflight.values()),
                return_exceptions=True
            )

    async def test_internal_timeout_not_misclassified(self):

        with patch.object(
            routes, "request_timeout_ms", 30000
        ), patch.object(
            routes.batcher,
            "submit",
            side_effect=TimeoutError(
                "Internal model timeout"
            )
        ):

            with self.assertRaisesRegex(
                TimeoutError,
                "Internal model timeout"
            ):

                await routes.predict_batch(
                    self.request
                )


if __name__ == "__main__":
    unittest.main()
