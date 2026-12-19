import asyncio
import unittest
from unittest.mock import patch

from app.core.batcher import DynamicBatcher, BatcherOverloadedError
from app.core.cached_engine import CachedInferenceEngine
from app.core.cache import InferenceCache
from app.core.registry import ModelRegistry
from app.schemas.inference import InferenceRequest


class TestWorkerRecovery(unittest.IsolatedAsyncioTestCase):

    async def test_cached_requests_resolve_after_worker_failure(self):

        batcher = DynamicBatcher(
            ModelRegistry(), max_batch_size=1
        )

        engine = CachedInferenceEngine(
            batcher, InferenceCache()
        )

        started = asyncio.Event()
        tasks = []

        async def blocked_execution(batch):
            started.set()
            await asyncio.Event().wait()

        async def wait_for_queue():
            while batcher.queue.qsize() != 1:
                await asyncio.sleep(0)

        with patch.object(
            batcher, "_execute_batch",
            side_effect=blocked_execution
        ):
            try:
                await batcher.start()

                tasks.append(asyncio.create_task(
                    engine.infer(InferenceRequest(
                        model="sentiment", text="First"
                    ))
                ))

                await asyncio.wait_for(started.wait(), 2)

                tasks.append(asyncio.create_task(
                    engine.infer(InferenceRequest(
                        model="sentiment", text="Second"
                    ))
                ))

                await asyncio.wait_for(wait_for_queue(), 2)

                batcher.worker_task.cancel()

                await asyncio.gather(
                    batcher.worker_task,
                    return_exceptions=True
                )

                results = await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    2
                )

                self.assertTrue(all(
                    isinstance(r, BatcherOverloadedError)
                    for r in results
                ))

                await asyncio.wait_for(engine.drain(), 2)
                await asyncio.wait_for(batcher.queue.join(), 2)

                self.assertEqual(batcher.queue.qsize(), 0)
                self.assertEqual(len(engine._inflight), 0)
                self.assertFalse(batcher.accepting_requests)

            finally:
                await batcher.stop()
                await asyncio.gather(*tasks, return_exceptions=True)
                await engine.drain()
