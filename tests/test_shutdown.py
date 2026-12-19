
import asyncio
import unittest

from unittest.mock import patch

from app.core.batcher import (
    DynamicBatcher,
    BatcherOverloadedError
)
from app.core.registry import ModelRegistry
from app.schemas.inference import InferenceRequest


class TestShutdown(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):

        self.batcher = DynamicBatcher(
            registry=ModelRegistry(),
            max_batch_size=8,
            max_wait_ms=5
        )

        self.request = InferenceRequest(
            model="sentiment",
            text="Testing graceful shutdown."
        )

    async def asyncTearDown(self):

        await asyncio.wait_for(
            self.batcher.stop(),
            timeout=2
        )

    async def test_stop_without_start(self):

        await self.batcher.stop()

        self.assertFalse(
            self.batcher.accepting_requests
        )

    async def test_idle_shutdown(self):

        await self.batcher.start()

        await asyncio.wait_for(
            self.batcher.stop(),
            timeout=2
        )

        self.assertIsNone(
            self.batcher.worker_task
        )

        self.assertFalse(
            self.batcher.accepting_requests
        )

    async def test_reject_after_shutdown(self):

        await self.batcher.start()
        await self.batcher.stop()

        with self.assertRaises(BatcherOverloadedError):

            await self.batcher.submit(self.request)

    async def test_pending_requests_complete(self):

        await self.batcher.start()

        with patch.object(
            self.batcher,
            "_predict_batch_sync",
            side_effect=lambda model, texts: [
                ("POSITIVE", 0.99)
                for _ in texts
            ]
        ):

            tasks = [
                asyncio.create_task(
                    self.batcher.submit(self.request)
                )
                for _ in range(20)
            ]

            await asyncio.sleep(0)

            await asyncio.wait_for(
                self.batcher.stop(),
                timeout=2
            )

            results = await asyncio.wait_for(
                asyncio.gather(*tasks),
                timeout=2
            )

        self.assertEqual(len(results), 20)

        self.assertTrue(
            all(
                result.prediction == "POSITIVE"
                for result in results
            )
        )

        self.assertEqual(
            self.batcher.queue.qsize(), 0
        )

        self.assertIsNone(
            self.batcher.worker_task
        )

    async def test_restart_after_shutdown(self):

        await self.batcher.start()
        await self.batcher.stop()
        await self.batcher.start()

        self.assertTrue(
            self.batcher.accepting_requests
        )

        self.assertFalse(
            self.batcher.worker_task.done()
        )

    
    async def test_worker_failure_cleanup(self):

        started = asyncio.Event()
        release = asyncio.Event()

        async def failing_worker():

            started.set()
            await release.wait()

            raise RuntimeError("Simulated worker failure")

        with patch.object(
            self.batcher,
            "_worker",
            side_effect=failing_worker
        ):

            await self.batcher.start()

        await started.wait()

        tasks = [
            asyncio.create_task(
                self.batcher.submit(self.request)
            )
            for _ in range(5)
        ]

        try:

            await asyncio.sleep(0)

            self.assertEqual(
                self.batcher.queue.qsize(), 5
            )

            release.set()

            with self.assertRaisesRegex(
                RuntimeError,
                "Simulated worker failure"
            ):

                await asyncio.wait_for(
                    self.batcher.stop(),
                    timeout=2
                )

            results = await asyncio.gather(
                *tasks,
                return_exceptions=True
            )

            self.assertTrue(
                all(
                    isinstance(result, BatcherOverloadedError)
                    for result in results
                )
            )

            self.assertEqual(
                self.batcher.queue.qsize(), 0
            )

            self.assertIsNone(
                self.batcher.worker_task
            )

            await asyncio.wait_for(
                self.batcher.queue.join(),
                timeout=2
            )

        finally:

            release.set()

            for task in tasks:
                task.cancel()

            await asyncio.gather(
                *tasks,
                return_exceptions=True
            )

    async def test_shutdown_during_collection(self):

        self.batcher.max_wait_ms = 10000

        await self.batcher.start()

        task = asyncio.create_task(
            self.batcher.submit(self.request)
        )

        try:

            await asyncio.sleep(0)
            await asyncio.sleep(0)

            self.assertEqual(
                self.batcher.queue.qsize(), 0
            )

            self.batcher.worker_task.cancel()

            await asyncio.wait_for(
                self.batcher.stop(),
                timeout=2
            )

            with self.assertRaises(BatcherOverloadedError):

                await asyncio.wait_for(
                    task,
                    timeout=2
                )

            await asyncio.wait_for(
                self.batcher.queue.join(),
                timeout=2
            )

        finally:

            task.cancel()

            await asyncio.gather(
                task,
                return_exceptions=True
            )


if __name__ == "__main__":
    unittest.main()
