import unittest
import httpx

from unittest.mock import patch

import main
from app.core.batcher import DynamicBatcher
from app.core.registry import ModelRegistry


class TestConfiguration(unittest.TestCase):

    def test_invalid_wait_times(self):

        for value in [
            float("nan"),
            float("inf"),
            float("-inf"),
            0,
            -1
        ]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    DynamicBatcher(
                        ModelRegistry(),
                        max_wait_ms=value
                    )

    def test_valid_wait_time(self):

        batcher = DynamicBatcher(
            ModelRegistry(),
            max_wait_ms=5.0
        )

        self.assertEqual(batcher.max_wait_ms, 5.0)


class TestHealth(unittest.IsolatedAsyncioTestCase):

    async def test_worker_health_lifecycle(self):

        batcher = DynamicBatcher(ModelRegistry())

        with patch.object(main, "batcher", batcher):

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app),
                base_url="http://test"
            ) as client:

                response = await client.get("/health")
                self.assertEqual(response.status_code, 503)

                await batcher.start()

                try:
                    response = await client.get("/health")
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(
                        response.json(),
                        {"status": "healthy"}
                    )
                finally:
                    await batcher.stop()

                response = await client.get("/health")
                self.assertEqual(response.status_code, 503)
