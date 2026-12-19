import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx
import main

from app.api import routes
from app.core.batcher import DynamicBatcher
from app.core.cache import InferenceCache
from app.core.cached_engine import CachedInferenceEngine
from app.core.engine import InferenceEngine
from app.core.registry import ModelRegistry


class FakeModel:

    def __init__(self):
        self.loads = 0
        self.batch_calls = 0

    def load(self):
        self.loads += 1

    def predict(self, text):
        return "POSITIVE", 0.99

    def predict_batch(self, texts):
        self.batch_calls += 1
        return [self.predict(text) for text in texts]

    def unload(self):
        pass


class TestCoreComponents(unittest.TestCase):

    def test_lru_eviction(self):

        cache = InferenceCache(capacity=2)
        a, b, c = ("m", "a"), ("m", "b"), ("m", "c")
        value = ("POSITIVE", 0.99)

        cache.put(a, value)
        cache.put(b, value)
        self.assertEqual(cache.get(a), value)
        cache.put(c, value)

        self.assertIsNone(cache.get(b))
        self.assertEqual(cache.get(a), value)
        self.assertEqual(cache.get(c), value)
        self.assertEqual(cache.stats()["evictions"], 1)

    def test_concurrent_lazy_loading(self):

        registry = ModelRegistry()
        model = FakeModel()
        registry.register("sentiment", model)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(
                registry.get, ["sentiment"] * 50
            ))

        self.assertTrue(all(r is model for r in results))
        self.assertEqual(model.loads, 1)


class TestHTTPIntegration(unittest.IsolatedAsyncioTestCase):

    async def test_inference_paths(self):

        registry = ModelRegistry()
        model = FakeModel()
        registry.register("sentiment", model)

        batcher = DynamicBatcher(registry, max_wait_ms=2)
        cache = InferenceCache()
        cached = CachedInferenceEngine(batcher, cache)
        engine = InferenceEngine(registry)

        with patch.multiple(
            routes,
            registry=registry,
            engine=engine,
            batcher=batcher,
            cache=cache,
            cached_engine=cached,
            cache_enabled=True
        ):
            await batcher.start()

            try:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=main.app),
                    base_url="http://test"
                ) as client:

                    payload = {
                        "model": "sentiment",
                        "text": "test"
                    }

                    outputs = []

                    for path in [
                        "/predict",
                        "/predict/batch",
                        "/predict/cached",
                        "/predict/cached"
                    ]:
                        response = await client.post(
                            path, json=payload
                        )
                        self.assertEqual(response.status_code, 200)
                        outputs.append(response.json())

                    self.assertEqual(
                        len({r["request_id"] for r in outputs}), 4
                    )

                    self.assertTrue(all(
                        r["prediction"] == "POSITIVE"
                        for r in outputs
                    ))

                    self.assertEqual(model.loads, 1)
                    self.assertEqual(model.batch_calls, 2)
                    self.assertEqual(cache.stats()["hits"], 1)

                    response = await client.post(
                        "/predict/batch",
                        json={"model": "missing", "text": "test"}
                    )

                    self.assertEqual(response.status_code, 404)

                    response = await client.post(
                        "/predict/cached",
                        json={"model": "sentiment", "text": ""}
                    )

                    self.assertEqual(response.status_code, 422)

            finally:
                await cached.drain()
                await batcher.stop()
