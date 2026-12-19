
import unittest

from concurrent.futures import ThreadPoolExecutor

from app.core.metrics import (
    MetricsCollector,
    render_prometheus
)


class TestMetrics(unittest.TestCase):

    def setUp(self):

        self.metrics = MetricsCollector(
            sample_capacity=5
        )

    def test_counters(self):

        self.metrics.increment("requests")
        self.metrics.increment("requests", 4)

        snapshot = self.metrics.snapshot()

        self.assertEqual(
            snapshot["counters"]["requests"], 5
        )

    def test_negative_counter_increment(self):

        with self.assertRaises(ValueError):

            self.metrics.increment("requests", -1)

    def test_gauges(self):

        self.metrics.set_gauge("active", 5)
        self.metrics.adjust_gauge("active", 2)
        self.metrics.adjust_gauge("active", -3)

        self.assertEqual(
            self.metrics.snapshot()["gauges"]["active"],
            4
        )

    def test_distribution_statistics(self):

        for value in [10, 20, 30, 40, 50]:

            self.metrics.observe("latency_ms", value)

        stats = self.metrics.snapshot()[
            "distributions"
        ]["latency_ms"]

        self.assertEqual(stats["sample_count"], 5)
        self.assertEqual(stats["mean"], 30)
        self.assertEqual(stats["min"], 10)
        self.assertEqual(stats["max"], 50)
        self.assertEqual(stats["p50"], 30)
        self.assertEqual(stats["p95"], 50)
        self.assertEqual(stats["p99"], 50)

    def test_bounded_samples(self):

        for value in range(10):

            self.metrics.observe("latency_ms", value)

        stats = self.metrics.snapshot()[
            "distributions"
        ]["latency_ms"]

        self.assertEqual(stats["sample_count"], 5)
        self.assertEqual(stats["min"], 5)
        self.assertEqual(stats["max"], 9)
        self.assertEqual(stats["mean"], 7)

    def test_thread_safety(self):

        def increment_requests():

            for _ in range(1000):

                self.metrics.increment("requests")

        with ThreadPoolExecutor(max_workers=8) as pool:

            futures = [
                pool.submit(increment_requests)
                for _ in range(8)
            ]

            for future in futures:
                future.result()

        self.assertEqual(
            self.metrics.snapshot()["counters"]["requests"],
            8000
        )

    def test_prometheus_export(self):

        self.metrics.increment("requests_total", 3)
        self.metrics.set_gauge("active", 2)
        self.metrics.observe("latency_ms", 10)

        output = render_prometheus(
            self.metrics.snapshot()
        )

        self.assertIn(
            "# TYPE inferenceflow_requests_total counter",
            output
        )

        self.assertIn(
            "inferenceflow_requests_total 3.0",
            output
        )

        self.assertIn(
            "inferenceflow_active 2.0",
            output
        )

        self.assertIn(
            "inferenceflow_latency_ms_p95 10.0",
            output
        )

        self.assertNotIn("_total_total", output)

        self.assertTrue(output.endswith("\n"))

    def test_prometheus_parser(self):

        from prometheus_client.parser import (
            text_string_to_metric_families
        )

        self.metrics.increment("requests_total", 3)
        self.metrics.set_gauge("active", 2)
        self.metrics.observe("latency_ms", 10)

        output = render_prometheus(
            self.metrics.snapshot()
        )

        families = list(
            text_string_to_metric_families(output)
        )

        samples = {
            sample.name: sample.value
            for family in families
            for sample in family.samples
        }

        self.assertEqual(
            samples["inferenceflow_requests_total"], 3
        )

        self.assertEqual(
            samples["inferenceflow_active"], 2
        )

        self.assertEqual(
            samples["inferenceflow_latency_ms_p95"], 10
        )

        self.assertIn(
            "inferenceflow_uptime_seconds",
            samples
        )

if __name__ == "__main__":
    unittest.main()
