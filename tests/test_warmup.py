
import unittest

from threading import RLock
from unittest.mock import Mock, patch, call

from app.core.warmup import warmup_models


class TestWarmup(unittest.IsolatedAsyncioTestCase):

    def setUp(self):

        self.registry = Mock()
        self.model = Mock()

        self.registry.list_models.return_value = [
            "sentiment"
        ]

        self.registry.get.return_value = self.model

        self.registry.get_lock.return_value = RLock()

        self.model.predict_batch.return_value = [
            ("POSITIVE", 0.99)
        ]

    async def test_successful_warmup(self):

        await warmup_models(
            self.registry,
            runs=3
        )

        self.registry.get.assert_called_once_with(
            "sentiment"
        )

        self.assertEqual(
            self.model.predict_batch.call_count,
            3
        )

        self.model.predict_batch.assert_has_calls([
            call(["InferenceFlow model warm-up."])
            for _ in range(3)
        ])

    async def test_multiple_models(self):

        second_model = Mock()

        self.registry.list_models.return_value = [
            "sentiment",
            "second_model"
        ]

        self.registry.get.side_effect = [
            self.model,
            second_model
        ]

        await warmup_models(
            self.registry,
            runs=2
        )

        self.assertEqual(
            self.model.predict_batch.call_count,
            2
        )

        self.assertEqual(
            second_model.predict_batch.call_count,
            2
        )

        self.assertEqual(
            self.registry.get.call_args_list,
            [
                call("sentiment"),
                call("second_model")
            ]
        )

    async def test_invalid_warmup_runs(self):

        for runs in [0, -1, -10]:

            with self.subTest(runs=runs):

                with self.assertRaises(ValueError):

                    await warmup_models(
                        self.registry,
                        runs=runs
                    )

        self.registry.get.assert_not_called()

    async def test_warmup_failure(self):

        self.model.predict_batch.side_effect = (
            RuntimeError("Simulated model failure")
        )

        with patch(
            "app.core.warmup.metrics.increment"
        ) as increment, patch(
            "app.core.warmup.metrics.observe"
        ) as observe, patch(
            "app.core.warmup.logger"
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "Simulated model failure"
            ):

                await warmup_models(
                    self.registry,
                    runs=3
                )

            increment.assert_called_once_with(
                "warmup_models_failed_total"
            )

            observe.assert_called_once()

            self.assertEqual(
                observe.call_args.args[0],
                "model_warmup_duration_ms"
            )

    async def test_warmup_metrics(self):

        with patch(
            "app.core.warmup.metrics.increment"
        ) as increment, patch(
            "app.core.warmup.metrics.observe"
        ) as observe:

            await warmup_models(
                self.registry,
                runs=3
            )

            increment.assert_called_once_with(
                "warmup_models_completed_total"
            )

            observe.assert_called_once()

            metric_name, duration = (
                observe.call_args.args
            )

            self.assertEqual(
                metric_name,
                "model_warmup_duration_ms"
            )

            self.assertGreaterEqual(
                duration,
                0
            )

    async def test_empty_registry(self):

        self.registry.list_models.return_value = []

        await warmup_models(
            self.registry,
            runs=3
        )

        self.registry.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
