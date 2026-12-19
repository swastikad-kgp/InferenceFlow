
import asyncio
import logging
import time

from app.core.registry import ModelRegistry
from app.core.metrics import metrics


logger = logging.getLogger("uvicorn.error")


def _warmup_model_sync(
    registry: ModelRegistry,
    model_name: str,
    runs: int
) -> None:

    with registry.get_lock(model_name):

        model = registry.get(model_name)

        for _ in range(runs):

            model.predict_batch(
                ["InferenceFlow model warm-up."]
            )


async def warmup_models(
    registry: ModelRegistry,
    runs: int = 3
) -> None:

    if runs < 1:
        raise ValueError(
            "Warm-up runs must be positive"
        )

    for model_name in registry.list_models():

        start = time.perf_counter()

        logger.info(
            "Warming up model: %s",
            model_name
        )

        try:

            await asyncio.to_thread(
                _warmup_model_sync,
                registry,
                model_name,
                runs
            )

            metrics.increment(
                "warmup_models_completed_total"
            )

        except Exception:

            metrics.increment(
                "warmup_models_failed_total"
            )

            logger.exception(
                "Warm-up failed for model: %s",
                model_name
            )

            raise

        finally:

            duration_ms = (
                time.perf_counter() - start
            ) * 1000

            metrics.observe(
                "model_warmup_duration_ms",
                duration_ms
            )

        logger.info(
            "Model %s warmed up in %.2f ms",
            model_name,
            duration_ms
        )
