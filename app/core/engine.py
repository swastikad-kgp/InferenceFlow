
import time
import uuid

from app.core.registry import ModelRegistry
from app.core.metrics import metrics

from app.schemas.inference import (
    InferenceRequest,
    InferenceResponse
)


class InferenceEngine:

    def __init__(self, registry: ModelRegistry):

        self.registry = registry

    def infer(
        self,
        request: InferenceRequest
    ) -> InferenceResponse:

        request_id = str(uuid.uuid4())

        start = time.perf_counter()

        with self.registry.get_lock(request.model):

            model = self.registry.get(request.model)

            execution_start = time.perf_counter()

            metrics.increment(
                "baseline_model_calls_total"
            )

            try:

                prediction, confidence = model.predict(
                    request.text
                )

            finally:

                execution_ms = (
                    time.perf_counter()
                    - execution_start
                ) * 1000

                metrics.observe(
                    "baseline_model_execution_ms",
                    execution_ms
                )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        return InferenceResponse(
            request_id=request_id,
            model=request.model,
            prediction=prediction,
            confidence=confidence,
            latency_ms=latency_ms
        )
