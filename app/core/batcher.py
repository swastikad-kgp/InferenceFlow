
import asyncio
import math
import time
import uuid

from collections import defaultdict
from dataclasses import dataclass, field

from app.core.registry import ModelRegistry
from app.core.metrics import metrics

from app.schemas.inference import (
    InferenceRequest,
    InferenceResponse
)

class BatcherOverloadedError(Exception):
    pass

@dataclass
class QueuedRequest:

    request: InferenceRequest

    future: asyncio.Future[InferenceResponse]

    arrival_time: float = field(
        default_factory=time.perf_counter
    )


class DynamicBatcher:

    def __init__(
     self,
     registry: ModelRegistry,
     max_batch_size: int = 8,
     max_wait_ms: float = 10.0,
     max_queue_size: int = 128
):

        if max_batch_size < 1:
            raise ValueError(
                "Batch size must be positive"
            )

        if not math.isfinite(max_wait_ms) or max_wait_ms <= 0:
            raise ValueError(
                "Waiting time must be finite and positive"
            )

        if max_queue_size < 1:
            raise ValueError(
                "Queue capacity must be positive"
            )

        self.max_queue_size = max_queue_size
        self.registry = registry
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms

        self.queue: asyncio.Queue[QueuedRequest] = (
            asyncio.Queue(maxsize=max_queue_size)
        )

        self.worker_task: asyncio.Task | None = None

        self.accepting_requests = False

    async def submit(
        self,
        request: InferenceRequest
    ) -> InferenceResponse:

        if (
            not self.accepting_requests
            or self.worker_task is None
            or self.worker_task.done()
        ):

            metrics.increment(
                "batcher_requests_rejected"
            )

            metrics.increment(
                "batcher_unavailable_rejections_total"
            )

            raise BatcherOverloadedError(
                "Inference service is temporarily unavailable. "
                "Please retry later."
            )

        loop = asyncio.get_running_loop()

        future = loop.create_future()

        queued_request = QueuedRequest(
            request=request,
            future=future
        )

        try:
            self.queue.put_nowait(queued_request)

        except asyncio.QueueFull:
            metrics.increment(
                "batcher_requests_rejected"
            )

            raise BatcherOverloadedError(
                "Inference queue is full. Please retry later."
            ) from None

        metrics.increment(
            "batcher_requests_submitted"
        )

        metrics.observe(
            "queue_depth_at_submission",
            self.queue.qsize()
        )
        try:

            return await future

        except asyncio.CancelledError:

            if future.cancelled():

                metrics.increment(
                    "batcher_requests_cancelled"
                )

            raise
        

    
    async def _collect_batch(
        self
    ) -> list[QueuedRequest]:

        first_request = await self.queue.get()

        batch = [first_request]

        try:

            deadline = (
                first_request.arrival_time
                + self.max_wait_ms / 1000.0
            )

            while len(batch) < self.max_batch_size:

                try:

                    queued_request = (
                        self.queue.get_nowait()
                    )

                    batch.append(queued_request)

                    continue

                except asyncio.QueueEmpty:
                    pass

                remaining = (
                    deadline - time.perf_counter()
                )

                if remaining <= 0:
                    break

                try:

                    async with asyncio.timeout(remaining):

                        queued_request = (
                            await self.queue.get()
                        )

                        batch.append(queued_request)

                except TimeoutError:
                    break

            return batch

        except BaseException:

            for item in batch:

                try:

                    if not item.future.done():

                        item.future.set_exception(
                            BatcherOverloadedError(
                                "Batch collection interrupted"
                            )
                        )

                        metrics.increment(
                            "batcher_requests_failed"
                        )

                finally:

                    self.queue.task_done()

            raise


    def _predict_batch_sync(
        self,
        model_name: str,
        texts: list[str]
    ) -> list[tuple[str, float]]:

        with self.registry.get_lock(model_name):

            model = self.registry.get(model_name)

            execution_start = time.perf_counter()

            metrics.increment(
                "batched_model_calls_total"
            )

            metrics.observe(
                "model_batch_size",
                len(texts)
            )

            try:

                return model.predict_batch(texts)

            finally:

                execution_ms = (
                    time.perf_counter()
                    - execution_start
                ) * 1000

                metrics.observe(
                    "batched_model_execution_ms",
                    execution_ms
                )

    async def _execute_batch(
        self,
        batch: list[QueuedRequest]
    ) -> None:

        groups = defaultdict(list)

        for item in batch:

            if not item.future.done():

                groups[item.request.model].append(
                    item
                )

        for model_name, items in groups.items():

            items = [
                item
                for item in items
                if not item.future.done()
            ]

            if not items:
                continue

            try:

                texts = [
                    item.request.text
                    for item in items
                ]

                dispatch_time = time.perf_counter()

                for item in items:

                    wait_ms = (
                        dispatch_time
                        - item.arrival_time
                    ) * 1000

                    metrics.observe(
                        "batcher_wait_ms",
                        wait_ms
                    )

                predictions = await asyncio.to_thread(
                    self._predict_batch_sync,
                    model_name,
                    texts
                )

                if len(predictions) != len(items):

                    raise RuntimeError(
                        "Incorrect number of predictions"
                    )

                for item, prediction in zip(
                    items, predictions
                ):

                    label, confidence = prediction

                    latency_ms = (
                        time.perf_counter()
                        - item.arrival_time
                    ) * 1000

                    response = InferenceResponse(
                        request_id=str(uuid.uuid4()),
                        model=model_name,
                        prediction=label,
                        confidence=float(confidence),
                        latency_ms=latency_ms
                    )

                    if not item.future.done():

                        item.future.set_result(
                            response
                        )

                        metrics.increment(
                            "batcher_requests_completed"
                        )

            except Exception as error:

                metrics.increment(
                    "batch_execution_failures"
                )

                for item in items:

                    if not item.future.done():

                        item.future.set_exception(
                            error
                        )

                        metrics.increment(
                            "batcher_requests_failed"
                        )

    
    async def _worker(self) -> None:

        try:

            while True:

                batch = await self._collect_batch()

                try:

                    metrics.increment(
                        "batches_collected_total"
                    )

                    metrics.observe(
                        "collected_batch_size",
                        len(batch)
                    )

                    metrics.set_gauge(
                        "active_batch_size",
                        len(batch)
                    )

                    await self._execute_batch(batch)

                except BaseException:

                    for item in batch:

                        if not item.future.done():

                            item.future.set_exception(
                                BatcherOverloadedError(
                                    "Inference worker interrupted"
                                )
                            )

                            metrics.increment(
                                "batcher_requests_failed"
                            )

                    raise

                finally:

                    metrics.set_gauge(
                        "active_batch_size", 0
                    )

                    for _ in batch:

                        self.queue.task_done()

        finally:

            self.accepting_requests = False

    def _on_worker_done(self, worker: asyncio.Task) -> None:

        if not worker.cancelled():
            worker.exception()

        if self.worker_task is not worker:
            return

        self.accepting_requests = False

        while True:

            try:
                item = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break

            try:
                if not item.future.done():
                    item.future.set_exception(
                        BatcherOverloadedError(
                            "Inference worker unavailable"
                        )
                    )
                    metrics.increment("batcher_requests_failed")
            finally:
                self.queue.task_done()

    async def start(self) -> None:

        if (
            self.worker_task is not None
            and not self.worker_task.done()
        ):
            return

        self.worker_task = asyncio.create_task(
            self._worker()
        )
        self.worker_task.add_done_callback(self._on_worker_done)

        self.accepting_requests = True

    
    async def stop(self) -> None:

        self.accepting_requests = False

        worker = self.worker_task

        if worker is None:
            return

        drain_task = asyncio.create_task(
            self.queue.join()
        )

        try:

            await asyncio.wait(
                {drain_task, worker},
                return_when=asyncio.FIRST_COMPLETED
            )

            if worker.done():

                metrics.increment(
                    "batcher_worker_unexpected_stops_total"
                )

                while True:

                    try:

                        item = self.queue.get_nowait()

                    except asyncio.QueueEmpty:
                        break

                    try:

                        if not item.future.done():

                            item.future.set_exception(
                                BatcherOverloadedError(
                                    "Inference worker unavailable"
                                )
                            )

                            metrics.increment(
                                "batcher_requests_failed"
                            )

                    finally:

                        self.queue.task_done()

                if not worker.cancelled():
                    worker.result()

            else:

                worker.cancel()

                try:

                    await worker

                except asyncio.CancelledError:
                    pass

        finally:

            drain_task.cancel()

            await asyncio.gather(
                drain_task,
                return_exceptions=True
            )

            self.worker_task = None

            metrics.set_gauge(
                "active_batch_size", 0
            )
