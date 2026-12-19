import asyncio
import time

from app.core.batcher import DynamicBatcher, QueuedRequest
from app.core.registry import ModelRegistry
from app.schemas.inference import InferenceRequest


async def main():

    batcher = DynamicBatcher(
        ModelRegistry(),
        max_batch_size=8,
        max_wait_ms=10.0
    )

    loop = asyncio.get_running_loop()

    for i in range(8):

        item = QueuedRequest(
            request=InferenceRequest(
                model="sentiment",
                text=f"Request {i}"
            ),
            future=loop.create_future(),
            arrival_time=time.perf_counter() - 0.1
        )

        await batcher.queue.put(item)

    batch = await batcher._collect_batch()

    print("Collected requests:", len(batch))
    print("Remaining in queue:", batcher.queue.qsize())

    assert len(batch) == 8
    assert batcher.queue.empty()

    print("Batch collection test passed!")


if __name__ == "__main__":
    asyncio.run(main())