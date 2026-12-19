import asyncio
import time

from app.core.batcher import DynamicBatcher
from app.core.registry import ModelRegistry
from app.models.sentiment import SentimentModel
from app.schemas.inference import InferenceRequest


async def main():

    registry = ModelRegistry()

    registry.register("sentiment", SentimentModel())

    batcher = DynamicBatcher(registry)

    texts = [
        "I love building software.",
        "This is absolutely terrible.",
        "Today is a wonderful day.",
        "I hate this experience.",
        "This project is amazing.",
        "I am extremely disappointed.",
        "Everything is going perfectly.",
        "This is the worst product ever."
    ]

    # Load model before measuring performance
    registry.get("sentiment")

    await batcher.start()

    try:

        start = time.perf_counter()

        requests = [
            InferenceRequest(
                model="sentiment",
                text=text
            )
            for text in texts
        ]

        responses = await asyncio.wait_for(
            asyncio.gather(
                *[batcher.submit(req) for req in requests]
            ),
            timeout=60
        )

        elapsed = (time.perf_counter() - start) * 1000

        for text, response in zip(texts, responses):

            print(f"Text: {text}")
            print(f"Prediction: {response.prediction}")
            print(f"Confidence: {response.confidence:.4f}")
            print(f"Latency: {response.latency_ms:.2f} ms")
            print("-" * 50)

        print(f"Total requests: {len(responses)}")
        print(f"Total elapsed: {elapsed:.2f} ms")

    finally:
        await asyncio.wait_for(batcher.stop(), timeout=15)


if __name__ == "__main__":
    asyncio.run(main())