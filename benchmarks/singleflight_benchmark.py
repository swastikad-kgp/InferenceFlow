
import asyncio
import time
import uuid
import json
from pathlib import Path
from collections import Counter

import httpx

BASE_URL = "http://127.0.0.1:8000"
TOTAL_REQUESTS = 50

OUTPUT = Path(__file__).resolve().parent / "final_analysis"


async def get_metrics(client):

    response = await client.get(BASE_URL + "/metrics")
    response.raise_for_status()

    return response.json()


async def send_request(client, payload, gate):

    await gate.wait()

    response = await client.post(
        BASE_URL + "/predict/cached",
        json=payload
    )

    return response


async def main():

    payload = {
        "model": "sentiment",
        "text": f"I really enjoyed this experience. {uuid.uuid4().hex}"
    }

    async with httpx.AsyncClient(
        timeout=60.0,
        limits=httpx.Limits(
            max_connections=50,
            max_keepalive_connections=50
        )
    ) as client:

        before = await get_metrics(client)

        if not before["configuration"]["cache_enabled"]:
            raise RuntimeError("Cache must be enabled")

        gate = asyncio.Event()

        tasks = [
            asyncio.create_task(
                send_request(client, payload, gate)
            )
            for _ in range(TOTAL_REQUESTS)
        ]

        await asyncio.sleep(0)

        start = time.perf_counter()

        gate.set()

        responses = await asyncio.gather(*tasks)

        duration = time.perf_counter() - start

        after = await get_metrics(client)

    statuses = Counter(
        response.status_code for response in responses
    )

    successful = [
        response.json()
        for response in responses
        if response.status_code == 200
    ]

    request_ids = {
        result["request_id"]
        for result in successful
    }

    predictions = {
        (result["prediction"], result["confidence"])
        for result in successful
    }

    def delta(name):

        return (
            after["counters"].get(name, 0)
            - before["counters"].get(name, 0)
        )

    submissions = delta("batcher_requests_submitted")

    result = {
        "total_requests": TOTAL_REQUESTS,
        "successful": len(successful),
        "failed": TOTAL_REQUESTS - len(successful),
        "status_codes": dict(statuses),
        "unique_request_ids": len(request_ids),
        "unique_predictions": len(predictions),
        "singleflight_leaders": delta("singleflight_leaders_total"),
        "singleflight_followers": delta("singleflight_followers_total"),
        "batcher_submissions": submissions,
        "model_calls": delta("batched_model_calls_total"),
        "cache_hits": after["cache"]["hits"] - before["cache"]["hits"],
        "cache_misses": after["cache"]["misses"] - before["cache"]["misses"],
        "duration_s": duration,
        "throughput": len(successful) / duration,
        "inference_input_reduction_pct": (
            1 - submissions / TOTAL_REQUESTS
        ) * 100
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT / "singleflight_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print("\nInferenceFlow Single-flight Validation")
    print("=" * 50)
    print(json.dumps(result, indent=4))

    assert len(successful) == TOTAL_REQUESTS
    assert len(request_ids) == TOTAL_REQUESTS
    assert len(predictions) == 1
    assert result["singleflight_leaders"] == 1
    assert result["singleflight_followers"] > 0
    assert submissions == 1
    assert result["model_calls"] == 1

    print("\nAll validation checks passed.")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
