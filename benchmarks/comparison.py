import asyncio
import time
import math
import statistics
import csv
from pathlib import Path

import httpx


BASE_URL = "http://127.0.0.1:8000"

ENDPOINTS = {
    "baseline": "/predict",
    "dynamic_batching": "/predict/batch"
}

TEXTS = [
    "I love building software.",
    "This experience was absolutely terrible.",
    "The movie was fantastic.",
    "I am disappointed with the results.",
    "This project is really exciting."
]

CONCURRENCY_LEVELS = [1, 5, 10, 20]
TOTAL_REQUESTS = 100
TRIALS = 3


async def send_request(client, url, i, semaphore):

    async with semaphore:

        payload = {
            "model": "sentiment",
            "text": TEXTS[i % len(TEXTS)]
        }

        start = time.perf_counter()

        try:
            response = await client.post(url, json=payload)
            response.raise_for_status()

            latency = (time.perf_counter() - start) * 1000

            return latency, True

        except httpx.HTTPError:

            latency = (time.perf_counter() - start) * 1000

            return latency, False


def percentile(values, p):

    values = sorted(values)

    index = math.ceil(p * len(values) / 100) - 1

    return values[index]


async def benchmark(method, concurrency, trial):

    url = BASE_URL + ENDPOINTS[method]

    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=60.0) as client:

        # Warm up the model and HTTP connection
        for _ in range(5):

            response = await client.post(
                url,
                json={
                    "model": "sentiment",
                    "text": "Warmup request"
                }
            )

            response.raise_for_status()

        start = time.perf_counter()

        tasks = [
            send_request(client, url, i, semaphore)
            for i in range(TOTAL_REQUESTS)
        ]

        results = await asyncio.gather(*tasks)

        duration = time.perf_counter() - start

    latencies = [
        latency
        for latency, success in results
        if success
    ]

    successful = len(latencies)
    failed = TOTAL_REQUESTS - successful

    result = {
        "method": method,
        "concurrency": concurrency,
        "trial": trial,
        "total_requests": TOTAL_REQUESTS,
        "successful": successful,
        "failed": failed,
        "duration_s": duration,
        "throughput": successful / duration,
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "p50_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": percentile(latencies, 95) if latencies else None,
        "p99_latency_ms": percentile(latencies, 99) if latencies else None
    }

    print("\n" + "=" * 50)

    for key, value in result.items():

        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

    return result


async def main():

    results = []

    for concurrency in CONCURRENCY_LEVELS:

        for trial in range(1, TRIALS + 1):

            methods = list(ENDPOINTS)

            if trial % 2 == 0:
                methods.reverse()

            for method in methods:

                result = await benchmark(
                    method,
                    concurrency,
                    trial
                )

                results.append(result)

    output_path = (
        Path(__file__).resolve().parent
        / "final_comparison_results.csv"
    )

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())