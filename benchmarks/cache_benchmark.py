
import asyncio
import argparse
import time
import math
import statistics
import random
import csv
import uuid

from pathlib import Path
from datetime import datetime

import httpx

BASE_URL = "http://127.0.0.1:8000"

ENDPOINTS = {
    "batching": "/predict/batch",
    "cached": "/predict/cached"
}

HIT_RATES = [0, 25, 50, 75, 100]
CONCURRENCY_LEVELS = [1, 10, 20]

TOTAL_REQUESTS = 100
TRIALS = 3

TEXTS = [
    "I really enjoyed this experience.",
    "This was extremely disappointing.",
    "The service was excellent.",
    "I regret making this decision.",
    "This project is very exciting."
]

def percentile(values, p):

    if not values:
        return None

    values = sorted(values)

    index = math.ceil(
        p * len(values) / 100
    ) - 1

    return values[index]

def create_workload(hit_rate, seed):

    namespace = uuid.uuid4().hex

    cached_count = (
        TOTAL_REQUESTS * hit_rate // 100
    )

    texts = [
        f"{TEXTS[i % len(TEXTS)]} "
        f"Reference {namespace}-{i}."
        for i in range(TOTAL_REQUESTS)
    ]

    prefill = texts[:cached_count]

    workload = texts.copy()

    random.Random(seed).shuffle(workload)

    return prefill, workload

async def get_cache_stats(client):

    response = await client.get(
        BASE_URL + "/cache/stats"
    )

    response.raise_for_status()

    return response.json()

async def prefill_cache(client, texts):

    for text in texts:

        response = await client.post(
            BASE_URL + ENDPOINTS["cached"],
            json={
                "model": "sentiment",
                "text": text
            }
        )

        response.raise_for_status()

async def send_request(
    client, endpoint, text, semaphore
):

    async with semaphore:

        start = time.perf_counter()

        try:

            response = await client.post(
                BASE_URL + endpoint,
                json={
                    "model": "sentiment",
                    "text": text
                }
            )

            response.raise_for_status()

            result = response.json()

            latency = (
                time.perf_counter() - start
            ) * 1000

            return latency, result

        except httpx.HTTPError:

            return None, None

async def benchmark(
    client,
    method,
    workload,
    concurrency,
    target_hit_rate,
    trial
):

    semaphore = asyncio.Semaphore(
        concurrency
    )

    before = await get_cache_stats(client)

    start = time.perf_counter()

    results = await asyncio.gather(
        *[
            send_request(
                client,
                ENDPOINTS[method],
                text,
                semaphore
            )
            for text in workload
        ]
    )

    duration = time.perf_counter() - start

    after = await get_cache_stats(client)

    latencies = [
        latency
        for latency, response in results
        if response is not None
    ]

    successful = len(latencies)

    hits = after["hits"] - before["hits"]

    misses = (
        after["misses"] - before["misses"]
    )

    lookups = hits + misses

    actual_hit_rate = (
        hits / lookups * 100
        if lookups else None
    )

    result = {
        "method": method,
        "target_hit_rate_pct": target_hit_rate,
        "actual_hit_rate_pct": actual_hit_rate,
        "concurrency": concurrency,
        "trial": trial,
        "total_requests": len(workload),
        "successful": successful,
        "failed": len(workload) - successful,
        "duration_s": duration,
        "throughput": successful / duration,
        "mean_latency_ms": (
            statistics.mean(latencies)
            if latencies else None
        ),
        "p50_latency_ms": (
            percentile(latencies, 50)
        ),
        "p95_latency_ms": (
            percentile(latencies, 95)
        ),
        "p99_latency_ms": (
            percentile(latencies, 99)
        ),
        "cache_hits": hits,
        "cache_misses": misses,
        "cache_evictions": (
            after["evictions"]
            - before["evictions"]
        )
    }

    print("\n" + "=" * 50)

    for key, value in result.items():

        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

    predictions = [
        response
        for _, response in results
    ]

    return result, predictions

def validate_predictions(first, second):

    for a, b in zip(first, second):

        if a is None or b is None:

            raise RuntimeError(
                "Request failed during comparison"
            )

        if a["prediction"] != b["prediction"]:

            raise RuntimeError(
                "Prediction label mismatch"
            )

        if not math.isclose(
            a["confidence"],
            b["confidence"],
            rel_tol=1e-4,
            abs_tol=1e-5
        ):

            raise RuntimeError(
                "Prediction confidence mismatch"
            )

async def main():

    results = []

    async with httpx.AsyncClient(
        timeout=60.0
    ) as client:

        stats = await get_cache_stats(client)

        if not stats["enabled"]:

            raise RuntimeError(
                "Cache must be enabled"
            )

        if stats["capacity"] < TOTAL_REQUESTS:

            raise RuntimeError(
                "Cache capacity is too small"
            )

        # Warm up both inference paths.

        for endpoint in ENDPOINTS.values():

            for i in range(5):

                response = await client.post(
                    BASE_URL + endpoint,
                    json={
                        "model": "sentiment",
                        "text": f"Warmup request {i}"
                    }
                )

                response.raise_for_status()

        for concurrency in CONCURRENCY_LEVELS:

            for hit_rate in HIT_RATES:

                for trial in range(1, TRIALS + 1):

                    prefill, workload = (
                        create_workload(
                            hit_rate,
                            seed=trial
                        )
                    )

                    methods = list(ENDPOINTS)

                    if trial % 2 == 0:
                        methods.reverse()

                    predictions = {}

                    for method in methods:

                        if method == "cached":

                            await prefill_cache(
                                client,
                                prefill
                            )

                        result, outputs = (
                            await benchmark(
                                client,
                                method,
                                workload,
                                concurrency,
                                hit_rate,
                                trial
                            )
                        )

                        results.append(result)

                        predictions[method] = outputs

                        if method == "cached":

                            expected_hits = (
                                TOTAL_REQUESTS
                                * hit_rate // 100
                            )

                            if (
                                result["cache_hits"]
                                != expected_hits
                                or result["cache_misses"]
                                != TOTAL_REQUESTS
                                - expected_hits
                            ):

                                raise RuntimeError(
                                    "Unexpected cache hit rate"
                                )

                    validate_predictions(
                        predictions["batching"],
                        predictions["cached"]
                    )

                    print(
                        "Prediction validation passed."
                    )

    output_dir = (
        Path(__file__).resolve().parent
        / "cache_experiments"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        output_dir
        / f"cache_results_{timestamp}.csv"
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nCache benchmark completed.")

    print(
        "Total measured requests:",
        sum(r["total_requests"] for r in results)
    )

    print(
        "Successful requests:",
        sum(r["successful"] for r in results)
    )

    print(
        "Failed requests:",
        sum(r["failed"] for r in results)
    )

    print(f"Results saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=["exploratory", "final"],
        default="exploratory",
        help="Benchmark workload configuration"
    )
    args = parser.parse_args()

    if args.profile == "final":
        HIT_RATES = [0, 50, 100]
        CONCURRENCY_LEVELS = [1, 10]

    print(f"Benchmark profile: {args.profile}")
    print(f"Hit rates: {HIT_RATES}")
    print(f"Concurrency levels: {CONCURRENCY_LEVELS}")

    asyncio.run(main())