import asyncio
import time
import math
import statistics
import httpx

URL="http://127.0.0.1:8000/predict"

TEXTS=[
    "I love building software.",
    "This experience was absolutely terrible.",
    "The movie was fantastic.",
    "I am disappointed with the results.",
    "This project is really exciting."
]


async def send_request(client,i,semaphore):
    async with semaphore:
        payload={
            "model":"sentiment",
            "text":TEXTS[i%len(TEXTS)]
        }

        start=time.perf_counter()

        try:
            response=await client.post(URL,json=payload)
            response.raise_for_status()

            latency=(time.perf_counter()-start)*1000

            return latency,True

        except httpx.HTTPError:
            latency=(time.perf_counter()-start)*1000
            return latency,False


def percentile(values,p):
    values=sorted(values)
    index=math.ceil(p*len(values)/100)-1
    return values[index]


async def benchmark(total_requests,concurrency):
    semaphore=asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=60.0) as client:

        warmup=await client.post(
            URL,
            json={
                "model":"sentiment",
                "text":"Warmup request"
            }
        )

        warmup.raise_for_status()

        start=time.perf_counter()

        tasks=[
            send_request(client,i,semaphore)
            for i in range(total_requests)
        ]

        results=await asyncio.gather(*tasks)

        duration=time.perf_counter()-start

    latencies=[
        latency for latency,success in results
        if success
    ]

    successful=len(latencies)
    failed=total_requests-successful

    print("\n"+"="*45)
    print(f"Total requests: {total_requests}")
    print(f"Concurrency: {concurrency}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Duration: {duration:.3f} seconds")
    print(f"Throughput: {successful/duration:.2f} req/s")

    if latencies:
        print(f"Mean latency: {statistics.mean(latencies):.2f} ms")
        print(f"P50 latency: {statistics.median(latencies):.2f} ms")
        print(f"P95 latency: {percentile(latencies,95):.2f} ms")
        print(f"P99 latency: {percentile(latencies,99):.2f} ms")


async def main():
    for concurrency in [1,5,10,20]:
        await benchmark(100,concurrency)


if __name__=="__main__":
    asyncio.run(main())