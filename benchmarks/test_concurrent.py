import asyncio
import time
import httpx


BASE_URL = "http://127.0.0.1:8000"


async def send_request(client, request_number):

    if request_number % 2 == 0:
        endpoint = "/predict"
        text = "I absolutely love this product."
        expected = "POSITIVE"
    else:
        endpoint = "/predict/batch"
        text = "This is absolutely terrible."
        expected = "NEGATIVE"

    response = await client.post(
        BASE_URL + endpoint,
        json={
            "model": "sentiment",
            "text": text
        }
    )

    response.raise_for_status()

    result = response.json()

    assert result["prediction"] == expected
    assert 0 <= result["confidence"] <= 1

    print(
        f"Request {request_number}: "
        f"{endpoint} | "
        f"{result['prediction']} | "
        f"{result['latency_ms']:.2f} ms"
    )

    return result


async def main():

    async with httpx.AsyncClient(timeout=60.0) as client:

        start = time.perf_counter()

        results = await asyncio.gather(
            *[
                send_request(client, i)
                for i in range(20)
            ],
            return_exceptions=True
        )

        elapsed = (time.perf_counter() - start) * 1000

        successful = sum(
            not isinstance(result, BaseException)
            for result in results
        )

        failed = len(results) - successful

        print("\n" + "=" * 50)
        print(f"Total requests: {len(results)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Total elapsed: {elapsed:.2f} ms")

        for result in results:
            if isinstance(result, BaseException):
                print(f"Error: {result!r}")

        if failed:
            raise RuntimeError("Concurrent test failed")


if __name__ == "__main__":
    asyncio.run(main())