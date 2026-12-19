
import os
import time
import socket
import threading
import uuid

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd
import streamlit as st
import uvicorn


st.set_page_config(
    page_title="InferenceFlow",
    page_icon="⚡",
    layout="wide"
)


@st.cache_resource
def start_backend():

    os.environ.setdefault("MAX_BATCH_SIZE", "8")
    os.environ.setdefault("MAX_WAIT_MS", "5")
    os.environ.setdefault("MAX_QUEUE_SIZE", "128")
    os.environ.setdefault("CACHE_ENABLED", "true")
    os.environ.setdefault("CACHE_CAPACITY", "1024")
    os.environ.setdefault("REQUEST_TIMEOUT_MS", "120000")

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))

    port = sock.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(
        "main:app",
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False
    )

    server = uvicorn.Server(config)

    thread = threading.Thread(
        target=server.run,
        kwargs={"sockets": [sock]},
        daemon=True
    )

    thread.start()

    deadline = time.monotonic() + 120

    while time.monotonic() < deadline:

        if not thread.is_alive():
            raise RuntimeError("Inference backend failed to start.")

        try:
            response = httpx.get(
                base_url + "/health",
                timeout=2
            )

            if response.status_code == 200:
                return base_url

        except httpx.HTTPError:
            pass

        time.sleep(0.5)

    server.should_exit = True
    raise RuntimeError("Inference backend startup timed out.")


st.title("⚡ InferenceFlow")
st.caption("Machine Learning Inference Serving Engine")

st.markdown(
    "Dynamic batching · LRU caching · Single-flight "
    "deduplication · Runtime observability"
)

st.sidebar.header("InferenceFlow")

st.sidebar.success("ML Systems Engineering Project")

st.sidebar.markdown(
    "[View GitHub Repository]"
    "(https://github.com/swastikad-kgp/InferenceFlow)"
)

st.sidebar.caption(
    "Built by Swastika | IIT Kharagpur"
)

try:
    with st.spinner("Starting inference engine..."):
        BASE_URL = start_backend()

except Exception as error:
    st.error(str(error))
    st.stop()


st.sidebar.success("Inference backend connected")

a, b, c, d = st.columns(4)

a.metric("Benchmarked requests", "27,050")
b.metric("Batching speedup", "1.91×")
c.metric("Caching speedup", "8.29×")
d.metric("Automated tests", "40/40")

st.caption(
    "Historical local benchmark results. "
    "Live demo performance may differ."
)

playground, concurrent, monitoring, benchmarks = st.tabs([
    "Inference Playground",
    "Concurrency Lab",
    "Live Metrics",
    "Benchmarks"
])


MODES = {
    "Baseline inference": "/predict",
    "Dynamic batching": "/predict/batch",
    "Cached + single-flight": "/predict/cached"
}


with playground:

    st.subheader("Inference Playground")

    text = st.text_area(
        "Enter text for sentiment classification",
        "InferenceFlow makes machine learning systems more efficient.",
        max_chars=2000
    )

    mode = st.selectbox(
        "Execution strategy",
        list(MODES)
    )

    st.caption(
        "Use non-sensitive sample text. "
        "This public demo uses a shared in-memory cache."
    )

    if st.button("Run inference", type="primary"):

        if not text.strip():
            st.warning("Please enter some text.")

        else:

            try:

                with st.spinner(
                    "Running inference. First use may require model loading..."
                ):

                    start = time.perf_counter()

                    response = httpx.post(
                        BASE_URL + MODES[mode],
                        json={
                            "model": "sentiment",
                            "text": text
                        },
                        timeout=130
                    )

                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000

                    response.raise_for_status()
                    result = response.json()

                x, y, z = st.columns(3)

                x.metric("Prediction", result["prediction"])

                y.metric(
                    "Confidence",
                    f"{result['confidence'] * 100:.2f}%"
                )

                z.metric(
                    "Internal latency",
                    f"{result['latency_ms']:.3f} ms"
                )

                st.metric(
                    "HTTP round-trip latency",
                    f"{elapsed:.2f} ms"
                )

                with st.expander("Raw API response"):
                    st.json(result)

            except httpx.HTTPError as error:
                st.error(f"Inference failed: {error}")


with concurrent:

    st.subheader("Concurrent Request Experiment")

    strategy = st.selectbox(
        "Inference strategy",
        list(MODES),
        key="concurrent_strategy"
    )

    count = st.slider(
        "Concurrent requests",
        2, 16, 8
    )

    workload = st.radio(
        "Workload",
        ["Distinct inputs", "Identical inputs"]
    )

    if st.button("Run concurrent experiment"):

        run_id = uuid.uuid4().hex

        inputs = [
            f"This is a wonderful experience. Experiment {run_id}, request {i}."
            if workload == "Distinct inputs"
            else f"InferenceFlow is an excellent system. Experiment {run_id}."
            for i in range(count)
        ]

        def send_request(value):

            try:

                response = httpx.post(
                    BASE_URL + MODES[strategy],
                    json={
                        "model": "sentiment",
                        "text": value
                    },
                    timeout=130
                )

                response.raise_for_status()
                return response.json()

            except httpx.HTTPError:
                return None

        with st.spinner("Processing concurrent requests..."):

            start = time.perf_counter()

            with ThreadPoolExecutor(
                max_workers=count
            ) as pool:

                results = list(
                    pool.map(send_request, inputs)
                )

            duration = time.perf_counter() - start

        successful = [
            result for result in results
            if result is not None
        ]

        x, y, z = st.columns(3)

        x.metric(
            "Successful requests",
            f"{len(successful)}/{count}"
        )

        y.metric(
            "Throughput",
            f"{len(successful) / duration:.2f} req/s"
        )

        z.metric(
            "Total duration",
            f"{duration:.3f} s"
        )

        if successful:
            st.dataframe(
                pd.DataFrame(successful),
                hide_index=True
            )


with monitoring:

    st.subheader("Live System Observability")

    try:

        response = httpx.get(
            BASE_URL + "/metrics",
            timeout=10
        )

        response.raise_for_status()
        metrics = response.json()

        counters = metrics["counters"]
        cache = metrics["cache"]
        batcher = metrics["batcher"]

        x, y, z = st.columns(3)

        x.metric(
            "Total requests",
            counters.get("requests_total", 0)
        )

        y.metric(
            "Model batch calls",
            counters.get("batched_model_calls_total", 0)
        )

        z.metric(
            "Cache hit rate",
            f"{cache['hit_rate'] * 100:.1f}%"
        )

        p, q, r = st.columns(3)

        p.metric("Queue depth", batcher["queue_depth"])

        q.metric(
            "Single-flight followers",
            counters.get("singleflight_followers_total", 0)
        )

        r.metric("Cache entries", cache["size"])

        st.button("Refresh metrics")

        st.caption(
            "Metrics are shared across visitors "
            "and reset when the server restarts."
        )

        with st.expander("Complete system metrics"):
            st.json(metrics)

    except httpx.HTTPError as error:
        st.error(f"Metrics unavailable: {error}")


with benchmarks:

    st.subheader("Performance Evaluation")

    st.caption(
        "Recorded experiments from the local GPU environment, "
        "not measurements from this hosted demo."
    )

    root = Path(__file__).resolve().parent

    analysis = root / "benchmarks" / "final_analysis"

    graphs = [
        ("Throughput", "throughput.png"),
        ("Mean latency", "mean_latency.png"),
        ("Throughput speedup", "throughput_speedup.png"),
        ("P95 tail latency", "p95_latency.png"),
        ("P99 tail latency", "p99_latency.png")
    ]

    for heading, filename in graphs:

        path = analysis / filename

        if path.exists():

            st.subheader(heading)
            st.image(str(path), use_container_width=True)

    st.subheader("Single-flight experiment")

    x, y, z = st.columns(3)

    x.metric("Concurrent requests", 50)
    y.metric("Model executions", 1)
    z.metric("Redundant inputs eliminated", "98%")
