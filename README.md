# InferenceFlow

**An intelligent ML inference serving engine with dynamic batching, LRU caching, single-flight request deduplication, and runtime observability.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_InferenceFlow-16A34A?logo=streamlit&logoColor=white)](https://inferenceflow-swastika.streamlit.app/)

## Interactive Live Demo

**[Launch InferenceFlow](https://inferenceflow-swastika.streamlit.app/)**

InferenceFlow includes a publicly hosted interactive dashboard designed to demonstrate its inference serving architecture, optimization strategies, and runtime behavior.

The dashboard communicates with the actual FastAPI inference engine through HTTP requests, rather than using simulated predictions or bypassing the serving layer.

| Dashboard module | Functionality |
|---|---|
| Inference Playground | Execute sentiment classification using baseline inference, dynamic batching, or cached inference. |
| Concurrency Lab | Generate concurrent workloads containing distinct or identical inputs and measure throughput and latency. |
| Live Metrics | Inspect request counters, model executions, queue depth, cache hit rates, and single-flight activity. |
| Benchmarks | Explore historical performance results and experimental comparisons. |

### Deployment Architecture

```mermaid
flowchart TD
    A[User Browser] --> B[Streamlit Dashboard]
    B -->|HTTP requests over loopback| C[FastAPI Inference Engine]
    C --> D[Baseline Inference]
    C --> E[Dynamic Batcher]
    C --> F[LRU Cache and Single-flight]
    F -->|Cache miss| E
    D --> G[Model Registry]
    E --> G
    G --> H[DistilBERT Model]
    C --> I[Runtime Metrics]
    I --> B

```

The public demo is hosted on Streamlit Community Cloud using a CPU-only PyTorch environment. The dashboard and FastAPI backend run within the same hosted application.

### Deployment Limitations

- Initial inference may experience higher latency due to cold model loading.
- Cloud performance may differ from historical local benchmarks.
- The in-memory cache and runtime metrics are shared across visitors and reset when the application restarts.
- The demonstration is intended for non-sensitive sample inputs and experimental workloads, not production traffic.

## Overview

InferenceFlow is an experimental machine learning inference serving engine designed to investigate the performance, concurrency, and reliability challenges involved in serving ML models through an API.

Rather than treating model inference as a simple prediction function, InferenceFlow implements a configurable serving layer that manages request scheduling, model execution, redundant computation, resource contention, and runtime monitoring.

The engine uses a DistilBERT sentiment classification model as its inference workload and provides three execution strategies:

- **Baseline inference:** Independent model execution for each incoming request.
- **Dynamic batching:** Aggregation of concurrent requests into batches to improve inference throughput.
- **Cached inference:** LRU caching combined with single-flight request deduplication to eliminate redundant model execution.

Each strategy is exposed through a dedicated REST API endpoint, enabling controlled performance comparisons under different workload conditions.

## Performance Highlights

| Metric | Observed result |
|---|---:|
| Dynamic batching throughput improvement | Up to 1.91× |
| Mean latency reduction at concurrency 10 | 47.85% |
| Reduction in batched model calls | 44.76% |
| Cached inference throughput improvement | Up to 8.29× |
| Identical concurrent requests consolidated | 50 into 1 |
| Redundant inference inputs eliminated in single-flight experiment | 98% |
| Successful measured requests across benchmark experiments | 27,050 |
| Automated tests passed locally | 40/40 |

These results were obtained from controlled local benchmark experiments. Performance improvements depend on concurrency, workload characteristics, cache hit rate, hardware, and batching configuration.

## Core Features

| Component | Functionality |
|---|---|
| Model Registry | Lazy model loading, model lifecycle management, and synchronized model access |
| Dynamic Batcher | Asynchronous request aggregation with configurable batch size and waiting deadlines |
| Inference Cache | Thread-safe, capacity-bounded LRU cache |
| Single-Flight Execution | Concurrent identical requests share a single inference computation |
| Backpressure | Bounded request queues and overload rejection |
| Request Deadlines | Configurable timeout enforcement with HTTP 504 responses |
| Model Warmup | Optional startup initialization to reduce cold-start overhead |
| Graceful Shutdown | Pending inference work is drained before server termination |
| Observability | Runtime counters, gauges, latency distributions, and Prometheus-compatible metrics |
| Benchmarking | Concurrency experiments, parameter sweeps, cache workload analysis, and performance visualization |
| Automated Testing | Unit tests for concurrency, deadlines, metrics, warmup, and shutdown behavior |
| Containerization | Verified CPU-based Docker deployment |
| Continuous Integration | GitHub Actions workflow for automated tests, Docker builds, and container health checks |

## System Architecture

```mermaid
flowchart TD
    Client["Concurrent HTTP Clients"] --> API["FastAPI Serving Layer"]
    API --> Baseline["Baseline Inference Engine"]
    API --> Batcher["Dynamic Batcher"]
    API --> Cached["Cached Inference Engine"]

    Cached --> Cache{"LRU Cache"}
    Cache -->|Cache Hit| Response["Inference Response"]
    Cache -->|Cache Miss| SF["Single-Flight Coordinator"]
    SF -->|Shared Inference| Batcher

    Batcher --> Queue["Bounded Async Request Queue"]
    Queue --> Scheduler["Batch Collection and Scheduling"]

    Baseline --> Registry["Model Registry"]
    Scheduler --> Registry

    Registry --> Model["DistilBERT Model"]
    Model --> Device["CPU / CUDA Execution"]

    Device --> Results["Prediction Results"]
    Results -->|Baseline| Response
    Results -->|Batched| Futures["Individual Request Futures"]
    Futures -->|Direct Batch Request| Response
    Futures -->|Cached Request| Update["Cache Update"]
    Update --> Response

    API -.-> Metrics["Metrics Collector"]
    Batcher -.-> Metrics
    Cached -.-> Metrics
    Metrics --> JSON["JSON Metrics"]
    Metrics --> Prometheus["Prometheus Exposition"]

    Response --> Client

    classDef entry fill:#1e3a5f,color:#fff,stroke:#60a5fa
    classDef engine fill:#164e63,color:#fff,stroke:#22d3ee
    classDef storage fill:#4c1d95,color:#fff,stroke:#a78bfa
    classDef execution fill:#14532d,color:#fff,stroke:#4ade80
    classDef monitor fill:#78350f,color:#fff,stroke:#fbbf24

    class Client,API,Response entry
    class Baseline,Batcher,Cached,SF,Scheduler engine
    class Cache,Queue,Registry,Update storage
    class Model,Device,Results,Futures execution
    class Metrics,JSON,Prometheus monitor
```

### Architectural Design

InferenceFlow separates HTTP request handling from inference scheduling, model execution, caching, and observability.

- **Serving layer:** Validates incoming requests and exposes independent inference strategies through REST endpoints.
- **Scheduling layer:** Collects concurrent requests using a bounded asynchronous queue and configurable batching policies.
- **Optimization layer:** Reuses previous predictions through LRU caching and consolidates identical in-flight requests.
- **Model layer:** Manages model initialization, synchronized access, and CPU or CUDA execution.
- **Observability layer:** Tracks request activity, queue behavior, model execution, cache efficiency, and latency statistics.

The architecture uses asynchronous request coordination while offloading blocking batched model execution to a worker thread. This prevents batched inference from directly blocking the asynchronous event loop.

### Design Principles

- Separation of concerns between serving, scheduling, and model execution.
- Bounded resource usage through configurable queue and cache capacities.
- Explicit overload handling instead of unlimited request accumulation.
- Reduced redundant computation through batching, caching, and single-flight coordination.
- Observable runtime behavior through structured metrics.
- Reproducible performance evaluation through automated benchmark clients.
- Portable CPU deployment through Docker, with CUDA support in compatible local environments.

## Request Lifecycle

### Dynamic Batching

Instead of executing the model independently for every request, the dynamic batcher collects incoming requests within a configurable time window.

```mermaid
sequenceDiagram
    participant A as Client A
    participant B as Client B
    participant C as Client C
    participant Q as Dynamic Batcher
    participant M as Model

    A->>Q: Submit request A
    B->>Q: Submit request B
    C->>Q: Submit request C

    Note over Q: Collect requests until batch size<br/>or waiting deadline is reached

    Q->>M: Execute batch [A, B, C]
    M-->>Q: Return predictions [A, B, C]

    Q-->>A: Individual response A
    Q-->>B: Individual response B
    Q-->>C: Individual response C
```

The batcher follows the following execution policy:

1. Accept incoming requests into a bounded asynchronous queue.
2. Associate each request with an individual future.
3. Collect requests until the maximum batch size or waiting deadline is reached.
4. Group collected requests by model.
5. Execute batched inference in a worker thread.
6. Distribute predictions to their corresponding request futures.

Dynamic batching introduces a scheduling trade-off: waiting briefly for additional requests can improve throughput under concurrent workloads, but may increase latency when traffic is low.

### Single-Flight Request Deduplication

Caching eliminates repeated computation after a prediction has already been generated. However, caching alone does not prevent multiple concurrent cache misses from triggering identical inference operations.

InferenceFlow addresses this problem through single-flight coordination.

```mermaid
sequenceDiagram
    participant A as Client A
    participant B as Client B
    participant C as Client C
    participant E as Cached Engine
    participant L as LRU Cache
    participant M as Dynamic Batcher

    A->>E: Predict text X
    E->>L: Lookup model and text
    L-->>E: Cache miss
    Note over E: Create shared inference task
    E->>M: Submit text X once

    B->>E: Predict text X
    C->>E: Predict text X

    Note over E: Followers await existing task

    M-->>E: Prediction result
    E->>L: Store prediction

    E-->>A: Response with unique request ID
    E-->>B: Response with unique request ID
    E-->>C: Response with unique request ID
```

The single-flight mechanism maintains a mapping between inference keys and active computation tasks.

- The first request becomes the leader and initiates inference.
- Subsequent identical requests become followers of the existing task.
- All participating requests receive the shared prediction with independent response identifiers.
- Successful predictions are inserted into the LRU cache.
- Completed or failed tasks are removed from the in-flight mapping.
- Cancellation shielding prevents an individual caller from cancelling shared inference work.

In the dedicated single-flight benchmark, 50 concurrent identical requests resulted in one leader, 49 followers, and exactly one underlying model call.

### Overload and Deadline Handling

InferenceFlow implements explicit mechanisms for handling resource contention and slow inference operations.

| Condition | System behavior |
|---|---|
| Request queue reaches capacity | HTTP 503 Service Unavailable |
| Asynchronous inference deadline expires | HTTP 504 Gateway Timeout |
| Requested model is not registered | HTTP 404 Not Found |
| Individual cached request is cancelled | Shared inference task remains protected |
| Server shutdown begins | Pending work is drained before termination |

Request deadlines limit how long asynchronous API callers wait for a response. They do not forcibly interrupt an already running model computation.

## Performance Evaluation

InferenceFlow was evaluated through controlled benchmark experiments covering dynamic batching, batching parameter selection, cache efficiency, and concurrent request deduplication.

### Experimental Environment

| Parameter | Configuration |
|---|---|
| Operating system | Windows |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (6 GB) |
| Python | 3.12 |
| Inference framework | PyTorch |
| Model | DistilBERT fine-tuned on SST-2 |
| Benchmark client | AsyncIO + HTTPX |
| Deployment | Local FastAPI server |
| Maximum batch size | 8 |
| Maximum batch waiting time | 5 ms |
| Maximum queue capacity | 128 |
| Request deadline | 30,000 ms |

### 1. Baseline vs Dynamic Batching

The final comparison benchmark evaluated four concurrency levels, with 100 measured requests per trial and three trials per execution strategy.

A total of 2,400 measured requests completed successfully.

| Concurrency | Baseline (req/s) | Dynamic batching (req/s) | Throughput speedup |
|---:|---:|---:|---:|
| 1 | 92.13 | 35.43 | 0.38x |
| 5 | 103.11 | 188.01 | 1.82x |
| 10 | 110.33 | 210.88 | 1.91x |
| 20 | 113.28 | 201.38 | 1.78x |

#### Throughput Comparison

![Throughput comparison](benchmarks/final_analysis/throughput.png)

#### Mean Latency Comparison

![Mean latency comparison](benchmarks/final_analysis/mean_latency.png)

| Concurrency | Baseline latency (ms) | Batched latency (ms) |
|---:|---:|---:|
| 1 | 10.86 | 28.28 |
| 5 | 47.63 | 25.99 |
| 10 | 87.79 | 45.78 |
| 20 | 162.25 | 91.14 |

At concurrency 10, dynamic batching achieved approximately 1.91x higher throughput and reduced mean latency by 47.85%.

#### Tail Latency

![P95 latency](benchmarks/final_analysis/p95_latency.png)

![P99 latency](benchmarks/final_analysis/p99_latency.png)

Tail latency measurements provide additional insight into request behavior beyond average response times.

The reported P95 and P99 values are averages of trial-level percentiles rather than percentiles calculated from a pooled request distribution.

#### Throughput Speedup

![Throughput speedup](benchmarks/final_analysis/throughput_speedup.png)

### Key Observations

- Dynamic batching improves throughput substantially under concurrent workloads.
- At concurrency 1, batching introduces scheduling overhead without sufficient opportunities for request aggregation.
- The largest average throughput improvement in the final comparison occurred at concurrency 10.
- Increasing concurrency does not guarantee proportional throughput improvements.
- Optimal batching behavior depends on model execution cost, hardware, request arrival patterns, and scheduling parameters.

### Model Execution Efficiency

Server-side metrics recorded the following execution counts, including benchmark warmup requests:

| Metric | Baseline | Dynamic batching |
|---|---:|---:|
| Requests processed | 1,260 | 1,260 |
| Model execution calls | 1,260 | 696 |

Dynamic batching reduced the number of model execution calls by 44.76%.

This represents a reduction in execution invocations, not necessarily an equivalent reduction in computational cost.

### 2. Batching Parameter Sweep

A separate parameter sweep evaluated the impact of maximum batch size, batch waiting time, and client concurrency.

- Total successful measured requests: 12,000
- Best observed average throughput: 331.14 requests/second
- Best observed configuration: batch size 8, waiting time 5 ms, concurrency 10

The parameter sweep was used to investigate configuration sensitivity and inform the final benchmark configuration.

These results are reported separately from the final comparison because they were obtained during a different experimental run.

### 3. Cache Performance

Reproduce the recorded workload configurations using:

- Final benchmark: `python benchmarks/cache_benchmark.py --profile final`
- Exploratory benchmark: `python benchmarks/cache_benchmark.py --profile exploratory`

Run these against an isolated local server using the documented experimental settings.


Cache experiments evaluated the relationship between cache hit rate, concurrency, and inference performance.

The final cache benchmark covered:

- Target cache hit rates of 0%, 50%, and 100%.
- Concurrency levels of 1 and 10.
- Three trials per workload configuration.
- 3,600 successfully completed measured requests.
- Zero observed cache hit-rate mismatches.

The final experiment achieved a maximum throughput improvement of 8.29x over uncached dynamic batching at concurrency 1 with a 100% cache hit rate.

An earlier exploratory cache experiment processed an additional 9,000 successful measured requests.

Cache acceleration depends strongly on workload repetition. A workload consisting entirely of previously unseen inputs cannot obtain the same benefit as a high-hit-rate workload.

### 4. Single-Flight Deduplication

The single-flight benchmark submitted 50 concurrent requests containing identical, previously uncached input.

| Metric | Observed result |
|---|---:|
| Concurrent requests | 50 |
| Successful HTTP responses | 50 |
| Unique response identifiers | 50 |
| Unique prediction results | 1 |
| Single-flight leaders | 1 |
| Single-flight followers | 49 |
| Batcher submissions | 1 |
| Underlying model calls | 1 |
| Cache hits | 0 |
| Cache misses | 50 |
| Redundant inference inputs eliminated | 98% |
| Total execution duration | 246.50 ms |

All benchmark assertions passed.

This experiment isolates the benefit of single-flight coordination: even when every incoming request encounters a cache miss, identical concurrent requests can share one underlying computation.

### Benchmark Artifacts

The repository includes raw benchmark results, analysis scripts, generated visualizations, and server-side metrics snapshots.

- [Final comparison results](benchmarks/final_comparison_results.csv)
- [Final benchmark analysis](benchmarks/final_analysis/)
- [Single-flight experiment results](benchmarks/final_analysis/singleflight_results.json)
- [Batching parameter sweeps](benchmarks/sweeps/)
- [Cache experiments](benchmarks/cache_experiments/)

Across the parameter sweep, exploratory cache benchmark, final comparison, final cache benchmark, and single-flight experiment, a total of 27,050 measured requests completed successfully.

### Experimental Limitations

- Benchmarks were conducted on a single local machine.
- The inference workload uses one sentiment classification model.
- Cache performance depends on the frequency of repeated inputs.
- Results may vary across hardware, model architectures, input lengths, and traffic distributions.
- Local benchmarks do not establish distributed or production-scale performance.
- Docker deployment was functionally verified on CPU, but the local performance results should not be interpreted as Docker performance measurements.

## Getting Started

### Prerequisites

- Python 3.12
- pip
- Internet access for initial model downloads
- Docker Desktop or Docker Engine (optional)
- CUDA-compatible GPU (optional)

InferenceFlow automatically selects CUDA when available and otherwise uses CPU inference.

### Local Installation

Clone the repository and navigate to the project directory.

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

For development, testing, and benchmarking, install the additional dependencies:

```bash
pip install -r requirements-dev.txt
```

For GPU acceleration, install a PyTorch build compatible with the system's CUDA environment.

### Start the Server

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The server will be available at:

- API: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs
- Alternative API documentation: http://127.0.0.1:8000/redoc
- Health check: http://127.0.0.1:8000/health

### Run the Interactive Dashboard Locally

After installing runtime and development dependencies:

```bash
python -m pip install streamlit==1.68.0
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501 in your browser.

The dashboard starts its own FastAPI backend in a background thread.

The cloud deployment uses Python 3.12, demo/streamlit_app.py and demo/requirements.txt.

### Docker Deployment

Build the Docker image:

```bash
docker build -t inferenceflow:1.0 .
```

Run the container:

```bash
docker run --rm --name inferenceflow -p 127.0.0.1:8000:8000 inferenceflow:1.0
```

The provided Dockerfile includes:

- Python 3.12 slim base image.
- CPU-only PyTorch installation.
- Application dependency installation.
- Automatic container health checks.
- Uvicorn server initialization.

The Docker deployment was successfully built and tested with live sentiment inference and cache verification.

The initial model download and initialization may exceed the default request deadline. Subsequent requests can succeed once model initialization completes.

For deployments requiring startup initialization, enable model warmup:

```bash
docker run --rm --name inferenceflow -p 127.0.0.1:8000:8000 -e WARMUP_ENABLED=true inferenceflow:1.0
```

Model warmup shifts initialization work to application startup. Startup duration depends on model availability, network speed, and hardware.

## API Reference

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Application health check |
| GET | `/models` | Registered models |
| POST | `/predict` | Baseline inference |
| POST | `/predict/batch` | Dynamically batched inference |
| POST | `/predict/cached` | Cached inference with single-flight deduplication |
| GET | `/cache/stats` | Cache utilization and hit-rate statistics |
| GET | `/metrics` | Structured runtime metrics |
| GET | `/metrics/prometheus` | Prometheus-compatible metrics |

### Inference Request

All three prediction endpoints accept the same request structure:

```json
{
  "model": "sentiment",
  "text": "InferenceFlow makes model serving more efficient."
}
```

### Example Response

```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "model": "sentiment",
  "prediction": "POSITIVE",
  "confidence": 0.9998,
  "latency_ms": 12.45
}
```

The response above is illustrative. Request identifiers, confidence scores, and latency values vary between requests.

The latency field represents internal inference-path latency rather than complete client-observed HTTP round-trip latency.

### Example API Request

```python
import httpx

response=httpx.post(
    "http://127.0.0.1:8000/predict/cached",
    json={
        "model":"sentiment",
        "text":"InferenceFlow is an amazing project."
    },
    timeout=60
)

print(response.status_code)
print(response.json())
```

The same request body can be submitted to `/predict` or `/predict/batch` to use the alternative execution strategies.

### Error Handling

| HTTP status | Meaning |
|---|---|
| 200 | Successful inference |
| 404 | Requested model is not registered |
| 422 | Invalid request structure |
| 503 | Inference queue overloaded or batcher unavailable |
| 504 | Asynchronous inference request deadline exceeded |

## Configuration

InferenceFlow supports runtime configuration through environment variables.

| Variable | Default | Description |
|---|---:|---|
| `MAX_BATCH_SIZE` | 8 | Maximum number of requests collected into a batch |
| `MAX_WAIT_MS` | 10.0 | Maximum batch collection waiting time in milliseconds |
| `MAX_QUEUE_SIZE` | 128 | Maximum pending queue capacity |
| `CACHE_CAPACITY` | 1024 | Maximum number of cached predictions |
| `CACHE_ENABLED` | true | Enable or disable prediction caching |
| `REQUEST_TIMEOUT_MS` | 30000 | Asynchronous inference request deadline |
| `WARMUP_ENABLED` | false | Enable model initialization and warmup at startup |
| `WARMUP_RUNS` | 3 | Number of startup warmup iterations |

### Example Configuration

Windows PowerShell:

```powershell
$env:MAX_BATCH_SIZE="8"
$env:MAX_WAIT_MS="5"
$env:MAX_QUEUE_SIZE="128"
$env:CACHE_ENABLED="true"
$env:WARMUP_ENABLED="true"

python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Linux/macOS:

```bash
MAX_BATCH_SIZE=8 MAX_WAIT_MS=5 MAX_QUEUE_SIZE=128 CACHE_ENABLED=true WARMUP_ENABLED=true python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The 5 ms batch waiting time used in the final benchmark is an experimental configuration rather than a universally optimal setting.

## Observability

InferenceFlow provides runtime observability through a centralized metrics collector.

Two metrics interfaces are available:

- `/metrics`: Structured JSON metrics for debugging and benchmark analysis.
- `/metrics/prometheus`: Prometheus-compatible text exposition for external monitoring systems.

### Monitored Components

| Category | Tracked information |
|---|---|
| HTTP requests | Request counts, successful responses, failures, and response latency |
| Dynamic batching | Submitted requests, completed requests, rejected requests, collected batches, and model calls |
| Queue utilization | Current queue depth, configured capacity, and request acceptance state |
| Cache | Hits, misses, evictions, utilization, and hit rate |
| Single-flight | Leader count, follower count, and active shared computations |
| Request deadlines | Timeout counts and endpoint-specific deadline failures |
| Model warmup | Startup initialization activity and duration |
| Runtime configuration | Active batching, caching, queue, and deadline settings |

Latency distributions are maintained using bounded rolling samples to prevent indefinite growth of metrics storage.

Prometheus-compatible exposition was validated using the Prometheus Python client parser.

The project exposes monitoring metrics but does not include a separately deployed Prometheus or Grafana monitoring stack.

## Reliability and Concurrency

InferenceFlow implements several mechanisms to improve behavior under concurrent workloads.

### Thread-Safe Model Access

The model registry maintains synchronized access to registered models using per-model reentrant locks.

This protects model initialization and coordinates model execution across inference paths.

### Bounded Request Queues

The dynamic batcher uses a bounded asynchronous queue rather than accepting an unlimited number of pending requests.

When the queue reaches capacity, additional requests are rejected explicitly instead of allowing uncontrolled queue growth.

### Cancellation Protection

Shared single-flight computations are protected from individual caller cancellation.

A caller may receive a timeout while the underlying shared computation continues and subsequently populates the cache.

### Graceful Shutdown

During application shutdown, outstanding cached inference tasks are drained before the dynamic batcher is stopped.

This allows accepted inference work to complete under normal shutdown conditions.

## Automated Testing

The project includes 40 automated tests covering concurrency, correctness, and lifecycle behavior.

| Test module | Coverage |
|---|---|
| `test_singleflight.py` | Request deduplication, cache reuse, cancellation protection, and failure recovery |
| `test_deadlines.py` | Request timeout behavior |
| `test_metrics.py` | Metrics collection and exposition |
| `test_shutdown.py` | Worker availability and graceful shutdown |
| `test_warmup.py` | Startup model initialization and warmup behavior |
| `test_worker_recovery.py` | Recovery from unexpected worker termination |
| `test_configuration_health.py` | Configuration validation and HTTP health checks |
| `test_integration.py` | LRU eviction, concurrent model loading, and HTTP inference integration |

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

Latest local test result:

```text
Ran 40 tests
OK
```

The automated test suite is complemented by live API verification, concurrency benchmarks, overload experiments, cache validation, and Docker smoke testing.

## Continuous Integration

The GitHub Actions workflow is defined in:

`.github/workflows/ci.yml`

The workflow performs:

1. Repository checkout.
2. Python 3.12 environment setup.
3. CPU-based dependency installation.
4. Automated test execution.
5. Docker image construction.
6. Container startup and HTTP health verification.
7. Container log collection and cleanup.

Live pretrained model inference is excluded from the CI health check to avoid requiring external model downloads during every workflow execution.

The CI workflow validates application changes and container build compatibility. It does not automatically deploy the application to a production environment.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| FastAPI | REST API serving |
| Uvicorn | ASGI server |
| Pydantic | Request and response validation |
| PyTorch | Model execution |
| Hugging Face Transformers | Pretrained model and tokenizer integration |
| AsyncIO | Asynchronous request scheduling and coordination |
| Threading | Synchronized model and cache access |
| HTTPX | Benchmark clients and dashboard-to-backend communication |
| Streamlit | Interactive inference and observability dashboard |
| Streamlit Community Cloud | Public CPU-based demo hosting |
| NumPy and Pandas | Benchmark data processing |
| Matplotlib | Performance visualization |
| Prometheus | Monitoring-compatible metrics exposition |
| Unittest | Automated testing |
| Docker | Portable application packaging |
| GitHub Actions | Continuous integration |

## Repository Organization

```text
InferenceFlow/
├── app/                      # Application implementation
│   ├── core/                 # Inference infrastructure
│   └── models/               # Model implementations
├── benchmarks/               # Benchmark clients and results
│   ├── final_analysis/       # Final graphs and metrics
│   ├── cache_experiments/    # Cache workload experiments
│   └── sweeps/               # Batching parameter experiments
├── tests/                    # Automated test suite
├── .github/
│   └── workflows/
│       └── ci.yml            # Continuous integration
├── streamlit_app.py          # Interactive dashboard
├── demo/                     # Cloud deployment
│   ├── streamlit_app.py      # Cloud launcher
│   └── requirements.txt     # Cloud dependencies
├── main.py                   # Application entry point
├── Dockerfile                # Container build configuration
├── .dockerignore
├── .gitignore
├── requirements.txt          # Runtime dependencies
├── requirements-dev.txt      # Development dependencies
└── README.md
```

## Engineering Trade-offs and Limitations

InferenceFlow is an experimental, single-process inference serving engine rather than a production-ready distributed serving platform.

Its current design intentionally exposes several systems-level trade-offs:

- Dynamic batching improves aggregation efficiency but introduces waiting overhead.
- Larger batches can increase throughput while increasing memory requirements.
- LRU caching consumes memory in exchange for reduced repeated computation.
- Single-flight coordination benefits identical concurrent requests but does not eliminate computation for distinct inputs.
- Queue capacity limits pending work but may result in overload rejection.
- Request deadlines limit caller waiting time without forcibly terminating active model computation.
- Model warmup reduces initialization overhead for subsequent requests but increases startup time.
- Model state, cache entries, and single-flight coordination are process-local.
- The Docker image uses CPU inference for portability.
- Authentication, distributed caching, persistent model storage, autoscaling, and multi-node scheduling are outside the current implementation scope.

## Future Directions

Potential extensions include:

- Adaptive batching based on request arrival patterns.
- Token-aware batching and padding optimization.
- Distributed inference workers.
- Shared caching across worker processes.
- Model version-aware cache invalidation.
- GPU-enabled container deployment.
- Load testing across heterogeneous models and hardware.
- External monitoring dashboards.
- Authentication and rate limiting.

These extensions are proposed future work and are not claimed as implemented functionality.

## Conclusion

InferenceFlow explores how systems engineering techniques can improve machine learning inference serving beyond basic model execution.

Through dynamic batching, caching, concurrent request deduplication, bounded scheduling, and runtime observability, the project demonstrates measurable performance improvements while explicitly documenting the associated engineering trade-offs.

The implementation combines asynchronous programming, machine learning inference, concurrency control, performance benchmarking, automated testing, and containerized deployment within a unified serving architecture.

## Author

Swastika Dash

Indian Institute of Technology Kharagpur

A personal research and learning project exploring machine learning inference systems, concurrent request processing, performance optimization and reliable model serving through systems engineering, experimental benchmarking and empirical evaluation.
