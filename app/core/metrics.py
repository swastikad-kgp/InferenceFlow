
import time

from threading import Lock
from collections import defaultdict, deque


class MetricsCollector:

    def __init__(self, sample_capacity: int = 10000):

        if sample_capacity < 1:
            raise ValueError(
                "Sample capacity must be positive"
            )

        self._lock = Lock()

        self._started_at = time.perf_counter()

        self._counters = defaultdict(int)

        self._gauges = defaultdict(float)

        self._samples = {}

        self._sample_capacity = sample_capacity

    def increment(
        self,
        name: str,
        amount: int = 1
    ) -> None:

        if amount < 0:
            raise ValueError(
                "Counter increment cannot be negative"
            )

        with self._lock:

            self._counters[name] += amount

    def set_gauge(
        self,
        name: str,
        value: float
    ) -> None:

        with self._lock:

            self._gauges[name] = value

    def adjust_gauge(
        self,
        name: str,
        amount: float
    ) -> None:

        with self._lock:

            self._gauges[name] += amount

    def observe(
        self,
        name: str,
        value: float
    ) -> None:

        with self._lock:

            if name not in self._samples:

                self._samples[name] = deque(
                    maxlen=self._sample_capacity
                )

            self._samples[name].append(value)

    @staticmethod
    def _summarize(values: list[float]) -> dict:

        if not values:
            return {}

        values = sorted(values)

        n = len(values)

        def percentile(p):

            index = max(
                0,
                (p * n + 99) // 100 - 1
            )

            return values[index]

        return {
            "sample_count": n,
            "mean": sum(values) / n,
            "min": values[0],
            "max": values[-1],
            "p50": percentile(50),
            "p95": percentile(95),
            "p99": percentile(99)
        }

    def snapshot(self) -> dict:

        with self._lock:

            counters = dict(self._counters)

            gauges = dict(self._gauges)

            samples = {
                name: list(values)
                for name, values
                in self._samples.items()
            }

            uptime = (
                time.perf_counter()
                - self._started_at
            )

        distributions = {
            name: self._summarize(values)
            for name, values in samples.items()
        }

        return {
            "uptime_seconds": uptime,
            "counters": counters,
            "gauges": gauges,
            "distributions": distributions
        }



def render_prometheus(snapshot: dict) -> str:

    lines = []

    def emit(name, metric_type, value):

        lines.append(
            f"# TYPE {name} {metric_type}"
        )

        lines.append(
            f"{name} {float(value)}"
        )

    emit(
        "inferenceflow_uptime_seconds",
        "gauge",
        snapshot["uptime_seconds"]
    )

    for name, value in sorted(
        snapshot["counters"].items()
    ):

        metric_name = f"inferenceflow_{name}"

        if not metric_name.endswith("_total"):
            metric_name += "_total"

        emit(metric_name, "counter", value)

    for name, value in sorted(
        snapshot["gauges"].items()
    ):

        emit(
            f"inferenceflow_{name}",
            "gauge",
            value
        )

    for name, distribution in sorted(
        snapshot["distributions"].items()
    ):

        for statistic, value in distribution.items():

            emit(
                f"inferenceflow_{name}_{statistic}",
                "gauge",
                value
            )

    return "\n".join(lines) + "\n"


metrics = MetricsCollector()
