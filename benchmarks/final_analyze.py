
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "final_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(ROOT / "final_comparison_results.csv")

METRICS = [
    "throughput",
    "mean_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms"
]

METHODS = {
    "baseline": ("Baseline", "#64748b"),
    "dynamic_batching": ("Dynamic batching", "#0d9488")
}

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.2
})

summary = data.groupby(
    ["method", "concurrency"]
)[METRICS].agg(["mean", "std"])

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()

summary.to_csv(
    OUTPUT / "summary.csv",
    index=False
)

baseline = summary[
    summary["method"] == "baseline"
]

batched = summary[
    summary["method"] == "dynamic_batching"
]

comparison = baseline.merge(
    batched,
    on="concurrency",
    suffixes=("_baseline", "_batched")
)

comparison["throughput_speedup"] = (
    comparison["throughput_mean_batched"]
    / comparison["throughput_mean_baseline"]
)

comparison["latency_reduction_pct"] = (
    1 -
    comparison["mean_latency_ms_mean_batched"]
    / comparison["mean_latency_ms_mean_baseline"]
) * 100

comparison.to_csv(
    OUTPUT / "speedups.csv",
    index=False
)


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUTPUT / filename,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


def plot_metric(metric, ylabel, title, filename):

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for method, (label, color) in METHODS.items():

        subset = summary[
            summary["method"] == method
        ].sort_values("concurrency")

        ax.errorbar(
            subset["concurrency"],
            subset[f"{metric}_mean"],
            yerr=subset[f"{metric}_std"],
            marker="o",
            linewidth=2,
            capsize=5,
            color=color,
            label=label
        )

    ax.set_title(title)
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel(ylabel)
    ax.set_xticks([1, 5, 10, 20])
    ax.set_ylim(bottom=0)
    ax.legend()

    fig.text(
        0.5, 0.01,
        "Mean of 3 trials; error bars show standard deviation",
        ha="center",
        fontsize=9,
        color="#64748b"
    )

    fig.subplots_adjust(bottom=0.15)

    save_figure(fig, filename)


plot_metric(
    "throughput",
    "Throughput (requests/sec)",
    "InferenceFlow: Baseline vs Dynamic Batching",
    "throughput.png"
)

plot_metric(
    "mean_latency_ms",
    "Mean latency (ms)",
    "Mean Request Latency",
    "mean_latency.png"
)

plot_metric(
    "p95_latency_ms",
    "P95 latency (ms)",
    "P95 Tail Latency",
    "p95_latency.png"
)

plot_metric(
    "p99_latency_ms",
    "P99 latency (ms)",
    "P99 Tail Latency",
    "p99_latency.png"
)


fig, ax = plt.subplots(figsize=(9, 5.5))

ax.plot(
    comparison["concurrency"],
    comparison["throughput_speedup"],
    marker="o",
    linewidth=2.5,
    color="#0d9488"
)

ax.axhline(
    1,
    linestyle="--",
    color="#64748b",
    label="Baseline parity"
)

for _, row in comparison.iterrows():

    ax.annotate(
        f"{row['throughput_speedup']:.2f}x",
        (
            row["concurrency"],
            row["throughput_speedup"]
        ),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center"
    )

ax.set_title("Dynamic Batching Throughput Speedup")
ax.set_xlabel("Concurrent requests")
ax.set_ylabel("Speedup over baseline")
ax.set_xticks([1, 5, 10, 20])
ax.set_ylim(
    0,
    max(2.2, comparison["throughput_speedup"].max() * 1.2)
)
ax.legend()

save_figure(fig, "throughput_speedup.png")


print("\nInferenceFlow Final Benchmark Analysis")
print("=" * 50)

print("Total requests:", data["total_requests"].sum())
print("Successful:", data["successful"].sum())
print("Failed:", data["failed"].sum())

print()

print(
    comparison[
        [
            "concurrency",
            "throughput_mean_baseline",
            "throughput_mean_batched",
            "throughput_speedup",
            "latency_reduction_pct"
        ]
    ].round(3).to_string(index=False)
)

print(f"\nAnalysis saved to: {OUTPUT}")
