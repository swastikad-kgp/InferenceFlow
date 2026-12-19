
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SWEEPS_DIR = ROOT / "sweeps"

CONFIGURATIONS = {
    "batch4_wait10": "Batch 4 / 10 ms",
    "batch8_wait10": "Batch 8 / 10 ms",
    "batch16_wait10": "Batch 16 / 10 ms",
    "batch8_wait5": "Batch 8 / 5 ms",
    "batch8_wait20": "Batch 8 / 20 ms"
}

METRICS = [
    "throughput",
    "mean_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms"
]

COLORS = [
    "#2563eb",
    "#0d9488",
    "#9333ea",
    "#ea580c",
    "#64748b"
]

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.2
})

def find_latest_sweep():

    directories = sorted(
        path for path in SWEEPS_DIR.iterdir()
        if path.is_dir()
        and all(
            (path / f"{name}.csv").exists()
            for name in CONFIGURATIONS
        )
    )

    if not directories:
        raise FileNotFoundError(
            "No complete benchmark sweep found."
        )

    return directories[-1]

def load_results(sweep_dir):

    frames = []

    for name in CONFIGURATIONS:

        path = sweep_dir / f"{name}.csv"

        frame = pd.read_csv(path)
        frame["configuration"] = name

        frames.append(frame)

    return pd.concat(
        frames,
        ignore_index=True
    )

def aggregate_results(data):

    summary = data.groupby(
        ["configuration", "method", "concurrency"]
    )[METRICS].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    return summary.reset_index()

def calculate_speedups(summary):

    baseline = summary[
        summary["method"] == "baseline"
    ]

    batched = summary[
        summary["method"] == "dynamic_batching"
    ]

    comparison = baseline.merge(
        batched,
        on=["configuration", "concurrency"],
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

    return comparison

def save_figure(fig, output_dir, filename):

    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

def plot_configurations(
    summary,
    metric,
    ylabel,
    title,
    filename,
    output_dir
):

    fig, ax = plt.subplots(figsize=(9, 5.5))

    batched = summary[
        summary["method"] == "dynamic_batching"
    ]

    for color, (name, label) in zip(
        COLORS, CONFIGURATIONS.items()
    ):

        subset = batched[
            batched["configuration"] == name
        ].sort_values("concurrency")

        ax.errorbar(
            subset["concurrency"],
            subset[f"{metric}_mean"],
            yerr=subset[f"{metric}_std"],
            marker="o",
            linewidth=2,
            capsize=4,
            color=color,
            label=label
        )

    ax.set_title(title)
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel(ylabel)
    ax.set_xticks([1, 5, 10, 20])
    ax.legend(fontsize=9)

    save_figure(fig, output_dir, filename)

def plot_speedups(comparison, output_dir):

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for color, (name, label) in zip(
        COLORS, CONFIGURATIONS.items()
    ):

        subset = comparison[
            comparison["configuration"] == name
        ].sort_values("concurrency")

        ax.plot(
            subset["concurrency"],
            subset["throughput_speedup"],
            marker="o",
            linewidth=2,
            color=color,
            label=label
        )

    ax.axhline(
        1.0,
        linestyle="--",
        color="black",
        alpha=0.6,
        label="Baseline parity"
    )

    ax.set_title("Dynamic batching throughput speedup")
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel("Speedup over baseline")
    ax.set_xticks([1, 5, 10, 20])
    ax.legend(fontsize=9)

    save_figure(
        fig,
        output_dir,
        "throughput_speedup.png"
    )

def plot_baseline_comparison(summary, output_dir):

    selected = summary[
        summary["configuration"] == "batch8_wait5"
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for method, label, color in [
        ("baseline", "Baseline", "#64748b"),
        ("dynamic_batching", "Dynamic batching", "#0d9488")
    ]:

        subset = selected[
            selected["method"] == method
        ].sort_values("concurrency")

        ax.errorbar(
            subset["concurrency"],
            subset["throughput_mean"],
            yerr=subset["throughput_std"],
            marker="o",
            linewidth=2,
            capsize=4,
            color=color,
            label=label
        )

    ax.set_title("Baseline vs dynamic batching")
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel("Throughput (requests/sec)")
    ax.set_xticks([1, 5, 10, 20])
    ax.legend()

    save_figure(
        fig,
        output_dir,
        "baseline_vs_batching.png"
    )

def plot_tradeoff(summary, output_dir):

    fig, ax = plt.subplots(figsize=(9, 6))

    batched = summary[
        (summary["method"] == "dynamic_batching")
        & (summary["concurrency"] == 10)
    ]

    for color, (name, label) in zip(
        COLORS, CONFIGURATIONS.items()
    ):

        row = batched[
            batched["configuration"] == name
        ].iloc[0]

        ax.scatter(
            row["mean_latency_ms_mean"],
            row["throughput_mean"],
            s=100,
            color=color,
            label=label
        )

    ax.set_title(
        "Throughput-latency trade-off at concurrency 10"
    )

    ax.set_xlabel("Mean latency (ms)")
    ax.set_ylabel("Throughput (requests/sec)")
    ax.legend(fontsize=9)

    save_figure(
        fig,
        output_dir,
        "throughput_latency_tradeoff.png"
    )

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sweep",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    sweep_dir = (
        args.sweep
        if args.sweep is not None
        else find_latest_sweep()
    )

    output_dir = sweep_dir / "analysis"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    data = load_results(sweep_dir)

    summary = aggregate_results(data)

    comparison = calculate_speedups(summary)

    summary.to_csv(
        output_dir / "summary.csv",
        index=False
    )

    comparison.to_csv(
        output_dir / "speedups.csv",
        index=False
    )

    plots = [
        (
            "throughput",
            "Throughput (requests/sec)",
            "Throughput across batching configurations",
            "throughput.png"
        ),
        (
            "mean_latency_ms",
            "Mean latency (ms)",
            "Mean latency across batching configurations",
            "mean_latency.png"
        ),
        (
            "p95_latency_ms",
            "P95 latency (ms)",
            "P95 latency across batching configurations",
            "p95_latency.png"
        ),
        (
            "p99_latency_ms",
            "P99 latency (ms)",
            "P99 latency across batching configurations",
            "p99_latency.png"
        )
    ]

    for metric, ylabel, title, filename in plots:

        plot_configurations(
            summary,
            metric,
            ylabel,
            title,
            filename,
            output_dir
        )

    plot_speedups(comparison, output_dir)

    plot_baseline_comparison(summary, output_dir)

    plot_tradeoff(summary, output_dir)

    print("\nInferenceFlow Performance Analysis")
    print("=" * 50)

    print(
        "Total requests:",
        data["total_requests"].sum()
    )

    print(
        "Successful requests:",
        data["successful"].sum()
    )

    print(
        "Failed requests:",
        data["failed"].sum()
    )

    best = summary[
        summary["method"] == "dynamic_batching"
    ].sort_values(
        "throughput_mean",
        ascending=False
    ).iloc[0]

    print(
        "Highest average throughput configuration:",
        best["configuration"]
    )

    print(
        "Concurrency:",
        best["concurrency"]
    )

    print(
        f"Throughput: {best['throughput_mean']:.2f} req/s"
    )

    print(
        f"\nAnalysis saved to: {output_dir}"
    )

if __name__ == "__main__":
    main()