
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "cache_experiments"

METRICS = [
    "throughput",
    "mean_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms"
]

METHODS = {
    "batching": "Dynamic batching",
    "cached": "Batching + LRU caching"
}

COLORS = {
    "batching": "#64748b",
    "cached": "#0d9488"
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


def find_latest_results():

    files = sorted(
        RESULTS_DIR.glob("cache_results_*.csv")
    )

    if not files:
        raise FileNotFoundError(
            "No cache benchmark results found."
        )

    return files[-1]


def aggregate_results(data):

    summary = data.groupby([
        "method",
        "concurrency",
        "target_hit_rate_pct"
    ])[METRICS].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    return summary.reset_index()


def calculate_speedups(summary):

    baseline = summary[
        summary["method"] == "batching"
    ]

    cached = summary[
        summary["method"] == "cached"
    ]

    comparison = baseline.merge(
        cached,
        on=[
            "concurrency",
            "target_hit_rate_pct"
        ],
        suffixes=("_batching", "_cached")
    )

    comparison["throughput_speedup"] = (
        comparison["throughput_mean_cached"]
        / comparison["throughput_mean_batching"]
    )

    comparison["latency_reduction_pct"] = (
        1 -
        comparison["mean_latency_ms_mean_cached"]
        / comparison["mean_latency_ms_mean_batching"]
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


def plot_metric(
    summary,
    metric,
    ylabel,
    title,
    filename,
    output_dir
):

    levels = sorted(
        summary["concurrency"].unique()
    )

    fig, axes = plt.subplots(
        1, len(levels),
        figsize=(5.5 * len(levels), 5),
        sharey=True,
        squeeze=False
    )

    axes = axes[0]

    for ax, concurrency in zip(
        axes, levels
    ):

        for method, label in METHODS.items():

            subset = summary[
                (summary["method"] == method)
                & (
                    summary["concurrency"]
                    == concurrency
                )
            ].sort_values("target_hit_rate_pct")

            ax.errorbar(
                subset["target_hit_rate_pct"],
                subset[f"{metric}_mean"],
                yerr=subset[f"{metric}_std"],
                marker="o",
                linewidth=2,
                capsize=4,
                color=COLORS[method],
                label=label
            )

        ax.set_title(
            f"Concurrency {concurrency}"
        )

        ax.set_xlabel("Target cache hit rate (%)")

        ax.set_xticks([0, 25, 50, 75, 100])

    axes[0].set_ylabel(ylabel)

    axes[0].legend(fontsize=9)

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold"
    )

    save_figure(
        fig,
        output_dir,
        filename
    )


def plot_speedups(comparison, output_dir):

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    for concurrency in sorted(
        comparison["concurrency"].unique()
    ):
        subset = comparison[
            comparison["concurrency"]
            == concurrency
        ].sort_values("target_hit_rate_pct")

        ax.plot(
            subset["target_hit_rate_pct"],
            subset["throughput_speedup"],
            marker="o",
            linewidth=2,
            label=f"Concurrency {concurrency}"
        )

    ax.axhline(
        1,
        linestyle="--",
        color="black",
        alpha=0.6,
        label="Baseline parity"
    )

    ax.set_title(
        "Caching throughput speedup"
    )

    ax.set_xlabel("Target cache hit rate (%)")

    ax.set_ylabel("Speedup over dynamic batching")

    ax.set_xticks([0, 25, 50, 75, 100])

    ax.legend()

    save_figure(
        fig,
        output_dir,
        "cache_speedup.png"
    )


def plot_hit_rate_validation(data, output_dir):

    cached = data[
        data["method"] == "cached"
    ]

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.scatter(
        cached["target_hit_rate_pct"],
        cached["actual_hit_rate_pct"],
        color="#0d9488",
        s=70,
        label="Measured hit rates"
    )

    ax.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        color="black",
        label="Expected hit rates"
    )

    ax.set_title(
        "Cache hit-rate validation"
    )

    ax.set_xlabel("Target hit rate (%)")
    ax.set_ylabel("Actual hit rate (%)")

    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])

    ax.legend()

    save_figure(
        fig,
        output_dir,
        "cache_hit_rate_validation.png"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    input_path = (
        args.input
        if args.input is not None
        else find_latest_results()
    )

    output_dir = (
        input_path.parent
        / f"{input_path.stem}_analysis"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    data = pd.read_csv(input_path)

    summary = aggregate_results(data)

    comparison = calculate_speedups(summary)

    summary.to_csv(
        output_dir / "cache_summary.csv",
        index=False
    )

    comparison.to_csv(
        output_dir / "cache_speedups.csv",
        index=False
    )

    plots = [
        (
            "throughput",
            "Throughput (requests/sec)",
            "Throughput across cache hit rates",
            "cache_throughput.png"
        ),
        (
            "mean_latency_ms",
            "Mean latency (ms)",
            "Mean latency across cache hit rates",
            "cache_mean_latency.png"
        ),
        (
            "p95_latency_ms",
            "P95 latency (ms)",
            "P95 latency across cache hit rates",
            "cache_p95_latency.png"
        ),
        (
            "p99_latency_ms",
            "P99 latency (ms)",
            "P99 latency across cache hit rates",
            "cache_p99_latency.png"
        )
    ]

    for metric, ylabel, title, filename in plots:

        plot_metric(
            summary,
            metric,
            ylabel,
            title,
            filename,
            output_dir
        )

    plot_speedups(
        comparison,
        output_dir
    )

    plot_hit_rate_validation(
        data,
        output_dir
    )

    best = comparison.sort_values(
        "throughput_speedup",
        ascending=False
    ).iloc[0]

    cached = data[
        data["method"] == "cached"
    ]

    mismatches = (
        cached["target_hit_rate_pct"]
        != cached["actual_hit_rate_pct"]
    ).sum()

    print("\nInferenceFlow Cache Analysis")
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

    print(
        "Cache hit-rate mismatches:",
        mismatches
    )

    print(
        f"Best throughput speedup: "
        f"{best['throughput_speedup']:.2f}x"
    )

    print(
        "Concurrency:",
        best["concurrency"]
    )

    print(
        "Target hit rate:",
        best["target_hit_rate_pct"]
    )

    print(
        f"\nAnalysis saved to: {output_dir}"
    )


if __name__ == "__main__":
    main()
