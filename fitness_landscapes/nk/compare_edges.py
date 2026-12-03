"""Compare single-substitution fitness differences on the two full NK landscapes."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
DIFFERENCES = [f"{kind}_delta_fitness_k{k}" for kind in ("abs", "squared") for k in (0, 3)]


def plot_distributions(table):
    width = 0.01
    largest = table[DIFFERENCES[:2]].to_numpy().max()
    bins = np.arange(int(np.ceil(largest / width)) + 1) * width
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Fitness changes across single-substitution edges", weight="bold")
    for ax, (k, color) in zip(axes, ((0, "#28648A"), (3, "#B85824"))):
        values = table[f"abs_delta_fitness_k{k}"]
        counts, _ = np.histogram(values, bins)
        assert counts.sum() == len(values)
        ax.stairs(100 * counts / len(values), bins, fill=True, color=color, alpha=.85)
        ax.set_title(f"ACDEFG full space   ·   K = {k}", loc="left", fontsize=11, weight="bold")
        ax.text(.97, .92, f"{len(values):,} edges", transform=ax.transAxes,
                ha="right", va="top", fontsize=9)
        ax.set_xlim(0, bins[-1])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE4E7", lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Absolute fitness difference", fontsize=11)
    fig.supylabel("Edges per 0.01-wide bin (%)", fontsize=11)
    FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIGURES / f"abs_delta_distribution.{ext}", dpi=300)
    plt.close(fig)


def main():
    table = pd.read_csv(RESULTS / "edges.csv", usecols=DIFFERENCES, float_precision="round_trip")
    stats = {}
    for k in (0, 3):
        absolute = table[f"abs_delta_fitness_k{k}"].to_numpy()
        squared = table[f"squared_delta_fitness_k{k}"].to_numpy()
        np.testing.assert_allclose(squared, absolute ** 2, rtol=1e-14, atol=0)
        stats[f"Full space K={k}"] = {
            "Mean absolute difference": absolute.mean(),
            "Median absolute difference": np.median(absolute),
            "Population standard deviation of absolute differences": absolute.std(ddof=0),
            "95th percentile of absolute differences": np.percentile(absolute, 95, method="linear"),
            "Mean squared difference": squared.mean(),
        }
    pd.DataFrame(stats).to_csv(RESULTS / "edge_difference_stats.csv", index_label="Metric",
                               encoding="utf-8-sig")
    plot_distributions(table)
    print(f"Compared {len(table):,} full-graph edges for K=0 and K=3.")


if __name__ == "__main__":
    main()
