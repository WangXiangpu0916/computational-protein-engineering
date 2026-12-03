"""Plot the fitness distribution of all strict local peaks in the K=3 landscape."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    folder = Path(__file__).resolve().parent
    results = folder / "results"
    figures = folder / "figures"
    with (results / "local_peaks.csv").open(encoding="utf-8", newline="") as stream:
        values = [float(row["fitness"]) for row in csv.DictReader(stream) if row["k"] == "3"]
    if not values:
        raise ValueError("No K=3 local peaks in local_peaks.csv")

    # Use 0.02-wide bins aligned with the fitness scale, including the maximum.
    left = int(np.floor(min(values) * 50))
    right = max(left + 1, int(np.ceil(max(values) * 50)))
    bins = np.arange(left, right + 1) / 50
    fig, ax = plt.subplots(figsize=(7.2, 4.25), layout="constrained")
    counts, _, _ = ax.hist(values, bins=bins, color="#28648A", edgecolor="white", linewidth=.8)
    assert counts.sum() == len(values)
    median = np.median(values)
    ax.axvline(median, color="#99421E", linestyle="--", linewidth=1.6, label=f"Median = {median:.3f}")
    ax.set_title(f"K = 3 local peak fitness  ·  {len(values)} peaks", loc="left", weight="bold")
    ax.set(xlabel="Local peak fitness", ylabel="Number of peaks", xlim=(bins[0], bins[-1]))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE4E7", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    figures.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(figures / f"local_peak_fitness_k3.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
