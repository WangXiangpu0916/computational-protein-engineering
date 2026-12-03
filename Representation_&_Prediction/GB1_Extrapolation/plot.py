"""Plot measured GB1 fitness, distance-stratified accuracy and geometry relative to WT."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from fit import METRICS, MODELS, load_features, load_samples

NAMES = {"onehot": "One-hot", "random": "Random ESM-2", "pretrained": "Pretrained ESM-2",
         "mean": "Training mean"}
COLORS = {"onehot": "#28648A", "random": "#B85824", "pretrained": "#287567", "mean": "#586571"}
DIST_COLORS = ["#615779", "#28648A", "#649E9D", "#B85824", "#873E63"]


def save(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(out / "figures" / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def distribution(out):
    measured = pd.read_csv(out / "landscape.csv")
    measured = measured.dropna(subset=["fitness"])
    fig, ax = plt.subplots(figsize=(7.5, 4.1))
    fig.subplots_adjust(left=.11, bottom=.16, right=.72, top=.88)
    fig.suptitle("Fitness across mutational distances", x=.11, ha="left")
    x_max = measured.fitness.max() * 1.06
    for distance, group in measured.groupby("distance"):
        values, counts = np.unique(group.fitness, return_counts=True)
        # Vertical jumps preserve repeated measurements at the assay floor.
        x = np.r_[min(0, values[0]) - .02, values, x_max]
        y = np.r_[0, np.cumsum(counts) / len(group), 1]
        ax.step(x, y, where="post", color=DIST_COLORS[distance], lw=1.7,
                ls=":" if distance == 0 else "-", label=f"{distance}   (n = {len(group):,})")
    ax.set(xlabel="Fitness relative to WT (log scale above 1)", ylabel="Cumulative fraction of variants",
           ylim=(-.025, 1.025), xlim=(x.min()-.015, x_max))
    ax.set_xscale("symlog", linthresh=1)
    ticks = [v for v in [0, .25, .5, .75, 1, 2, 5, 10] if v <= x_max]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.grid(axis="y")
    ax.legend(title="Distance from WT", loc="center left", bbox_to_anchor=(1.02, .5))
    save(fig, out, "figure_1_fitness_distribution")


def performance(out, metrics):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.0), sharex=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.11, top=.79, wspace=.22, hspace=.38)
    fig.suptitle("Predictive performance across mutational distances", x=.10, ha="left")
    labels = ["Pearson r", "Spearman ρ", "RMSE", "MAE"]
    for i, (axis, key, label) in enumerate(zip(axes.flat, METRICS, labels)):
        axis.axvspan(2.5, 4.25, color="#F6EEE7", zorder=0)
        axis.axvline(2.5, color="#B9ADA2", lw=.9, ls=":")
        for model, marker in zip((*MODELS, "mean"), ("o", "^", "s", "D")):
            sub = metrics[metrics.model == model].sort_values("distance")
            axis.plot(sub.distance, sub[key], label=NAMES[model], marker=marker, ms=4,
                      color=COLORS[model], ls="--" if model == "mean" else "-", lw=1.6)
        axis.set(xlim=(.75, 4.25), xticks=[1, 2, 3, 4], ylabel=label)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if i < 2:
            axis.text(.23, 1.035, "Same-distance holdout", transform=axis.transAxes, ha="center", fontsize=8)
            axis.text(.76, 1.035, "Extrapolation", transform=axis.transAxes, ha="center", fontsize=8)
        else:
            axis.set_xlabel("Hamming distance from WT")
        axis.grid(axis="y")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper left", bbox_to_anchor=(.09, .924))
    save(fig, out, "figure_2_predictive_performance")


def predictions_figure(out, pred, metrics):
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 7.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.135, right=.99, top=.86, bottom=.10, hspace=.12, wspace=.11)
    fig.suptitle("Observed versus predicted fitness", x=.08, y=.976, ha="left")
    fig.text(.98, .955, "Dashed line shows y = x", ha="right", fontsize=9)
    values = pred.loc[pred.model.isin(MODELS), ["y_true", "y_pred"]]
    left, right = values.y_true.min(), values.y_true.max()
    low, high = values.min().min(), values.max().max()
    padding = .04 * (high-low or 1)
    for row, model in enumerate(MODELS):
        axes[row, 0].set_ylabel(f"{NAMES[model]}\nPredicted fitness")
        for col, distance in enumerate(range(1, 5)):
            axis = axes[row, col]
            group = pred[(pred.model == model) & (pred.distance == distance)]
            axis.plot([left-padding, right+padding], [left-padding, right+padding],
                      color="#586571", ls="--", lw=.85)
            axis.scatter(group.y_true, group.y_pred, color=DIST_COLORS[distance],
                         s=13 if distance == 1 else 6, alpha=.7 if distance == 1 else .26,
                         edgecolors="none", zorder=3)
            r = metrics.loc[(metrics.model == model) & (metrics.distance == distance), "pearson_r"].item()
            axis.text(.05, .94, f"r = {r:.2f}", ha="left", va="top", transform=axis.transAxes, fontsize=8)
            axis.set(xlim=(left-padding, right+padding), ylim=(low-padding, high+padding))
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.grid()
            if row == 0:
                role = "Holdout" if distance < 3 else "Extrapolation"
                axis.set_title(f"{role} · d = {distance}\nn = {len(group):,}")
            if row == 2:
                axis.set_xlabel("Observed fitness")
    save(fig, out, "figure_3_observed_predicted")


def geometry(out, samples):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 4.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.98, top=.76, bottom=.25, wspace=.30)
    fig.suptitle("Embedding distance from wild-type GB1", x=.105, y=.97, ha="left")
    wt = samples.index[samples.split == "reference"].item()
    non_wt = samples.distance > 0
    records = []
    for axis, model in zip(axes, ("random", "pretrained")):
        x = load_features(out, samples, model).astype(np.float64)
        units = x / np.linalg.norm(x, axis=1, keepdims=True)
        # This is 1 - cosine similarity, stable even for nearly parallel vectors.
        dist = .5 * np.sum((units-units[wt])**2, axis=1)
        if not np.isfinite(dist).all():
            raise ValueError("Undefined cosine distance")
        rho = samples.loc[non_wt, "distance"].corr(pd.Series(dist[non_wt], index=samples.index[non_wt]),
                                                  method="spearman")
        for d in range(1, 5):
            layer = dist[samples.distance == d]
            p10, q1, med, q3, p90 = np.quantile(layer, [.10, .25, .5, .75, .90])
            records.append(dict(model=model, distance=d, n=len(layer), p10=p10, q1=q1, median=med,
                                q3=q3, p90=p90, spearman_all_non_wt=rho))
            axis.vlines(d, p10, p90, color=COLORS[model], lw=1.2)
            axis.vlines(d, q1, q3, color=COLORS[model], lw=6)
            axis.scatter(d, med, color="white", edgecolors=COLORS[model], s=26, zorder=3)
        axis.set(title=f"{NAMES[model]}    ·    ρ = {rho:.2f}",
                 xlabel="Hamming distance from WT", xticks=range(1, 5), xlim=(.58, 4.42))
        axis.grid(axis="y")
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Cosine distance from WT")
    fig.text(.105, .068, "Markers show medians. Thick bars span quartiles and thin bars span the 10th–90th percentiles.",
             fontsize=8)
    fig.text(.105, .027, "Spearman ρ uses all sampled non-WT sequences.",
             fontsize=8)
    pd.DataFrame(records).to_csv(out / "geometry.csv", index=False)
    save(fig, out, "figure_4_representation_distance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    (out / "figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.titlesize": 15, "figure.titleweight": "bold",
                         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlepad": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#99A4AB", "text.color": "#20313D", "axes.axisbelow": True,
                         "grid.color": "#DEE4E7", "grid.linewidth": .65, "legend.frameon": False,
                         "svg.fonttype": "none"})
    metrics = pd.read_csv(out / "metrics.csv")
    distribution(out)
    performance(out, metrics)
    predictions_figure(out, pd.read_csv(out / "predictions.csv"), metrics)
    geometry(out, load_samples(out))
