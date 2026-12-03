from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
MODELS = {"Ridge": "ridge", "Random Forest": "random_forest"}
COLORS = {"Ridge": "#28648A", "Random Forest": "#B85824"}
TESTS = ("interpolation", "extrapolation")
LANDSCAPES = (0, 3)


def load_results():
    with np.load(RESULTS / "landscape_splits.npz") as splits:
        indices = dict(training=splits["train_idx"], interpolation=splits["interp_test_idx"],
                       extrapolation=splits["extrap_test_idx"])
    with np.load(RESULTS / "encoded_landscapes.npz") as data:
        sequence = data["sequence"]
        fitness = {k: data[f"y_k{k}"] for k in LANDSCAPES}

    metrics, predictions = {}, {}
    for model, folder in MODELS.items():
        summary = pd.read_csv(RESULTS / folder / "metrics.csv").set_index(["k", "split"])
        rows = pd.read_csv(RESULTS / folder / "predictions.csv", float_precision="round_trip")
        for k in LANDSCAPES:
            for split in TESTS:
                group = rows[(rows.k == k) & (rows.split == split)].sort_values("row_index")
                idx = np.sort(indices[split])
                scores = summary.loc[(k, split)]
                if not (scores.n == len(idx)
                        and np.array_equal(group.row_index, idx)
                        and np.array_equal(group.sequence, sequence[idx])
                        and np.array_equal(group.y_true, fitness[k][idx])):
                    raise ValueError(f"Test rows differ from the saved split for {model}, K={k}, {split}")
                r = group.y_true.corr(group.y_pred)
                rmse = np.sqrt(np.mean((group.y_pred - group.y_true) ** 2))
                np.testing.assert_allclose([r, rmse], [scores.pearson_r, scores.rmse],
                                           rtol=1e-8, atol=1e-14)
                metrics[k, model, split] = scores
                predictions[k, model, split] = group
    return indices, fitness, metrics, predictions


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def format_rmse(value):
    return f"{value:.1e}" if 0 < value < 0.001 else f"{value:.3f}"


def plot_performance(metrics, indices):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.9), sharey="row")
    fig.subplots_adjust(left=.10, right=.98, top=.82, bottom=.08, hspace=.35, wspace=.11)
    fig.suptitle("Model prediction performance", x=.10, y=.97, ha="left")
    x = np.arange(len(LANDSCAPES))
    for col, split in enumerate(TESTS):
        axes[0, col].set_title(f"{split.title()}   ·   n = {len(indices[split]):,}")
        for row, metric in enumerate(("pearson_r", "rmse")):
            ax = axes[row, col]
            for offset, model in zip((-.18, .18), MODELS):
                values = [metrics[k, model, split][metric] for k in LANDSCAPES]
                bars = ax.bar(x + offset, values, width=.33, label=model, color=COLORS[model])
                labels = [f"{v:.3f}" if row == 0 else format_rmse(v) for v in values]
                ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
            ax.set_xticks(x, [f"K = {k}" for k in LANDSCAPES])
            ax.margins(x=.12, y=.18)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="y")
    axes[0, 0].set_ylabel("Pearson r")
    axes[1, 0].set_ylabel("RMSE")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.99, .98), ncol=2)
    save(fig, "prediction_performance")


def plot_predictions(predictions, metrics, indices):
    fig, axes = plt.subplots(4, 2, figsize=(7.5, 11.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.21, right=.98, top=.915, bottom=.055, hspace=.12, wspace=.08)
    fig.suptitle("Predicted versus true fitness", x=.08, y=.985, ha="left")
    values = pd.concat(predictions.values())[["y_true", "y_pred"]].to_numpy()
    limits = (min(0, np.floor(values.min() * 10) / 10), max(1, np.ceil(values.max() * 10) / 10))
    for col, split in enumerate(TESTS):
        axes[0, col].set_title(f"{split.title()}\n{len(indices[split]):,} sequences")
        axes[-1, col].set_xlabel("True fitness")
    for row, (k, model) in enumerate((k, model) for k in LANDSCAPES for model in MODELS):
        for col, split in enumerate(TESTS):
            ax = axes[row, col]
            group = predictions[k, model, split]
            scores = metrics[k, model, split]
            ax.plot(limits, limits, "--", color="#586571", lw=1, label="Ideal prediction  y = x")
            dense = split == "extrapolation"
            ax.scatter(group.y_true, group.y_pred, s=6 if dense else 13, alpha=.23 if dense else .70,
                       color=COLORS[model], edgecolors="none", zorder=3)
            ax.text(.04, .96, f"r = {scores.pearson_r:.3f}\nRMSE = {format_rmse(scores.rmse)}",
                    transform=ax.transAxes, va="top", fontsize=8)
            ax.set(xlim=limits, ylim=limits, aspect="equal")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid()
        axes[row, 0].text(-.24, .5, f"K = {k}\n{model}", ha="right", va="center",
                          transform=axes[row, 0].transAxes, color=COLORS[model], weight="bold")
    fig.supylabel("Predicted fitness", x=.018, fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.99, .983))
    save(fig, "observed_predicted_fitness")


def plot_distributions(fitness, indices):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.35), sharey=True)
    fig.subplots_adjust(left=.10, right=.98, top=.80, bottom=.22, wspace=.13)
    fig.suptitle("True fitness by data split", x=.10, y=.96, ha="left")
    labels = [f"{s.title()}\nn = {len(idx):,}" for s, idx in indices.items()]
    for ax, k in zip(axes, LANDSCAPES):
        ax.boxplot([fitness[k][idx] for idx in indices.values()], tick_labels=labels,
                   widths=.52, patch_artist=True,
                   boxprops=dict(facecolor="#C1DAD5", edgecolor="#32655F"),
                   medianprops=dict(color="#174E48", linewidth=2),
                   whiskerprops=dict(color="#32655F"), capprops=dict(color="#32655F"),
                   flierprops=dict(marker="o", markersize=2.7, markeredgewidth=0,
                                   markerfacecolor="#386B65", alpha=.60))
        ax.set_title(f"K = {k}")
        ax.grid(axis="y")
    axes[0].set_ylabel("True fitness")
    fig.text(.10, .04, "Boxes span the middle 50%. Whiskers extend to the most extreme values within 1.5 × IQR.",
             fontsize=8, color="#46545E")
    save(fig, "fitness_by_split")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 9, "figure.titlesize": 15, "figure.titleweight": "bold",
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlepad": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#99A4AB",
        "text.color": "#20313D", "axes.axisbelow": True, "grid.color": "#DEE4E7",
        "grid.linewidth": .65, "legend.frameon": False, "svg.fonttype": "none",
    })
    indices, fitness, metrics, predictions = load_results()
    plot_performance(metrics, indices)
    plot_predictions(predictions, metrics, indices)
    plot_distributions(fitness, indices)
    print(f"Saved three figures in PNG and SVG format to {FIGURES}")
