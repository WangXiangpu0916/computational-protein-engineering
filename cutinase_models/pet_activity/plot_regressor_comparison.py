"""Plot repeat distributions and paired forest-minus-Ridge changes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from compare_regressors import DEST
from plot_functional_prediction import COLORS, save
from prediction_splits import read_table

MODELS = {
    "ohe": "Aligned OHE", "plm_random": "Random PLM", "plm_trained": "Extant-only MLM",
    "lase_original": "Pretrained LASE", "esm2_650m": "ESM-2 650M",
    "lase_corrected": "LASE, residues only", "mlm_aligned": "Extant MLM, aligned",
}
PRIMARY = list(MODELS)[:5]
Y = [0, 1, 2, 3, 4, 5.65, 6.65]
COLORS = {**COLORS, "mlm_aligned": "#50847a"}


def distribution(ax, y, values, color, marker, offset):
    assert len(values) == 10
    ax.scatter(values, y + offset + np.linspace(-.085, .085, len(values)), color=color,
               s=20, alpha=.48, linewidths=0, zorder=2)
    q1, median, q3 = np.quantile(values, [.25, .5, .75])
    ax.plot([q1, q3], [y, y], lw=3, color=color, solid_capstyle="round")
    ax.plot(median, y, marker, ms=7, mec=color, mew=1.5,
            mfc="white" if marker == "o" else color, zorder=3)


def figure(metrics, deltas, paired):
    fig = plt.figure(figsize=(13.6, 7.65))
    grid = fig.add_gridspec(1, 3 if paired else 2, left=.19, right=.97, bottom=.18,
                            top=.78, wspace=.20, width_ratios=[1, 1, .72] if paired else [1, 1])
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    heading = ("Effect of downstream regression model on predictive performance" if paired else
               "Functional prediction performance across representations and regression models")
    fig.text(.035, .936, heading, weight="bold", fontsize=19)
    fig.text(.035, .88, "PET hydrolysis activity   /   195 assay records   /   10 repeats of grouped five-fold cross-validation",
             color="#46525a", fontsize=12)
    for i, (ax, metric, label) in enumerate(zip(axes, ["pearson_r", "rmse"],
                                                ["Pearson r", "RMSE (scaled A₂₆₀)"], strict=True)):
        title = f"Δ {label}" if paired else label
        ax.set_title(f"{'AB'[i]}    {title}", loc="left", weight="bold", pad=10)
        for (model, _), y in zip(MODELS.items(), Y, strict=True):
            if paired:
                values = deltas.loc[deltas.model == model, metric]
                distribution(ax, y, values, COLORS[model], "D", -.17)
            else:
                rows = metrics[metrics.model == model]
                for reg, dy, mark in [("ridge", -.20, "o"), ("random_forest", .20, "D")]:
                    distribution(ax, y + dy, rows.loc[rows.regressor == reg, metric],
                                 COLORS[model], mark, -.105)
        ax.set_ylim(7.2, -.65)
        ax.axhline(4.85, lw=.8, color="#a9afb2")
        ax.grid(axis="x", color="#e6e9eb")
        ax.set_yticks(Y, labels=list(MODELS.values()) if i == 0 else [])
        ax.tick_params(axis="y", length=0, pad=9)
        ax.set_xlabel(("Forest gain →" if i == 0 else "← Forest gain") if paired else
                      ("Higher is better →" if i == 0 else "← Lower is better"))
        if paired:
            ax.axvline(0, color="#626b70", lw=1.2, ls="--")
    if paired:
        rank = fig.add_subplot(grid[0, 2])
        rank.set_title("C    RMSE rank", loc="left", weight="bold", pad=10)
        rank.set_ylim(axes[0].get_ylim())
        rank.set_xlim(0, 1)
        rank.axis("off")
        means = metrics[metrics.model.isin(PRIMARY)].pivot_table(index="model", columns="regressor", values="rmse")
        ranks = means.rank()
        for model, y in zip(PRIMARY, Y):
            rank.text(.07, y, f"{ranks.loc[model, 'ridge']:.0f}   →   {ranks.loc[model, 'random_forest']:.0f}",
                      ha="left", va="center", color=COLORS[model], fontsize=15, weight="bold")
        rank.text(.06, 5.65, "Ridge → Forest\nFive primary inputs", va="center", color="#46525a", fontsize=11)
        caption = "Differences are Forest minus Ridge within each repeat. Dashed lines mark zero change."
    else:
        handles = [Line2D([], [], marker=m, ls="", ms=8, mec="#46525a", mfc=fill, label=label)
                   for m, fill, label in [("o", "white", "Ridge"), ("D", "#46525a", "Random forest")]]
        fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(.98, .045), frameon=False, ncol=2)
        caption = "Upper row: Ridge. Lower row: random forest."
    fig.text(.035, .079, caption, fontsize=11)
    fig.text(.035, .043, "Small dots show repeats, large markers show medians and bars span the interquartile range. "
             "The bottom two rows are pooling controls.", color="#46525a", fontsize=10)
    save(fig, "regressor_paired_changes" if paired else "regressor_performance")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#92999c", "xtick.color": "#46525a", "ytick.color": "#46525a",
                         "svg.fonttype": "none", "svg.hashsalt": "pet-regressors"})
    metrics = read_table(DEST / "metrics_by_repeat.csv")
    deltas = read_table(DEST / "paired_by_repeat.csv")
    for paired in (False, True):
        figure(metrics, deltas, paired)
