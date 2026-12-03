"""Audit matched OOF predictions and summarize paired effects on the published splits."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fit_functional_prediction import ALPHAS
from prediction_splits import OUT, PRED, SPACE, read_table
from quality_control import TARGET
from model_paths import predictions_for
from sensitivity import extra_folds, pair_identity
from summarize_functional_prediction import METRICS, scores

RESULTS = HERE / "results"
MODELS = {
    "ohe": "One-hot encoding", "random": "Random encoder", "mlm": "Archived MLM",
    "budget_mlm": "Budget-matched MLM", "phylo_shuffle": "Permuted tree",
    "phylo": "Phylogenetic contrast", "supervised_shuffle": "Permuted labels · MLM adapter",
    "supervised": "Supervised · MLM adapter", "multitask": "Joint · MLM adapter",
    "scratch_shuffle": "Permuted labels · random start",
    "scratch_supervised": "Supervised · random start", "scratch_multitask": "Joint · random start",
}
COLORS = {"mean": "#0078a1", "aligned": "#c54b20"}
FOLD = ["repeat", "outer_fold", "row_0based"]
PRIMARY = ("ohe", "random", "mlm", "phylo", "supervised", "multitask", "scratch_supervised", "scratch_multitask")
ACTIVITY_ARMS = {"supervised", "supervised_shuffle", "multitask", "scratch_supervised",
                 "scratch_multitask", "scratch_shuffle"}


def nearest_training_identity(samples, outer):
    identity = pair_identity(samples)
    parts = []
    for (repeat, fold), test in outer.groupby(["repeat", "outer_fold"]):
        train = outer[(outer.repeat == repeat) & (outer.outer_fold != fold)]
        assert set(train.sequence_group_id).isdisjoint(test.sequence_group_id)
        best = identity[np.ix_(test.row_0based, train.row_0based)].max(1)
        parts.append(test[FOLD].assign(nearest_identity=best))
    nearest = pd.concat(parts, ignore_index=True)
    # Select sequence-identity strata without using activities or predictions.
    nearest["identity_stratum"] = np.where(nearest.nearest_identity >= .99, ">=99%", "<99%")
    return nearest


def check_arms(pred, optional=()):
    assert set(MODELS) - set(optional) <= set(pred.model) <= set(MODELS)
    ridge = pred[pred.pooling != "head"]
    assert pred.loc[pred.pooling == "head", "alpha"].isna().all()
    assert ridge.alpha.isin(ALPHAS).all()
    assert ridge.groupby(["model", "pooling", "repeat", "outer_fold"]).alpha.nunique().eq(1).all()
    for model, rows in pred.groupby("model"):
        required = {"mean", "aligned", "head"} if model in ACTIVITY_ARMS else {"mean", "aligned"}
        assert set(rows.pooling) == required, model


def check_predictions(pred, samples, outer):
    keys = FOLD + ["model", "pooling"]
    assert pred[keys].notna().all().all() and not pred.duplicated(keys).any()
    assert np.isfinite(pred[["prediction", "activity"]]).all().all()
    reference = outer[FOLD].sort_values(FOLD).reset_index(drop=True)
    for _, rows in pred.groupby(["model", "pooling"]):
        np.testing.assert_array_equal(rows[FOLD].sort_values(FOLD).to_numpy(), reference.to_numpy())
        np.testing.assert_allclose(rows.activity, samples.activity.to_numpy()[rows.row_0based],
                                   rtol=0, atol=1e-12)
    check_arms(pred)


def repeated_metrics(pred, nearest):
    combined = pred.merge(nearest, on=FOLD, how="left", validate="many_to_one")
    assert combined.identity_stratum.notna().all()
    rows = []
    for (model, pool, repeat), group in combined.groupby(["model", "pooling", "repeat"]):
        for stratum, part in [("all", group), *group.groupby("identity_stratum")]:
            rows.append(dict(model=model, pooling=pool, repeat=repeat, stratum=stratum,
                             n=len(part), **scores(part)))
    return pd.DataFrame(rows)


def paired_comparisons(metrics):
    full = metrics[metrics.stratum == "all"].set_index(["model", "pooling", "repeat"]).sort_index()
    available = set(full.index.droplevel("repeat"))
    pairs = [((m, "aligned"), (m, "mean")) for m, p in sorted(available) if p == "mean"]
    for pool in COLORS:
        for a, b in [("mlm", "random"), ("phylo", "random"), ("phylo", "budget_mlm"),
                     ("phylo", "phylo_shuffle"), ("supervised", "mlm"),
                     ("supervised", "supervised_shuffle"), ("multitask", "mlm"),
                     ("multitask", "supervised"), ("phylo", "mlm")]:
            pairs.append(((a, pool), (b, pool)))
        for m in PRIMARY[1:]:
            pairs.append(((m, pool), ("ohe", pool)))
        for m in ("scratch_supervised", "scratch_multitask"):
            pairs.append(((m, pool), ("random", pool)))
    for pool in ("mean", "aligned", "head"):
        for left, right in (("scratch_supervised", "scratch_shuffle"), ("scratch_multitask", "scratch_supervised"),
                            ("scratch_supervised", "supervised"), ("scratch_multitask", "multitask")):
            pairs.append(((left, pool), (right, pool)))
    rows = []
    for left, right in pairs:
        if left not in available or right not in available:
            continue
        delta = full.loc[left, list(METRICS)] - full.loc[right, list(METRICS)]
        rows.append(delta.reset_index().assign(model=left[0], pooling=left[1],
                                                reference=right[0], reference_pooling=right[1]))
    return pd.concat(rows, ignore_index=True)


def plot(metrics):
    models = [m for m in MODELS if m in set(metrics.model)]
    assert set(models) == set(metrics.model), "Provide a descriptive display name for each model."
    fig, axes = plt.subplots(1, 3, figsize=(12.4, .47 * len(models) + 2.0), sharey=True)
    for ax, metric, stratum, title in zip(
        axes, ["rmse", "spearman_rho", "rmse"], ["all", "all", "<99%"],
        ["A   Prediction error", "B   Rank correlation", "C   Nearest identity <99%"], strict=True
    ):
        part = metrics[metrics.stratum == stratum]
        for i, model in enumerate(models):
            for offset, (pool, color) in zip((-.13, .13), COLORS.items(), strict=True):
                values = part.loc[(part.model == model) & (part.pooling == pool), metric]
                if values.empty:
                    continue
                y = i + offset
                ax.plot([values.min(), values.max()], [y, y], color=color, lw=1.5, alpha=.75)
                ax.scatter(values.mean(), y, color=color, s=28, zorder=3,
                           marker="o" if pool == "mean" else "s", edgecolor="white", linewidth=.5)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Spearman ρ" if metric == "spearman_rho" else "RMSE (scaled A₂₆₀)")
        ax.grid(axis="x", color="#d8dce0", lw=.6)
        ax.set_axisbelow(True)
        for first in ("supervised_shuffle", "scratch_shuffle"):
            if first in models:
                ax.axhline(models.index(first) - .5, color="#d8dce0", lw=.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=.10)
    axes[0].set_yticks(range(len(models)), [MODELS[m] for m in models])
    axes[0].set_ylim(len(models)-.45, -.6)
    handles = [Line2D([], [], color=c, marker=marker, ls="-", label=label)
               for c, marker, label in zip(COLORS.values(), ["o", "s"],
                                            ["Protein mean", "Homologous positions"], strict=True)]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.54, .02))
    fig.subplots_adjust(left=.23, bottom=.16, top=.93, right=.99, wspace=.24)
    dest = HERE / "figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / "objectives.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def sensitivity_results(samples, metrics):
    pred = pd.concat([read_table(predictions_for(model, "sensitivity")) for model in MODELS], ignore_index=True)
    assert set(pred.design) == {"half_labels", "identity99", "identity95"}
    assignments = pd.concat([pd.DataFrame(dict(design=name, repeat=1, outer_fold=fold, row_0based=test,
                                               activity=samples.activity.to_numpy()[test],
                                               prediction=samples.activity.to_numpy()[train].mean()))
                             for name, fold, train, test, _ in extra_folds(samples)])
    rows = []
    for design, part in pred.groupby("design"):
        assert set(part.repeat) == {1}
        assert not part.duplicated(["model", "pooling", "row_0based"]).any()
        assert np.isfinite(part[["activity", "prediction"]]).all().all()
        expected = assignments[assignments.design == design].sort_values("row_0based")
        np.testing.assert_array_equal(expected.row_0based, samples.row_0based)
        assert set(expected.outer_fold) == {1, 2, 3, 4, 5}
        rows.append(dict(design=design, model="train_mean", pooling="constant",
                         n=len(expected), **scores(expected)))
        for key, run in part.groupby(["model", "pooling"]):
            s = run.sort_values("row_0based")
            np.testing.assert_array_equal(s[FOLD], expected[FOLD])
            np.testing.assert_allclose(s.activity, samples.activity, rtol=0, atol=1e-12)
            rows.append(dict(design=design, model=key[0], pooling=key[1], n=len(s), **scores(s)))
        check_arms(part, optional=("scratch_shuffle",))
    base = metrics[(metrics.stratum == "all") & (metrics.repeat == 1)].assign(design="full_labels")
    legacy = read_table(PRED / "metrics_by_repeat.csv")
    baseline = legacy[(legacy.model == "mean") & (legacy.repeat == 1)]
    assert len(baseline) == 1
    rows.append(dict(design="full_labels", model="train_mean", pooling="constant", n=len(samples),
                     **baseline.iloc[0][list(METRICS)].to_dict()))
    summary = pd.concat([base.drop(columns=["repeat", "stratum"]), pd.DataFrame(rows)], ignore_index=True)
    summary.to_csv(RESULTS / "sensitivity_metrics.csv", index=False)

    designs = ["full_labels", "half_labels", "identity99", "identity95"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.5), sharey=True, constrained_layout=True)
    panels = [summary[summary.pooling == p].pivot(index="model", columns="design", values="rmse")
              .loc[list(PRIMARY), designs].to_numpy() for p in COLORS]
    low, high = np.min(panels), np.max(panels)
    for ax, values, title in zip(axes, panels, ["A   Protein mean", "B   Homologous positions"], strict=True):
        shaded = ax.imshow(values, cmap="Blues", vmin=low, vmax=high, aspect="auto")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=9)
        ax.set_xticks(range(4), ["Full\nlabels", "Half\nlabels", "99%\ngroups", "95%\ngroups"])
        ax.set_yticks(range(len(PRIMARY)), [MODELS[m] for m in PRIMARY])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        for (i, j), value in np.ndenumerate(values):
            color = "white" if (value-low)/(high-low) > .62 else "#152c4a"
            ax.text(j, i, f"{value:.3f}", color=color, ha="center", va="center", fontsize=10)
    fig.colorbar(shaded, ax=axes, shrink=.75, label="RMSE (scaled A₂₆₀)", location="right")
    fig.savefig(HERE / "figures/sensitivity.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    samples = read_table(SPACE / "samples.csv")
    target = read_table(OUT / "analysis_dataset.csv")
    np.testing.assert_array_equal(samples.Name, target.Name)
    np.testing.assert_array_equal(samples.activity, target[TARGET])
    outer = read_table(PRED / "outer_splits.csv")
    np.testing.assert_array_equal(samples.Name.to_numpy()[outer.row_0based], outer.Name)
    np.testing.assert_array_equal(samples.sequence_group_id.to_numpy()[outer.row_0based],
                                  outer.sequence_group_id)
    pred = pd.concat([read_table(predictions_for(model, "oof")) for model in MODELS], ignore_index=True)
    check_predictions(pred, samples, outer)
    nearest = nearest_training_identity(samples, outer)
    composition = nearest.merge(samples[["row_0based", "Phase", "activity"]], on="row_0based",
                                validate="many_to_one")
    composition.groupby(["identity_stratum", "Phase"]).agg(
        test_appearances=("row_0based", "size"), records=("row_0based", "nunique"),
        min_identity=("nearest_identity", "min"), max_identity=("nearest_identity", "max"),
        activity_mean=("activity", "mean"), activity_sd=("activity", "std"),
    ).to_csv(RESULTS / "identity_strata.csv")
    metrics = repeated_metrics(pred, nearest)
    metrics.to_csv(RESULTS / "metrics_by_repeat.csv", index=False)
    paired_comparisons(metrics).to_csv(RESULTS / "paired_by_repeat.csv", index=False)
    plot(metrics)
    sensitivity_results(samples, metrics)


if __name__ == "__main__":
    main()
