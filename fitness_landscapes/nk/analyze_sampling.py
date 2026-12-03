"""Compare uniform and parent-centered sampling on the two complete NK landscapes."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
SAMPLE_SIZE, PARENTS, REPEATS, SEED = 1000, 4, 40, 42
LANDSCAPES = (0, 3)


def local_scores(n, source, target, squared):
    degree = np.bincount(source, minlength=n) + np.bincount(target, minlength=n)
    msfd = np.full((n, squared.shape[1]), np.nan)
    lde = np.full_like(msfd, np.nan)
    for col, weights in enumerate(squared.T):
        total = (np.bincount(source, weights, minlength=n)
                 + np.bincount(target, weights, minlength=n))
        np.divide(total, degree, out=msfd[:, col], where=degree > 0)
        np.divide(total, degree + 1, out=lde[:, col], where=degree > 0)
    return degree, msfd, lde


def clustered_sample(letters, parents, rng):
    # Fill Hamming shells around the nearest parent, breaking boundary ties uniformly.
    distances = np.min([np.count_nonzero(letters != letters[p], axis=1)
                        for p in parents], axis=0)
    cutoff = np.partition(distances, SAMPLE_SIZE - 1)[SAMPLE_SIZE - 1]
    interior = np.flatnonzero(distances < cutoff)
    boundary = np.flatnonzero(distances == cutoff)
    return np.r_[interior, rng.choice(boundary, SAMPLE_SIZE - len(interior), replace=False)]


def plot_agreement(trials):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7), sharey=True, layout="constrained")
    for ax, k in zip(axes, LANDSCAPES):
        for i, (strategy, color) in enumerate([("Uniform", "#27668C"), ("Clustered", "#B65322")]):
            values = trials.loc[(trials.k == k) & (trials.strategy == strategy), "spearman"]
            ax.boxplot(values, positions=[i], widths=.48, showfliers=False,
                       medianprops={"color": "black", "linewidth": 2})
            ax.scatter(i + np.linspace(-.13, .13, len(values)), values,
                       alpha=.55, s=12, color=color)
        ax.set(xticks=[0, 1], xticklabels=["Uniform", "Clustered"], title=f"K = {k}",
               ylim=(min(0, trials.spearman.min()) - .04, 1), axisbelow=True)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Spearman correlation with full-graph scores")
    fig.suptitle(f"Local ruggedness ranks across {REPEATS} samples of {SAMPLE_SIZE:,} nodes")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "rank_agreement.png", dpi=220)
    plt.close(fig)


def main():
    nodes = pd.read_csv(RESULTS / "aligned_landscapes.csv").set_index("sequence", verify_integrity=True).sort_index()
    weights = [f"squared_delta_fitness_k{k}" for k in LANDSCAPES]
    edges = pd.read_csv(RESULTS / "edges.csv", usecols=["source", "target", *weights],
                        float_precision="round_trip")
    source = nodes.index.get_indexer(edges.source)
    target = nodes.index.get_indexer(edges.target)
    squared = edges[weights].to_numpy()
    if min(source.min(), target.min()) < 0 or not np.isfinite(squared).all() or (squared < 0).any():
        raise ValueError("Invalid endpoints or squared differences in edges.csv")
    n = len(nodes)
    degree, reference, reference_lde = local_scores(n, source, target, squared)
    np.testing.assert_array_equal(degree, 30)
    np.testing.assert_allclose(reference_lde, reference * 30 / 31, atol=0)
    np.testing.assert_allclose(reference.mean(axis=0), squared.mean(axis=0))
    ref_table = pd.DataFrame(index=nodes.index)
    global_n = int(np.ceil(n / 10))
    global_top = np.zeros(reference.shape, dtype=bool)
    for col, k in enumerate(LANDSCAPES):
        ref_table[f"ruggedness_k{k}"] = reference[:, col]
        ref_table[f"rank_k{k}"] = ref_table[f"ruggedness_k{k}"].rank(ascending=False)
        positions = pd.Series(reference[:, col]).nlargest(global_n).index
        global_top[positions, col] = True
    ref_table.to_csv(RESULTS / "reference_ranks.csv")

    letters = np.array([list(seq) for seq in nodes.index])
    rng = np.random.default_rng(SEED)
    records = []
    for trial in range(1, REPEATS + 1):
        uniform = rng.choice(n, SAMPLE_SIZE, replace=False)
        parents = rng.choice(n, PARENTS, replace=False)
        clustered = clustered_sample(letters, parents, rng)
        for strategy, sample in [("Uniform", uniform), ("Clustered", clustered)]:
            selected = np.zeros(n, dtype=bool)
            selected[sample] = True
            assert selected.sum() == SAMPLE_SIZE
            retained = selected[source] & selected[target]
            neighbors, observed, observed_lde = local_scores(
                n, source[retained], target[retained], squared[retained])
            eligible = neighbors > 0
            eligible_ids = np.flatnonzero(eligible)
            count = int(eligible.sum())
            top_n = int(np.ceil(count / 10))
            for col, k in enumerate(LANDSCAPES):
                scores = pd.DataFrame({"full": reference[eligible, col], "sample": observed[eligible, col]},
                                      index=eligible_ids)
                # The same node order breaks any tie at the top-decile boundary.
                top_full = scores.nlargest(top_n, "full").index
                top_sample = scores.nlargest(top_n, "sample").index
                sampled_hits = int(global_top[sample, col].sum())
                evaluable_hits = int(global_top[eligible, col].sum())
                identified_hits = int(global_top[top_sample, col].sum())
                assert identified_hits <= evaluable_hits <= sampled_hits <= global_n
                rho_msfd = scores["full"].rank().corr(scores["sample"].rank())
                rho_lde = pd.Series(reference_lde[eligible, col]).rank().corr(
                    pd.Series(observed_lde[eligible, col]).rank())
                records.append({
                    "trial": trial, "strategy": strategy, "k": k,
                    "parents": " ".join(nodes.index[parents]) if strategy == "Clustered" else "",
                    "sampled_nodes": SAMPLE_SIZE, "evaluable_nodes": count,
                    "isolated_fraction": 1 - count / SAMPLE_SIZE,
                    "spearman": rho_msfd, "spearman_lde": rho_lde,
                    "lde_minus_msfd": rho_lde - rho_msfd,
                    "top_decile_overlap": len(top_full.intersection(top_sample)) / top_n,
                    "global_top_nodes": global_n, "called_nodes": top_n,
                    "global_top_sampled": sampled_hits, "global_top_evaluable": evaluable_hits,
                    "global_top_identified": identified_hits,
                    "sampling_recall": sampled_hits / global_n, "identification_recall": identified_hits / global_n,
                })
    trials = pd.DataFrame(records)
    trials.to_csv(RESULTS / "sampling_trials.csv", index=False, float_format="%.8g")
    recall = trials.groupby(["k", "strategy"]).agg(
        global_top_nodes=("global_top_nodes", "first"), mean_sampled_hits=("global_top_sampled", "mean"),
        min_sampled_hits=("global_top_sampled", "min"), max_sampled_hits=("global_top_sampled", "max"),
        mean_evaluable_hits=("global_top_evaluable", "mean"), mean_called_nodes=("called_nodes", "mean"),
        mean_identified_hits=("global_top_identified", "mean"), mean_sampling_recall=("sampling_recall", "mean"),
        mean_identification_recall=("identification_recall", "mean"))
    recall.to_csv(RESULTS / "global_recall.csv", float_format="%.8g")
    sensitivity = trials.groupby(["k", "strategy"]).agg(
        median_spearman_msfd=("spearman", "median"), median_spearman_lde=("spearman_lde", "median"),
        median_within_trial_change=("lde_minus_msfd", "median"))
    sensitivity.to_csv(RESULTS / "normalization_sensitivity.csv", float_format="%.8g")
    # Coverage depends only on the shared genotype graph.
    coverage = trials.loc[trials.k == 0].groupby("strategy").agg(
        trials=("trial", "size"), sampled_per_trial=("sampled_nodes", "first"),
        mean_evaluable=("evaluable_nodes", "mean"), mean_isolated_fraction=("isolated_fraction", "mean"),
        min_isolated_fraction=("isolated_fraction", "min"), max_isolated_fraction=("isolated_fraction", "max"))
    coverage.to_csv(RESULTS / "neighbor_coverage.csv", float_format="%.8g")
    plot_agreement(trials)
    print(trials.groupby(["k", "strategy"])[["spearman", "top_decile_overlap"]].median())
    print(coverage.to_string())


if __name__ == "__main__":
    main()
