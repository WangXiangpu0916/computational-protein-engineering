"""Compare uniform and parent-centered sampling on the two complete NK landscapes."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
GRAPH = HERE.parent / "Genotype_Graph"
SAMPLE_SIZE, PARENTS, REPEATS, SEED = 1000, 4, 40, 42
LANDSCAPES = (0, 3)


def local_scores(n, source, target, squared):
    degree = np.bincount(source, minlength=n) + np.bincount(target, minlength=n)
    scores = np.full((n, squared.shape[1]), np.nan)
    for col, weights in enumerate(squared.T):
        total = (np.bincount(source, weights, minlength=n)
                 + np.bincount(target, weights, minlength=n))
        np.divide(total, degree, out=scores[:, col], where=degree > 0)
    return degree, scores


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
               ylim=(0, 1), axisbelow=True)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Spearman correlation with full-graph scores")
    fig.suptitle(f"Local ruggedness ranks across {REPEATS} samples of {SAMPLE_SIZE:,} nodes")
    fig.savefig(HERE / "rank_agreement.png", dpi=220)
    plt.close(fig)


def main():
    nodes = pd.read_csv(GRAPH / "nodes.csv").set_index("sequence", verify_integrity=True)
    weights = [f"squared_delta_fitness_k{k}" for k in LANDSCAPES]
    edges = pd.read_csv(GRAPH / "edges.csv", usecols=["source", "target", *weights],
                        float_precision="round_trip")
    source = nodes.index.get_indexer(edges.source)
    target = nodes.index.get_indexer(edges.target)
    squared = edges[weights].to_numpy()
    if min(source.min(), target.min()) < 0 or not np.isfinite(squared).all() or (squared < 0).any():
        raise ValueError("Invalid endpoints or squared differences in edges.csv")
    n = len(nodes)
    degree, reference = local_scores(n, source, target, squared)
    np.testing.assert_array_equal(degree, nodes.degree)
    np.testing.assert_allclose(reference.mean(axis=0), squared.mean(axis=0))
    ref_table = pd.DataFrame(index=nodes.index)
    for col, k in enumerate(LANDSCAPES):
        ref_table[f"ruggedness_k{k}"] = reference[:, col]
        ref_table[f"rank_k{k}"] = ref_table[f"ruggedness_k{k}"].rank(ascending=False)
    ref_table.to_csv(HERE / "reference_ranks.csv")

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
            neighbors, observed = local_scores(n, source[retained], target[retained], squared[retained])
            eligible = neighbors > 0
            count = int(eligible.sum())
            top_n = int(np.ceil(count / 10))
            for col, k in enumerate(LANDSCAPES):
                scores = pd.DataFrame({"full": reference[eligible, col], "sample": observed[eligible, col]})
                # The same node order breaks any tie at the top-decile boundary.
                top_full = scores.nlargest(top_n, "full").index
                top_sample = scores.nlargest(top_n, "sample").index
                records.append({
                    "trial": trial, "strategy": strategy, "k": k,
                    "parents": " ".join(nodes.index[parents]) if strategy == "Clustered" else "",
                    "sampled_nodes": SAMPLE_SIZE, "evaluable_nodes": count,
                    "isolated_fraction": 1 - count / SAMPLE_SIZE,
                    "spearman": scores["full"].rank().corr(scores["sample"].rank()),
                    "top_decile_overlap": len(top_full.intersection(top_sample)) / top_n,
                })
    trials = pd.DataFrame(records)
    trials.to_csv(HERE / "sampling_trials.csv", index=False, float_format="%.8g")
    # Coverage depends only on the shared genotype graph.
    coverage = trials.loc[trials.k == 0].groupby("strategy").agg(
        trials=("trial", "size"), sampled_per_trial=("sampled_nodes", "first"),
        mean_evaluable=("evaluable_nodes", "mean"), mean_isolated_fraction=("isolated_fraction", "mean"),
        min_isolated_fraction=("isolated_fraction", "min"), max_isolated_fraction=("isolated_fraction", "max"))
    coverage.to_csv(HERE / "neighbor_coverage.csv", float_format="%.8g")
    plot_agreement(trials)
    print(trials.groupby(["k", "strategy"])[["spearman", "top_decile_overlap"]].median())
    print(coverage.to_string())


if __name__ == "__main__":
    main()
