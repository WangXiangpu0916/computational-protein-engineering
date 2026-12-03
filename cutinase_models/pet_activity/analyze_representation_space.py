"""Compare fixed sequence geometries and derive label-free two-dimensional projections."""
import itertools
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from threadpoolctl import threadpool_limits

from quality_control import OUT, TARGET, digest, read_csv, save_json, write_csv

SUBDIR = Path("representation_space")
SPACE = OUT / SUBDIR
MAIN = ("ohe", "lase_original", "plm_trained", "plm_random", "esm2_650m")
TSNE_PARAMS = dict(n_components=2, perplexity=30, random_state=0, init="random", learning_rate=200,
                   max_iter=1000, early_exaggeration=12, method="barnes_hut", angle=0.5, metric="euclidean", n_jobs=1)
K = 5


def rank_correlation(x, y):
    # Average ranks handle ties, particularly the discrete OHE distances.
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def local_summary(distances, activity_difference, groups, phases):
    # Split the remaining weight evenly over ties at the kth boundary.
    d = np.where(groups[:, None] == groups, np.inf, distances)
    cutoff = np.partition(d, K-1, axis=1)[:, K-1, None]
    nearer, tied = d < cutoff, d == cutoff
    weights = nearer + tied * ((K - nearer.sum(1, keepdims=True)) / tied.sum(1, keepdims=True))
    np.testing.assert_allclose(weights.sum(1), K)
    return dict(mean_5nn_abs_activity=float(np.mean(np.sum(weights * activity_difference, axis=1) / K)),
                mean_5nn_same_phase_fraction=float(np.mean(np.sum(weights * (phases[:, None] == phases), axis=1) / K)))


def main():
    sample_map = read_csv(SPACE / "samples.csv")
    data_file = OUT / "analysis_dataset.csv"
    qc = json.loads((SPACE / "extraction_qc.json").read_text())
    assert qc["analysis_dataset_sha256"] == digest(data_file.read_bytes())
    data = read_csv(data_file)
    names = np.array([r["Name"] for r in data])
    assert [r["Name"] for r in sample_map] == names.tolist()
    assert [int(r["row_0based"]) for r in sample_map] == list(range(len(names)))
    groups = np.array([r["sequence_group_id"] for r in data])
    phases = np.array([r["Phase"] for r in data])
    y = np.array([float(r[TARGET]) for r in data])
    lengths = np.array([len(r["Sequence"]) for r in data])
    idx = np.triu_indices(len(names), 1)
    distinct = groups[idx[0]] != groups[idx[1]]
    assert len(distinct) == 18915 and distinct.sum() == 18914
    activity = np.abs(y[:,None] - y)
    dy = activity[idx]
    assert np.isfinite(dy).all()
    with np.load(SPACE / "representations.npz", allow_pickle=False) as source:
        np.testing.assert_array_equal(source["sample_ids"], names)
        matrices = {key: source[key].astype(np.float64) for key in (*MAIN, "lase_corrected")}
    changes = matrices["lase_corrected"] - matrices["lase_original"]
    before, after = matrices["lase_original"], matrices["lase_corrected"]
    l2 = np.linalg.norm(changes, axis=1)
    relative_l2 = l2 / np.linalg.norm(before, axis=1)
    cosine = np.clip(np.sum(before * after, axis=1) / (np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)), -1, 1)
    max_abs = np.abs(changes).max(axis=1)
    sensitivity = [dict(row_0based=i, Name=name, length=lengths[i], official_has_SEP=lengths[i] < lengths.max(),
                        l2=l2[i], relative_l2=relative_l2[i], max_abs=max_abs[i], cosine=cosine[i]) for i,name in enumerate(names)]
    write_csv(SUBDIR / "lase_sensitivity_by_sample.csv", sensitivity)

    distances = {key: pdist(x, metric="euclidean") for key,x in matrices.items()}
    full = {key: squareform(v) for key,v in distances.items()}
    for d in full.values():
        assert np.isfinite(d).all() and np.array_equal(d, d.T) and np.all(d.diagonal() == 0)
    np.savez_compressed(SPACE / "distances.npz", sample_ids=names, activity_abs=activity, **full)
    subsets = {"all": np.ones_like(distinct), "different_sequences": distinct}
    functional, geometry = [], []
    for subset, keep in subsets.items():
        for key, d in distances.items():
            functional.append(dict(representation=key, subset=subset, pairs=int(keep.sum()),
                                   spearman_rho=rank_correlation(d[keep], dy[keep]), median_distance=np.median(d[keep])))
        for a,b in itertools.combinations(distances, 2):
            da, db = distances[a][keep], distances[b][keep]
            geometry.append(dict(first=a, second=b, subset=subset, pairs=int(keep.sum()),
                                 spearman_rho=rank_correlation(da, db), pearson_r=np.corrcoef(da,db)[0,1]))
    write_csv(SUBDIR / "distance_activity.csv", functional)
    write_csv(SUBDIR / "distance_geometry.csv", geometry)
    d0, d1 = distances["lase_original"], distances["lase_corrected"]
    sensitivity_stats = dict(
        pairwise_distance_pearson=float(np.corrcoef(d0,d1)[0,1]), pairwise_distance_spearman=rank_correlation(d0,d1),
        relative_distance_frobenius=float(np.linalg.norm(d1-d0)/np.linalg.norm(d0)),
        max_abs_pair_distance_change=float(np.abs(d1-d0).max()),
        most_changed_by_l2=names[np.argmax(l2)])
    for label, mask in (("all", np.ones(len(y), dtype=bool)), ("SEP", lengths < lengths.max()), ("no_SEP", lengths == lengths.max())):
        sensitivity_stats[label] = dict(records=int(mask.sum()))
        for metric, values in (("l2", l2), ("relative_l2", relative_l2), ("cosine", cosine), ("max_abs", max_abs)):
            sensitivity_stats[label][metric] = dict(min=float(values[mask].min()), median=float(np.median(values[mask])),
                                                    max=float(values[mask].max()))
    save_json(SUBDIR / "lase_sensitivity.json", sensitivity_stats)

    projections, coordinates = [], []
    with threadpool_limits(limits=1):
        for key in MAIN:
            x = matrices[key]
            pca = PCA(n_components=2, svd_solver="full")
            pc = pca.fit_transform(x)
            tsne = TSNE(**TSNE_PARAMS)
            xy = tsne.fit_transform(x)
            assert np.isfinite(pc).all() and np.isfinite(xy).all()
            projections.append(dict(representation=key, pc1_fraction=pca.explained_variance_ratio_[0],
                                    pc2_fraction=pca.explained_variance_ratio_[1],
                                    tsne_trustworthiness_k5=trustworthiness(x,xy,n_neighbors=K,metric="euclidean"),
                                    tsne_kl=tsne.kl_divergence_, **local_summary(full[key], activity, groups, phases)))
            coordinates.extend(dict(representation=key, row_0based=i, Name=name, pc1=pc[i,0], pc2=pc[i,1],
                                    tsne1=xy[i,0], tsne2=xy[i,1]) for i,name in enumerate(names))
    write_csv(SUBDIR / "space_metrics.csv", projections)
    write_csv(SUBDIR / "coordinates.csv", coordinates)
    save_json(SUBDIR / "analysis_settings.json", dict(main_representations=MAIN, auxiliary="lase_corrected",
              pca="center columns, full SVD, no scaling", tsne=TSNE_PARAMS, trustworthiness_neighbors=K,
              distances="Euclidean, float64, complete unscaled features", independent_pair_p_values=False,
              different_sequence_mean_abs_activity=float(dy[distinct].mean()),
              different_sequence_same_phase_fraction=float(np.mean((phases[idx[0]] == phases[idx[1]])[distinct])),
              neighborhood="other sequence groups, equal fractional weights at fifth-neighbor ties",
              python=platform.python_version(), packages={p:version(p) for p in ("numpy","scipy","scikit-learn","matplotlib")}))


if __name__ == "__main__":
    main()
