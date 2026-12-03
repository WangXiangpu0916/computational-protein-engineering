"""Distance-stratified, retrospective ridge evaluation on measured GB1 variants."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

MODELS = ("onehot", "random", "pretrained")
ALPHAS = np.logspace(-6, 3, 10)  # Same search grid as the NK benchmark.
METRICS = ["pearson_r", "spearman_rho", "rmse", "mae"]


def load_samples(out):
    samples = pd.read_csv(out / "samples.csv", float_precision="round_trip")
    landscape = pd.read_csv(out / "landscape.csv", float_precision="round_trip")
    if not samples.variant.is_unique or not samples.sequence.is_unique or not landscape.variant.is_unique:
        raise ValueError("Expected unique variants throughout the measured landscape and split")
    source = landscape.set_index("variant").loc[samples.variant]
    np.testing.assert_array_equal(samples.distance, source.distance)
    np.testing.assert_allclose(samples.fitness, source.fitness, rtol=0, atol=0)
    if not np.isfinite(samples.fitness).all():
        raise ValueError("Each sampled variant must have measured fitness")
    ref = samples.loc[samples.split == "reference"]
    if len(ref) != 1 or ref.distance.iloc[0] != 0:
        raise ValueError("Expected a single wild-type reference row")
    wt = ref.sequence.iloc[0]
    if not (samples.sequence.str.len() == len(wt)).all():
        raise ValueError("Sequence length differs from the reference")
    distance = [sum(a != b for a, b in zip(seq, wt)) for seq in samples.sequence]
    np.testing.assert_array_equal(samples.distance, distance)
    train = samples[samples.split == "train"]
    test = samples[samples.split == "test"]
    if (set(train.distance) != {1, 2} or set(test.distance) != {1, 2, 3, 4}
            or len(train) + len(test) + 1 != len(samples)):
        raise ValueError("Unexpected split assignment or missing distance class")
    return samples


def load_features(out, samples, model):
    with np.load(out / f"{model}.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["variant"], samples.variant)
        features = archive["X"]
    if features.ndim != 2 or features.shape[0] != len(samples) or not np.isfinite(features).all():
        raise ValueError(f"Invalid feature matrix for {model}")
    return features


def scores(observed, predicted):
    vary = len(observed) >= 2 and np.ptp(observed) > 0 and np.ptp(predicted) > 0
    return dict(pearson_r=pearsonr(observed, predicted).statistic if vary else np.nan,
                spearman_rho=spearmanr(observed, predicted).statistic if vary else np.nan,
                rmse=np.sqrt(mean_squared_error(observed, predicted)),
                mae=mean_absolute_error(observed, predicted))


def fit(out, samples, seed):
    train = samples[samples.split == "train"]
    test = samples[samples.split == "test"]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(train, train.distance))
    membership = train[["variant", "distance"]].copy()
    for i, (_, validation) in enumerate(folds):
        membership.loc[train.index[validation], "cv_validation_fold"] = i + 1
    membership.astype({"cv_validation_fold": int}).to_csv(out / "cv_folds.csv", index=False)
    samples.groupby(["split", "distance"]).size().rename("n").to_csv(out / "split_audit.csv")
    summary = test.groupby("distance").fitness.describe()
    summary["zero_fraction"] = test.fitness.eq(0).groupby(test.distance).mean()
    summary.to_csv(out / "test_fitness.csv")

    pred = {"mean": np.full(len(test), train.fitness.mean())}
    cv_results, best = [], []
    for name in MODELS:
        features = load_features(out, samples, name).astype(np.float64, copy=False)
        estimator = make_pipeline(VarianceThreshold(), StandardScaler(),
                                  Ridge(fit_intercept=True, solver="cholesky"))
        search = GridSearchCV(estimator, {"ridge__alpha": ALPHAS}, cv=folds,
                              scoring="neg_root_mean_squared_error", error_score="raise")
        with threadpool_limits(limits=2, user_api="blas"):
            search.fit(features[train.index], train.fitness)
            pred[name] = search.predict(features[test.index])
        results = search.cv_results_
        cv = pd.DataFrame(dict(model=name, alpha=ALPHAS, mean_rmse=-results["mean_test_score"],
                               std_rmse=results["std_test_score"], rank=results["rank_test_score"]))
        for i in range(len(folds)):
            cv[f"fold_{i+1}_rmse"] = -results[f"split{i}_test_score"]
        cv_results.append(cv)
        best.append(dict(model=name, alpha=search.best_params_["ridge__alpha"],
                         mean_cv_rmse=-search.best_score_, n_train=len(train), seed=seed,
                         features_retained=search.best_estimator_[0].get_support().sum()))
    pd.concat(cv_results).to_csv(out / "cv_results.csv", index=False)
    pd.DataFrame(best).to_csv(out / "best_parameters.csv", index=False)

    predictions = pd.concat([test[["variant", "distance", "fitness"]].rename(columns={"fitness": "y_true"})
                             .assign(model=name, y_pred=values) for name, values in pred.items()])
    predictions.to_csv(out / "predictions.csv", index=False)
    metrics = [dict(model=name, distance=distance, n=len(rows), **scores(rows.y_true, rows.y_pred))
               for (name, distance), rows in predictions.groupby(["model", "distance"])]
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)


def verify(out, samples):
    """Recompute metrics independently from serialized predictions and check row identities."""
    predictions = pd.read_csv(out / "predictions.csv", float_precision="round_trip")
    metrics = pd.read_csv(out / "metrics.csv", float_precision="round_trip").set_index(["model", "distance"])
    test = samples[samples.split == "test"].set_index("variant").sort_index()
    train = samples[samples.split == "train"].set_index("variant").sort_index()
    folds = pd.read_csv(out / "cv_folds.csv").set_index("variant").sort_index()
    pd.testing.assert_index_equal(folds.index, train.index)
    np.testing.assert_array_equal(folds.distance, train.distance)
    assert set(folds.cv_validation_fold) == set(range(1, 6))
    assert metrics.index.is_unique and len(metrics) == 16
    assert set(predictions.model) == {"mean", *MODELS}
    for model, rows in predictions.groupby("model"):
        rows = rows.set_index("variant").sort_index()
        pd.testing.assert_index_equal(rows.index, test.index)
        np.testing.assert_array_equal(rows.distance, test.distance)
        np.testing.assert_array_equal(rows.y_true, test.fitness)
        assert np.isfinite(rows.y_pred).all()
        if model == "mean":
            np.testing.assert_allclose(rows.y_pred, train.fitness.mean(), rtol=1e-14)
        else:
            load_features(out, samples, model)
        for distance, group in rows.groupby("distance"):
            true, pred = group.y_true, group.y_pred
            vary = true.nunique() > 1 and pred.nunique() > 1
            error = (pred - true).to_numpy()
            expected = [np.corrcoef(true, pred)[0, 1] if vary else np.nan,
                        np.corrcoef(true.rank(), pred.rank())[0, 1] if vary else np.nan,
                        np.sqrt(error @ error / len(error)), np.abs(error).mean()]
            row = metrics.loc[model, distance]
            assert row.n == len(group)
            np.testing.assert_allclose(row[METRICS], expected, rtol=1e-9, atol=1e-12, equal_nan=True)
    print(f"Verified {len(metrics)} metric rows against {len(predictions)} saved predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    samples = load_samples(args.out)
    if not args.verify_only:
        fit(args.out, samples, args.seed)
    verify(args.out, samples)
