from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit

if __package__:
    from .split_landscapes import make_cv_test_fold
else:
    from split_landscapes import make_cv_test_fold

RESULTS = Path(__file__).resolve().parent / "results"


def run_experiment(estimator, param_grid, fixed_params, output):
    with np.load(RESULTS / "encoded_landscapes.npz") as data:
        X = data["X"]
        targets = {k: data[f"y_k{k}"] for k in (0, 3)}
        sequence = data["sequence"]
        distance = data["hamming_distance"]
    with np.load(RESULTS / "landscape_splits.npz") as splits:
        train = splits["train_idx"]
        tests = {
            "interpolation": splits["interp_test_idx"],
            "extrapolation": splits["extrap_test_idx"],
        }
        seed = int(splits["seed"].item())
        # Older split archives stored just the seed used for the Ridge folds.
        if "cv_test_fold" in splits:
            test_fold = splits["cv_test_fold"]
        else:
            test_fold = make_cv_test_fold(distance[train], seed)

    used = np.concatenate([train, *tests.values()])
    if len(np.unique(sequence[used])) != len(used):
        raise ValueError("Each sequence must occur only once across the saved splits")

    X_train = X[train]
    if test_fold.shape != train.shape or not np.array_equal(np.unique(test_fold), np.arange(5)):
        raise ValueError("Expected one validation fold (0 to 4) per training row")
    folds = list(PredefinedSplit(test_fold).split())
    parameters, cv_scores, metrics, predictions = [], [], [], []

    for k, y in targets.items():
        search = GridSearchCV(
            estimator,
            param_grid,
            cv=folds,
            scoring="neg_root_mean_squared_error",
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y[train])
        model = search.best_estimator_
        parameters.append({
            "k": k, **search.best_params_,
            **{name: model.get_params()[name] for name in fixed_params},
            "n_train": len(train), "cv_seed": seed,
            "cv_folds": len(folds), "mean_cv_rmse": -search.best_score_,
        })

        scores = search.cv_results_
        cv = pd.DataFrame({
            "k": k, **{name: scores[f"param_{name}"] for name in param_grid},
            "mean_rmse": -scores["mean_test_score"],
            "std_rmse": scores["std_test_score"], "rank": scores["rank_test_score"],
        })
        for fold in range(len(folds)):
            cv[f"fold_{fold + 1}_rmse"] = -scores[f"split{fold}_test_score"]
        cv_scores.append(cv)

        for split, idx in tests.items():
            observed = y[idx]
            predicted = model.predict(X[idx])
            metrics.append({
                "k": k, "split": split, "n": len(idx),
                "pearson_r": pearsonr(observed, predicted).statistic,
                "rmse": root_mean_squared_error(observed, predicted),
            })
            predictions.append(pd.DataFrame({
                "k": k, "split": split, "row_index": idx, "sequence": sequence[idx],
                "hamming_distance": distance[idx], "y_true": observed, "y_pred": predicted,
            }))

    output.mkdir(exist_ok=True)
    pd.DataFrame(parameters).to_csv(output / "best_parameters.csv", index=False)
    pd.concat(cv_scores).to_csv(output / "cv_results.csv", index=False)
    pd.concat(predictions).to_csv(output / "predictions.csv", index=False)
    performance = pd.DataFrame(metrics)
    performance.to_csv(output / "metrics.csv", index=False)
    print(performance.to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fit the two NK prediction benchmarks.")
    parser.add_argument("--model", choices=("ridge", "random_forest", "both"), default="both")
    model = parser.parse_args().model
    if model in ("ridge", "both"):
        run_experiment(
            Ridge(fit_intercept=True, solver="svd"),
            {"alpha": np.logspace(-6, 3, 10)},
            ("fit_intercept", "solver"),
            RESULTS / "ridge",
        )
    if model in ("random_forest", "both"):
        run_experiment(
            RandomForestRegressor(n_estimators=200, random_state=42),
            {"max_features": [0.25, 0.5, 1.0], "min_samples_leaf": [1, 2, 4]},
            ("n_estimators", "random_state"),
            RESULTS / "random_forest",
        )
