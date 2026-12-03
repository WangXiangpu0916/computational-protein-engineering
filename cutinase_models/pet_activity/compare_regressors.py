"""Compare a fixed random forest with archived Ridge predictions on identical PET folds."""
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from fit_functional_prediction import folds, inputs
from prediction_splits import OUTER, PRED, REPEATS, SEED, read_table
from quality_control import OUT
from summarize_functional_prediction import METRICS, describe, scores

DEST = OUT / "regressor_comparison"
POOL = OUT / "pooling_ablation"
ALL_METRICS = (*METRICS, "pearson_r_squared")
RF_PARAMS = dict(n_estimators=300, max_depth=10, max_features="sqrt",
                 min_samples_split=0.01, min_samples_leaf=0.005,
                 criterion="squared_error", bootstrap=True)
KEY = ["repeat", "row_0based"]
IDENTITY = ["outer_fold", "Name", "Phase", "sequence_group_id", "activity"]


def archived(filename):
    primary = read_table(PRED / filename).query("scaling == 'standard'")
    aligned = read_table(POOL / filename).query("cohort == 'all_records' and arm == 'aligned'")
    return pd.concat([primary, aligned.assign(model="mlm_aligned")], ignore_index=True)


def main():
    samples, features = inputs()
    with np.load(POOL / "residue_states.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["sample_ids"], samples.Name)
        states = archive["states"]
        assert states.shape == (195, 267, 256) and np.isfinite(states).all()
        features["mlm_aligned"] = states.reshape(len(samples), -1)
    splits = list(folds(samples))
    expected = pd.concat([samples.iloc[test].assign(repeat=r, outer_fold=f)
                          for r, f, _, test, _ in splits]).set_index(KEY).sort_index()
    ridge = archived("oof_predictions.csv")
    assert set(ridge.model) == set(features)
    paired_rows = []
    y = samples.activity.to_numpy()
    for model, x in features.items():
        rows = ridge[ridge.model == model].set_index(KEY).sort_index()
        pd.testing.assert_frame_equal(rows[IDENTITY], expected[IDENTITY], check_exact=True)
        rows = rows[[*IDENTITY, "model", "prediction"]].rename(columns={"prediction": "ridge"})
        forest_predictions = np.full((REPEATS, len(samples)), np.nan)
        for repeat, fold, train, test, _ in splits:
            scaler = StandardScaler()
            train_x = scaler.fit_transform(x[train].astype(float, copy=False))
            test_x = scaler.transform(x[test].astype(float, copy=False))
            seed = SEED + OUTER * (repeat - 1) + fold
            forest = RandomForestRegressor(**RF_PARAMS, random_state=seed, n_jobs=8)
            forest.fit(train_x, y[train])
            forest.n_jobs = 1  # Sum tree predictions in a reproducible order.
            forest_predictions[repeat - 1, test] = forest.predict(test_x)
        rows["random_forest"] = forest_predictions.ravel()
        assert np.isfinite(rows[["ridge", "random_forest"]]).all().all()
        paired_rows.append(rows.reset_index())
        print(f"{model}: {len(splits)} forests, {len(rows)} paired predictions", flush=True)

    oof = pd.concat(paired_rows, ignore_index=True)
    metrics = []
    for (model, repeat), group in oof.groupby(["model", "repeat"]):
        for regressor in ("ridge", "random_forest"):
            values = scores(group.assign(prediction=group[regressor]))
            metrics.append(dict(model=model, repeat=repeat, regressor=regressor,
                                **values, pearson_r_squared=values["pearson_r"] ** 2))
    metrics = pd.DataFrame(metrics)
    assert np.isfinite(metrics[list(ALL_METRICS)]).all().all()
    index = ["model", "repeat"]
    old = archived("metrics_by_repeat.csv").set_index(index).sort_index()
    per_regressor = metrics.set_index(["regressor", *index]).sort_index()
    ridge_metrics = per_regressor.loc["ridge"]
    pd.testing.assert_index_equal(old.index, ridge_metrics.index)
    np.testing.assert_allclose(old[list(METRICS)], ridge_metrics[list(METRICS)], atol=1e-12, rtol=0)
    deltas = (per_regressor.loc["random_forest"] - ridge_metrics).reset_index()
    DEST.mkdir(exist_ok=True)
    for frame, filename in (
        (oof, "oof_predictions"), (metrics, "metrics_by_repeat"), (deltas, "paired_by_repeat"),
        (describe(metrics, ["model", "regressor"], ALL_METRICS), "performance_summary"),
        (describe(deltas, ["model"], ALL_METRICS), "paired_summary"),
    ):
        frame.to_csv(DEST / f"{filename}.csv", index=False)
    settings = dict(rf=RF_PARAMS, seed="5200 + 5 * (repeat - 1) + outer_fold (both one-based)",
                    fold_source="functional_prediction/outer_splits.csv", records=len(samples),
                    sequence_groups=samples.sequence_group_id.nunique(), paired_oof_rows=len(oof),
                    ridge_repeat_metrics_verified=len(old) * len(METRICS),
                    python=platform.python_version(),
                    packages={p: version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib")})
    (DEST / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
