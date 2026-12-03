"""Nested group cross-validation of frozen representations on the saved assignments."""
import argparse
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prediction_splits import INNER, OUTER, PRED, REPEATS, SEED, SPACE, read_table
from quality_control import OUT, TARGET, digest

FEATURES = ("ohe", "lase_original", "plm_random", "plm_trained", "esm2_650m", "lase_corrected")
PRIMARY = ("mean", *FEATURES[:-1])
ALPHAS = np.logspace(-4, 4, 9)


class GlobalRMSScaler(StandardScaler):
    """Center each column; apply one training-derived factor to every column."""

    def fit(self, X, y=None):
        super().fit(X, y)
        varying = self.var_ > 0
        factor = np.sqrt(self.var_[varying].mean()) if varying.any() else 1.0
        self.scale_ = np.full(self.var_.shape, factor)
        return self


def inputs():
    data_file = OUT / "analysis_dataset.csv"
    data = read_table(data_file)
    samples = read_table(SPACE / "samples.csv")
    qc = json.loads((SPACE / "extraction_qc.json").read_text())
    assert digest(data_file.read_bytes()) == qc["analysis_dataset_sha256"]
    for k in ("Name", "Phase", "sequence_group_id"):
        np.testing.assert_array_equal(data[k], samples[k])
    np.testing.assert_array_equal(data[TARGET], samples.activity)
    np.testing.assert_array_equal(samples.row_0based, np.arange(len(samples)))
    assert data.Name.is_unique and len(data) == 195 and data.Sequence.nunique() == data.sequence_group_id.nunique() == 194
    assert data.groupby("Sequence").sequence_group_id.nunique().max() == 1
    with np.load(SPACE / "representations.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["sample_ids"], samples.Name)
        features = {name:archive[name].astype(np.float64) for name in FEATURES}
    for k,x in features.items():
        assert list(x.shape) == qc["matrices"][k]["shape"] and np.isfinite(x).all()
    return samples, features


def folds(samples):
    outer = read_table(PRED / "outer_splits.csv")
    inner = read_table(PRED / "inner_splits.csv")
    for table in (outer, inner):
        aligned = samples.iloc[table.row_0based]
        for k in ("Name", "sequence_group_id"):
            np.testing.assert_array_equal(aligned[k], table[k])
    assert set(outer.repeat) == set(inner.repeat) == set(range(1, REPEATS+1))
    assert len(outer) == REPEATS*len(samples) and len(inner) == REPEATS*(OUTER-1)*len(samples)
    for repeat, assignment in outer.groupby("repeat"):
        assignment = assignment.sort_values("row_0based")
        np.testing.assert_array_equal(assignment.row_0based, samples.row_0based)
        assert assignment.groupby("sequence_group_id").outer_fold.nunique().max() == 1
        assert set(assignment.outer_fold) == set(range(1, OUTER+1))
        for fold in range(1, OUTER+1):
            test = np.flatnonzero(assignment.outer_fold.to_numpy() == fold)
            train = np.flatnonzero(assignment.outer_fold.to_numpy() != fold)
            inside = inner[(inner.repeat == repeat) & (inner.outer_fold == fold)].sort_values("row_0based")
            np.testing.assert_array_equal(inside.row_0based, train)
            assert inside.groupby("sequence_group_id").inner_fold.nunique().max() == 1
            assert set(inside.inner_fold) == set(range(1, INNER+1))
            memberships = inside.inner_fold.to_numpy()
            cv = [(np.flatnonzero(memberships != i),np.flatnonzero(memberships == i)) for i in range(1,INNER+1)]
            yield repeat, fold, train, test, cv


def frequency_audit(scaler, n):
    count = np.rint(scaler.mean_ * n).astype(int)
    varying = (count > 0) & (count < n)
    var = scaler.var_
    global_scale = np.sqrt(var[varying].mean())
    bins = {"singleton": count == 1, "2_to_5": (count >= 2) & (count <= 5),
            "6_to_under_20pct": (count >= 6) & (count < .2*n),
            "20_to_80pct": (count >= .2*n) & (count <= .8*n),
            "over_80pct": (count > .8*n) & varying}
    assert np.array_equal(sum(mask.astype(int) for mask in bins.values()), varying.astype(int))
    records = []
    for label, mask in bins.items():
        gains = 1/scaler.scale_[mask]
        records.append(dict(frequency_bin=label, train_records=n, features=mask.sum(), constants=(~varying).sum(),
                            global_multiplier=1/global_scale,
                            median_standard_multiplier=np.median(gains) if mask.any() else np.nan,
                            standardized_variance_share=mask.sum()/varying.sum(),
                            global_variance_share=var[mask].sum()/var.sum()))
    return records


def main():
    samples, features = inputs()
    y = samples.activity.to_numpy()
    predictions, tuning, scale_audits, choices = [], [], [], []
    with threadpool_limits(limits=1):
        for repeat, fold, train, test, cv in folds(samples):
            key = dict(repeat=repeat, outer_fold=fold)
            test_rows = samples.iloc[test][["row_0based","Name","Phase","sequence_group_id","activity"]]
            predictions.append(test_rows.assign(**key, model="mean", scaling="baseline", prediction=y[train].mean()))
            for name, x in features.items():
                for mode, scaler in (("standard", StandardScaler()), ("center_global", GlobalRMSScaler())):
                    estimator = Pipeline([("scaler",scaler), ("ridge",Ridge(solver="cholesky", fit_intercept=True))])
                    grid = GridSearchCV(estimator, {"ridge__alpha":ALPHAS}, scoring="neg_root_mean_squared_error",
                                        cv=cv, refit=True, error_score="raise", n_jobs=1)
                    grid.fit(x[train], y[train])
                    model_key = dict(**key, model=name, scaling=mode)
                    result = grid.cv_results_
                    best = grid.best_index_
                    selected_alpha = grid.best_params_["ridge__alpha"]
                    assert best == np.argmin(-result["mean_test_score"])
                    trace = pd.DataFrame(dict(**model_key, alpha=ALPHAS, mean_inner_rmse=-result["mean_test_score"],
                                              rank=result["rank_test_score"], selected=np.arange(len(ALPHAS)) == best))
                    for i in range(INNER):
                        trace[f"inner_{i+1}_rmse"] = -result[f"split{i}_test_score"]
                    tuning.append(trace)
                    choices.append(dict(**model_key, train_n=len(train), test_n=len(test), alpha=selected_alpha,
                                        best_inner_rmse=-grid.best_score_))
                    pred = grid.predict(x[test])
                    assert np.isfinite(pred).all()
                    predictions.append(test_rows.assign(**model_key, prediction=pred))
                    if (name, mode) == ("ohe", "standard"):
                        scale_audits.extend(dict(**key, **r) for r in frequency_audit(grid.best_estimator_["scaler"],len(train)))
            if fold == OUTER:
                print(f"Completed repeat {repeat}/{REPEATS}", flush=True)
    pred = pd.concat(predictions).sort_values(["model","scaling","repeat","row_0based"])
    assert len(pred) == REPEATS*len(samples)*(1+2*len(FEATURES))
    assert pred.groupby(["model","scaling","repeat"]).Name.nunique().eq(len(samples)).all()
    pred.to_csv(PRED / "oof_predictions.csv", index=False)
    pd.concat(tuning).to_csv(PRED / "inner_search.csv", index=False)
    pd.DataFrame(choices).to_csv(PRED / "selected_alphas.csv", index=False)
    pd.DataFrame(scale_audits).to_csv(PRED / "ohe_frequency_audit.csv", index=False, na_rep="NaN")
    paths = [OUT / "analysis_dataset.csv", SPACE / "samples.csv", SPACE / "representations.npz",
             PRED / "outer_splits.csv", PRED / "inner_splits.csv"]
    config = dict(seed_base=SEED, repeats=REPEATS, outer_folds=OUTER, inner_folds=INNER, alphas=ALPHAS.tolist(),
                  selection="lowest unweighted mean validation-fold RMSE; first (smallest) alpha on exact tie",
                  group="sequence_group_id", solver="cholesky", fit_intercept=True,
                  center_global="center per feature; divide all columns by sqrt(mean of positive training variances)",
                  sha256={p.name:digest(p.read_bytes()) for p in paths}, python=platform.python_version(),
                  packages={p:version(p) for p in ("numpy","scipy","pandas","scikit-learn","matplotlib")})
    (PRED / "settings.json").write_text(json.dumps(config, indent=2)+"\n",encoding="utf-8")


def dual_predict(x, y, train, test, mode, alphas):
    mu = x[train].mean(axis=0)
    z = x[train] - mu
    var = np.mean(z*z, axis=0)
    if mode == "standard":
        scale = np.where(var > 0, np.sqrt(var), 1.)
    else:
        scale = np.sqrt(np.mean(var[var > 0])) if np.any(var > 0) else 1.
    z /= scale
    test_z = (x[test]-mu)/scale
    eigenvalues, vectors = np.linalg.eigh(z @ z.T)
    avg = y[train].mean()
    weights = (vectors.T @ (y[train]-avg))[:,None] / (eigenvalues[:,None]+alphas)
    return avg + ((test_z @ z.T) @ vectors) @ weights


def verify_predictions():
    samples, xs = inputs()
    y = samples.activity.to_numpy()
    pred = read_table(PRED / "oof_predictions.csv")
    selected = read_table(PRED / "selected_alphas.csv")
    trace = read_table(PRED / "inner_search.csv")
    keys = ["repeat","outer_fold","model","scaling"]
    pred = pred.set_index(keys).sort_index()
    selected = selected.set_index(keys).sort_index()
    trace = trace.set_index(keys).sort_index()
    assert selected.index.is_unique
    curve_error = oof_error = 0.
    candidates = outer_models = checks = baseline_records = 0
    with threadpool_limits(limits=1):
        for repeat,fold,train,test,inner in folds(samples):
            baseline = pred.loc[(repeat,fold,"mean","baseline")].sort_values("row_0based")
            np.testing.assert_array_equal(baseline.row_0based,test)
            np.testing.assert_allclose(baseline.prediction,y[train].mean(),atol=1e-13,rtol=0)
            baseline_records += len(test)
            train_groups = set(samples.iloc[train].sequence_group_id)
            assert train_groups.isdisjoint(samples.iloc[test].sequence_group_id)
            for fit,val in inner:
                assert set(samples.iloc[train[fit]].sequence_group_id).isdisjoint(samples.iloc[train[val]].sequence_group_id)
                checks += 1
            for name,x in xs.items():
                for mode in ("standard","center_global"):
                    key = (repeat,fold,name,mode)
                    trial = trace.loc[key].sort_values("alpha")
                    np.testing.assert_allclose(trial.alpha,ALPHAS)
                    errors = []
                    for fit,val in inner:
                        yp = dual_predict(x,y,train[fit],train[val],mode,ALPHAS)
                        errors.append(np.sqrt(np.mean((yp-y[train[val],None])**2,axis=0)))
                    errors = np.array(errors)
                    recorded = trial[[f"inner_{i}_rmse" for i in range(1,INNER+1)]].to_numpy().T
                    curve_error = max(curve_error,float(np.abs(recorded-errors).max()))
                    np.testing.assert_allclose(recorded,errors,atol=1e-7,rtol=0)
                    np.testing.assert_allclose(trial.mean_inner_rmse,errors.mean(0),atol=1e-7,rtol=0)
                    alpha = ALPHAS[errors.mean(0).argmin()]
                    assert np.isclose(alpha,selected.loc[key,"alpha"]) and np.isclose(trial.loc[trial.selected,"alpha"].item(),alpha)
                    rows = pred.loc[key].sort_values("row_0based")
                    np.testing.assert_array_equal(rows.Name,samples.iloc[test].Name)
                    np.testing.assert_array_equal(rows.activity,y[test])
                    prediction = dual_predict(x,y,train,test,mode,np.array([alpha]))[:,0]
                    oof_error = max(oof_error,float(np.max(np.abs(rows.prediction-prediction))))
                    np.testing.assert_allclose(rows.prediction,prediction,atol=1e-7,rtol=0)
                    candidates += errors.size
                    outer_models += 1
    assert candidates == REPEATS*OUTER*INNER*len(ALPHAS)*len(FEATURES)*2
    assert len(pred) == REPEATS*len(samples)*(1+2*len(FEATURES))
    audit = dict(method="independent centered Gram matrix eigensolve", inner_validation_rmse_values=candidates,
                 outer_ridge_models=outer_models, inner_group_disjoint_checks=checks, baseline_records=baseline_records,
                 oof_records=len(pred), all_selected_alphas_match=True, max_abs_inner_rmse_error=curve_error,
                 max_abs_outer_prediction_error=oof_error, absolute_tolerance=1e-7)
    (PRED/"verification.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Replay saved predictions in the dual form")
    if parser.parse_args().verify_only:
        verify_predictions()
    else:
        main()
