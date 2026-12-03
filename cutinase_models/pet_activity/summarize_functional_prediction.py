"""Calculate repeat-level OOF metrics and paired contrasts from saved predictions."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fit_functional_prediction import FEATURES, PRIMARY
from prediction_splits import PRED, REPEATS, read_table

METRICS = ("pearson_r","spearman_rho","rmse","mae","r2")


def scores(rows):
    y, pred = rows.activity.to_numpy(), rows.prediction.to_numpy()
    err = pred-y
    correlated = np.ptp(y) != 0 and np.ptp(pred) != 0
    return dict(pearson_r=np.corrcoef(y,pred)[0,1] if correlated else np.nan,
                spearman_rho=np.corrcoef(rankdata(y),rankdata(pred))[0,1] if correlated else np.nan,
                rmse=np.sqrt(np.mean(err**2)), mae=np.mean(np.abs(err)),
                r2=1-np.sum(err**2)/np.sum((y-y.mean())**2) if np.ptp(y) else np.nan)


def describe(table, keys, metrics):
    long = table.melt(id_vars=keys, value_vars=metrics, var_name="metric", value_name="value")
    grouped = long.groupby([*keys,"metric"]).value
    summary = grouped.agg(n_defined="count",mean="mean",median="median",sd="std")
    summary["q1"] = grouped.quantile(.25)
    summary["q3"] = grouped.quantile(.75)
    summary["iqr"] = summary.q3-summary.q1
    return summary.reset_index()


def paired_deltas(per_repeat):
    values = per_repeat.set_index(["model","scaling","repeat"])[list(METRICS)].sort_index()
    contrasts = []

    def add(left, lm, right, rm, family):
        a, b = values.loc[left,lm], values.loc[right,rm]
        np.testing.assert_array_equal(a.index, b.index)
        delta = (a-b).reset_index()
        contrasts.append(delta.assign(family=family, left_model=left, left_scaling=lm, right_model=right, right_scaling=rm))

    for mode in ("standard","center_global"):
        for right,left in combinations(PRIMARY, 2):
            if (left,right) == ("esm2_650m","lase_original"):
                left,right = right,left
            add(left,mode,right,"baseline" if right == "mean" else mode,"between_models")
        add("lase_corrected",mode,"lase_original",mode,"special_tokens")
    for model in FEATURES:
        add(model,"center_global",model,"standard","scaling")
    return pd.concat(contrasts, ignore_index=True)


def write(frame, filename):
    frame.to_csv(PRED / filename, index=False, na_rep="NaN")


def main():
    pred = read_table(PRED / "oof_predictions.csv")
    assert np.isfinite(pred[["prediction","activity"]]).all().all()
    by_run = ["model","scaling","repeat"]
    repeat_stats, fold_stats, phase_stats = [], [], []
    for key, run in pred.groupby(by_run):
        assert len(run) == run.Name.nunique() == 195 and run.sequence_group_id.nunique() == 194
        info = dict(zip(by_run,key,strict=True))
        repeat_stats.append(dict(**info, n=len(run), **scores(run)))
        for fold, rows in run.groupby("outer_fold"):
            fold_stats.append(dict(**info, outer_fold=fold, n=len(rows), **scores(rows)))
        for phase, rows in run.groupby("Phase"):
            err = rows.prediction-rows.activity
            phase_stats.append(dict(**info, Phase=phase, records=len(rows), bias=err.mean(),
                                    rmse=np.sqrt(np.mean(err**2)), mae=np.abs(err).mean()))
    repeat_stats, fold_stats, phase_stats = map(pd.DataFrame, (repeat_stats,fold_stats,phase_stats))
    assert len(repeat_stats) == 13*REPEATS and len(fold_stats) == 5*len(repeat_stats)
    assert fold_stats.loc[fold_stats.model == "mean", ["pearson_r","spearman_rho"]].isna().all().all()
    write(repeat_stats, "metrics_by_repeat.csv")
    write(describe(repeat_stats,["model","scaling"],METRICS), "performance_summary.csv")
    write(fold_stats, "fold_metrics.csv")
    write(phase_stats, "phase_errors_by_repeat.csv")
    write(describe(phase_stats,["model","scaling","Phase","records"],["mae","rmse","bias"]), "phase_error_summary.csv")
    paired = paired_deltas(repeat_stats)
    write(paired,"paired_by_repeat.csv")
    keys = ["family","left_model","left_scaling","right_model","right_scaling"]
    write(describe(paired,keys,METRICS),"paired_summary.csv")
    ids = ["model","scaling","row_0based","Name","Phase","sequence_group_id","activity"]
    means = pred.groupby(ids).prediction.agg(repeats="count", mean_oof="mean", sd_oof="std").reset_index()
    assert len(means) == 13*195 and means.repeats.eq(REPEATS).all()
    write(means,"sample_mean_oof.csv")


if __name__ == "__main__":
    main()
