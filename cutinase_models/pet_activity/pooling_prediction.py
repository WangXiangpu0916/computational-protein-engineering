"""Test pooling choices with the same frozen encoder and sequence-grouped folds."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from fit_functional_prediction import ALPHAS, folds, inputs
from prediction_splits import PRED, SPACE, read_table
from quality_control import GROUPS, OUT, read_csv
from summarize_functional_prediction import METRICS, describe, scores

DEST = OUT / "pooling_ablation"
ARMS = ("ohe","mean","aligned","mutation_aligned","mutation_mean","site_shuffle")


def restrict_folds(samples, selected):
    loc = np.full(len(samples),-1)
    loc[selected] = np.arange(len(selected))
    def restrict(ix):
        return loc[ix][loc[ix] >= 0]
    for rep,fold,train,test,inner in folds(samples):
        tr,te = restrict(train),restrict(test)
        cv = [(restrict(train[a]),restrict(train[b])) for a,b in inner]
        assert len(tr)+len(te)==len(selected) and len(te)>0
        for a,b in cv:
            assert len(b)>0 and np.array_equal(np.sort(np.r_[a,b]),tr)
        yield rep,fold,tr,te,cv


def representation_matrices(z, features, selected, cohort, shuffle_seeds):
    h, seq = z["states"][selected],z["aligned"][selected]
    yield "ohe",features["ohe"][selected]
    yield "mean",features["plm_trained"][selected]
    yield "aligned",h.reshape(len(h),-1)
    if cohort == "all_records":
        anchor = list(z["sample_ids"]).index("35_442")
        reference, parent_seq = z["states"][anchor],z["aligned"][anchor]
    else:
        idx = z["verified_parent"][selected]
        assert np.all(idx>=0)
        reference,parent_seq = z["parents"][idx],z["parent_alignment"][idx]
    changed = seq != parent_seq
    delta = (h-reference)*changed[...,None]
    yield "mutation_aligned",delta.reshape(len(h),-1)
    count = changed.sum(1,keepdims=True)
    yield "mutation_mean",delta.sum(1,dtype=np.float64)/np.maximum(1,count)
    # Break cross-protein site correspondence while retaining width, gap pattern and mean.
    shuffled = h.copy()
    for i,letters in enumerate(seq):
        occupied = np.flatnonzero(letters!=b"-")
        order = np.random.default_rng(shuffle_seeds[i]).permutation(occupied)
        shuffled[i,occupied] = h[i,order]
    np.testing.assert_allclose(shuffled.sum(1,dtype=float),h.sum(1,dtype=float),rtol=1e-12,atol=1e-12)
    yield "site_shuffle",shuffled.reshape(len(h),-1)


def inner_predictions(x, y, train, valid, alphas):
    # Reuse the training-fold transform and Gram matrix across the Ridge fits.
    scaler = StandardScaler()
    z = scaler.fit_transform(x[train].astype(float,copy=False))
    v = scaler.transform(x[valid].astype(float,copy=False))
    center = z.mean(0)
    z -= center
    gram = z @ z.T
    avg = y[train].mean()
    dual = []
    for alpha in alphas:
        system = gram.copy()
        system.flat[::len(system)+1] += alpha
        dual.append(solve(system,y[train]-avg,assume_a="pos"))
    coef = z.T @ np.column_stack(dual)
    return v @ coef + (avg-center @ coef)


def evaluate(samples, z, features, alphas, out):
    seeds = {r["sequence_group_id"]: int(r["site_shuffle_seed"]) for r in read_csv(GROUPS)}
    predictions, searches, split_sizes = [],[],[]
    for cohort, selected in (("all_records",np.arange(len(samples))),
                             ("verified_mutants",np.flatnonzero(z["verified_parent"]>=0))):
        s = samples.iloc[selected].reset_index(drop=True)
        y = s.activity.to_numpy()
        cv = list(restrict_folds(samples,selected))
        for r,f,tr,te,inner in cv:
            split_sizes.append(dict(cohort=cohort,repeat=r,outer_fold=f,train=len(tr),test=len(te),
                                    **{f"inner_val_{i}":len(b) for i,(a,b) in enumerate(inner,1)}))
        shuffle_seeds = [seeds[g] for g in samples.sequence_group_id.iloc[selected]]
        for arm,x in representation_matrices(z,features,selected,cohort,shuffle_seeds):
            assert np.isfinite(x).all() and x.shape[0]==len(s)
            max_check = 0.
            for r,f,tr,te,inner in cv:
                validation_rmse = []
                for i,(a,b) in enumerate(inner):
                    path = inner_predictions(x,y,a,b,alphas)
                    if (r,f,i)==(1,1,0):
                        for j in (0,4,len(alphas)-1):
                            check = make_pipeline(StandardScaler(),Ridge(alpha=alphas[j],solver="cholesky"))
                            check.fit(x[a].astype(float),y[a])
                            diff = np.abs(check.predict(x[b].astype(float))-path[:,j]).max()
                            max_check = max(max_check,float(diff))
                            np.testing.assert_allclose(diff,0,atol=2e-6)
                    validation_rmse.append(np.mean((path-y[b,None])**2,axis=0)**.5)
                err = np.array(validation_rmse)
                avg = err.mean(0)
                best = avg.argmin()
                est = make_pipeline(StandardScaler(),Ridge(alpha=alphas[best],solver="cholesky",fit_intercept=True))
                est.fit(x[tr].astype(float,copy=False),y[tr])
                pred = est.predict(x[te].astype(float,copy=False))
                assert np.isfinite(pred).all()
                tags = dict(cohort=cohort,arm=arm,repeat=r,outer_fold=f)
                predictions.append(s.iloc[te][["row_0based","Name","sequence_group_id","Phase","activity"]].assign(
                    **tags,prediction=pred,alpha=alphas[best]))
                searches.append(pd.DataFrame(dict(**tags,alpha=alphas,selected=np.arange(len(avg))==best,
                                                   mean_rmse=avg,**{f"inner_{i+1}_rmse":e for i,e in enumerate(err)})))
            print(f"{cohort} {arm}: 50 refits, inner pipeline check {max_check:.2g}",flush=True)
    p = pd.concat(predictions,ignore_index=True)
    search = pd.concat(searches,ignore_index=True)
    assert len(search)==len(ARMS)*2*50*len(alphas) and search.selected.sum()==len(ARMS)*2*50
    search.to_csv(out/"alpha_search.csv",index=False)
    if out == DEST:
        pd.DataFrame(split_sizes).to_csv(out/"split_sizes.csv",index=False)
    return p


def matched_test_cases(pred, out):
    # Both training cohorts predict these exact same held-out mutants in each repeat.
    ids = pred.loc[pred.cohort=="verified_mutants","Name"].unique()
    same_features = ("ohe","mean","aligned","site_shuffle")
    rows = pred[pred.Name.isin(ids) & pred.arm.isin(same_features)]
    stats = []
    for (cohort,arm,r), part in rows.groupby(["cohort","arm","repeat"]):
        assert len(part)==part.Name.nunique()==len(ids)
        stats.append(dict(training_cohort=cohort,arm=arm,repeat=r,**scores(part)))
    frame = pd.DataFrame(stats)
    frame.to_csv(out/"matched_test_by_repeat.csv",index=False)
    describe(frame,["training_cohort","arm"],METRICS).to_csv(out/"matched_test_summary.csv",index=False)


def summarize(pred, samples, z, out, check_legacy):
    # The two legacy controls must reproduce phase three on the same IDs, alphas and folds.
    prev = read_table(PRED/"oof_predictions.csv")
    max_diff = 0. if check_legacy else None
    controls = (("mean","plm_trained"),("ohe","ohe")) if check_legacy else ()
    for arm,old in controls:
        cols = ["repeat","outer_fold","row_0based"]
        a = pred[(pred.cohort=="all_records") & (pred.arm==arm)].sort_values(cols)
        b = prev[(prev.model==old) & (prev.scaling=="standard")].sort_values(cols)
        np.testing.assert_array_equal(a[cols],b[cols])
        np.testing.assert_allclose(a.prediction,b.prediction,atol=1e-8,rtol=0)
        best = read_table(PRED/"selected_alphas.csv")
        base = best[(best.model==old)&(best.scaling=="standard")].sort_values(cols[:2])
        np.testing.assert_allclose(a.drop_duplicates(cols[:2]).alpha,base.alpha)
        max_diff = max(max_diff,float(np.abs(a.prediction.to_numpy()-b.prediction.to_numpy()).max()))
    values, backgrounds = [], []
    parents = dict(zip(samples.Name,np.where(z["verified_parent"]>=0,z["parent_names"][z["verified_parent"]],"")))
    for (cohort,arm,r), part in pred.groupby(["cohort","arm","repeat"]):
        assert len(part)==part.Name.nunique()==(195 if cohort=="all_records" else sum(z["verified_parent"]>=0))
        tags = dict(cohort=cohort,arm=arm,repeat=r)
        values.append(dict(**tags,**scores(part)))
        if cohort=="verified_mutants":
            for parent,group in part.groupby(part.Name.map(parents)):
                backgrounds.append(dict(**tags,parent=parent,n=len(group),**scores(group)))
    stats = pd.DataFrame(values)
    stats.to_csv(out/"metrics_by_repeat.csv",index=False)
    describe(stats,["cohort","arm"],METRICS).to_csv(out/"performance_summary.csv",index=False)
    back = pd.DataFrame(backgrounds)
    back.to_csv(out/"by_parent_repeat.csv",index=False)
    describe(back,["cohort","arm","parent","n"],METRICS).to_csv(out/"by_parent_summary.csv",index=False)
    contrasts = []
    for cohort in stats.cohort.unique():
        s = stats[stats.cohort==cohort].set_index(["arm","repeat"]).sort_index()[list(METRICS)]
        for arm,other in [("aligned","mean"),("mutation_aligned","mean"),("mutation_mean","mean"),
                          ("mutation_aligned","aligned"),("mutation_aligned","mutation_mean"),("aligned","ohe"),
                          ("aligned","site_shuffle")]:
            d = (s.loc[arm]-s.loc[other]).reset_index()
            contrasts.append(d.assign(cohort=cohort,arm=arm,reference=other))
    d = pd.concat(contrasts,ignore_index=True)
    d.to_csv(out/"paired_by_repeat.csv",index=False)
    describe(d,["cohort","arm","reference"],METRICS).to_csv(out/"paired_summary.csv",index=False)
    matched_test_cases(pred,out)
    return max_diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended-alpha",action="store_true",help="also search 1e5, 1e6 and 1e7 in all arms")
    extended = parser.parse_args().extended_alpha
    alphas = np.r_[ALPHAS,1e5,1e6,1e7] if extended else ALPHAS
    out = DEST/"alpha_sensitivity" if extended else DEST
    out.mkdir(exist_ok=True)
    samples, features = inputs()
    with np.load(DEST/"residue_states.npz",allow_pickle=False) as archive:
        z = dict(archive)
    np.testing.assert_array_equal(z["sample_ids"],samples.Name)
    with threadpool_limits(limits=2):
        pred = evaluate(samples,z,features,alphas,out)
    pred.sort_values(["cohort","arm","repeat","row_0based"]).to_csv(out/"oof_predictions.csv",index=False)
    max_diff = summarize(pred,samples,z,out,check_legacy=not extended)
    (out/"verification.json").write_text(json.dumps(dict(oof_records=len(pred),outer_refits=len(ARMS)*2*50,
         phase3_control_max_abs_prediction_error=max_diff,exact_legacy_alpha_agreement=None if extended else True,
         alpha_grid=alphas.tolist(),inner_pipeline_spot_checks=len(ARMS)*2*3),indent=2)+"\n")


if __name__=="__main__":
    main()
