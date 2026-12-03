"""Cross-validate both readouts for the frozen encoders and one-hot controls."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fit_functional_prediction import ALPHAS, folds, inputs
from pooling_features import encode_alignment
from pooling_prediction import inner_predictions
from prediction_splits import PRED, read_table
from quality_control import ENCODER, OUT
from model_paths import predictions_for, results_for

MODELS = ("ohe", "random", "mlm", "phylo", "phylo_shuffle", "budget_mlm")
COLS = ["repeat", "outer_fold", "row_0based", "model", "pooling", "activity", "prediction", "alpha"]
FOLD = ["repeat", "outer_fold"]


def archived(model, pooling):
    if model == "random":
        previous = read_table(PRED / "oof_predictions.csv")
        choices = read_table(PRED / "selected_alphas.csv")
        def select(table):
            return table[(table.model == "plm_random") & (table.scaling == "standard")]
        previous = select(previous).merge(select(choices)[[*FOLD, "alpha"]], on=FOLD, validate="many_to_one")
    else:
        arm = "ohe" if model == "ohe" else pooling
        previous = read_table(OUT / "pooling_ablation/oof_predictions.csv")
        previous = previous[(previous.cohort == "all_records") & (previous.arm == arm)]
    return previous.assign(model=model, pooling=pooling)[COLS]


def ridge_oof(x, y, splits, model, pooling):
    predictions = []
    for repeat, fold, train, test, cv in splits:
        errors = []
        for inner_train, inner_valid in cv:
            a, b = train[inner_train], train[inner_valid]
            preds = inner_predictions(x, y, a, b, ALPHAS)
            errors.append(np.mean((preds - y[b, None]) ** 2, axis=0) ** .5)
        alpha = ALPHAS[np.mean(errors, axis=0).argmin()]
        pred = inner_predictions(x, y, train, test, [alpha])[:, 0]
        predictions.append(pd.DataFrame(dict(repeat=repeat, outer_fold=fold, row_0based=test,
            model=model, pooling=pooling, activity=y[test], prediction=pred, alpha=alpha)))
    return pd.concat(predictions, ignore_index=True)


def representations(model, aligned, features, sensitivity):
    if model == "mlm":
        yield "mean", features["plm_trained"] if sensitivity else None
        if sensitivity:
            with np.load(OUT / "pooling_ablation/residue_states.npz", allow_pickle=False) as archive:
                yield "aligned", archive["states"].reshape(len(aligned), -1)
        else:
            yield "aligned", None
        return
    if model == "ohe":
        site = features["ohe"].reshape(len(aligned), aligned.shape[1], 20)
        np.testing.assert_array_equal(site.sum(2), aligned != "-")
        mean = site.sum(1) / (aligned != "-").sum(1)[:, None]
        yield "mean", mean
        yield "aligned", features["ohe"] if sensitivity else None
        return
    weight = ENCODER / "results/initial.pt" if model == "random" else results_for(model) / f"{model}.pt"
    states = encode_alignment(aligned, weight)
    mean = states.sum(1) / (aligned != "-").sum(1)[:, None]
    if model == "random":
        np.testing.assert_allclose(mean, features["plm_random"], atol=2e-5, rtol=1e-5)
        yield "mean", features["plm_random"] if sensitivity else None
    else:
        yield "mean", mean
    yield "aligned", states.reshape(len(states), -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Optional subset of arms to recompute")
    parser.add_argument("--sensitivity", action="store_true", help="Fit the three supplemental split designs")
    args = parser.parse_args()
    models = args.models or MODELS
    if set(models) - set(MODELS) or len(set(models)) != len(models):
        parser.error(f"specify distinct arms from {MODELS}")
    torch.set_num_threads(2)
    samples, features = inputs()
    if args.sensitivity:
        from sensitivity import extra_folds
        designs = {}
        for design, fold, train, test, cv in extra_folds(samples):
            designs.setdefault(design, []).append((1, fold, train, test, cv))
        assert set(designs) == {"identity95", "identity99", "half_labels"}
    else:
        designs = {"primary": list(folds(samples))}
    expected = {}
    for design, splits in designs.items():
        held_out = pd.concat([pd.DataFrame(dict(repeat=r, outer_fold=f, row_0based=t)) for r,f,_,t,_ in splits])
        expected[design] = held_out.sort_values(["repeat", "row_0based"])
        for _, repeat_rows in held_out.groupby("repeat"):
            np.testing.assert_array_equal(np.sort(repeat_rows.row_0based), samples.row_0based)
    with np.load(OUT / "pooling_ablation/residue_states.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["sample_ids"], samples.Name)
        aligned = archive["aligned"].astype("U1")
    columns = ["design", *COLS] if args.sensitivity else COLS
    with threadpool_limits(limits=2):
        for model in models:
            output = predictions_for(model, "sensitivity" if args.sensitivity else "oof")
            output.parent.mkdir(exist_ok=True)
            arms = []
            for pooling, x in representations(model, aligned, features, args.sensitivity):
                for design, splits in designs.items():
                    predictions = (archived(model, pooling) if x is None else
                                   ridge_oof(x, samples.activity.to_numpy(), splits, model, pooling))
                    predictions = predictions.sort_values(["repeat", "row_0based"])
                    held_out = expected[design]
                    keys = [*FOLD, "row_0based"]
                    np.testing.assert_array_equal(predictions[keys], held_out[keys])
                    np.testing.assert_array_equal(predictions.activity, samples.activity.iloc[held_out.row_0based])
                    assert np.isfinite(predictions.prediction).all() and predictions.alpha.isin(ALPHAS).all()
                    arms.append(predictions.assign(design=design) if args.sensitivity else predictions)
            keys = [c for c in ("design", "model", "pooling", "repeat", "row_0based") if c in columns]
            result = pd.concat(arms)[columns].sort_values(keys)
            assert not result.duplicated(keys).any()
            tmp = output.with_suffix(".tmp")
            result.to_csv(tmp, index=False)
            tmp.replace(output)
            print(f"{model}: both readouts complete", flush=True)


if __name__ == "__main__":
    main()
