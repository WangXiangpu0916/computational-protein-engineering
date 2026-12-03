"""Nested CV and final fits for full encoder training from archived random weights.

The training recipe was fixed in the first repeat. The remaining repeats and
shuffled-target comparison were added after examining that pilot.
"""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from functional import (ALPHAS, ENCODER, EPOCHS, PAD, ProteinEncoder, RAW, SEED,
                        corrupt, encode, fasta, folds, inputs, mean_state, pad, ridge_path)
from prediction_splits import OUT, PRED, read_table
from sensitivity import extra_folds
from model_paths import predictions_for, results_for
from train import rate, save

BATCH = 8
ARMS = ("scratch_supervised", "scratch_multitask", "scratch_shuffle")


def fit(arm, inputs, labels, initial, seed, device):
    torch.manual_seed(seed)
    encoder = ProteinEncoder().to(device)
    encoder.load_state_dict(initial)
    head = nn.Linear(256, 1).to(device)
    parameters = [*encoder.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(parameters, weight_decay=.01)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=amp)
    center, scale = labels.mean(), labels.std()
    assert scale > 0
    target = (labels - center) / scale
    if arm == "scratch_shuffle":
        target = np.random.default_rng([seed, 19]).permutation(target)
    target = torch.tensor(target, dtype=torch.float32, device=device)
    order_rng = np.random.default_rng(seed)
    mask_rng = np.random.default_rng([seed, 17])
    batches = math.ceil(len(labels) / BATCH)
    for epoch in range(EPOCHS):
        for batch, rows in enumerate(np.array_split(order_rng.permutation(len(labels)), batches)):
            step = epoch * batches + batch + 1
            optimizer.param_groups[0]["lr"] = rate(step, EPOCHS * batches)
            clean = torch.as_tensor(inputs[rows], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                states = encoder.encode(clean)
                pooled = mean_state(states.float(), clean < PAD)
                loss = F.mse_loss(head(pooled).float().flatten(), target[rows])
            scaler.scale(loss).backward()
            if arm == "scratch_multitask":
                noisy, targets = corrupt(inputs[rows], mask_rng)
                # The extra noisy forward must not change the next clean batch's dropout draw.
                with torch.random.fork_rng(devices=[device] if amp else []):
                    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                        scores = encoder(torch.as_tensor(noisy, device=device)).float()
                        mlm = F.cross_entropy(scores.transpose(1, 2), torch.as_tensor(targets, device=device))
                    scaler.scale(mlm).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
    return encoder.eval(), head.eval(), center, scale


@torch.inference_mode()
def readouts(fitted, inputs, occupied):
    encoder, head, avg, sd = fitted
    device = next(encoder.parameters()).device
    means = np.empty((len(inputs), 256), np.float32)
    site = np.zeros((*occupied.shape, 256), np.float32)
    direct = np.empty(len(inputs), np.float32)
    for start in range(0, len(inputs), BATCH):
        ix = slice(start, start + BATCH)
        x = torch.as_tensor(inputs[ix], device=device)
        h = encoder.encode(x)
        valid = x < PAD
        mean = mean_state(h, valid)
        site[ix][occupied[ix]] = h[valid].cpu().numpy()
        means[ix] = mean.cpu().numpy()
        direct[ix] = (head(mean).flatten() * sd + avg).cpu().numpy()
    np.testing.assert_allclose(site.sum(1) / occupied.sum(1)[:, None], means, atol=8e-6, rtol=2e-5)
    return means, site.reshape(len(site), -1), direct


def paths(arm, tokens, occupied, groups, train, test, train_y, initial, seed, device):
    assert len(train) == len(train_y) and set(groups[train]).isdisjoint(groups[test])
    fitted = fit(arm, tokens[train], train_y, initial, seed, device)
    ids = np.r_[train, test]
    means, aligned, direct = readouts(fitted, tokens[ids], occupied[ids])
    return np.stack([ridge_path(x, train_y) for x in (means, aligned)]), direct[len(train):]


def final_models(tokens, occupied, labels, initial, device, arm):
    fitted = fit(arm, tokens, labels, initial, SEED, device)
    ix = [0, len(labels) // 2, len(labels) - 1]
    reference = readouts(fitted, tokens[ix], occupied[ix])[2]
    encoder, head, avg, sd = fitted
    with torch.no_grad():
        head.weight.mul_(sd)
        head.bias.mul_(sd).add_(avg)
    path = results_for(arm) / f"{arm}_all.pt"
    save(dict(encoder=encoder.cpu().state_dict(), head=head.cpu().state_dict(),
              seed=SEED, activity_scale="published scaled control-subtracted A260"), path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = ProteinEncoder().eval()
    direct = nn.Linear(256, 1)
    net.load_state_dict(state["encoder"])
    direct.load_state_dict(state["head"])
    with torch.inference_mode():
        x = torch.as_tensor(tokens[ix])
        pred = direct(mean_state(net.encode(x), x < PAD)).flatten().numpy()
    np.testing.assert_allclose(pred, reference, atol=2e-5, rtol=1e-5)


@threadpool_limits.wrap(limits=2)
def main(arm):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sensitivity", action="store_true")
    mode.add_argument("--final-models", action="store_true")
    args = parser.parse_args()
    if args.final_models and arm.endswith("shuffle"):
        return
    start = time.monotonic()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    initial = torch.load(ENCODER / "results/initial.pt", weights_only=True, map_location="cpu")
    samples, _ = inputs()
    lab = fasta(RAW / "cutinase_sequences_ALN.fasta", aligned=True)
    aligned = [lab[name] for name in samples.Name]
    tokens = pad([encode(s.replace("-", "")) for s in aligned])
    occupied = np.array([list(s) for s in aligned]) != "-"
    np.testing.assert_array_equal(occupied.sum(1), (tokens < PAD).sum(1))
    y = samples.activity.to_numpy()
    groups = samples.sequence_group_id.to_numpy()
    destination = results_for(arm)
    destination.mkdir(exist_ok=True)
    if args.final_models:
        final_models(tokens, occupied, y, initial, device, arm)
        return
    out = predictions_for(arm, "sensitivity" if args.sensitivity else "oof")
    partitions = ((d, 1, *s) for d, *s in extra_folds(samples)) if args.sensitivity else (
        ("legacy", *split) for split in folds(samples))
    here = Path(__file__).resolve()
    sources = [here, here.with_name("functional.py"), here.with_name("sensitivity.py"), ENCODER / "results/initial.pt",
               ENCODER / "model.py", ENCODER / "train.py", RAW / "cutinase_sequences_ALN.fasta",
               OUT / "analysis_dataset.csv", PRED / "outer_splits.csv", PRED / "inner_splits.csv"]
    work = out.with_suffix(f".{device.type}.{torch.__version__}.partial")
    current = work.exists() and all(p.stat().st_mtime_ns <= work.stat().st_mtime_ns for p in sources)
    results = read_table(work) if current else pd.DataFrame()
    rows = [results] if not results.empty else []
    completed = {} if results.empty else dict(tuple(results.groupby(["design", "repeat", "outer_fold", "model"])))
    for design, rep, fold, train, test, cv in partitions:
        key = (design, rep, fold, arm)
        if key in completed:
            previous = completed[key]
            assert len(previous) == len(test) * 3 and np.isfinite(previous.prediction).all()
            for pool in ("mean", "aligned", "head"):
                part = previous[previous.pooling == pool].sort_values("row_0based")
                np.testing.assert_array_equal(part.row_0based, np.sort(test))
                np.testing.assert_array_equal(part.activity, y[np.sort(test)])
            continue
        errors = []
        for k, (local, val) in enumerate(cv, 1):
            a, b = train[local], train[val]
            proposed, _ = paths(arm, tokens, occupied, groups, a, b, y[a], initial,
                                SEED + 1000 * rep + 10 * fold + k, device)
            errors.append(np.mean((proposed - y[b, None])**2, axis=1)**.5)
        best = np.mean(errors, axis=0).argmin(1)
        proposed, direct = paths(arm, tokens, occupied, groups, train, test, y[train], initial,
                                 SEED + 1000 * rep + 10 * fold, device)
        for k, pool in enumerate(("mean", "aligned", "head")):
            pred = direct if pool == "head" else proposed[k, :, best[k]]
            alpha = np.nan if pool == "head" else ALPHAS[best[k]]
            rows.append(pd.DataFrame(dict(design=design, repeat=rep, outer_fold=fold, row_0based=test, model=arm,
                pooling=pool, activity=y[test], prediction=pred, alpha=alpha)))
        results = pd.concat(rows, ignore_index=True)
        tmp = work.with_suffix(".writing")
        results.to_csv(tmp, index=False)
        tmp.replace(work)
        rows = [results]
        print(f"{design} repeat {rep} fold {fold}: cumulative {time.monotonic()-start:.0f}s", flush=True)
    results = pd.concat(rows, ignore_index=True)
    assert len(results) == (3 if args.sensitivity else 10) * 3 * len(samples) and np.isfinite(results.prediction).all()
    assert not results.duplicated(["design", "repeat", "model", "pooling", "row_0based"]).any()
    if not args.sensitivity:
        results = results.drop(columns="design")
    tmp = out.with_suffix(".tmp")
    results.to_csv(tmp, index=False)
    tmp.replace(out)
    work.unlink(missing_ok=True)


if __name__ == "__main__":
    for arm in ARMS:
        main(arm)
