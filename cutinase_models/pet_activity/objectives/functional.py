"""Nested activity-supervised and joint MLM/activity adaptation of the archived encoder."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fit_functional_prediction import ALPHAS, folds, inputs
from model import PAD, ProteinEncoder, corrupt, encode, pad
from pooling_prediction import inner_predictions
from prediction_splits import read_table
from quality_control import ENCODER, OUT, RAW, fasta
from sensitivity import extra_folds
from model_paths import predictions_for, results_for
from train import save

ARMS = ("supervised", "multitask", "supervised_shuffle")
EPOCHS, BATCH, RANK, LR, SEED = 6, 32, 8, 0.001, 6103


class Adaptation(nn.Module):
    """Add BA to the final feed-forward output weight. The archived weight stays frozen."""

    def __init__(self):
        super().__init__()
        self.down = nn.Linear(1024, RANK, bias=False)
        self.up = nn.Linear(RANK, 256, bias=False)
        nn.init.zeros_(self.up.weight)
        self.activity = nn.Linear(256, 1)

    def states(self, stored, indices, norm):
        hidden, base = stored[:2]
        return norm(base[indices] + self.up(self.down(hidden[indices])))


@torch.no_grad()
def capture(model, tokens, positions, width):
    # Store only inputs to the changed linear map and to the final normalization.
    device = next(model.parameters()).device
    values = {}
    def hook(key):
        def collect(module, args):
            values[key] = args[0]
        return collect
    handles = [layer.register_forward_pre_hook(hook(key)) for key, layer in
               [("hidden", model.blocks[-1].ffn[-1]), ("base", model.norm)]]
    arrays = [torch.zeros((len(tokens), width, size), device=device) for size in (1024, 256)]
    try:
        for start in range(0, len(tokens), 8):
            block = torch.as_tensor(tokens[start:start + 8], device=device)
            model.encode(block)
            for local in range(len(block)):
                source, target = positions[start + local]
                for dest, key in zip(arrays, ("hidden", "base"), strict=True):
                    dest[start + local, target] = values[key][local, source]
    finally:
        for handle in handles:
            handle.remove()
    return arrays


def cache_inputs(model, samples):
    aligned = fasta(RAW / "cutinase_sequences_ALN.fasta", aligned=True)
    letters = np.array([list(aligned[name]) for name in samples.Name])
    records = read_table(OUT / "analysis_dataset.csv")
    sequences = [s.replace("-", "") for s in map("".join, letters)]
    np.testing.assert_array_equal(sequences, records.Sequence)
    np.testing.assert_array_equal(samples.Name, records.Name)
    tokens = pad([encode(s) for s in sequences])
    device = next(model.parameters()).device
    clean = capture(model, tokens, [(np.flatnonzero(row < PAD), np.flatnonzero(occ))
                                    for row, occ in zip(tokens, letters != "-", strict=True)], letters.shape[1])
    occupied = torch.tensor(letters != "-", device=device)
    clean.append(occupied)
    masks = []
    for epoch in range(EPOCHS):
        noisy, targets = corrupt(tokens, np.random.default_rng([SEED, epoch]))
        selected = [np.flatnonzero(row >= 0) for row in targets]
        width = max(map(len, selected))
        locations = [(src, np.arange(len(src))) for src in selected]
        masked = capture(model, noisy, locations, width)
        labels = np.full((len(tokens), width), -100)
        for i, (src, dst) in enumerate(locations):
            labels[i, dst] = targets[i, src]
        masks.append((*masked, torch.tensor(labels, device=device)))
    with torch.no_grad():
        # At zero update the cached path must reproduce ordinary unmasked encoding.
        manual = model.norm(clean[1][0, occupied[0]])
        actual = model.encode(torch.tensor(tokens[:1], device=device))[0, tokens[0] < PAD]
        torch.testing.assert_close(manual, actual, atol=6e-5, rtol=1e-5)
    return clean, masks


def mean_state(states, valid):
    return (states * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)


def fit_encoder(arm, train, labels, clean, masks, encoder, seed):
    # labels is an isolated vector containing only the current fitting partition.
    device = clean[0].device
    torch.manual_seed(seed)
    model = Adaptation().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    mean, std = labels.mean(), labels.std()
    target = (labels - mean) / std
    if arm == "supervised_shuffle":
        target = np.random.default_rng([seed, 19]).permutation(target)
    target = torch.tensor(target, device=device, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    for epoch in range(EPOCHS):
        order = rng.permutation(len(train))
        for start in range(0, len(order), BATCH):
            local = order[start:start + BATCH]
            ids = train[local]
            states = model.states(clean, ids, encoder.norm)
            predicted = model.activity(mean_state(states, clean[2][ids])).flatten()
            loss = F.mse_loss(predicted, target[local])
            if arm == "multitask":
                masked = masks[epoch]
                logits = encoder.head(model.states(masked, ids, encoder.norm))
                loss = loss + F.cross_entropy(logits.transpose(1, 2), masked[2][ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    assert model.up.weight.detach().abs().max().item() > 0
    return model, mean, std


@torch.no_grad()
def readouts(model, encoder, clean, ids, mean, std):
    means = np.empty((len(ids), 256), np.float32)
    aligned = np.empty((len(ids), clean[2].shape[1] * 256), np.float32)
    head = np.empty(len(ids), np.float32)
    for start in range(0, len(ids), BATCH):
        rows = ids[start:start + BATCH]
        states = model.states(clean, rows, encoder.norm)
        valid = clean[2][rows]
        pooled = mean_state(states, valid)
        block = slice(start, start + len(rows))
        means[block] = pooled.cpu().numpy()
        aligned[block] = (states * valid.unsqueeze(-1)).flatten(1).cpu().numpy()
        head[block] = (model.activity(pooled).flatten() * std + mean).cpu().numpy()
    return means, aligned, head


def ridge_path(x, labels):
    """Fit the archived standardized ridge in feature blocks to bound host memory."""
    n = len(labels)
    gram = np.zeros((len(x), n))
    for start in range(0, x.shape[1], 1024):
        z = x[:, start:start + 1024].astype(np.float64)
        scaler = StandardScaler(copy=False).fit(z[:n])
        scaler.transform(z)
        z -= z[:n].mean(0)
        gram += z @ z[:n].T
    values, vectors = np.linalg.eigh(gram[:n])
    dual = (vectors.T @ (labels - labels.mean()))[:, None] / (values[:, None] + ALPHAS)
    return labels.mean() + (gram[n:] @ vectors) @ dual


def paths(arm, train, test, labels, clean, masks, encoder, seed, groups):
    assert set(groups[train]).isdisjoint(groups[test]) and len(labels) == len(train)
    fitted, avg, scale = fit_encoder(arm, train, labels, clean, masks, encoder, seed)
    ids = np.r_[train, test]
    mean, aligned, direct = readouts(fitted, encoder, clean, ids, avg, scale)
    ridge = [ridge_path(x, labels) for x in (mean, aligned)]
    return ridge, direct[len(train):]


def load_functional(archive, device="cpu"):
    """Return the merged encoder and a mean-pooled linear head in the original assay units."""
    state = torch.load(archive, weights_only=True, map_location=device)
    base = ENCODER / "results/best.pt"
    net = ProteinEncoder().to(device).eval()
    net.load_state_dict(torch.load(base, weights_only=True, map_location=device))
    adapter = Adaptation().to(device)
    adapter.load_state_dict(state["adapter"])
    with torch.no_grad():
        net.blocks[-1].ffn[-1].weight.add_(adapter.up.weight @ adapter.down.weight)
        adapter.activity.weight.mul_(state["label_std"])
        adapter.activity.bias.mul_(state["label_std"]).add_(state["label_mean"])
    return net, adapter.activity


def final_models(samples, clean, masks, encoder, arm):
    rows = np.arange(len(samples))
    sequences = read_table(OUT / "analysis_dataset.csv").Sequence
    fitted, avg, scale = fit_encoder(arm, rows, samples.activity.to_numpy(),
                                     clean, masks, encoder, SEED)
    path = results_for(arm) / f"{arm}_all.pt"
    save(dict(adapter={k: v.cpu() for k, v in fitted.state_dict().items()},
              label_mean=float(avg), label_std=float(scale), rank=RANK), path)
    device = clean[0].device
    merged, head = load_functional(path, device)
    check = rows[[0, len(rows)//2, -1]]
    tokens = torch.tensor(pad([encode(sequences[i]) for i in check]), device=device)
    with torch.no_grad():
        direct = head(mean_state(merged.encode(tokens), tokens < PAD)).flatten().cpu().numpy()
    reference = readouts(fitted, encoder, clean, check, avg, scale)[2]
    np.testing.assert_allclose(direct, reference, rtol=1e-4, atol=2e-5)


def main(arm):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--final-models", action="store_true", help="fit deployable adapters to all 195 records")
    args = parser.parse_args()
    if args.final_models and arm.endswith("shuffle"):
        return
    sensitivity = args.sensitivity
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples, _ = inputs()
    groups, y = samples.sequence_group_id.to_numpy(), samples.activity.to_numpy()
    encoder = ProteinEncoder().to(device).eval().requires_grad_(False)
    encoder.load_state_dict(torch.load(ENCODER / "results/best.pt", map_location=device, weights_only=True))
    clean, masks = cache_inputs(encoder, samples)
    destination = results_for(arm)
    destination.mkdir(exist_ok=True)
    if args.final_models:
        final_models(samples, clean, masks, encoder, arm)
        return
    output = predictions_for(arm, "sensitivity" if sensitivity else "oof")
    partitions = ((design, 1, *split) for design, *split in extra_folds(samples)) if sensitivity else (
        ("legacy", *split) for split in folds(samples))
    # A matching work file can resume a long run after an interrupted outer fold.
    from prediction_splits import PRED
    sources = [Path(__file__), HERE / "sensitivity.py", ENCODER / "model.py", ENCODER / "results/best.pt",
               RAW / "cutinase_sequences_ALN.fasta", OUT / "analysis_dataset.csv",
               PRED / "outer_splits.csv", PRED / "inner_splits.csv"]
    work = output.with_suffix(f".{device.type}.{torch.__version__}.partial")
    current = work.exists() and all(p.stat().st_mtime_ns <= work.stat().st_mtime_ns for p in sources)
    rows = [read_table(work)] if current else []
    done = set(rows[0][["design", "repeat", "outer_fold"]].itertuples(index=False, name=None)) if rows else set()
    with threadpool_limits(limits=2):
        # Compare all nine penalties, including a second feature block and constant columns.
        rng = np.random.default_rng(SEED)
        x = rng.normal(size=(31, 1200)).astype(np.float32)
        x[:23, :180] = 0
        synthetic = rng.normal(size=23)
        reference = inner_predictions(x, synthetic, np.arange(23), np.arange(23, 31), ALPHAS)
        np.testing.assert_allclose(ridge_path(x, synthetic), reference, rtol=1e-8, atol=1e-8)
        for design, rep, fold, train, test, cv in partitions:
            if (design, rep, fold) in done:
                continue
            errors = []
            for k, (local, val) in enumerate(cv, 1):
                a, b = train[local], train[val]
                seed = SEED + 1000 * rep + 10 * fold + k
                prediction, _ = paths(arm, a, b, y[a], clean, masks, encoder, seed, groups)
                errors.append(np.sqrt(np.mean((prediction - y[b, None])**2, axis=1)))
            chosen = np.mean(errors, axis=0).argmin(axis=1)
            seed = SEED + 1000 * rep + 10 * fold
            proposed, head = paths(arm, train, test, y[train], clean, masks, encoder, seed, groups)
            for k, pooling in enumerate(("mean", "aligned", "head")):
                pred = head if pooling == "head" else proposed[k][:, chosen[k]]
                assert np.isfinite(pred).all()
                rows.append(pd.DataFrame(dict(design=design, repeat=rep, outer_fold=fold, row_0based=test, model=arm,
                    pooling=pooling, activity=y[test], prediction=pred,
                    alpha=np.nan if pooling == "head" else ALPHAS[chosen[k]])))
            progress = pd.concat(rows, ignore_index=True)
            temporary = work.with_suffix(".writing")
            progress.to_csv(temporary, index=False)
            temporary.replace(work)
            rows = [progress]
            print(f"Completed {design} repeat {rep} fold {fold}", flush=True)
    result = pd.concat(rows, ignore_index=True)
    assert len(result) == (3 if sensitivity else 10) * len(samples) * 3
    assert not result.duplicated(["design","repeat","model","pooling","row_0based"]).any()
    if not sensitivity:
        result = result.drop(columns="design")
    temporary = output.with_suffix(".tmp")
    result.to_csv(temporary, index=False)
    temporary.replace(output)
    work.unlink()
    if sensitivity:
        return
    settings = dict(epochs=EPOCHS, batch=BATCH, rank=RANK, lr=LR, seed=SEED, device=str(device),
                    torch=torch.__version__, numpy=np.__version__, model=arm, supervised_encoders=50*5,
                    checkpoint="cutinase_models/extant_mlm/results/best.pt", alpha_grid=ALPHAS.tolist())
    (destination / f"{arm}_settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    for arm in ARMS:
        main(arm)
