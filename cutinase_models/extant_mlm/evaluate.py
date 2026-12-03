"""Evaluate the four predictors, export embeddings and plot the completed run."""
import csv
import json
import math
import os
import numpy as np
import torch
from model import (AA, MASK, PAD, ProteinEncoder, encode, evaluate, fixed_batches,
                   fixed_masks, load_split, metrics, pad)
from prepare import HERE, RAW, OUT, fasta


def table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def embed(model, sequences):
    model.eval()
    vectors = []
    for i in range(0, len(sequences), 8):
        x = torch.tensor(pad([encode(s) for s in sequences[i:i+8]]), device="cuda")
        h = model.encode(x)
        residues = (x < PAD).unsqueeze(-1)
        vectors.extend(((h * residues).sum(1) / residues.sum(1)).cpu().numpy())
    return np.asarray(vectors)


@torch.inference_mode()
def masked_gain_by_component(model, batches, freq):
    with (OUT / "split.csv").open() as f:
        groups = [int(r["component"]) for r in csv.DictReader(f) if r["split"] == "validation"]
    values = []
    logfreq = torch.tensor(np.log(freq), device="cuda", dtype=torch.float32)
    for x, y in batches:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        active = x == MASK
        safe = y.clamp_min(0)
        model_logp = logits.float().log_softmax(-1).gather(-1, safe.unsqueeze(-1)).squeeze(-1)
        gain = ((model_logp - logfreq[safe]) * active).sum(1)
        values.extend(torch.stack((gain, active.sum(1)), dim=1).cpu().tolist())
    by_sequence = np.reshape(values, (-1, len(groups), 2)).sum(0)
    by_group = np.array([by_sequence[np.array(groups)==g].sum(0) for g in sorted(set(groups))])
    draws = np.random.default_rng(42).integers(len(by_group), size=(5000, len(by_group)))
    totals = by_group[draws].sum(1)
    lo, hi = np.quantile(totals[:, 0]/totals[:, 1], [.025, .975])
    return dict(metric="frequency NLL minus best model NLL at MASK positions",
                components=len(by_group), draws=len(draws), seed=42,
                mean_gain_nats=by_group[:,0].sum()/by_group[:,1].sum(), percentile_95=[lo,hi])


def figures(history, best_epoch, baseline, distance, cosines):
    os.environ.setdefault("MPLCONFIGDIR", str(HERE.parents[1] / ".venv" / "task8-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 220, "font.family": "DejaVu Sans"})
    epochs = [r["epoch"] for r in history]
    fig, ax = plt.subplots(figsize=(6.4, 3.65), layout="constrained")
    for key, label, color in (("train_loss","Training · dynamic masks","#28648a"),
                              ("val_loss","Validation · fixed masks","#b65629")):
        ax.plot(epochs, [r[key] for r in history], label=label, color=color, lw=1.5)
    ax.axhline(baseline, color="#606060", ls="--", lw=.9, label="Train-frequency baseline")
    ax.scatter(best_epoch, history[best_epoch-1]["val_loss"], color="#b65629", edgecolor="white",
               s=38, zorder=4, label=f"Selected epoch {best_epoch}")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy (nats per selected residue)", xlim=(1, epochs[-1]))
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, fontsize=8)
    fig.savefig(OUT/"learning_curve.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.25), layout="constrained", sharex=True)
    bins = []
    for ax, (label, y) in zip(axes, cosines.items()):
        bins.append(ax.hexbin(distance, y, gridsize=33, mincnt=1, cmap="viridis"))
        ax.set(title=label, xlabel="Sequence distance (1 − identity)")
    norm = LogNorm(vmin=1, vmax=max(b.get_array().max() for b in bins))
    for b in bins:
        b.set_norm(norm)
    fig.colorbar(bins[0], ax=axes, label="Pairs per bin", shrink=.85)
    axes[0].set_ylabel("Embedding cosine distance")
    fig.savefig(OUT/"embedding_distances.png")
    plt.close(fig)


def main():
    train, val = load_split()
    with np.load(OUT / "validation_masks.npz") as f:
        masks = dict(f)
    assert all(np.array_equal(masks[k], v) for k, v in fixed_masks(val).items())
    counts = np.bincount(np.concatenate(train), minlength=25)[:20]
    assert np.all(counts > 0)
    freq = counts / counts.sum()
    (OUT/"train_frequencies.json").write_text(json.dumps(dict(zip(AA, freq.tolist())), indent=2)+"\n")
    labels = masks["labels"]
    scores = []
    subsets = ("all_selected", "mask_only")
    for subset, chosen in zip(subsets, (labels >= 0, masks["inputs"] == MASK)):
        targets = labels[chosen]
        n = targets.size
        scores.append(dict(method="uniform", subset=subset, **metrics(n*math.log(20), n/20, n)))
        scores.append(dict(method="train_frequency", subset=subset,
                           **metrics(-np.log(freq[targets]).sum(), (targets==freq.argmax()).sum(), n)))
    lab = fasta(RAW / "cutinase_sequences.fasta")
    aligned = fasta(RAW / "cutinase_sequences_ALN.fasta", aligned=True)
    assert all(aligned[k].replace("-", "") == s for k,s in lab.items())
    names = list(lab)
    seqs, inverse = np.unique(list(lab.values()), return_inverse=True)
    sample_map = [dict(row_0based=i, sample_id=k, length=len(lab[k]), unique_sequence_index=int(inverse[i]))
                  for i,k in enumerate(names)]
    table("embedding_samples.csv", sample_map)
    representatives = {s:k for k,s in lab.items()}
    msa = np.array([list(aligned[representatives[s]]) for s in seqs])
    valid = np.isin(msa, list(AA))
    distance = []
    for i in range(len(seqs)-1):
        common = valid[i] & valid[i+1:]
        distance.extend(1 - ((msa[i] == msa[i+1:]) & common).sum(1)/common.sum(1))
    distance = np.array(distance)
    batches = list(fixed_batches(masks, "cuda"))
    analysis, cosines = [], {}
    for label, file in (("random", "initial.pt"), ("trained", "best.pt")):
        model = ProteinEncoder().cuda()
        model.load_state_dict(torch.load(OUT/file, map_location="cuda", weights_only=True))
        for subset, result in zip(subsets, evaluate(model, batches)):
            scores.append(dict(method=label, subset=subset, **result))
        unique_vectors = embed(model, seqs)
        vectors = unique_vectors[inverse]
        assert vectors.shape == (len(names), 256) and np.isfinite(vectors).all()
        np.save(OUT/f"embeddings_{label}.npy", vectors, allow_pickle=False)
        double = unique_vectors.astype(np.float64)
        normed = double / np.linalg.norm(double, axis=1, keepdims=True)
        pairwise = (1-normed @ normed.T)[np.triu_indices(len(seqs), 1)]
        power = np.linalg.svd(double-double.mean(0), compute_uv=False)**2
        spectrum = power / power.sum()
        corr = np.corrcoef(distance, pairwise)[0,1]
        analysis.append(dict(model=label, unique_sequences=len(seqs), pairs=len(pairwise),
                             median_cosine_distance=float(np.median(pairwise)),
                             first_pc_variance_fraction=spectrum[0], participation_ratio=1/(spectrum@spectrum),
                             pearson_sequence_vs_embedding_distance=corr))
        cosines[label.capitalize()] = pairwise
    table("validation_comparison.csv", scores)
    table("embedding_analysis.csv", analysis)
    state = torch.load(OUT/"checkpoint.pt", map_location="cpu", weights_only=True)
    best_epoch = state["best_epoch"]
    assert abs(state["best_loss"]-next(r["loss"] for r in scores if r["method"]=="trained"
                                       and r["subset"]=="all_selected")) < 1e-5
    gain = masked_gain_by_component(model, batches, freq)
    mask_losses = {r["method"]:r["loss"] for r in scores if r["subset"]=="mask_only"}
    assert abs(gain["mean_gain_nats"] - (mask_losses["train_frequency"]-mask_losses["trained"])) < 1e-5
    (OUT/"masked_gain.json").write_text(json.dumps(gain, indent=2)+"\n")
    baseline = next(r["loss"] for r in scores if r["method"]=="train_frequency" and r["subset"]=="all_selected")
    figures(state["history"], best_epoch, baseline, distance, cosines)
    print("Selected epoch:", best_epoch)
    print(scores)
    print(analysis)


if __name__ == "__main__":
    main()
