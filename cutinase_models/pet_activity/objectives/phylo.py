"""Train family encoders with aligned budgets and training-only tree supervision."""
import argparse
import csv
import json
import math
import platform
import sys
import tempfile
from io import StringIO
from pathlib import Path

import Bio
import numpy as np
import torch
from Bio import Align, Phylo
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "extant_mlm"))
from model_paths import results_for
from model import ProteinEncoder, X, corrupt, encode, pad
from prepare import HERE as FAMILY, OUT, RAW, fasta
from train import rate, save

EPOCHS, BATCH, SEED, TEMPERATURE = 8, 8, 7281, 0.1
REFERENCE = FAMILY.parents[1] / "cutinase_asr" / "results" / "tree_35.nwk"


def distances(tree, names):
    """Sum the lengths of edges separating each pair of selected tips."""
    tips = {c.name for c in tree.get_terminals()}
    assert len(tips) == tree.count_terminals() and set(names) <= tips
    index = {name: i for i, name in enumerate(names)}
    dist = np.zeros((len(names), len(names)))
    for node in tree.find_clades():
        if node is tree.root:
            continue
        inside = np.zeros(len(names), dtype=bool)
        for tip in node.get_terminals():
            if tip.name in index:
                inside[index[tip.name]] = True
        dist += max(0, node.branch_length) * (inside[:, None] != inside)
    assert np.allclose(dist, dist.T) and not dist.diagonal().any()
    return dist


def training_tree(names, strings):
    # Infer distances before reading the published tree, which contains assay-matching tips.
    aligner = Align.PairwiseAligner(mode="global", match_score=0, mismatch_score=-1, gap_score=-1)
    matrix = [[-aligner.score(seq, other) / max(len(seq), len(other)) for other in strings[:i]]
              + [0.] for i, seq in enumerate(strings)]
    tree = DistanceTreeConstructor().nj(DistanceMatrix(names, matrix))
    d = distances(tree, names)
    ref = distances(Phylo.read(REFERENCE, "newick"), names)
    tri = np.triu_indices(len(names), 1)
    audit = dict(tree_method="neighbor joining on normalized pairwise global edit distances",
                 negative_edges_clamped=sum((c.branch_length or 0) < 0 for c in tree.find_clades()),
                 reference_tree="cutinase_asr/results/tree_35.nwk", training_tip_pairs=len(tri[0]),
                 patristic_spearman_tree35=float(spearmanr(d[tri], ref[tri]).statistic))
    return d, audit


def pool(states, tokens):
    valid = (tokens <= X).unsqueeze(-1)
    return (states.float() * valid).sum(1) / valid.sum(1)


@torch.inference_mode()
def validation_geometry(arms):
    """Measure cosine–tree rank agreement on the held-out extant groups after training."""
    with (OUT / "split.csv").open() as f:
        names = [r["sequence_id"] for r in csv.DictReader(f) if r["split"] == "validation"]
    assert len(names) == len(set(names)) == 39
    corpus = fasta(FAMILY / "pretraining_sequences.fasta")
    seqs = [encode(corpus[k]) for k in names]
    reference = distances(Phylo.read(REFERENCE, "newick"), names)[np.triu_indices(len(names), 1)]
    weights = dict(random=OUT/"initial.pt", mlm=OUT/"best.pt",
                   **{k: results_for(k)/f"{k}.pt" for k in arms})
    encoder = ProteinEncoder().eval()
    scores = {}
    for arm, weight in weights.items():
        encoder.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"))
        means = []
        for pos in range(0, len(names), BATCH):
            tokens = torch.from_numpy(pad(seqs[pos:pos+BATCH]))
            means.append(pool(encoder.encode(tokens), tokens).numpy())
        rho = spearmanr(pdist(np.vstack(means), metric="cosine"), reference).statistic
        assert np.isfinite(rho)
        scores[arm] = float(rho)
    return dict(tips=len(names), pairs=len(reference), embedding_cosine_vs_tree35_spearman=scores)


def positive_weights(tree_dist, ids):
    d = tree_dist[np.ix_(ids, ids)].copy()
    np.fill_diagonal(d, np.inf)
    near = np.isclose(d, d.min(axis=1, keepdims=True), atol=1e-12, rtol=0)
    return near / near.sum(axis=1, keepdims=True)


def train(arm, sequences, tree_dist, device, out):
    torch.manual_seed(SEED)
    encoder = ProteinEncoder().to(device)
    encoder.load_state_dict(torch.load(OUT / "initial.pt", weights_only=True, map_location=device))
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=3e-4, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=device.type=="cuda")
    order_rng = np.random.default_rng(SEED)
    mask_rng = np.random.default_rng(SEED + 1)
    batches = math.ceil(len(sequences) / BATCH)
    history = []
    step = 0
    for epoch in range(EPOCHS):
        total_loss, count = 0., 0
        for ids in np.array_split(order_rng.permutation(len(sequences)), batches):
            clean = pad([sequences[i] for i in ids])
            step += 1
            optimizer.param_groups[0]["lr"] = rate(step, EPOCHS*batches)
            optimizer.zero_grad(set_to_none=True)
            if arm == "budget_mlm":
                x, labels = corrupt(clean, mask_rng)
                tokens = torch.as_tensor(x, device=device)
                targets = torch.as_tensor(labels, device=device)
                n = int((labels >= 0).sum())
            else:
                tokens = torch.as_tensor(clean, device=device)
                targets = torch.tensor(positive_weights(tree_dist, ids), device=device, dtype=torch.float32)
                n = len(ids)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type=="cuda"):
                states = encoder.encode(tokens)
                if arm == "budget_mlm":
                    loss = F.cross_entropy(encoder.head(states).float().transpose(1, 2), targets)
                else:
                    z = F.normalize(pool(states, tokens))
                    logits = (z @ z.T).float() / TEMPERATURE
                    logits = logits.masked_fill(torch.eye(n, dtype=torch.bool, device=device), -1e4)
                    loss = F.cross_entropy(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1., error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()*n
            count += n
        history.append(total_loss/count)
        print(arm, epoch+1, history[-1], flush=True)
    state = {k: v.detach().cpu() for k, v in encoder.state_dict().items()}
    save(state, out / f"{arm}.pt")
    return history


def verify(arm, sequences, d, device):
    toy = Phylo.read(StringIO("((A:1,B:1):2,(C:2,D:3):1);"), "newick")
    sub = distances(toy, ["C", "A", "B"])
    np.testing.assert_array_equal(sub, [[0, 6, 6], [6, 0, 2], [6, 2, 0]])
    np.testing.assert_array_equal(positive_weights(sub, [0, 1, 2]), [[0,.5,.5], [0,0,1], [0,1,0]])
    destination = results_for(arm)
    path = destination / "training.json"
    settings = json.loads(path.read_text())
    with tempfile.TemporaryDirectory() as folder:
        loss = train(arm, sequences, d, device, Path(folder))
        a, b = (torch.load(p/f"{arm}.pt", weights_only=True, map_location="cpu") for p in (destination, Path(folder)))
    assert a.keys() == b.keys()
    delta = max(float(torch.max(torch.abs(value - b[k]))) for k, value in a.items())
    metrics = dict(max_abs_parameter_difference=delta, state_tensors=len(a),
                   max_abs_epoch_loss_difference=float(np.max(np.abs(np.subtract(loss, settings["epoch_mean_loss"][arm])))),
                   hand_checked_tree_distances=True, hand_checked_nearest_positives_with_tie=True)
    settings[f"{arm}_repeat_run"] = metrics
    path.write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    print(metrics, flush=True)


def main(arms):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="repeat primary-arm training in a temporary folder")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with (OUT / "split.csv").open() as f:
        names = [r["sequence_id"] for r in csv.DictReader(f) if r["split"] == "train"]
    corpus = fasta(FAMILY / "pretraining_sequences.fasta")
    strings = [corpus[k] for k in names]
    experimental = set(fasta(RAW / "cutinase_sequences.fasta").values())
    with (HERE.parent / "results" / "analysis_dataset.csv").open() as f:
        experimental.update(r["Sequence"] for r in csv.DictReader(f))
    assert len(set(strings)) == len(names) == 347
    assert not {s.removeprefix("M") for s in strings} & {s.removeprefix("M") for s in experimental}
    sequences = [encode(s) for s in strings]
    destination = results_for(arms[0])
    destination.mkdir(parents=True, exist_ok=True)
    print("Inferring tree on 347 training sequences", flush=True)
    d, audit = training_tree(names, strings)
    if args.verify:
        verify(arms[0], sequences, d, device)
        return
    perm = np.random.default_rng(SEED + 2).permutation(len(names))
    settings = dict(**audit, seed=SEED, n_train=len(names), epochs=EPOCHS,
                    max_batch_size=BATCH, steps_per_arm=EPOCHS*math.ceil(len(names)/BATCH),
                    temperature=TEMPERATURE, experimental_overlap_ignoring_initial_M=0,
                    optimizer="AdamW, weight decay 0.01, clip norm 1, archived cosine/warmup schedule",
                    epoch_mean_loss={}, device=str(device), torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                    python=platform.python_version(), numpy=np.__version__, biopython=Bio.__version__)
    for arm in arms:
        target = d[np.ix_(perm, perm)] if arm == "phylo_shuffle" else d
        settings["epoch_mean_loss"][arm] = train(arm, sequences, target, device, destination)
    settings["validation_geometry"] = validation_geometry(arms)
    (destination/"training.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main(("phylo", "phylo_shuffle"))
    if "--verify" not in sys.argv:
        main(("budget_mlm",))
