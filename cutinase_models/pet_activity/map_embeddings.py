"""Replay the saved family encoder protein vectors and audit their sequence-level provenance."""
import json
from collections import Counter

import numpy as np
import torch

from quality_control import OUT, PARENT, RAW, ROOT, ENCODER, digest, fasta, read_csv, save_json, write_csv
from model import PAD, ProteinEncoder, encode, pad

RESULTS = ENCODER / "results"
FILES = {
    "results/embeddings_random.npy": "196 protein vectors from the initial weights",
    "results/embeddings_trained.npy": "196 protein vectors from the validation-selected weights",
    "results/embedding_samples.csv": "row and unique sequence index for each experimental name",
    "results/initial.pt": "random initialization",
    "results/best.pt": "validation-selected state_dict",
    "results/checkpoint.pt": "latest resumable state including last and best weights",
    "results/history.csv": "per-epoch training and validation metrics",
    "results/config.json": "architecture and original corpus/split fingerprints",
    "results/split.csv": "corpus ID, train/validation allocation and similarity component",
    "pretraining_sequences.fasta": "actual pretraining and validation corpus",
    "prepare.py": "source of corpus construction",
    "model.py": "architecture and tokenization for CPU replay",
    "evaluate.py": "source of experimental inputs, pooling and row order",
    "train.py": "checkpoint saving and selection logic",
}


def load_pt(name):
    return torch.load(RESULTS / name, map_location="cpu", weights_only=True)


@torch.inference_mode()
def replay(label, state, sequences, inverse):
    model = ProteinEncoder().cpu().eval()
    model.load_state_dict(state, strict=True)
    original = np.load(RESULTS / f"embeddings_{label}.npy", allow_pickle=False)
    assert original.shape == (len(inverse), 256) and np.isfinite(original).all()
    vectors = []
    for i in range(0, len(sequences), 8):
        x = torch.from_numpy(pad([encode(s) for s in sequences[i:i+8]]))
        residual = (x < PAD).unsqueeze(-1)
        vectors.append(((model.encode(x) * residual).sum(1) / residual.sum(1)).numpy())
    reproduced = np.concatenate(vectors)[inverse]
    np.testing.assert_allclose(reproduced, original, atol=2e-5, rtol=1e-5)
    for j in np.unique(inverse):
        subset = original[inverse == j]
        assert np.all(subset == subset[0])
    return dict(shape=list(original.shape), dtype=str(original.dtype), all_finite=True,
                distinct_vectors=len(np.unique(original, axis=0)), max_abs_cpu_replay=float(np.max(np.abs(reproduced-original))))


def overlaps(experiment, corpus):
    exact = set(corpus)
    no_m = {s.removeprefix("M") for s in exact}
    return dict(experimental_records=len(experiment), exact_match_names=[k for k,s in experiment.items() if s in exact],
                ignoring_one_initial_M_names=[k for k,s in experiment.items() if s.removeprefix("M") in no_m])


def main():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    original = {r["Name"]: r["Sequence"] for r in read_csv(RAW / "cutinase_fitness.csv")}
    clean = {r["Name"]: r for r in read_csv(OUT / "analysis_dataset.csv")}
    lab = fasta(RAW / "cutinase_sequences.fasta")
    samples = read_csv(RESULTS / "embedding_samples.csv")
    names = [r["sample_id"] for r in samples]
    assert names == list(lab) and len(set(names)) == len(names) == len(original)
    assert set(names) == set(original) and set(names) - set(clean) == {PARENT}
    unique, inverse = np.unique([lab[k] for k in names], return_inverse=True)
    assert len(unique) == 194
    mapping = []
    for i, r in enumerate(samples):
        name = r["sample_id"]
        assert int(r["row_0based"]) == i and int(r["length"]) == len(lab[name])
        assert int(r["unique_sequence_index"]) == inverse[i] and unique[inverse[i]] == lab[name]
        assert (original[name] == lab[name]) == (name in clean)
        if name in clean:
            assert clean[name]["Sequence"] == lab[name]
        mapping.append(dict(**r, actual_input_sequence=lab[name], input_sha256=digest(lab[name].encode()),
                            matches_activity_csv=original[name] == lab[name], use_for_task5=name in clean,
                            sequence_group_id=clean[name]["sequence_group_id"] if name in clean else ""))

    config = json.loads((RESULTS / "config.json").read_text())
    checkpoint = load_pt("checkpoint.pt")
    initial, best = load_pt("initial.pt"), load_pt("best.pt")
    last = checkpoint["model"]
    assert best.keys() == initial.keys() == last.keys() == checkpoint["best_model"].keys()
    assert all(torch.equal(v, checkpoint["best_model"][k]) for k,v in best.items())
    assert any(not torch.equal(best[k], last[k]) for k in best)
    assert any(not torch.equal(best[k], initial[k]) for k in best)
    history = read_csv(RESULTS / "history.csv")
    epochs = [int(r["epoch"]) for r in history]
    assert epochs == [r["epoch"] for r in checkpoint["history"]] == list(range(1, epochs[-1] + 1))
    best_epoch = int(min(history, key=lambda r: float(r["val_loss"]))["epoch"])
    assert checkpoint["best_epoch"] == best_epoch and int(history[-1]["optimizer_step"]) == checkpoint["step"]
    saved_states = sorted(p.relative_to(ENCODER).as_posix() for p in ENCODER.rglob("*.pt"))
    verified = {label: replay(label, state, unique, inverse) for label, state in (("random",initial), ("trained",best))}
    fp_status = {}
    for path in (ENCODER / "pretraining_sequences.fasta", RESULTS / "split.csv"):
        data = path.read_bytes()
        expected = config["input_sha256"][path.name]
        variants = {"as_stored": data, "LF": data.replace(b"\r\n", b"\n"),
                    "CRLF": data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")}
        fp_status[path.name] = next(label for label,b in variants.items() if digest(b) == expected)
    corpus = fasta(ENCODER / "pretraining_sequences.fasta")
    split = read_csv(RESULTS / "split.csv")
    assert {r["sequence_id"] for r in split} == corpus.keys() and len(split) == len(corpus) == len(set(corpus.values()))
    assert {r["split"] for r in split} == {"train", "validation"}
    sets = dict(published_fasta=lab, published_csv=original, clean={k:r["Sequence"] for k,r in clean.items()})
    overlap = {}
    for label in ("train", "validation"):
        seqs = [corpus[r["sequence_id"]] for r in split if r["split"] == label]
        overlap[label] = {source: overlaps(data, seqs) for source, data in sets.items()}
    inventory = [dict(path=(ENCODER / f).relative_to(ROOT).as_posix(), role=role,
                      bytes=(ENCODER / f).stat().st_size, sha256=digest((ENCODER / f).read_bytes())) for f,role in FILES.items()]
    write_csv("embedding_sources.csv", inventory)
    write_csv("embedding_row_map.csv", mapping)
    save_json("embedding_validation.json", dict(embeddings=verified, row_count=len(names), unique_input_sequences=len(unique),
              usable_records=len(clean), mismatched_names=[k for k in names if original[k] != lab[k]],
              corpus_size=len(corpus), split_counts=dict(Counter(r["split"] for r in split)),
              overlap=overlap, corpus_hash_match_mode=fp_status, replay_device="cpu", atol=2e-5, rtol=1e-5,
              checkpoint=dict(stored_files=saved_states, keys=list(checkpoint), best_epoch=best_epoch, last_epoch=epochs[-1],
                              optimizer_steps=checkpoint["step"], best_matches_standalone=True,
                              last_differs_from_best=True, optimizer_and_scaler_present=bool(checkpoint["optimizer"] and checkpoint["scaler"]))))


if __name__ == "__main__":
    main()
