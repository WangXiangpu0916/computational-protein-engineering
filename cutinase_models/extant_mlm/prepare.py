"""Verify the published FASTAs and split whole sequence-similarity components."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "raw_data" / "cutinase"
OUT = HERE / "results"
AA = "ACDEFGHIKLMNPQRSTVWY"
SEED = 42


def fasta(path, aligned=False):
    records = {}
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith(">"):
            key = line[1:].split()[0]
            if key in records:
                raise ValueError(f"Duplicate FASTA ID: {key}")
            records[key] = ""
        elif line.strip():
            residues = "".join(line.split()).upper().replace(".", "-")
            records[key] += residues if aligned else residues.replace("-", "")
    alphabet = set(AA + "X" + ("-" if aligned else ""))
    if not records or any(not s or set(s) - alphabet for s in records.values()):
        raise ValueError(f"Empty or invalid protein sequence in {path}")
    return records


def main():
    alignment = fasta(RAW / "extant_alignment.fasta", aligned=True)
    lab = fasta(RAW / "cutinase_sequences.fasta")
    assert lab == fasta(RAW / "cutinase_sequences_ALN.fasta")
    experimental = set(lab.values())
    shorter = {s[1:] for s in experimental if s.startswith("M")}
    unique = {}
    for name, aligned in alignment.items():
        s = aligned.replace("-", "")
        if s not in experimental and s not in shorter:
            unique.setdefault(s, name)
    expected = {name: s for s, name in unique.items()}
    path = HERE / "pretraining_sequences.fasta"
    if not path.exists():
        path.write_text("".join(f">{name}\n{s}\n" for name, s in expected.items()), encoding="ascii")
    seqs = fasta(path)
    assert seqs == expected and len(seqs) == 386
    assert sum(map(len, seqs.values())) == 111604 and len(lab) == 196 and len(experimental) == 194
    names = list(seqs)
    msa = np.array([list(alignment[k]) for k in names], dtype="S1")
    valid = np.isin(msa, np.array(list(AA), dtype="S1"))
    identity = np.eye(len(names))
    for i in range(len(names) - 1):
        shared = valid[i] & valid[i+1:]
        overlap = shared.sum(1)
        assert np.all(overlap > 0)
        identity[i, i+1:] = identity[i+1:, i] = ((msa[i] == msa[i+1:]) & shared).sum(1) / overlap

    components = []
    unassigned = set(range(len(names)))
    while unassigned:
        first = min(unassigned)
        unassigned.remove(first)
        group, pending = [first], [first]
        while pending:
            neighbors = sorted(unassigned.intersection(np.flatnonzero(identity[pending.pop()] >= .80)))
            unassigned.difference_update(neighbors)
            pending.extend(neighbors)
            group.extend(neighbors)
        components.append(group)
    # Balance length before observing any model losses; never divide a component.
    target = round(.10 * len(names))
    length_bin = np.digitize([len(seqs[name]) for name in names], [250, 300, 350, 400])
    expected_bins = np.bincount(length_bin, minlength=5) * target / len(names)
    best_distance = float("inf")
    validation = set()
    rng = np.random.default_rng(SEED)
    for _ in range(256):
        candidate = []
        for g in rng.permutation(len(components)):
            if len(candidate) + len(components[g]) <= target:
                candidate.extend(components[g])
        distance = abs(np.bincount(length_bin[candidate], minlength=5) - expected_bins).sum()
        if len(candidate) == target and distance < best_distance:
            best_distance = distance
            validation = set(candidate)
    tr = sorted(set(range(len(names))) - validation)
    va = sorted(validation)
    ids = {i: g for g, group in enumerate(components) for i in group}
    assert len(va) == target
    cross = identity[np.ix_(va, tr)]
    assert cross.max() < .80
    OUT.mkdir(exist_ok=True)
    with (OUT / "split.csv").open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence_id", "split", "component", "length", "nearest_other_split_identity"])
        for i, name in enumerate(names):
            opposite = tr if i in validation else va
            writer.writerow([name, "validation" if i in validation else "train", ids[i],
                             len(seqs[name]), identity[i, opposite].max()])
    info = {"identity_threshold": .80, "components": len(components),
            "largest_component": max(map(len, components)), "cross_max_identity": float(cross.max()),
            "median_validation_nearest_train_identity": float(np.median(cross.max(1)))}
    for label, members in (("train", tr), ("validation", va)):
        subset = [seqs[names[i]] for i in members]
        lengths = [len(s) for s in subset]
        info[label] = dict(sequences=len(subset), components=len({ids[i] for i in members}),
                           residues=sum(lengths), X=sum(s.count("X") for s in subset),
                           min_length=min(lengths), median_length=float(np.median(lengths)), max_length=max(lengths))
    (OUT / "split_stats.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
