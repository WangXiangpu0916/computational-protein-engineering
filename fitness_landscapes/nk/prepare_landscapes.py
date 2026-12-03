from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE.parents[1] / "raw_data" / "nk"
RESULTS = HERE / "results"
OUTPUT = RESULTS / "aligned_landscapes.csv"
ALPHABET = "ACDEFG"
LENGTH = 6
REFERENCE = "AAAAAA"


def read_landscape(k):
    # Preserve the fitness values exactly as written in the source CSV.
    data = pd.read_csv(
        RAW_DIR / f"k{k}_r0.csv", usecols=["sequence", "fitness"], dtype=str,
        keep_default_na=False, na_values=[""],
    )
    if data.isna().any().any():
        raise ValueError(f"K={k} has a missing sequence or fitness value")
    return data.rename(columns={"fitness": f"fitness_k{k}"})


def hamming_distance(sequence):
    if len(sequence) != len(REFERENCE):
        raise ValueError(f"Expected {len(REFERENCE)} positions in {sequence!r}")
    return sum(a != b for a, b in zip(sequence, REFERENCE))


if __name__ == "__main__":
    k0 = read_landscape(0)
    k3 = read_landscape(3)
    aligned = k0.merge(k3, on="sequence", validate="one_to_one")
    if len(aligned) != len(k0) or len(aligned) != len(k3):
        raise ValueError("K=0 and K=3 contain different sets of sequences")

    aligned["hamming_distance"] = aligned["sequence"].map(hamming_distance)
    sequences = aligned["sequence"]
    if not sequences.str.fullmatch(f"[{ALPHABET}]{{{LENGTH}}}", na=False).all():
        raise ValueError(f"Every sequence must contain {LENGTH} residues from {ALPHABET}")
    if len(aligned) != len(ALPHABET) ** LENGTH or not sequences.is_unique:
        raise ValueError("Expected one row for every possible six-residue sequence")

    residues = np.array([list(sequence) for sequence in sequences])
    # Each position contributes six adjacent columns in ACDEFG order.
    one_hot = residues[:, :, None] == list(ALPHABET)
    X = one_hot.reshape(len(aligned), LENGTH * len(ALPHABET)).astype(np.uint8)
    y_k0 = aligned["fitness_k0"].to_numpy(dtype=np.float64)
    y_k3 = aligned["fitness_k3"].to_numpy(dtype=np.float64)
    distance = aligned["hamming_distance"].to_numpy()
    if not (np.isfinite(y_k0).all() and np.isfinite(y_k3).all()):
        raise ValueError("Expected finite fitness values for both landscapes")
    if not np.array_equal(distance, (residues != "A").sum(axis=1)):
        raise ValueError("Hamming distances do not match the sequences")

    RESULTS.mkdir(exist_ok=True)
    aligned.to_csv(OUTPUT, index=False)
    print(f"Aligned {len(aligned):,} sequences. Saved to {OUTPUT}")
    output = RESULTS / "encoded_landscapes.npz"
    np.savez_compressed(
        output,
        X=X,
        y_k0=y_k0,
        y_k3=y_k3,
        row_index=aligned.index.to_numpy(),
        sequence=sequences.to_numpy(dtype=str),
        hamming_distance=distance,
        alphabet=ALPHABET,
    )
    print(f"Saved X {X.shape}, y_k0 {y_k0.shape}, y_k3 {y_k3.shape} to {output}")
