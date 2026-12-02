from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ALPHABET = "ACDEFG"
LENGTH = 6


if __name__ == "__main__":
    data = pd.read_csv(HERE / "aligned_landscapes.csv", float_precision="round_trip")
    sequences = data["sequence"]
    if not sequences.str.fullmatch(f"[{ALPHABET}]{{{LENGTH}}}", na=False).all():
        raise ValueError(f"Every sequence must contain {LENGTH} residues from {ALPHABET}")
    if len(data) != len(ALPHABET) ** LENGTH or not sequences.is_unique:
        raise ValueError("Expected one row for every possible six-residue sequence")

    residues = np.array([list(sequence) for sequence in sequences])
    # Each position contributes six adjacent columns in ACDEFG order.
    one_hot = residues[:, :, None] == list(ALPHABET)
    X = one_hot.reshape(len(data), LENGTH * len(ALPHABET)).astype(np.uint8)
    y_k0 = data["fitness_k0"].to_numpy(dtype=np.float64)
    y_k3 = data["fitness_k3"].to_numpy(dtype=np.float64)
    distance = data["hamming_distance"].to_numpy()
    if not (np.isfinite(y_k0).all() and np.isfinite(y_k3).all()):
        raise ValueError("Expected finite fitness values for both landscapes")
    if not np.array_equal(distance, (residues != "A").sum(axis=1)):
        raise ValueError("Hamming distances do not match the sequences")

    output = HERE / "encoded_landscapes.npz"
    np.savez_compressed(
        output,
        X=X,
        y_k0=y_k0,
        y_k3=y_k3,
        row_index=data.index.to_numpy(),
        sequence=sequences.to_numpy(dtype=str),
        hamming_distance=distance,
        alphabet=ALPHABET,
    )
    print(f"Saved X {X.shape}, y_k0 {y_k0.shape}, y_k3 {y_k3.shape} to {output}")

    with np.load(output) as data:
        for key in data.files:
            print(key, data[key].shape, data[key].dtype)
