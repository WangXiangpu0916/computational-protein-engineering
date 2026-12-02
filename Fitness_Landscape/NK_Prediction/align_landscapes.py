from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE.parents[1] / "raw_data" / "nk"
OUTPUT = HERE / "aligned_landscapes.csv"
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
    aligned.to_csv(OUTPUT, index=False)
    print(f"Aligned {len(aligned):,} sequences. Saved to {OUTPUT}")
