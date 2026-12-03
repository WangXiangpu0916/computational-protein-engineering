"""Prepare a fixed retrospective panel from the published GB1 measurements."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "raw_data" / "GB1"
sys.path.insert(0, str(ROOT / "Fitness_Landscape" / "NK_Prediction"))
from split_landscapes import split_layer

CSV_SHA256 = "8c0b9311cb6e0bedad65a180e13b390609067364dc57086ad863b8aef43293ec"
SITES = (39, 40, 41, 54)
WT = "VDGV"
AA = "ACDEFGHIKLMNPQRSTVWY"


def prepare(out, seed, cap, smoke):
    if cap < 1:
        raise ValueError("The extrapolation cap must be positive")
    source = RAW / "gb1.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != CSV_SHA256:
        raise ValueError("Unexpected Sandhu CSV checksum; see raw_data/GB1/README.md")
    ref = "".join((RAW / "reference.fasta").read_text().splitlines()[1:])
    if len(ref) != 56 or "".join(ref[s - 1] for s in SITES) != WT:
        raise ValueError("GB1 reference does not match the assay coordinates")
    data = pd.read_csv(source, usecols=["sequence", "fitness"], keep_default_na=False,
                       converters={"fitness": float}).rename(columns={"sequence": "variant"})
    if (not data.variant.is_unique or not data.variant.str.fullmatch(f"[{AA}]{{4}}").all()
            or not np.isfinite(data.fitness).all() or (data.fitness < 0).any()):
        raise ValueError("The measured table must have unique four-site IDs and finite scores")
    if data.loc[data.variant.eq(WT), "fitness"].tolist() != [1.0]:
        raise ValueError("Expected exactly one wild-type measurement at unit fitness")
    data["distance"] = data.variant.map(lambda v: sum(a != b for a, b in zip(v, WT)))
    out.mkdir(parents=True, exist_ok=True)
    data[["variant", "distance", "fitness"]].to_csv(out / "landscape.csv", index=False)
    summaries = []
    splits = []
    for distance, layer in data.groupby("distance", sort=True):
        fit = layer.fitness
        possible = math.comb(4, distance) * 19**distance
        summaries.append(dict(distance=distance, possible=possible, measured=len(layer),
                              absent=possible - len(layer), explicit_zero=int(fit.eq(0).sum()),
                              mean=fit.mean(), std=fit.std(), minimum=fit.min(),
                              q25=fit.quantile(.25), median=fit.median(),
                              q75=fit.quantile(.75), maximum=fit.max()))
        # Independent per-layer streams keep one distance's sample stable as others change.
        rng = np.random.default_rng([seed, distance])
        ids = layer.index.to_numpy()
        if distance == 0:
            groups = {"reference": ids}
        elif distance < 3:
            if smoke:
                ids = rng.choice(ids, min(20, len(ids)), replace=False)
            train, test = split_layer(ids, rng)
            groups = {"train": train, "test": test}
        else:
            n = min(cap, len(ids), 12 if smoke else len(ids))
            groups = {"test": rng.choice(ids, n, replace=False)}
        for split, idx in groups.items():
            splits.append(data.loc[idx].assign(split=split))
    panel = pd.concat(splits).sort_index()

    def expand(variant):
        seq = list(ref)
        for site, aa in zip(SITES, variant):
            seq[site - 1] = aa
        return "".join(seq)

    panel["sequence"] = panel.variant.map(expand)
    assert panel.index.is_unique and panel.sequence.is_unique
    assert panel.sequence.map(lambda s: "".join(s[i - 1] for i in SITES)).equals(panel.variant)
    assert panel.sequence.map(lambda s: sum(a != b for a, b in zip(s, ref))).equals(panel.distance)
    assert panel.loc[panel.split.eq("train"), "distance"].isin([1, 2]).all()
    panel[["variant", "sequence", "distance", "split", "fitness"]].to_csv(out / "samples.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "landscape_summary.csv", index=False)
    config = dict(seed=seed, cap_per_extrapolation_layer=cap, smoke=smoke,
                  train_fraction_per_near_layer=0.8, sites_one_based=SITES,
                  reference_sequence=ref, source_csv_sha256=CSV_SHA256)
    (out / "data_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(panel.groupby(["distance", "split"]).size().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cap", type=int, default=2000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prepare(args.out, args.seed, args.cap, args.smoke)
