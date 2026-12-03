"""Label-budget and homology-held-out partitions, defined without activity measurements."""
import sys
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fit_functional_prediction import folds
from quality_control import AA, RAW, fasta


def pair_identity(samples):
    source = fasta(RAW / "cutinase_sequences_ALN.fasta", aligned=True)
    letters = np.array([list(source[s]) for s in samples.Name])
    standard = np.isin(letters, list(AA))
    shared = standard[:, None] & standard[None, :]
    assert shared.any(2).all()
    return ((letters[:, None] == letters[None, :]) & shared).sum(2) / shared.sum(2)


def extra_folds(samples):
    groups = samples.sequence_group_id.to_numpy()
    for rep, fold, train, test, inner in folds(samples):
        if rep > 1:
            break
        rng = np.random.default_rng([7801, fold])
        # Sample within each existing inner validation fold so all four remain represented.
        selected = []
        for _, valid in inner:
            ids = np.unique(groups[train[valid]])
            selected.extend(rng.choice(ids, size=(len(ids) + 1) // 2, replace=False))
        keep = np.isin(groups[train], selected)
        inside = [(np.flatnonzero(np.isin(np.flatnonzero(keep), ix)),
                   np.flatnonzero(np.isin(np.flatnonzero(keep), val))) for ix, val in inner]
        assert not set(groups[train[keep]]) & set(groups[test])
        yield "half_labels", fold, train[keep], test, inside

    identity = pair_identity(samples)
    for threshold in (0.95, 0.99):
        _, components = connected_components(identity >= threshold, directed=False)
        design = f"identity{round(threshold * 100)}"
        for fold, (train, test) in enumerate(GroupKFold(5).split(components, groups=components), 1):
            cv = list(GroupKFold(4).split(train, groups=components[train]))
            assert identity[np.ix_(train, test)].max() < threshold
            for a, b in cv:
                assert identity[np.ix_(train[a], train[b])].max() < threshold
            yield design, fold, train, test, cv


def audit_family_overlap():
    """Check assay–pretraining proximity despite their different alignment coordinates."""
    from Bio.Align import PairwiseAligner
    from prediction_splits import read_table
    from quality_control import ENCODER, OUT

    assays = sorted(set(read_table(OUT / "analysis_dataset.csv").Sequence))
    family = fasta(ENCODER / "pretraining_sequences.fasta")
    split = read_table(ENCODER / "results/split.csv")
    aligner = PairwiseAligner(mode="global", match_score=0, mismatch_score=-1, gap_score=-1)
    report = {}
    for name, group in split.groupby("split"):
        members = [family[key] for key in group.sequence_id]
        assert not {s.removeprefix("M") for s in assays} & {s.removeprefix("M") for s in members}
        nearest = [max(1 + aligner.score(s, t) / max(len(s), len(t)) for t in members) for s in assays]
        report[name] = dict(family_sequences=len(members), unique_assay_sequences=len(assays),
                            exact_overlap_ignoring_initial_M=0, maximum_similarity=max(nearest),
                            median_nearest_similarity=float(np.median(nearest)),
                            assays_at_least_95pct=sum(v >= .95 for v in nearest),
                            assays_at_least_99pct=sum(v >= .99 for v in nearest))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/family_overlap.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    audit_family_overlap()
