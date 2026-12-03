"""Audit the three author tables by name and preserve the published activity labels."""
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "raw_data" / "cutinase"
ENCODER = HERE.parent / "extant_mlm"
OUT = HERE / "results"
FIGURES = HERE / "figures"
GROUPS = HERE / "sequence_groups.csv"
sys.path.insert(0, str(ENCODER))
from prepare import AA, fasta

TARGET = "Scaled Average Absorbance  (control subtracted)"
REPS = [f"Scaled Rep {i} A260 nm (a.u.) (control subtracted)" for i in (1, 2, 3)]
RAW_REPS = [key.removeprefix("Scaled ") for key in REPS]
RAW_MEAN = "Average Absorbance (control subtracted)"
PARENT = "55_547"
MUTANT = "55_547_N205C/S252C"
TF = {"Tfcut2_E9LVH9", "Tfcut2_Q47RJ7"}
TOL = Decimal("1e-8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def duplicates(sequences):
    names = defaultdict(list)
    for name, sequence in sequences.items():
        names[sequence].append(name)
    return [group for group in names.values() if len(group) > 1]


def sequence_stats(sequences):
    lengths = list(map(len, sequences.values()))
    return dict(records=len(lengths), distinct_sequences=len(set(sequences.values())),
                min_length=min(lengths), median_length=statistics.median(lengths), max_length=max(lengths),
                length_counts=dict(sorted(Counter(lengths).items())), duplicate_groups=duplicates(sequences),
                symbols="".join(sorted(set("".join(sequences.values())))))


def main():
    OUT.mkdir(exist_ok=True)
    rows = read_csv(RAW / "cutinase_fitness.csv")
    fields = list(rows[0])
    missing = {k: sum(r[k].strip().lower() in {"", "na", "nan", "null", "n/a"} for r in rows) for k in fields}
    assert not any(missing.values())
    assert all(Decimal(r[k]).is_finite() for r in rows for k in fields if k not in {"Sequence", "Name", "Phase"})
    seqs = {r["Name"]: r["Sequence"] for r in rows}
    lab = fasta(RAW / "cutinase_sequences.fasta", aligned=True)
    aln = fasta(RAW / "cutinase_sequences_ALN.fasta", aligned=True)
    ungapped = {name: seq.replace("-", "") for name, seq in aln.items()}
    assert len(rows) == len(seqs) == 196 and seqs.keys() == lab.keys() == aln.keys()
    assert lab == ungapped and len(set(map(len, aln.values()))) == 1
    assert all(seq and set(seq) <= set(AA) for seq in [*seqs.values(), *lab.values()])
    assert {name for name in seqs if seqs[name] != lab[name]} == {PARENT}
    parent = seqs[PARENT]
    assert parent.startswith("M") and len(parent) == len(lab[PARENT]) + 1
    changes = [f"{a}{pos}{b}" for pos, (a, b) in enumerate(zip(parent[1:], lab[PARENT], strict=True), 2) if a != b]
    assert changes == ["N206C", "S253C"] and lab[PARENT] == seqs[MUTANT] == lab[MUTANT]
    assert list(map(set, duplicates(seqs))) == [TF]
    assert {frozenset(g) for g in duplicates(lab)} == {frozenset(TF), frozenset((PARENT, MUTANT))}
    registry = read_csv(GROUPS)
    groups = {seqs[r["representative_name"]]: r["sequence_group_id"] for r in registry}
    assert len(groups) == len(registry) == len(set(groups.values()))
    assert set(groups) == {seq for name, seq in seqs.items() if name != PARENT}
    issues, audit, clean = [], [], []
    errors = []
    for r in rows:
        name, seq = r["Name"], r["Sequence"]
        target = Decimal(r[TARGET])
        scaled_mean = statistics.mean(Decimal(r[k]) for k in REPS)
        error = abs(scaled_mean - target)
        errors.append(error)
        assert error <= TOL
        raw_mean = statistics.mean(Decimal(r[k]) for k in RAW_REPS)
        if abs(raw_mean - Decimal(r[RAW_MEAN])) > TOL:
            issues.append(dict(Name=name, issue="unscaled_mean_disagrees", observed=r[RAW_MEAN],
                               comparison=str(round(raw_mean, 12)), decision="retain published scaled target"))
        if name in (PARENT, MUTANT):
            issues.append(dict(Name=name, issue="FASTA_alias", observed="same FASTA sequence for both names",
                               comparison="CSV parent M + N206/S253; FASTA C205/C252 without leading M",
                               decision="exclude conflicted parent" if name == PARENT else "retain matched mutant"))
        if name in TF:
            issues.append(dict(Name=name, issue="identical_sequence_distinct_activity", observed=r[TARGET],
                               comparison=" | ".join(sorted(TF)), decision="retain both records in one sequence group"))
        audit.append(dict(Name=name, Phase=r["Phase"], csv_length=len(seq), fasta_length=len(lab[name]),
                          aln_columns=len(aln[name]), aln_ungapped_length=len(ungapped[name]),
                          csv_equals_fasta=seq == lab[name], csv_equals_ungapped_aln=seq == ungapped[name],
                          fasta_equals_ungapped_aln=lab[name] == ungapped[name], scaled_target=r[TARGET],
                          scaled_replicate_mean=str(round(scaled_mean, 12)), absolute_difference=float(error),
                          included=name != PARENT))
        if name != PARENT:
            clean.append(dict(Name=name, Phase=r["Phase"], Sequence=seq, sequence_group_id=groups[seq],
                              **{k: r[k] for k in [*RAW_REPS, RAW_MEAN, *REPS, TARGET]}))
    cleaned = {r["Name"]: r["Sequence"] for r in clean}
    assert len(clean) == 195 and len(set(cleaned.values())) == 194
    assert len({r[TARGET] for r in clean if r["Name"] in TF}) == 2
    write_csv("analysis_dataset.csv", clean)
    write_csv("name_audit.csv", audit)
    write_csv("anomalies.csv", issues)
    phases = lambda records: dict(Counter(r["Phase"] for r in records))
    targets = [Decimal(r[TARGET]) for r in clean]
    save_json("data_qc.json", dict(target_column=TARGET, tolerance_absolute=str(TOL),
              maximum_absolute_scaled_mean_error=float(max(errors)), scaled_means_within_tolerance=len(errors),
              missing_by_csv_field=missing, csv=sequence_stats(seqs), fasta=sequence_stats(lab),
              aligned_fasta=sequence_stats(aln), ungapped_alignment=sequence_stats(ungapped),
              cleaned=sequence_stats(cleaned), original_phases=phases(rows), cleaned_phases=phases(clean),
              unique_names=len(seqs), matched_csv_and_fasta=sum(seqs[k] == lab[k] for k in seqs),
              negative_targets_original=sum(Decimal(r[TARGET]) < 0 for r in rows),
              negative_targets_clean=sum(y < 0 for y in targets), cleaned_target_range=[float(min(targets)), float(max(targets))],
              issue_counts=dict(Counter(r["issue"] for r in issues)), parent_substitutions=changes))


if __name__ == "__main__":
    main()
