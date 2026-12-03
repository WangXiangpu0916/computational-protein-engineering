"""Map published cutinase states and assays onto the extant MSA using shared extant sequences."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
from Bio import Align, SeqIO
from Bio.Align import substitution_matrices


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RAW = PROJECT.parent / "raw_data" / "cutinase"
IDS = {10: "10_543", 35: "35_442", 55: "55_547"}
PAIRS = list(combinations(IDS, 2))
AA = "ARNDCQEGHILKMFPSTWYV"
MEAN = "Scaled Average Absorbance  (control subtracted)"
SE = "Scaled SE  (control subtracted)"


def fasta(path):
    return {k: str(v.seq) for k, v in SeqIO.to_dict(SeqIO.parse(path, "fasta")).items()}


def columns(seq):
    return [i for i, aa in enumerate(seq, 1) if aa != "-"]


def coordinate_map(refs, post):
    lab = fasta(RAW / "cutinase_sequences_ALN.fasta")
    extant = fasta(RAW / "extant_alignment.fasta")
    assert len({k.split("_")[1] for k in extant}) == len(extant)
    extant = {k.split("_")[1]: v for k, v in extant.items()}
    lab_cols = columns(lab["35_442"])
    assert columns(lab["10_543"]) == lab_cols and columns(lab["55_547"]) == lab_cols[1:]
    assert all(lab[IDS[t]].replace("-", "") == refs[t] for t in (10, 35))
    engineered = lab[IDS[55]].replace("-", "")
    assert refs[55][0] == "M" and len(refs[55]) == len(engineered) + 1
    assert [(i, a, b) for i, (a, b) in enumerate(zip(refs[55][1:], engineered), 2) if a != b] == [
        (206, "N", "C"), (253, "S", "C")]

    votes = defaultdict(Counter)
    anchors = []
    for name, seq in lab.items():
        acc = name.split("_")[-1]
        if acc not in extant:
            continue
        native = extant[acc].replace("-", "")
        construct = seq.replace("-", "")
        if construct not in (native, "M" + native):
            continue
        offset = len(construct) - len(native)
        anchors.append(name)
        for lab_col, msa_col in zip(columns(seq)[offset:], columns(extant[acc]), strict=True):
            votes[lab_col][msa_col] += 1
    # Independently check placement across every equally optimal published-to-reconstructed alignment.
    aligner = Align.PairwiseAligner(mode="global", substitution_matrix=substitution_matrices.load("BLOSUM62"),
                                    open_gap_score=-10, extend_gap_score=-0.5)
    optimal = defaultdict(set)
    for t, name in IDS.items():
        retained = post[t].query("parsimony_call == 'present'")
        seq = "".join(retained.map_aa)
        for alignment in aligner.align(seq, refs[t]):
            for i, j in alignment.indices.T:
                if j >= 0:
                    optimal[j + 1].add(int(retained.index[i]) if i >= 0 else 0)
    rows = []
    for pos, lab_col in enumerate(lab_cols, 1):
        count = votes[lab_col]
        choices = count.most_common()
        col = None
        status = "unresolved"
        if len(choices) == 1:
            col, status = choices[0][0], "anchor_agreement"
        elif len(choices) > 1 and choices[0][1] > choices[1][1] and optimal[pos] == {choices[0][0]}:
            col, status = choices[0][0], "majority_and_all_optima"
        rows.append(dict(published_pos=pos, assay_aln_col=lab_col, msa_col=col, mapping=status,
                         anchor_votes="|".join(f"{c}:{n}" for c, n in choices),
                         all_optimal_cols="|".join(str(c) if c else "gap" for c in sorted(optimal[pos])),
                         **{f"published_{t}": s[pos - 1] for t, s in refs.items()}))
    mapped = pd.DataFrame(rows).set_index("published_pos").astype({"msa_col": "Int64"})
    assert mapped.msa_col.dropna().is_monotonic_increasing and mapped.msa_col.dropna().is_unique
    print("Anchors:", ", ".join(anchors))
    return mapped, votes


def assay(row):
    reps = [row[f"Scaled Rep {i} A260 nm (a.u.) (control subtracted)"] for i in (1, 2, 3)]
    assert np.isclose(mean(reps), row[MEAN]) and np.isclose(stdev(reps) / 3**.5, row[SE])
    return dict(phase=row.Phase, **{f"scaled_rep_{i}": x for i, x in enumerate(reps, 1)},
                scaled_mean=row[MEAN], scaled_sem=row[SE])


def main():
    data = pd.read_csv(RAW / "cutinase_fitness.csv").set_index("Name")
    assert data.index.is_unique
    refs = {t: data.at[name, "Sequence"] for t, name in IDS.items()}
    post = {t: pd.read_csv(PROJECT / f"tree{t}_asr/site_posteriors.csv").set_index("msa_col") for t in IDS}
    sites = pd.read_csv(PROJECT / "three_tree_comparison/homologous_sites.csv").set_index("msa_col")
    js_cols = [f"js_bits_{a}_{b}" for a, b in PAIRS]
    max_js = sites[js_cols].max(axis=1)
    cutoff = max_js[sites.core_min_map_pp.notna()].quantile(.95)
    mapping, votes = coordinate_map(refs, post)
    mapping.to_csv(HERE / "coordinate_map.csv")
    changes, tests = [], []
    parent = data.loc[IDS[35]]
    assert all(len(s) == len(mapping) for s in refs.values())
    for pos, m in mapping.iterrows():
        types = {t: refs[t][pos - 1] for t in IDS}
        if len(set(types.values())) == 1:
            continue
        for c, support in votes[m.assay_aln_col].most_common():
            site = sites.loc[c]
            selected = pd.notna(m.msa_col) and c == m.msa_col
            row = dict(published_pos=pos, assay_aln_col=m.assay_aln_col, candidate_msa_col=c, mapping=m.mapping,
                       selected=selected, anchor_count=support, site_class=site.site_class,
                       **{f"published_{t}": types[t] for t in IDS},
                       **{f"map_{t}": site[f"state_{t}"] for t in IDS},
                       max_js_bits=max_js[c], high_js_cutoff=cutoff,
                       high_js=bool(max_js[c] >= cutoff) if pd.notna(site.core_min_map_pp) else None)
            for a, b in PAIRS:
                row[f"published_diff_{a}_{b}"] = types[a] != types[b]
                row[f"map_diff_{a}_{b}"] = site[f"state_{a}"] != site[f"state_{b}"]
                row[f"js_bits_{a}_{b}"] = site[f"js_bits_{a}_{b}"]
            changes.append(row)
    for name, row in data[data.index.str.startswith("443_35_")].iterrows():
        mutation = name.split("_")[-1]
        original, alt = mutation[0], mutation[-1]
        pos = int(mutation[1:-1]) + 1
        seq = list(refs[35][1:])
        assert seq[pos - 2] == original
        seq[pos - 2] = alt
        assert "".join(seq) == row.Sequence
        m = mapping.loc[pos]
        for c, count in votes[m.assay_aln_col].most_common():
            site = sites.loc[c]
            record = dict(sample=name, mutation=mutation, published_pos=pos, published_mutation=f"{original}{pos}{alt}",
                          assay_aln_col=m.assay_aln_col, candidate_msa_col=c, mapping=m.mapping,
                          selected=pd.notna(m.msa_col) and c == m.msa_col, anchor_count=count,
                          occupancy=site.occupancy_35, published_variable=len({s[pos-1] for s in refs.values()}) > 1,
                          reconstructed_variable=site.site_class == "substitution", original=original, tested=alt,
                          **assay(row), delta_vs_parent=row[MEAN] - parent[MEAN])
            for t in IDS:
                r = post[t].loc[c]
                pp = r["p_" + alt]
                record.update({f"map_{t}": r.map_aa, f"p_parent_{t}": r["p_" + original],
                               f"p_tested_{t}": pp, f"rank_tested_{t}": 1 + sum(r["p_" + aa] > pp for aa in AA)})
            record["site_ambiguous_35"] = bool(post[35].at[c, "alt_pp"] >= .2)
            tests.append(record)
    changes = pd.DataFrame(changes)
    tests = pd.DataFrame(tests).sort_values(["published_pos", "anchor_count"], ascending=[True, False])
    assert len(mapping) == 261 and tests["sample"].nunique() == 29
    changes.to_csv(HERE / "published_substitutions.csv", index=False)
    tests.to_csv(HERE / "tested_alternates.csv", index=False)
    parents = pd.DataFrame([dict(sample=n, **assay(data.loc[n])) for n in IDS.values()])
    parents.to_csv(HERE / "parent_activity.csv", index=False)
    resolved = tests[tests.selected & (tests.occupancy == "present")]
    rho = resolved.p_tested_35.rank().corr(resolved.delta_vs_parent.rank())
    print(f"95th percentile of max JSD: {cutoff:.8f}; Spearman rho ({len(resolved)} mapped variants): {rho:.4f}")


if __name__ == "__main__":
    main()
