"""Compare independent ASRs in the 753 original alignment columns (all indices one-based)."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from Bio import SeqIO


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ANCESTORS = ("10_543", "35_442", "55_547")
AA = "ARNDCQEGHILKMFPSTWYV"


def write_rows(name, rows):
    with (RESULTS / name).open("w", encoding="ascii", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def js_divergence(p, q):
    """Row-wise Jensen-Shannon divergence in bits; inputs are normalized."""
    middle = (p + q) / 2
    def kl(x):
        ratio = np.divide(x, middle, out=np.ones_like(x), where=x > 0)
        return np.sum(x * np.log2(ratio), axis=1)
    return (kl(p) + kl(q)) / 2


def msa_positions(mask):
    return " ".join(str(i + 1) for i in np.flatnonzero(mask))


def main():
    sites = [{"msa_col": i} for i in range(1, 754)]
    masked, distributions, map_pp, alt_pp = [], [], [], []
    references, fasta = [], []
    with (HERE.parent / "raw_data/cutinase/cutinase_fitness.csv").open(newline="") as handle:
        published = {r["Name"]: r["Sequence"] for r in csv.DictReader(handle)}
    for ancestor in ANCESTORS:
        number = ancestor.split("_")[0]
        folder = RESULTS / f"tree_{number}"
        with (folder / "site_posteriors.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if [int(r["msa_col"]) for r in rows] != list(range(1, 754)):
            raise ValueError(f"Original alignment coordinates are incomplete: {ancestor}")
        calls = [r["map_aa"] if r["parsimony_call"] == "present" else "-" for r in rows]
        aligned = "".join(calls)
        inferred = str(SeqIO.read(folder / f"{ancestor}_reconstructed.fasta", "fasta").seq)
        if aligned.replace("-", "") != inferred:
            raise ValueError(f"MAP plus gap mask differs from the exported sequence: {ancestor}")
        fasta.append(f">{ancestor}_reconstructed\n{aligned}\n")
        masked.append(calls)
        p = np.array([[float(r["p_" + aa]) for aa in AA] for r in rows])
        if not np.allclose(p.sum(axis=1), 1, atol=.0101) or not np.all((p >= 0) & (p <= 1)):
            raise ValueError(f"Invalid amino-acid posterior: {ancestor}")
        distributions.append(p / p.sum(axis=1, keepdims=True))
        map_pp.append([float(r["map_pp"]) for r in rows])
        alt_pp.append([float(r["alt_pp"]) for r in rows])
        for site, r, call in zip(sites, rows, calls):
            site.update({f"state_{number}": call, f"occupancy_{number}": r["parsimony_call"],
                         f"pos_{number}": r["reconstructed_pos"], f"aa_map_{number}": r["map_aa"],
                         f"map_pp_{number}": r["map_pp"], f"alt_aa_{number}": r["alt_aa"],
                         f"alt_pp_{number}": r["alt_pp"]})
        query, ref = (str(r.seq) for r in SeqIO.parse(folder / "comparison.fasta", "fasta"))
        if query.replace("-", "") != inferred or ref.replace("-", "") != published[ancestor]:
            raise ValueError(f"Incorrect reconstruction or published reference: {ancestor}")
        matches = sum(a == b for a, b in zip(query, ref))
        paired = sum(a != "-" and b != "-" for a, b in zip(query, ref))
        references.append(dict(ancestor=ancestor, inferred_aa=len(inferred), published_aa=len(published[ancestor]),
                               matches=matches, substitutions=paired - matches, reconstructed_only=ref.count("-"),
                               published_only=query.count("-"), alignment_cols=len(query),
                               identity_full=round(matches / len(query), 6), identity_paired=round(matches / paired, 6)))
    calls = np.array(masked)
    occupied = calls != "-"
    common = occupied.all(axis=0)
    min_pp = np.min(map_pp, axis=0)
    max_alt = np.max(alt_pp, axis=0)
    n_states = np.array([len(set(col) - {"-"}) for col in calls.T])
    variable = n_states > 1
    # Use nearby common residues, excluding the focal site, to distinguish regional from single-site uncertainty.
    core_cols = np.flatnonzero(common)
    neighborhood = np.full(753, np.nan)
    for index, col in enumerate(core_cols):
        nearby = core_cols[max(0, index - 5):index + 6]
        neighborhood[col] = min_pp[nearby[nearby != col]].mean()
    for i, site in enumerate(sites):
        mixed_gap = 0 < occupied[:, i].sum() < 3
        if mixed_gap:
            kind = "substitution_and_gap" if variable[i] else "gap_difference"
        elif common[i]:
            kind = "substitution" if variable[i] else "same_residue"
        else:
            kind = "all_gap"
        site.update(site_class=kind, core_min_map_pp=min_pp[i] if common[i] else "",
                    core_max_alt_pp=max_alt[i] if common[i] else "",
                    neighbor_mean_min_pp=round(neighborhood[i], 5) if common[i] else "")

    pairwise = []
    for a, b in combinations(range(3), 2):
        both = occupied[a] & occupied[b]
        one = occupied[a] ^ occupied[b]
        sub = both & (calls[a] != calls[b])
        same = both & ~sub
        hamming = int(sub.sum() + one.sum())
        union = int(both.sum() + one.sum())
        js = js_divergence(distributions[a], distributions[b])
        low_pair = np.minimum(map_pp[a], map_pp[b]) < .8
        label = "_".join(ANCESTORS[k].split("_")[0] for k in (a, b))
        for site, value in zip(sites, js):
            site["js_bits_" + label] = round(value, 6)
        pairwise.append(dict(ancestor_a=ANCESTORS[a], ancestor_b=ANCESTORS[b], overlap_cols=int(both.sum()),
                             union_cols=union, matches=int(same.sum()), aa_hamming=int(sub.sum()),
                             single_gap_cols=int(one.sum()), gap_inclusive_hamming=hamming,
                             identity_paired=round(same.sum() / both.sum(), 6),
                             identity_union=round(same.sum() / union, 6),
                             changed_min_pp_below_0_8=int((sub & low_pair).sum()),
                             same_min_pp_below_0_8=int((same & low_pair).sum()),
                             js_mean_paired=round(js[both].mean(), 6), js_mean_same=round(js[same].mean(), 6),
                             js_mean_substitutions=round(js[sub].mean(), 6) if sub.any() else "",
                             substitution_msa_cols=msa_positions(sub), single_gap_msa_cols=msa_positions(one)))

    lower_quartile = np.quantile(neighborhood[common], .25)
    low_masks = {f"min_MAP_below_{c}": min_pp < c for c in (.7, .8, .9)}
    low_masks["max_alternate_at_least_0.2"] = max_alt >= .2
    low_masks["neighbor_mean_bottom_quartile"] = neighborhood <= lower_quartile
    confidence = []
    for rule, low in low_masks.items():
        for group, group_mask in [("variable", common & variable), ("invariant", common & ~variable)]:
            confidence.append(dict(rule=rule, group=group, sites=int(group_mask.sum()),
                                   low_sites=int((group_mask & low).sum()),
                                   low_fraction=round(low[group_mask].mean(), 6),
                                   median_min_map_pp=np.median(min_pp[group_mask]),
                                   median_neighbor_mean=round(np.median(neighborhood[group_mask]), 6)))
    write_rows("published_comparisons.csv", references)
    write_rows("pairwise_distances.csv", pairwise)
    write_rows("homologous_sites.csv", sites)
    write_rows("confidence_summary.csv", confidence)
    (RESULTS / "ancestors_753.fasta").write_text("".join(fasta), encoding="ascii")
    print(f"{common.sum()} common residues; {sum(common & variable)} variable; "
          f"lower quartile of neighboring confidence = {lower_quartile:.5f}")


if __name__ == "__main__":
    main()
