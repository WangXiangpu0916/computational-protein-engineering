"""Run marginal ASR for the LCC/TfCut2 ancestor on a published cutinase tree."""

import argparse
import csv
import re
import shutil
import subprocess
from io import StringIO
from pathlib import Path

import numpy as np
from Bio import Align, Phylo, SeqIO
from Bio.Align import substitution_matrices


HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "raw_data" / "cutinase"
NODES = {10: 543, 35: 442, 55: 547}
LCC = "sp_G9BY57_PETH_UNKP"
TFCUT2 = "tr_E5BBQ3_E5BBQ3_THEFU"
AA = "ARNDCQEGHILKMFPSTWYV"


def inputs(number=35):
    sequences = SeqIO.to_dict(SeqIO.parse(RAW / "extant_alignment.fasta", "fasta"))
    tree = Phylo.read(HERE.parent / "results" / f"tree_{number}.nwk", "newick")
    tips = tree.get_terminals()
    target = tree.common_ancestor(LCC, TFCUT2)
    if (len(tips) != len(sequences) or {t.name for t in tips} != sequences.keys()
            or len(sequences) != 397 or {len(r) for r in sequences.values()} != {753}
            or target.name.split("/")[0] != f"Node{NODES[number] - 397}"
            or target.count_terminals() != (91 if number == 35 else 97)):
        raise ValueError(f"Unexpected Tree {number} MRCA or alignment")
    return sequences, tree, target


def prepare(work, sequences, number=35):
    work.mkdir(parents=True, exist_ok=True)
    # Numeric Newick tip labels address the PHYLIP rows in their original order.
    tip_id = {name: str(i) for i, name in enumerate(sequences, 1)}
    source = HERE.parent / "results" / f"tree_{number}.nwk"
    newick = re.sub(r"(?<=\))Node[\d./]+", "", source.read_text(encoding="ascii"))
    newick = re.sub(r"(?<=[(,])([^():,]+)(?=:)", lambda m: tip_id[m[1]], newick)
    (work / "tree.nwk").write_text(newick, encoding="ascii")
    with (work / "extant.phy").open("w", encoding="ascii") as handle:
        print(len(sequences), len(next(iter(sequences.values()))), file=handle)
        for name, rec in sequences.items():
            print(f"t{tip_id[name]}  {rec.seq}", file=handle)
    shutil.copyfile(HERE / "codeml.ctl", work / "codeml.ctl")


def gap_costs(tree, target, sequences):
    """Minimum number of binary state changes conditional on the MRCA state."""
    neighbors = {node: list(node.clades) for node in tree.find_clades()}
    for node in tree.find_clades():
        for child in node:
            neighbors[child].append(node)

    def visit(node, parent):
        if node.is_terminal():
            gap = np.array(list(str(sequences[node.name].seq))) == "-"
            return np.array([~gap, gap], dtype=int) * (len(sequences) + 1)
        cost = np.zeros((2, len(next(iter(sequences.values())))), dtype=int)
        for child in neighbors[node]:
            if child is not parent:
                absent, present = visit(child, node)
                cost += np.array([np.minimum(absent, present + 1), np.minimum(present, absent + 1)])
        return cost

    return visit(target, None)


def read_rst(work, sequences, target, number=35):
    probabilities = []
    reported_map = None
    target_number = None
    in_table = False
    names = list(sequences)
    aliases = {f"t{names.index(t.name) + 1}" for t in target.get_terminals()}
    with (work / "rst").open(encoding="ascii") as handle:
        for line in handle:
            if "tree with node labels" in line.lower():
                newick = next(s for s in handle if s.strip())
                labeled = Phylo.read(StringIO(newick), "newick")
                for tip in labeled.get_terminals():
                    tip.name = tip.name.split("_")[-1]
                node = labeled.common_ancestor(f"t{names.index(LCC) + 1}", f"t{names.index(TFCUT2) + 1}")
                if {t.name for t in node.get_terminals()} != aliases:
                    raise ValueError("MRCA descendant sets differ in the input and CodeML trees")
                target_number = int(node.confidence)
                if target_number != NODES[number]:
                    raise ValueError(f"Unexpected CodeML node {target_number}")
            if line.startswith("Prob distribution at node "):
                in_table = line.startswith(f"Prob distribution at node {target_number},")
            elif in_table and ":" in line:
                site = int(line.split()[0])
                probs = {aa: float(p) for aa, p in re.findall(r"([A-Z])\(\s*([\d.]+)\)", line.split(":")[-1])}
                if (site != len(probabilities) + 1 or set(probs) != set(AA)
                        or abs(sum(probs.values()) - 1) > .0101 or not all(0 <= p <= 1 for p in probs.values())):
                    raise ValueError(f"Invalid or unordered posterior at site {site}")
                probabilities.append(probs)
            elif re.match(rf"^node\s+#{target_number}\s+", line, re.I):
                reported_map = "".join(line.split()[2:])
    if len(probabilities) != 753 or reported_map is None or len(reported_map) != 753:
        raise ValueError("Incomplete CodeML marginal reconstruction")
    if any(p[aa] != max(p.values()) for aa, p in zip(reported_map, probabilities)):
        raise ValueError("Reconstructed sequence disagrees with the posterior table")
    return probabilities, reported_map


def compare(work, sequences, tree, target, number=35):
    posterior, states = read_rst(work, sequences, target, number)
    absent, present = gap_costs(tree, target, sequences)
    mask = absent > present
    columns = np.flatnonzero(mask)
    inferred = "".join(states[i] for i in columns)
    # The reference enters only after all residue and gap decisions are final.
    published = SeqIO.to_dict(SeqIO.parse(RAW / "cutinase_sequences.fasta", "fasta"))
    ancestor = f"{number}_{NODES[number]}"
    # The 55_547 FASTA duplicates the engineered disulfide mutant (paper Fig. 2).
    with (RAW / "cutinase_fitness.csv").open(newline="", encoding="utf-8") as handle:
        ref, = (r["Sequence"] for r in csv.DictReader(handle) if r["Name"] == ancestor)
    prefix = {10: "543_10_", 35: "443_35_", 55: "547_55_"}[number]
    alternates = {}
    for name, rec in published.items():
        if name.startswith(prefix):
            # These experimentally tested alternate constructs omit the reference's initial M.
            diffs = [(i, a, b) for i, (a, b) in enumerate(zip(ref[1:], str(rec.seq)), 1) if a != b]
            if len(rec) != len(ref) - 1 or len(diffs) != 1:
                raise ValueError(f"Unexpected alternate construct: {name}")
            i, a, b = diffs[0]
            if name != f"{prefix}{a}{i}{b}" or i in alternates:
                raise ValueError(f"Alternate-site numbering mismatch: {name}")
            alternates[i] = b  # zero-based index into the full published reference
    aligner = Align.PairwiseAligner(mode="global", substitution_matrix=substitution_matrices.load("BLOSUM62"),
                                    open_gap_score=-10, extend_gap_score=-0.5)
    alignment = aligner.align(inferred, ref)[0]
    positions = {i: j for i, j in alignment.indices.T if i >= 0 and j >= 0}
    out = HERE.parent / f"tree{number}_asr"
    out.mkdir(exist_ok=True)
    (out / f"{ancestor}_reconstructed.fasta").write_text(f">{ancestor}_reconstructed\n{inferred}\n", encoding="ascii")
    (out / "comparison.fasta").write_text(
        f">{ancestor}_reconstructed\n{alignment[0]}\n>{ancestor}_published\n{alignment[1]}\n", encoding="ascii")
    with (out / "site_posteriors.csv").open("w", encoding="ascii", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["msa_col", "gap_cost", "presence_cost", "parsimony_call", "reconstructed_pos",
                         "published_pos", "published_aa", "map_aa", "map_pp", "alt_aa", "alt_pp",
                         "alt_pp_ge_0.2", "published_tested_alternate", *("p_" + aa for aa in AA)])
        pos = 0
        for i, (p, aa) in enumerate(zip(posterior, states)):
            alt = max((a for a in AA if a != aa), key=p.get)
            call = "present" if mask[i] else "gap" if absent[i] < present[i] else "tie"
            ref_pos = positions.get(pos) if mask[i] else None
            writer.writerow([i + 1, absent[i], present[i], call, pos + 1 if mask[i] else "",
                             ref_pos + 1 if ref_pos is not None else "", ref[ref_pos] if ref_pos is not None else "",
                             aa, p[aa], alt, p[alt], int(p[alt] >= .2), alternates.get(ref_pos, ""),
                             *(p[a] for a in AA)])
            pos += int(mask[i])
    print(f"{len(posterior)} columns; reconstructed {len(inferred)} aa; published {len(ref)} aa")
    print(alignment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="working directory for large PAML intermediate files")
    parser.add_argument("codeml", type=Path)
    parser.add_argument("lg", type=Path, help="PAML dat/lg.dat")
    parser.add_argument("--tree", type=int, choices=NODES, default=35)
    args = parser.parse_args()
    sequences, tree, target = inputs(args.tree)
    prepare(args.work, sequences, args.tree)
    shutil.copyfile(args.lg, args.work / "lg.dat")
    with (args.work / "console.txt").open("w") as log:
        subprocess.run([args.codeml.resolve(), "codeml.ctl"], cwd=args.work, stdout=log,
                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=True)
    compare(args.work, sequences, tree, target, args.tree)
