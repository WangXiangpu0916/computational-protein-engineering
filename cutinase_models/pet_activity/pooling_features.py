"""Project a frozen family encoder onto the published experimental alignment."""
import hashlib
import json
import re

import numpy as np
import pandas as pd
import torch

from prediction_splits import SPACE, read_table
from quality_control import OUT, RAW, ENCODER, fasta
from model import PAD, ProteinEncoder, encode, pad

DEST = OUT / "pooling_ablation"
ANCHOR = "35_442"
PARENTS = (ANCHOR, "55_547")
PREFIXES = {"443_35_":ANCHOR, "AncD3_":ANCHOR, "547_55_":"55_547",
            "AncG4_":"55_547", "55_547_":"55_547"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@torch.inference_mode()
def encode_alignment(aligned, weight):
    model = ProteinEncoder().cpu().eval().requires_grad_(False)
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    seqs = ["".join(row[row != "-"]) for row in aligned]
    unique, inverse = np.unique(seqs,return_inverse=True)
    hidden = []
    for i in range(0,len(unique),8):
        tokens = torch.from_numpy(pad([encode(s) for s in unique[i:i+8]]))
        output = model.encode(tokens)
        for j,seq in enumerate(unique[i:i+8]):
            valid = tokens[j] < PAD
            np.testing.assert_array_equal(tokens[j,valid].numpy(), encode(seq)[1:-1])
            hidden.append(output[j,valid].numpy())
    states = np.zeros((*aligned.shape,256),dtype=np.float32)
    for i,j in enumerate(inverse):
        states[i,aligned[i] != "-"] = hidden[j]
    assert np.isfinite(states).all() and not states[aligned == "-"].any()
    return states


def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    DEST.mkdir(exist_ok=True)
    ds = read_table(OUT / "analysis_dataset.csv")
    ids = ds.Name.to_numpy(dtype=str)
    lab = fasta(RAW/"cutinase_sequences_ALN.fasta",aligned=True)
    aligned = np.array([list(lab[k]) for k in ids])
    assert aligned.shape == (195,267)
    assert [s.replace("-","") for s in map("".join,aligned)] == ds.Sequence.tolist()
    # For the annotated constructs, use the CSV parent with precisely one leading M removed.
    # The named double mutant supplies the alignment coordinates of the second parent, not its residues.
    raw = read_table(RAW/"cutinase_fitness.csv").set_index("Name")
    mature = [raw.at[parent,"Sequence"][1:] for parent in PARENTS]
    assert all(raw.at[p,"Sequence"].startswith("M") for p in PARENTS)
    template = np.array(list(lab["55_547_N205C/S252C"]))
    mature_aln = np.tile(template,(2,1))
    for i,s in enumerate(mature):
        mature_aln[i,template != "-"] = list(s)
    assert "".join(mature_aln[0]) == "-" + lab[ANCHOR][1:]
    assert [(a,i,b) for i,(a,b) in enumerate(zip(mature[1],lab["55_547_N205C/S252C"].replace("-","")),1)
            if a != b] == [("N",205,"C"),("S",252,"C")]

    parent_idx = np.full(len(ds),-1,dtype=int)
    anchor = np.array(list(lab[ANCHOR]))
    audit = []
    for i,(name,row) in enumerate(zip(ids,aligned,strict=True)):
        diffs = np.flatnonzero(row != anchor)
        info = dict(row_0based=i,Name=name,anchor_differences=len(diffs),
                    anchor_columns=" ".join(map(str,diffs+1)),candidate_parent="",declared="",
                    observed="",status="no_explicit_mutation_annotation",verified_columns="")
        for prefix,parent in PREFIXES.items():
            if not name.startswith(prefix):
                continue
            declared = name[len(prefix):].split("/")
            assert all(re.fullmatch(r"[A-Z]\d+[A-Z]",m) for m in declared)
            j = PARENTS.index(parent)
            assert np.array_equal(row=="-", mature_aln[j]=="-")
            seq = ds.Sequence.iloc[i]
            observed = [f"{a}{n}{b}" for n,(a,b) in enumerate(zip(mature[j],seq,strict=True),1) if a!=b]
            match = sorted(declared) == sorted(observed)
            info.update(candidate_parent=parent,declared="/".join(declared),observed="/".join(observed),
                        status="verified" if match else "annotation_disagrees")
            if match:
                parent_idx[i] = j
                info["verified_columns"] = " ".join(map(str,np.flatnonzero(row!=mature_aln[j])+1))
            break
        audit.append(info)
    weight = ENCODER/"results/best.pt"
    inv = read_table(OUT/"embedding_sources.csv")
    assert sha(weight) == inv.loc[inv.path.str.endswith("/best.pt"),"sha256"].item()
    states = encode_alignment(np.vstack([aligned,mature_aln]),weight)
    h = states[:len(ds)]
    with np.load(SPACE/"representations.npz",allow_pickle=False) as saved:
        np.testing.assert_array_equal(ids,saved["sample_ids"])
        pooled = h.sum(1)/np.sum(aligned!="-",axis=1)[:,None]
        max_error = np.abs(pooled-saved["plm_trained"]).max()
        np.testing.assert_allclose(pooled,saved["plm_trained"],atol=2e-5,rtol=1e-5)
    twin = ds[ds.sequence_group_id.duplicated(keep=False)].index.to_numpy()
    np.testing.assert_array_equal(h[twin[0]],h[twin[1]])
    np.savez_compressed(DEST/"residue_states.npz",sample_ids=ids,aligned=aligned.astype("S1"),
                        states=h,parent_names=np.array(PARENTS),parents=states[len(ds):],
                        parent_alignment=mature_aln.astype("S1"),verified_parent=parent_idx)
    audit = pd.DataFrame(audit)
    audit.to_csv(DEST/"mutation_audit.csv",index=False)
    paths = [OUT/"analysis_dataset.csv",RAW/"cutinase_sequences_ALN.fasta",RAW/"cutinase_fitness.csv",weight,
             SPACE/"representations.npz",OUT/"functional_prediction/outer_splits.csv",OUT/"functional_prediction/inner_splits.csv"]
    summary = dict(weights="Family encoder best.pt, epoch 131", cpu_threads=torch.get_num_threads(),
                   anchor=ANCHOR, states_shape=list(h.shape), gap_vector="zero", pooled_vs_saved_max_abs=float(max_error),
                   parent_audit=audit.status.value_counts().to_dict(), verified_by_parent=audit[audit.status=="verified"].candidate_parent.value_counts().to_dict(),
                   input_sha256={p.name:sha(p) for p in paths})
    (DEST/"extraction.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
