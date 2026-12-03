"""Extract sequence features in activity-table order."""
import argparse
import sys
import tempfile
from pathlib import Path
from importlib.metadata import version

import numpy as np
import torch

from quality_control import AA, OUT, RAW, ROOT, TARGET, ENCODER, TF, digest, fasta, read_csv, save_json, write_csv
from lase_pooling import COMMIT, PARAMS, WEIGHTS, check_sources

SUBDIR = Path("representation_space")
SPACE = OUT / SUBDIR
ESM_REV = "08e4846e537177426273712802403f7ba8261b6c"
ESM_SHA256 = "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0"


@torch.inference_mode()
def lase(sequences):
    from DataProc import get_lase_tokenizer
    from LASEModel import ProteinBERT
    from Utils import get_representations

    width = max(map(len, sequences))
    # The upstream call tokenizes the entire list before making batches.
    original = get_representations(sequences, WEIGHTS, device="cpu", **PARAMS)
    model = ProteinBERT(**{k: v for k, v in PARAMS.items() if k != "batch_size"}).cpu().eval()
    model.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location="cpu"), strict=True)
    tokenizer = get_lase_tokenizer()
    vocab = {a: tokenizer.convert_tokens_to_ids(a) for a in AA}
    assert not set(vocab.values()).intersection(tokenizer.all_special_ids)

    def residue_pool(batch, padded_width):
        # Residue 1 occupies column 0, as in the official path after removal of CLS.
        ids = torch.full((len(batch), padded_width), tokenizer.pad_token_id, dtype=torch.long)
        for row, seq in enumerate(batch):
            ids[row, :len(seq)] = torch.tensor([vocab[a] for a in seq])
        pad_mask = ids == tokenizer.pad_token_id
        assert (~pad_mask).sum(1).tolist() == list(map(len, batch))
        hidden = model._forward_pass(ids, pad_mask)[1].numpy()
        mask = np.broadcast_to(pad_mask.numpy()[..., None], hidden.shape)
        return np.ma.array(hidden, mask=mask).mean(axis=1).filled(np.nan)

    batch_size = PARAMS["batch_size"]
    corrected = np.concatenate([residue_pool(sequences[i:i+batch_size], width)
                                for i in range(0, len(sequences), batch_size)])
    for i in (min(range(len(sequences)), key=lambda j: len(sequences[j])), sequences.index(max(sequences, key=len))):
        solo = residue_pool([sequences[i]], len(sequences[i]))[0]
        np.testing.assert_allclose(corrected[i], solo, rtol=1e-5, atol=5e-6)
    longest = np.array([len(s) == width for s in sequences])
    np.testing.assert_allclose(original[longest], corrected[longest], atol=5e-6, rtol=1e-5)
    return original, corrected


@torch.inference_mode()
def esm2(sequences, folder):
    from safetensors import safe_open
    from transformers import EsmForMaskedLM, EsmTokenizer
    sys.path.insert(0, str(ROOT / "fitness_landscapes" / "gb1"))
    from embed import encode_batch, sha

    files = ("model.safetensors", "config.json", "vocab.txt", "special_tokens_map.json", "tokenizer_config.json")
    hashes = {name: sha(folder / name) for name in files}
    if hashes["model.safetensors"] != ESM_SHA256:
        raise ValueError("The ESM-2 weights differ from the official pinned SHA-256.")
    tokenizer = EsmTokenizer.from_pretrained(folder, local_files_only=True)
    model, loading = EsmForMaskedLM.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                                   output_loading_info=True)
    # Earlier Transformers versions serialized this deterministic, now nonpersistent buffer.
    unused = set(loading.get("unexpected_keys", []))
    if unused == {"esm.embeddings.position_ids"}:
        with safe_open(folder / "model.safetensors", framework="pt") as state:
            assert torch.equal(state.get_tensor("esm.embeddings.position_ids"), model.esm.embeddings.position_ids)
    elif unused:
        raise ValueError(f"Unexpected ESM-2 weights: {unused}")
    if any(loading.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"ESM-2 weight mismatch: {loading}")
    assert (model.config.num_hidden_layers, model.config.hidden_size, model.config.num_attention_heads) == (33, 1280, 20)
    assert model.config.position_embedding_type == "rotary"
    device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 3.0*1024**3 else "cpu")
    model.requires_grad_(False).eval().to(device)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    unique, inverse = np.unique(sequences, return_inverse=True)
    batch = 4
    features = np.concatenate([encode_batch(model, tokenizer, unique[i:i+batch], device)
                               for i in range(0, len(unique), batch)])
    assert features.shape == (len(unique), 1280) and np.isfinite(features).all()
    return features[inverse], dict(model="esm2_t33_650M_UR50D", revision=ESM_REV, sha256=hashes,
                device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                dtype=str(next(model.parameters()).dtype), frozen=True, batch_size=batch, unique_sequences=len(unique),
                layer=33, parameters=sum(p.numel() for p in model.parameters()),
                pooling="last hidden state; arithmetic mean over residues only; model-native attention mask",
                loading=loading, packages={p: version(p) for p in ("torch", "transformers", "safetensors")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=ROOT / ".venv/task5-cutinase-lase.zip")
    parser.add_argument("--esm-dir", type=Path, default=ROOT / ".venv/task5-esm2-650m")
    args = parser.parse_args()
    data_path = OUT / "analysis_dataset.csv"
    data = read_csv(data_path)
    names = [r["Name"] for r in data]
    seqs = [r["Sequence"] for r in data]
    assert len(data) == len(set(names)) == 195 and len(set(seqs)) == 194 and "55_547" not in names
    assert len({r["sequence_group_id"] for r in data}) == 194
    alignment = fasta(RAW / "cutinase_sequences_ALN.fasta", aligned=True)
    aligned = [alignment[name] for name in names]
    assert all(len(s) == 267 and s.replace("-", "") == seq for s, seq in zip(aligned, seqs, strict=True))
    assert AA == "ACDEFGHIKLMNPQRSTVWY"
    letters = np.array([list(s) for s in aligned])
    blocks = letters[:, :, None] == np.array(list(AA))
    np.testing.assert_array_equal(blocks.sum(2), letters != "-")
    matrices = {"ohe": blocks.reshape(len(data), -1).astype(np.uint8)}
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with tempfile.TemporaryDirectory() as tmp:
        hashes = check_sources(args.archive, Path(tmp))
        sys.path.insert(0, tmp)
        matrices["lase_original"], matrices["lase_corrected"] = lase(seqs)

    mapping = {r["sample_id"]: r for r in read_csv(OUT / "embedding_row_map.csv") if r["use_for_task5"] == "True"}
    assert set(mapping) == set(names)
    source_rows = [int(mapping[k]["row_0based"]) for k in names]
    source_names = read_csv(ENCODER / "results/embedding_samples.csv")
    for name, seq, i in zip(names, seqs, source_rows, strict=True):
        assert source_names[i]["sample_id"] == name and mapping[name]["actual_input_sequence"] == seq
    inventory = {r["path"]: r["sha256"] for r in read_csv(OUT / "embedding_sources.csv")}
    for label in ("trained", "random"):
        path = ENCODER / f"results/embeddings_{label}.npy"
        fingerprint = digest(path.read_bytes())
        assert fingerprint == inventory[path.relative_to(ROOT).as_posix()]
        hashes[path.relative_to(ROOT).as_posix()] = fingerprint
        matrices["plm_" + label] = np.load(path, allow_pickle=False)[source_rows]

    matrices["esm2_650m"], esm_info = esm2(seqs, args.esm_dir)
    pair = [i for i,k in enumerate(names) if k in TF]
    assert len(pair) == 2 and seqs[pair[0]] == seqs[pair[1]]
    dimensions = dict(ohe=5340, lase_original=64, lase_corrected=64, plm_random=256, plm_trained=256, esm2_650m=1280)
    checks = {}
    for label, x in matrices.items():
        assert x.shape == (195, dimensions[label]) and np.isfinite(x).all()
        np.testing.assert_allclose(x[pair[0]], x[pair[1]], atol=5e-6, rtol=1e-5)
        checks[label] = dict(shape=list(x.shape), dtype=str(x.dtype), nan=int(np.isnan(x).sum()),
                             nonfinite=int((~np.isfinite(x)).sum()), zero_variance=int((x.max(0) == x.min(0)).sum()),
                             tfcut2_pair_exact=bool(np.array_equal(x[pair[0]], x[pair[1]])),
                             tfcut2_max_abs=float(np.max(np.abs(x[pair[0]].astype(float)-x[pair[1]]))))
    SPACE.mkdir(exist_ok=True)
    rows = [dict(row_0based=i, Name=r["Name"], Phase=r["Phase"], sequence_group_id=r["sequence_group_id"],
                 sequence_sha256=digest(seqs[i].encode()), length=len(seqs[i]), activity=r[TARGET],
                 task8_row_0based=source_rows[i]) for i,r in enumerate(data)]
    write_csv(SUBDIR / "samples.csv", rows)
    np.savez_compressed(SPACE / "representations.npz", sample_ids=np.array(names), **matrices)
    save_json(SUBDIR / "extraction_qc.json", dict(analysis_dataset_sha256=digest(data_path.read_bytes()),
              upstream_commit=COMMIT, sources_sha256=hashes, ohe_alphabet=AA, alignment_columns=267, gap="all zero",
              official_global_residue_width=max(map(len,seqs)), batch_size=PARAMS["batch_size"],
              corrected_first_residue_position=0, corrected_singleton_min_max_tests_passed=True,
              duplicate_names=[names[i] for i in pair], matrices=checks, esm2=esm_info))


if __name__ == "__main__":
    main()
