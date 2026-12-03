"""Run the pinned authors' inference path on CPU and audit what enters pooling."""
import json
import platform
import sys
import tempfile
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from quality_control import OUT, RAW, ROOT, TARGET, digest, read_csv, save_json

COMMIT = "298c67c8ea5153010265893aa9a72f1682f013f5"
SOURCES = {
    "src/Utils.py": "21cd63b34d9f62be6aa3568551ab14086490d9bfc519b50be7f1c693a3432eea",
    "src/DataProc.py": "fb4031617f0f6690a9d945c9ea24a894a520788673c5f7b661f323b2c55eed30",
    "src/LASEModel.py": "8c8a68dc64dd3436577d66a083db63dc4b2755f7942a08b9dd49e90951f9f3bf",
    "dimension_reduction_visualisation.ipynb": "ca694c2e71afd64670e233f6ae768594d7ed2097a2131097a54c43637ee86143",
}
WEIGHTS = RAW / "final_epoch_model.pt"
PARAMS = dict(batch_size=32, hidden_dim=64, num_heads=2, dropout_pr=0.1, num_layers=3)


def check_sources(archive, directory):
    fingerprints = dict(SOURCES)
    with zipfile.ZipFile(archive) as z:
        assert z.comment.decode() == COMMIT
        prefix = z.namelist()[0]
        for member, expected in SOURCES.items():
            data = z.read(prefix + member)
            assert digest(data) == expected
            if member.endswith(".py"):
                (directory / Path(member).name).write_bytes(data)
            else:
                cells = ["".join(c["source"]) for c in json.loads(data)["cells"]]
                assert any(f'df["{TARGET}"]' in c and "seq_ls = df.Sequence.tolist()" in c for c in cells)
                call = next(c for c in cells if "lase_seqs = get_representations(" in c)
                assert "".join(call.split()).endswith('(seq_ls,Path("models/final_epoch_model.pt"),32,64,2,0.1,3,)')
        for member in ("data/cutinase_fitness.csv", "data/cutinase_sequences.fasta",
                       "data/cutinase_sequences_ALN.fasta", "models/final_epoch_model.pt"):
            original = z.read(prefix + member)
            assert original == (RAW / Path(member).name).read_bytes()
            fingerprints[member] = digest(original)
    return fingerprints


@torch.inference_mode()
def verify(sequences, names):
    from DataProc import get_lase_tokenizer
    from LASEModel import ProteinBERT
    from Utils import get_representations, prepare_fasta

    model = ProteinBERT(**{k: v for k, v in PARAMS.items() if k != "batch_size"}).cpu().eval()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    loaded = model.load_state_dict(state, strict=True)
    assert not loaded.missing_keys and not loaded.unexpected_keys
    for key, tensor in model.state_dict().items():
        assert tensor.dtype == state[key].dtype and torch.equal(tensor, state[key])
    tokenizer = get_lase_tokenizer()
    special = {s: tokenizer.convert_tokens_to_ids(s) for s in ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")}
    loader = prepare_fasta(sequences, PARAMS["batch_size"])
    cursor, sep_rows, pads, first_shapes = 0, 0, 0, {}
    pooled = []
    for b in loader:
        ids, mask = b["input_ids"], b["attention_mask"]
        assert mask.dtype == torch.bool and torch.equal(mask, ids == special["[PAD]"])
        probs, hidden, layers = model._forward_pass(ids, mask)
        assert hidden.shape == (*ids.shape, 64) and probs.shape == (*ids.shape, 25) and len(layers) == 3
        assert torch.isfinite(hidden).all() and torch.isfinite(probs).all()
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(ids, dtype=probs.dtype))
        for row, valid in zip(ids, ~mask, strict=True):
            seq = sequences[cursor]
            residues = tokenizer.convert_tokens_to_ids(list(seq))
            assert not set(residues).intersection(special.values())
            observed = row[valid].tolist()
            expected_sep = len(seq) < ids.shape[1]
            assert observed == residues + ([special["[SEP]"]] if expected_sep else [])
            sep_rows += int(expected_sep)
            cursor += 1
        pads += int(mask.sum())
        mean = hidden.masked_fill(mask.unsqueeze(-1), 0).sum(1) / (~mask).sum(1, keepdim=True)
        pooled.append(mean.numpy())
        if not first_shapes:
            first_shapes = dict(tokens=list(ids.shape), probabilities=list(probs.shape), hidden=list(hidden.shape))
    assert cursor == len(sequences) and 0 < sep_rows < cursor and pads > 0
    official = get_representations(sequences, WEIGHTS, device="cpu", **PARAMS)
    assert official.shape == (cursor, 64) and np.isfinite(official).all()
    manual = np.concatenate(pooled)
    np.testing.assert_allclose(official, manual, atol=5e-6, rtol=1e-5)

    # A single longest sequence sheds SEP. A shorter sequence in a mixed-length input keeps it.
    i = min(range(cursor), key=lambda j: len(sequences[j]))
    singleton = get_representations([sequences[i]], WEIGHTS, device="cpu", **PARAMS)[0]
    sep_effect = float(np.max(np.abs(singleton - official[i])))
    assert sep_effect > 1e-5
    probe = next(iter(prepare_fasta([sequences[i], max(sequences, key=len)], 32)))
    ids, mask = probe["input_ids"], probe["attention_mask"]
    h1 = model._forward_pass(ids, mask)[1]
    h2 = model._forward_pass(ids.masked_fill(mask, tokenizer.convert_tokens_to_ids("W")), mask)[1]
    pad_delta = (h1[~mask] - h2[~mask]).abs().max().item()
    assert mask.any() and pad_delta < 1e-5
    return dict(device="cpu", mode="eval + inference_mode", notebook_parameters=PARAMS, strict_load=True,
                state_tensors=len(state), parameters=sum(p.numel() for p in model.parameters()),
                missing_keys=list(loaded.missing_keys), unexpected_keys=list(loaded.unexpected_keys),
                dtype=str(next(model.parameters()).dtype), equal_loaded_tensors=len(state),
                first_batch_shapes=first_shapes, pooled_shape=list(official.shape), all_finite=True,
                vocabulary=tokenizer.get_vocab(), special_ids=special, padded_positions=pads,
                rows_with_unmasked_SEP=sep_rows, rows_without_SEP=cursor-sep_rows,
                rows_with_CLS_UNK_or_MASK=0, mask_is_exactly_PAD=True,
                manual_vs_official_pool_max_abs=float(np.max(np.abs(official - manual))),
                masked_PAD_perturbation_max_abs_at_nonpad=pad_delta,
                singleton_probe=dict(Name=names[i], length=len(sequences[i]),
                                     max_abs_change_vs_dataset=sep_effect))


def main():
    archive = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".venv/task5-cutinase-lase.zip"
    data = read_csv(OUT / "analysis_dataset.csv")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        hashes = check_sources(archive, directory)
        sys.path.insert(0, str(directory))
        result = verify([r["Sequence"] for r in data], [r["Name"] for r in data])
    result.update(upstream_commit=COMMIT, sha256=hashes, python=platform.python_version(),
                  packages={p: version(p) for p in ("torch", "numpy", "transformers", "biopython",
                                                    "pytorch-lightning", "torchmetrics", "scikit-learn", "pandas")})
    save_json("lase_verification.json", result)


if __name__ == "__main__":
    main()
