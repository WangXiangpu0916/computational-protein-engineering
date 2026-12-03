"""Extract row-aligned one-hot and frozen ESM-2 features for measured GB1 variants."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import EsmConfig, EsmForMaskedLM, EsmTokenizer


MODEL = Path(__file__).resolve().parents[2] / "raw_data" / "esm2_8M"
AA = "ACDEFGHIKLMNPQRSTVWY"
SITES = (38, 39, 40, 53)  # zero-based GB1 positions
CHUNK = 256


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_archive(path, **arrays):
    # Only publish complete archives so an interrupted write can be retried.
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_samples(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = np.asarray([row["variant"] for row in rows])
    sequences = [row["sequence"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Expected a nonempty table with unique variant IDs")
    background = sequences[0]
    for row, seq in zip(rows, sequences):
        if (len(seq) != 56 or set(seq) - set(AA) or
                "".join(seq[j] for j in SITES) != row["variant"] or
                any(a != b for j, (a, b) in enumerate(zip(seq, background)) if j not in SITES) or
                int(row["distance"]) != sum(a != b for a, b in zip(row["variant"], "VDGV")) or
                not np.isfinite(float(row["fitness"]))):
            raise ValueError(f"Invalid GB1 sequence, distance or measurement for {row['variant']}")
    return ids, sequences


@torch.inference_mode()
def encode_batch(model, tokenizer, sequences, device):
    tokens = tokenizer([" ".join(seq) for seq in sequences], return_tensors="pt",
                       padding=True, return_special_tokens_mask=True)
    residue = tokens["attention_mask"].bool() & ~tokens["special_tokens_mask"].bool()
    expected = [tokenizer.convert_tokens_to_ids(list(seq)) for seq in sequences]
    assert all(ids[mask].tolist() == wanted for ids, mask, wanted in
               zip(tokens["input_ids"], residue, expected))
    states = model.esm(input_ids=tokens["input_ids"].to(device),
                       attention_mask=tokens["attention_mask"].to(device)).last_hidden_state
    keep = residue.to(device).unsqueeze(-1)
    return ((states * keep).sum(1) / keep.sum(1)).cpu().numpy()


def extract(out, kind, ids, sequences, signature, device, batch_size, seed):
    cache_key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    output = out / f"{kind}.npz"
    if output.exists():
        with np.load(output) as z:
            if str(z["cache_key"]) == cache_key:
                assert np.array_equal(z["variant"], ids)
                return json.loads(str(z["audit"]))

    audit = dict(signature=signature, count=len(ids), device=str(device), seconds=0.0)
    if kind == "onehot":
        start = perf_counter()
        table = np.asarray([[AA.index(a) for a in seq] for seq in sequences])
        x = np.eye(len(AA), dtype=np.uint8)[table].reshape(len(ids), -1)
        assert np.array_equal(x.reshape(*table.shape, len(AA)).argmax(2), table)
        audit.update(alphabet=AA, device="cpu", seconds=perf_counter() - start)
    else:
        start = perf_counter()
        config = EsmConfig.from_pretrained(MODEL, local_files_only=True)
        assert (config.hidden_size, config.num_hidden_layers, config.num_attention_heads) == (320, 6, 20)
        tokenizer = EsmTokenizer.from_pretrained(MODEL, local_files_only=True)
        torch.manual_seed(seed)
        if kind == "random":
            model = EsmForMaskedLM(config)
            source = "EsmForMaskedLM(config), seeded constructor"
        else:
            model, loading = EsmForMaskedLM.from_pretrained(
                MODEL, local_files_only=True, output_loading_info=True)
            if any(loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
                raise ValueError(f"Incomplete ESM-2 checkpoint: {loading}")
            source = "EsmForMaskedLM.from_pretrained, local checkpoint"
        embeddings = model.get_input_embeddings().weight.detach().cpu().numpy()
        audit.update(init=source, token_embedding_sha256=hashlib.sha256(embeddings.tobytes()).hexdigest(),
                     model_parameters=sum(p.numel() for p in model.parameters()))
        model.requires_grad_(False).eval().to(device)
        assert not any(p.requires_grad for p in model.parameters()) and not model.training
        audit.update(init_seconds=perf_counter() - start, pooling="last hidden state, residue mean",
                     peak_cuda_allocated_MiB=0, min_batch_setting=batch_size)
        parts = out / f".{kind}-{cache_key[:20]}"
        parts.mkdir(exist_ok=True)
        chunks = []
        x = np.empty((len(ids), 320), dtype=np.float32)
        for first in range(0, len(ids), CHUNK):
            stop = min(first + CHUNK, len(ids))
            part = parts / f"{first}.npz"
            chunks.append(part)
            if not part.exists():
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                pos = first
                while pos < stop:
                    end = min(pos + batch_size, stop)
                    try:
                        x[pos:end] = encode_batch(model, tokenizer, sequences[pos:end], device)
                    except torch.cuda.OutOfMemoryError:
                        if batch_size == 1 or device.type != "cuda":
                            raise
                        batch_size = max(1, batch_size // 2)
                    else:
                        pos = end
                        continue
                    torch.cuda.empty_cache()
                peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
                save_archive(part, X=x[first:stop], variant=ids[first:stop], seconds=perf_counter()-start,
                             peak=peak, batch_size=batch_size, cache_key=cache_key)
            with np.load(part) as z:
                assert str(z["cache_key"]) == cache_key and np.array_equal(z["variant"], ids[first:stop])
                x[first:stop] = z["X"]
                audit["seconds"] += float(z["seconds"])
                audit["peak_cuda_allocated_MiB"] = max(audit["peak_cuda_allocated_MiB"], float(z["peak"]))
                audit["min_batch_setting"] = min(audit["min_batch_setting"], int(z["batch_size"]))
            print(f"{kind}: {stop}/{len(ids)}", flush=True)

    assert np.isfinite(x).all()
    audit.update(shape=list(x.shape), dtype=str(x.dtype))
    save_archive(output, X=x, variant=ids, audit=json.dumps(audit), cache_key=cache_key)
    if kind != "onehot":
        for part in chunks:
            part.unlink(missing_ok=True)
        if parts.exists() and not any(parts.iterdir()):
            parts.rmdir()
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    ids, sequences = read_samples(args.out / "samples.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audit = {}
    ordered_sequences = "\n".join(f"{key}\t{seq}" for key, seq in zip(ids, sequences))
    signature = dict(ordered_sequence_sha256=hashlib.sha256(ordered_sequences.encode()).hexdigest(),
                     script_sha256=sha(Path(__file__)), numpy=np.__version__)
    for kind in ("onehot", "random", "pretrained"):
        if kind == "random":
            signature.update(seed=args.seed, torch=torch.__version__, transformers=transformers.__version__,
                             cuda=torch.version.cuda, hardware=torch.cuda.get_device_name() if
                             device.type == "cuda" else "cpu", batch_size=args.batch_size)
            for filename in ("config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"):
                signature[filename] = sha(MODEL / filename)
        if kind == "pretrained":
            signature["model.safetensors"] = sha(MODEL / "model.safetensors")
        audit[kind] = extract(args.out, kind, ids, sequences, dict(signature, kind=kind),
                              device, args.batch_size, args.seed)
    assert audit["random"]["model_parameters"] == audit["pretrained"]["model_parameters"]
    assert audit["random"]["token_embedding_sha256"] != audit["pretrained"]["token_embedding_sha256"]
    (args.out / "embedding_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
