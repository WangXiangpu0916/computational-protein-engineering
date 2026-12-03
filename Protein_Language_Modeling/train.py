"""Train on CUDA. Resume from the last completed epoch with --resume."""
import argparse
import csv
import hashlib
import json
import math
import platform
import time

import numpy as np
import torch
from torch.nn import functional as F
from model import (AA, BOS, CONFIG, EOS, MASK, PAD, X, ProteinEncoder, corrupt, evaluate,
                   fixed_batches, fixed_masks, load_split, metrics, pad)
from prepare import HERE, OUT, SEED


def replace_after_close(tmp, path):
    # A Windows scanner or reader may briefly hold the destination without delete sharing.
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.1 * 2**attempt)


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    replace_after_close(tmp, path)


def write_history(history):
    path = OUT / "history.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    replace_after_close(tmp, path)


def rate(step, total):
    warm = math.ceil(CONFIG["warmup_fraction"] * total)
    peak, floor = CONFIG["peak_lr"], CONFIG["min_lr"]
    if step <= warm:
        return peak * step / warm
    return floor + .5 * (peak - floor) * (1 + math.cos(math.pi * (step - warm) / (total - warm)))


def preflight(train):
    rng = np.random.default_rng(42)
    test = np.array([[BOS, *range(20), X, EOS, PAD]] * 500)
    x, y = corrupt(test, rng)
    assert np.all(y[test >= 20] == -100) and np.array_equal(y[y >= 0], test[y >= 0])
    assert np.array_equal(test[y < 0], x[y < 0]) and .75 < (x[y >= 0] == MASK).mean() < .85
    model = ProteinEncoder().cuda()
    model.eval()
    example = torch.tensor(pad(train[:2]), device="cuda")
    with torch.no_grad():
        reference = model(example)
        extra = F.pad(example, (0, 8), value=PAD)
        torch.testing.assert_close(reference, model(extra)[:, :example.size(1)], atol=3e-5, rtol=3e-5)
        assert reference.shape == (*example.shape, 20)
    model.train()
    x, y = corrupt(pad(sorted(train, key=len)[-CONFIG["micro_batch"]:]), rng)
    before = model.head.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=.0003)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    with torch.autocast("cuda", dtype=torch.float16):
        scores = model(torch.tensor(x, device="cuda"))
        loss = F.cross_entropy(scores.transpose(1, 2), torch.tensor(y, device="cuda"))
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    scaler.step(opt)
    scaler.update()
    assert torch.isfinite(loss) and not torch.equal(before, model.head.weight)
    return dict(smoke_loss=loss.item(), gradient_norm=norm.item(), padding_invariance="passed",
                max_length_microbatch_tested=int(x.shape[1]), smoke_precision="FP16")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, default=CONFIG["max_epochs"])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA for FP16 AMP")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    train, val = load_split()
    batch = CONFIG["micro_batch"]
    group_size = batch * CONFIG["accumulation"]
    planned = math.ceil(len(train) / group_size) * CONFIG["max_epochs"]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (OUT / "split.csv", HERE / "pretraining_sequences.fasta")}
    config = dict(CONFIG, planned_steps=planned, warmup_steps=math.ceil(.05 * planned),
                  python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), input_sha256=hashes)
    final = OUT / "checkpoint.pt"
    if final.exists() and not args.resume:
        raise FileExistsError("checkpoint.pt exists; use --resume or start in a fresh results directory")
    masks = fixed_masks(val)
    if not args.resume:
        smoke = preflight(train)
        torch.cuda.empty_cache()
        np.savez_compressed(OUT / "validation_masks.npz", **masks)
        (OUT / "preflight.json").write_text(json.dumps(smoke, indent=2) + "\n")
    with np.load(OUT / "validation_masks.npz") as saved:
        assert all(np.array_equal(masks[k], saved[k]) for k in masks)
    validation_batches = list(fixed_batches(masks, "cuda"))
    torch.manual_seed(SEED)
    model = ProteinEncoder().cuda()
    config["parameters"] = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["peak_lr"], weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    history, best, best_epoch, step = [], math.inf, 0, 0
    if args.resume:
        state = torch.load(final, map_location="cuda", weights_only=True)
        assert state["config"] == config
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best, best_epoch, step = (state[k] for k in ("history", "best_loss", "best_epoch", "step"))
        save(state["best_model"], OUT / "best.pt")
        best_model = {k: v.cpu() for k, v in state["best_model"].items()}
        del state
        write_history(history)
    else:
        save(model.state_dict(), OUT / "initial.pt")
        (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for epoch in range(len(history) + 1, min(args.stop_after, CONFIG["max_epochs"]) + 1):
        if epoch - 1 - best_epoch >= CONFIG["patience"]:
            break
        # Epoch-indexed streams reproduce shuffling, dropout and masks across process restarts.
        torch.manual_seed(SEED + 1000 * epoch)
        rng = np.random.default_rng([SEED, epoch])
        lengths = np.array(list(map(len, train)))
        order = np.argsort(lengths + rng.uniform(-45, 45, len(train)))
        groups = [order[i:i+group_size] for i in range(0, len(train), group_size)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        model.train()
        totals = torch.zeros(3, device="cuda", dtype=torch.float64)
        skipped = 0
        first_lr = rate(step+1, planned)
        for g in rng.permutation(len(groups)):
            group = groups[g]
            micro = [corrupt(pad([train[j] for j in group[i:i+batch]]), rng)
                     for i in range(0, len(group), batch)]
            count = sum(np.count_nonzero(y >= 0) for _, y in micro)
            assert count > 0
            optimizer.zero_grad(set_to_none=True)
            lr = rate(step+1, planned)
            optimizer.param_groups[0]["lr"] = lr
            for x, y in micro:
                x = torch.as_tensor(x, device="cuda")
                y = torch.as_tensor(y, device="cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                    nll = F.cross_entropy(logits.transpose(1, 2), y, reduction="sum")
                scaler.scale(nll / count).backward()
                totals += torch.stack((nll.detach(), (logits.detach().argmax(-1) == y).sum(), (y >= 0).sum()))
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["clip_norm"])
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                skipped += 1
            else:
                step += 1
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - start
        train_scores = metrics(*totals.tolist())
        val_scores, mask_scores = evaluate(model, validation_batches)
        elapsed = time.perf_counter() - start
        if not math.isfinite(val_scores["loss"]):
            raise ValueError("Non-finite validation loss")
        row = dict(epoch=epoch, optimizer_step=step, skipped_steps=skipped, lr_first=first_lr, lr_last=lr,
                   train_seconds=train_seconds, epoch_seconds=elapsed,
                   residues_per_train_second=int((lengths-2).sum()) / train_seconds,
                   peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        for label, scores in (("train", train_scores), ("val", val_scores), ("val_mask", mask_scores)):
            row.update({f"{label}_{k}": v for k, v in scores.items()})
        history.append(row)
        if val_scores["loss"] < best:
            best, best_epoch = val_scores["loss"], epoch
            best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save(best_model, OUT / "best.pt")
        save(dict(config=config, history=history, model=model.state_dict(), optimizer=optimizer.state_dict(),
                  scaler=scaler.state_dict(), step=step, best_epoch=best_epoch, best_loss=best,
                  best_model=best_model), final)
        write_history(history)
        print(f"epoch {epoch:3} train {train_scores['loss']:.4f} val {val_scores['loss']:.4f} "
              f"best {best_epoch} time {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
