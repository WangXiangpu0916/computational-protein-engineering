"""Bidirectional protein encoder and shared tokenization / MLM evaluation."""
import csv
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import AA, HERE, OUT, SEED, fasta

X, PAD, MASK, BOS, EOS = range(20, 25)
CONFIG = dict(seed=SEED, hidden=256, layers=2, heads=4, head_dim=64, ffn=1024,
              max_length=512, vocabulary=list(AA + "X") + ["PAD", "MASK", "BOS", "EOS"],
              output_classes=20, position_embedding="learned", activation="GELU", dropout=.1,
              micro_batch=8, accumulation=2, optimizer="AdamW", peak_lr=.0003, min_lr=.00003,
              warmup_fraction=.05, weight_decay=.01, mask_probability=.15,
              mask_random_keep=[.8,.1,.1], validation_mask_seeds=[43,44,45],
              clip_norm=1., precision="CUDA FP16 AMP", max_epochs=150, patience=15)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(256)
        self.qkv = nn.Linear(256, 3 * 256)
        self.proj = nn.Linear(256, 256)
        self.drop = nn.Dropout(.1)
        self.norm2 = nn.LayerNorm(256)
        self.ffn = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Dropout(.1), nn.Linear(1024, 256))

    def forward(self, h, valid_keys):
        b, n, _ = h.shape
        q, k, v = self.qkv(self.norm1(h)).reshape(b, n, 3, 4, 64).permute(2, 0, 3, 1, 4).unbind(0)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=valid_keys,
                                             dropout_p=.1 if self.training else 0.)
        h = h + self.drop(self.proj(att.transpose(1, 2).reshape(b, n, 256)))
        return h + self.drop(self.ffn(self.norm2(h)))


class ProteinEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(25, 256, padding_idx=PAD)
        self.position = nn.Embedding(512, 256)
        nn.init.normal_(self.token.weight, std=.02)
        nn.init.zeros_(self.token.weight[PAD])
        nn.init.normal_(self.position.weight, std=.02)
        self.drop = nn.Dropout(.1)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.norm = nn.LayerNorm(256)
        self.head = nn.Linear(256, 20)

    def encode(self, tokens):
        h = self.drop(self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device)))
        valid_keys = (tokens != PAD)[:, None, None, :]
        for block in self.blocks:
            h = block(h, valid_keys)
        return self.norm(h)

    def forward(self, tokens):
        return self.head(self.encode(tokens))


def encode(seq):
    if len(seq) + 2 > 512:
        raise ValueError("Sequence with BOS and EOS exceeds positional embedding capacity")
    return np.array([BOS, *[(AA+"X").index(a) for a in seq], EOS], dtype=np.int64)


def load_split():
    sequences = fasta(HERE / "pretraining_sequences.fasta")
    with (OUT / "split.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(sequences) and {r["sequence_id"] for r in rows} == sequences.keys()
    return [[encode(sequences[r["sequence_id"]]) for r in rows if r["split"] == label]
            for label in ("train", "validation")]


def pad(seqs):
    width = 8 * math.ceil(max(map(len, seqs)) / 8)
    batch = np.full((len(seqs), width), PAD, dtype=np.int64)
    for i, seq in enumerate(seqs):
        batch[i, :len(seq)] = seq
    return batch


def corrupt(tokens, rng):
    selected = (tokens < 20) & (rng.random(tokens.shape) < .15)
    action = rng.random(tokens.shape)
    masked = selected & (action < .8)
    random = selected & (action >= .8) & (action < .9)
    inputs = tokens.copy()
    inputs[masked] = MASK
    inputs[random] = rng.integers(20, size=random.sum())
    return inputs, np.where(selected, tokens, -100)


def fixed_masks(validation):
    clean = pad(validation)
    pairs = [corrupt(clean, np.random.default_rng(s)) for s in CONFIG["validation_mask_seeds"]]
    return {k: np.stack(values) for k, values in zip(("inputs", "labels"), zip(*pairs))}


def fixed_batches(masks, device):
    for row_x, row_y in zip(masks["inputs"], masks["labels"], strict=True):
        for i in range(0, len(row_x), 8):
            x, y = row_x[i:i+8], row_y[i:i+8]
            width = math.ceil((x != PAD).sum(1).max() / 8) * 8
            yield torch.tensor(x[:, :width], device=device), torch.tensor(y[:, :width], device=device)


@torch.inference_mode()
def evaluate(model, batches):
    model.eval()
    sums = torch.zeros((2, 3), dtype=torch.float64, device=next(model.parameters()).device)
    for x, y in batches:
        with torch.autocast("cuda", dtype=torch.float16):
            scores = model(x)
        losses = F.cross_entropy(scores.float().transpose(1, 2), y, reduction="none")
        correct = scores.argmax(-1) == y
        for i, mask in enumerate((y >= 0, x == MASK)):
            sums[i] += torch.stack(((losses * mask).sum(), (correct & mask).sum(), mask.sum()))
    return [metrics(*row) for row in sums.tolist()]


def metrics(nll_sum, correct, n):
    loss = nll_sum / n
    return dict(n_targets=int(n), loss=loss, accuracy=correct / n, perplexity=math.exp(loss))
