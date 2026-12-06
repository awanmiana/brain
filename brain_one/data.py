"""Data loading for BrainOne.

- raw text corpora (code / English) -> token stream -> (x, y) batches
- verified JSONL records (prompt/solution/tests) -> SFT text
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from bpe_tokenizer import Vocab, load_tokens

from .config import VOCAB_PATH


def read_texts(paths):
    chunks = []
    for p in paths:
        p = Path(p)
        if p.exists():
            chunks.append(p.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(chunks)


def mix_texts(weighted_paths):
    """weighted_paths: list of (path, weight). Weight = relative repeats."""
    chunks = []
    for p, w in weighted_paths:
        txt = read_texts([p])
        if txt:
            chunks.extend([txt] * max(1, int(round(w))))
    return "\n\n".join(chunks)


def jsonl_to_text(path):
    """Format verified records as prompt -> solution training text."""
    out = []
    p = Path(path)
    if not p.exists():
        return ""
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        prompt = rec.get("prompt", "")
        sol = rec.get("solution", "")
        out.append(prompt.rstrip() + "\n" + sol.rstrip() + "\n\n")
    return "".join(out)


class TokenData:
    def __init__(self, text, vocab=None, val_frac=0.05, min_val=256, val_text=None):
        self.vocab = vocab or Vocab(load_tokens(VOCAB_PATH))
        ids = self.vocab.encode(text)
        if len(ids) < 64:
            raise SystemExit("corpus too small: %d tokens" % len(ids))
        if val_text:
            self.train = ids
            self.val = self.vocab.encode(val_text)
            if len(self.val) < 32:
                raise SystemExit("validation corpus too small: %d tokens" % len(self.val))
            return
        n_val = max(min_val, int(len(ids) * val_frac))
        n_val = min(n_val, max(32, len(ids) // 4))
        self.train = ids[:-n_val]
        self.val = ids[-n_val:]

    def get_batch(self, batch, seq, split="train", rng=None, device="cpu"):
        rng = rng or random
        ids = self.train if split == "train" else self.val
        xs, ys = [], []
        for _ in range(batch):
            p = rng.randrange(0, max(1, len(ids) - seq - 1))
            chunk = ids[p:p + seq + 1]
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        x = torch.tensor(xs, dtype=torch.long, device=device)
        y = torch.tensor(ys, dtype=torch.long, device=device)
        return x, y
