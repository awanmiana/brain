#!/usr/bin/env python3
"""Train a byte-pair-encoding (BPE) tokenizer on the brain corpora.

Writes `brain_vocab.json`: {"tokens": [tokens as hex strings]} — id = index.
Provides `load_tokens()` and the `Vocab` class (`encode`/`decode`).
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

VOCAB_SIZE = 2048
MAX_CORPUS_CHARS = 100_000


def train_bpe(corpus, vocab_size=VOCAB_SIZE, max_chars=MAX_CORPUS_CHARS):
    data = corpus.encode("utf-8", "replace")[:max_chars]
    words = [[(b,) for b in w] for w in re.findall(rb"[^\s]+", data) if w]  # symbols: tuples of ints
    vocab = {bytes([b]): b for b in range(256)}
    while len(vocab) < vocab_size and words:
        pair_counts = Counter()
        for w in words:
            for a, b in zip(w[:-1], w[1:]):
                pair_counts[(a, b)] += 1
        if not pair_counts:
            break
        (a, b), _ = pair_counts.most_common(1)[0]
        tok = bytes(a + b)
        if tok in vocab:
            break
        new_words = []
        for w in words:
            nw = []
            i = 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    nw.append(a + b)
                    i += 2
                else:
                    nw.append(w[i])
                    i += 1
            new_words.append(nw)
        words = new_words
        vocab[tok] = len(vocab)
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    return tokens


def load_tokens(path="brain_vocab.json"):
    return [bytes.fromhex(t) for t in json.loads(Path(path).read_text())["tokens"]]


class Vocab:
    def __init__(self, tokens):
        self.tokens = tokens
        self.id_of = {t: i for i, t in enumerate(tokens)}
        self._max_len = max(len(t) for t in tokens)

    def encode(self, text):
        data = text.encode("utf-8", "replace")
        ids = []
        i, n = 0, len(data)
        while i < n:
            for L in range(min(self._max_len, n - i), 0, -1):
                piece = data[i:i + L]
                if piece in self.id_of:
                    ids.append(self.id_of[piece])
                    i += L
                    break
            else:
                ids.append(self.id_of.get(bytes([data[i]]), 0))
                i += 1
        return ids

    def decode(self, ids):
        return b"".join(self.tokens[i] for i in ids).decode("utf-8", "replace")


def main(out="brain_vocab.json", vocab_size=VOCAB_SIZE):
    from coder_1m_moe import combined_corpus
    corpus = combined_corpus()
    tokens = train_bpe(corpus, vocab_size=vocab_size)
    Path(out).write_text(json.dumps({"tokens": [t.hex() for t in tokens]}) + "\n")
    v = Vocab(tokens)
    print(f"wrote {out}: {len(tokens)} tokens; sample encode('def fizzbuzz(n):') -> {v.encode('def fizzbuzz(n):')[:12]} ...")


if __name__ == "__main__":
    main(*(sys.argv[1:] if len(sys.argv) > 1 else []))
