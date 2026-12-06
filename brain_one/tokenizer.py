"""BrainOne tokenizer - train a byte-level BPE and export `brain_one_vocab.json`.

Uses the `tokenizers` library (Rust) when available; the exported file is the
same hex-token format `bpe_tokenizer.Vocab` already understands, so inference
stays dependency-free.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_VOCAB_SIZE = 8192
DEFAULT_OUT = "brain_one_vocab.json"


def _bytes_to_unicode():
    """GPT-2 byte-level alphabet: byte -> printable unicode char."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def train_tokenizer(corpus_paths, vocab_size=DEFAULT_VOCAB_SIZE, out=DEFAULT_OUT,
                    log=print):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    texts = []
    for p in corpus_paths:
        p = Path(p)
        if p.exists():
            texts.append(p.read_text(encoding="utf-8", errors="replace"))
    if not texts:
        raise SystemExit("no corpus for tokenizer training")

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
    )
    tk.train_from_iterator(texts, trainer=trainer, length=sum(len(t) for t in texts))

    vocab = tk.get_vocab()
    inv = {v: k for k, v in _bytes_to_unicode().items()}
    tokens = [None] * len(vocab)
    for s, i in vocab.items():
        tokens[i] = bytes(inv[c] for c in s).hex()
    Path(out).write_text(json.dumps({"tokens": tokens}), encoding="utf-8")

    # round-trip check through the actual inference Vocab
    from bpe_tokenizer import Vocab, load_tokens
    v = Vocab(load_tokens(out))
    sample = texts[0][:20000]
    decoded = v.decode(v.encode(sample))
    if decoded != sample:
        raise SystemExit("tokenizer round-trip failed")
    n_chars = len(sample)
    n_tokens = len(v.encode(sample))
    log("tokenizer: %d tokens, round-trip OK, %.3f tokens/char on sample"
        % (len(tokens), n_tokens / max(1, n_chars)))
    log("-> %s" % out)
    return out
