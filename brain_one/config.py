"""BrainOne configuration and parameter presets.

Dense decoder only. At this scale (millions) a dense model beats an MoE:
every parameter receives gradient on every token, there is no router to
collapse, and there is nothing to load-balance.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BrainOneConfig:
    vocab_size: int = 2048
    d: int = 512
    layers: int = 10
    heads: int = 8
    kv_heads: int = 4
    ffn: int = 1408
    max_seq: int = 1024
    rope_base: float = 10000.0
    tie_embeddings: bool = True
    seed: int = 20261206

    def to_dict(self):
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d):
        fields = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**fields)


# Presets measured by `python -m brain_one params`:
#   b1-11m  ~ 10.5M trained parameters (edge / smoke)
#   b1-30m  ~ 30.5M trained parameters (the default first target)
#   b1-33m  ~ 33.5M trained parameters (the cap)
PRESETS = {
    "b1-11m": BrainOneConfig(d=384, layers=6, heads=6, kv_heads=3, ffn=1024, max_seq=512),
    "b1-30m": BrainOneConfig(d=512, layers=10, heads=8, kv_heads=4, ffn=1408, max_seq=1024),
    "b1-33m": BrainOneConfig(d=512, layers=11, heads=8, kv_heads=4, ffn=1408, max_seq=1024),
}

DEFAULT_PRESET = "b1-30m"
VOCAB_PATH = "brain_one_vocab.json"
