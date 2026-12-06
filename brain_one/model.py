"""BrainOne model - a dense decoder-only transformer.

Components: RMSNorm, RoPE, grouped-query attention (GQA), SwiGLU MLP,
tied input/output embeddings. No MoE, no dropout by default.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BrainOneConfig


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _rope(x, positions, base=10000.0):
    """Rotary position embedding for (S, H, head_dim)."""
    S, H, hd = x.shape
    half = hd // 2
    if half == 0:
        return x
    freqs = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    angles = positions.to(torch.float32)[:, None] * freqs[None, :]
    cos = angles.cos()[:, None, :]
    sin = angles.sin()[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: BrainOneConfig):
        super().__init__()
        self.heads = cfg.heads
        self.hd = cfg.d // cfg.heads
        self.kv_heads = cfg.kv_heads
        self.rope_base = cfg.rope_base
        self.q = nn.Linear(cfg.d, cfg.heads * self.hd, bias=False)
        self.k = nn.Linear(cfg.d, cfg.kv_heads * self.hd, bias=False)
        self.v = nn.Linear(cfg.d, cfg.kv_heads * self.hd, bias=False)
        self.o = nn.Linear(cfg.heads * self.hd, cfg.d, bias=False)
        self._mask = None
        self._mask_len = -1

    def _causal_mask(self, S, device):
        if self._mask is None or self._mask_len != S or self._mask.device != device:
            self._mask = torch.triu(
                torch.ones(S, S, dtype=torch.bool, device=device), diagonal=1
            )
            self._mask_len = S
        return self._mask

    def forward(self, x):
        S = x.shape[0]
        q = self.q(x).view(S, self.heads, self.hd)
        k = self.k(x).view(S, self.kv_heads, self.hd)
        v = self.v(x).view(S, self.kv_heads, self.hd)
        pos = torch.arange(S, device=x.device)
        q = _rope(q, pos, self.rope_base)
        k = _rope(k, pos, self.rope_base)
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        rep = self.heads // self.kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=0)
            v = v.repeat_interleave(rep, dim=0)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.hd)
        scores = scores.masked_fill(self._causal_mask(S, x.device), float("-inf"))
        out = torch.softmax(scores, dim=-1) @ v
        out = out.transpose(0, 1).reshape(S, self.heads * self.hd)
        return self.o(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: BrainOneConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d, cfg.ffn, bias=False)
        self.w3 = nn.Linear(cfg.d, cfg.ffn, bias=False)
        self.w2 = nn.Linear(cfg.ffn, cfg.d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: BrainOneConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d)
        self.mlp = SwiGLU(cfg)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class BrainOne(nn.Module):
    """Dense decoder-only LM. `forward(ids, targets)` returns (logits, loss)."""

    def __init__(self, cfg: BrainOneConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d))
        nn.init.normal_(self.tok_emb, 0.0, 0.02)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.ln_f = RMSNorm(cfg.d)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0.0, 0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids, targets=None):
        idx = torch.as_tensor(ids, dtype=torch.long, device=self.tok_emb.device)
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)
        B, S = idx.shape
        x = self.tok_emb[idx].reshape(B * S, self.cfg.d)
        # run each sequence independently so attention never crosses rows
        outs = []
        for b in range(B):
            h = x[b * S:(b + 1) * S]
            for blk in self.blocks:
                h = blk(h)
            outs.append(self.ln_f(h))
        x = torch.stack(outs, dim=0).reshape(B * S, self.cfg.d)
        logits = (x @ self.tok_emb.T).view(B, S, self.cfg.vocab_size)
        loss = None
        if targets is not None:
            tgt = torch.as_tensor(targets, dtype=torch.long, device=logits.device)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        return logits, loss

    def n_params(self):
        # The output head is the embedding matrix itself (tied), so every
        # parameter is counted exactly once.
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, prompt_ids, n=64, temperature=0.0, top_k=0, stop_ids=None):
        """Greedy by default. Returns new token ids (not including the prompt)."""
        ids = list(prompt_ids)
        out = []
        stop_ids = set(stop_ids or [])
        for _ in range(n):
            logits, _ = self.forward(ids)
            logits = logits[0, -1].float()
            if temperature and temperature > 0:
                logits = logits / temperature
                if top_k and top_k < logits.numel():
                    kth = torch.topk(logits, top_k).values[-1]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            else:
                nxt = int(torch.argmax(logits).item())
            ids.append(nxt)
            out.append(nxt)
            if nxt in stop_ids:
                break
        return out


def build_model(cfg: BrainOneConfig):
    return BrainOne(cfg)
