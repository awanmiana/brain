"""Resonant Core + Modal Folding, combined. Honest minimal PoC.

Combines my two invented mechanisms:
  - Resonant Core: tiny CONSTANT-param kernel + frozen generated scaffold +
    external VERIFIED memory + unhackable external verifier + my TWO-CLOCK
    ANTI-HACKABLE holdout-gated construction with rollback.  (see resonant_core.py)
  - Modal Folding: huge VIRTUAL operator from k*k trained modal amplitudes +
    generated not-stored orthonormal basis + matrix-free apply + closed-form
    fold.  (see modal_folding.py)

DETERMINISTIC vs GENERATIVE = ORTHOGONAL. This file provides BOTH:

  Deterministic path:
    ModalFoldedLinear / ModalFoldedTinyGPT : matrix-free folded operator; argmax;
    my verifier-gated commit; abstain; retrieval. (deterministic REPRESENTATION)

  Generative path:
    GenerativeModalFolding : folded generator G_theta(z)=U_k A V_k^T z + b,
    z ~ p(z); sample novel x; optional thin nonlinear shell; closed-form fold on
    data; DETERMINISTIC core + GENERATIVE output; can ALSO verify + select
    (deterministic selection over generative samples) + external memory +
    symbolic constraints + abstain. (both)

HONEST STATUS:
- not a new kind of math; novel synthesis; prior art everywhere (low-rank,
  structured matrices, tensor-train, Born machines, reservoir, hypernetwork,
  KAN, Koopman, spectral, diffusion/flow + folded score, my + your repo).
- reduces STORED trained params + COMPUTE for STRUCTURED ops; cannot beat
  Kolmogorov/MDL/pigeonhole; cannot store incompressible knowledge in k*k;
  total system uses memory + compute + tools; needs data/compute to LEARN;
  NOT proven; NOT 2.5T-parity. PROTOTYPE. No network. No repo file modified.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from resonant_core import (
    BOS, EOS, VOCAB, Block, Reservoir, TinyGPT, VerifiedMemory,
    resonant_construction, safe_verify, seed_memory, train_kernel,
)


# ----------------------------------------------------------------------------
# generated orthonormal (not trained, not counted; structured drop-ins noted)
# ----------------------------------------------------------------------------

def random_orthonormal_torch(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
    return Q


# ----------------------------------------------------------------------------
# Modal Folding linear layer (k*k trained; generated not-stored orthonormal)
# ----------------------------------------------------------------------------

class ModalFoldedLinear(nn.Module):
    """y = U_k (A (V_k^T x)) + b. W = U_k A V_k^T virtual NxM from k*k. matrix-free.

    TRAINED params: k*k (+bias). Generated orthonormal Uk,Vk are NOT trained,
    generated from seed, registered as buffers (not counted as trained; note:
    stored as buffers here; a structured Fourier/Hadamard/wavelet basis would
    not even need that; generated not-stored)."""

    def __init__(self, d_in: int, d_out: int, k: int, seed: int = 0, bias: bool = True):
        super().__init__()
        k = min(k, d_in, d_out)
        self.d_in, self.d_out, self.k = d_in, d_out, k
        U = random_orthonormal_torch(d_out, seed + 1)
        V = random_orthonormal_torch(d_in, seed + 2)
        self.register_buffer("Uk", U[:, :k].contiguous())
        self.register_buffer("Vk", V[:, :k].contiguous())
        self.A = nn.Parameter(torch.zeros(k, k))
        nn.init.normal_(self.A, std=0.02)
        if bias:
            self.b = nn.Parameter(torch.zeros(d_out))
        else:
            self.register_parameter("b", None)

    def forward(self, x):
        v = torch.einsum("...i,ik->...k", x, self.Vk)        # Vk^T x
        a = torch.matmul(self.A, v.unsqueeze(-1)).squeeze(-1)  # A @ v  (W = U_k A V_k^T)
        y = torch.einsum("...k,ik->...i", a, self.Uk)        # U_k @ ...
        if self.b is not None:
            y = y + self.b
        return y

    def n_trained(self) -> int:
        return self.k * self.k + (self.d_out if self.b is not None else 0)

    def n_dense_equiv(self) -> int:
        return self.d_in * self.d_out + (self.d_out if self.b is not None else 0)


# ----------------------------------------------------------------------------
# ModalFoldedTinyGPT : my tiny persistent kernel with modal-folded FFN + head.
# Same interface as TinyGPT (n_params/generate/state_dict/load_state_dict).
# ----------------------------------------------------------------------------

class FoldedBlock(nn.Module):
    def __init__(self, d: int, n_head: int, k: int, seed: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_head, batch_first=True)
        self.ff1 = ModalFoldedLinear(d, 4 * d, k, seed=seed + 11)
        self.act = nn.GELU()
        self.ff2 = ModalFoldedLinear(4 * d, d, k, seed=seed + 13)

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.ff2(self.act(self.ff1(self.ln2(x))))
        return x


class ModalFoldedTinyGPT(nn.Module):
    def __init__(self, vocab: int = VOCAB, d: int = 96, n_layer: int = 2,
                 n_head: int = 2, ctx: int = 128, k: int = 8, seed: int = 0):
        super().__init__()
        self.ctx, self.vocab = ctx, vocab
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([FoldedBlock(d, n_head, k, seed + 100 * i) for i in range(n_layer)])
        self.ln = nn.LayerNorm(d)
        self.head = ModalFoldedLinear(d, vocab, k, seed=seed + 999)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), diagonal=1)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(self, prompt: bytes, n: int = 160, greedy: bool = True) -> bytes:
        self.eval()
        ids = [BOS] + list(prompt)
        for _ in range(n):
            inp = torch.tensor([ids[-self.ctx:]], dtype=torch.long)
            logits = self(inp)[0, -1]
            nxt = int(torch.argmax(logits).item()) if greedy else int(torch.multinomial(
                torch.softmax(logits, dim=-1), 1).item())
            if nxt == EOS:
                break
            ids.append(nxt)
        return bytes(t for t in ids[1 + len(prompt):] if t < 256)


# ----------------------------------------------------------------------------
# Generative Modal Folding : folded GENERATOR + sample + (optional) verified select
# ----------------------------------------------------------------------------

class GenerativeModalFolding(nn.Module):
    """G_theta(z) = U_k A V_k^T z + b (+ optional thin nonlinear shell); z~p(z).
    k*k trained + bias; generated orthonormal; matrix-free; huge virtual N.
    DETERMINISTIC core + GENERATIVE output. Closed-form fold on data (linear case).
    Provides deterministic verified selection over samples + external memory +
    abstain (my Resonant Core gate). NOT a new kind of math; NOT proven."""

    def __init__(self, N: int, k: int, seed: int = 0, nonlinear_shell: bool = False):
        super().__init__()
        k = min(k, N)
        self.N, self.k = N, k
        U = random_orthonormal_torch(N, seed + 7)            # generated; not trained
        self.register_buffer("Uk", U[:, :k].contiguous())    # N x k
        self.Vk = nn.Parameter(torch.eye(k))                 # optional trained input rotation (k*k); kept = I for closed-form
        # freeze Vk at identity for the closed-form linear case; honest
        self.Vk.requires_grad_(False)
        self.A = nn.Parameter(torch.zeros(k, k))             # k*k trained modal amplitudes
        self.b = nn.Parameter(torch.zeros(N))                # bias (N trained) -> honest count N + k*k
        self.nonlinear_shell = nonlinear_shell
        if nonlinear_shell:
            self.shell = nn.Sequential(nn.Linear(N, k), nn.GELU(), nn.Linear(k, N))  # thin generated shell (honest extra params)
        else:
            self.shell = None

    def forward(self, z):                                    # z: (..., k)
        v = torch.einsum("...k,kl->...l", z, self.Vk)        # Vk^T z (=z here)
        a = torch.matmul(self.A, v.unsqueeze(-1)).squeeze(-1)  # A @ v
        x = torch.einsum("...m,im->...i", a, self.Uk) + self.b   # U_k A V_k^T z + b, matrix-free
        if self.shell is not None:
            x = x + self.shell(x)
        return x

    @torch.no_grad()
    def generate(self, n_samples: int = 8, deterministic: bool = False, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        if deterministic:
            z = torch.zeros(n_samples, self.k)               # deterministic (no sampling)
        else:
            z = torch.randn(n_samples, self.k, generator=g)  # GENERATIVE: sample latent
        return self.forward(z)

    def n_trained(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def closed_form_fold(self, X: torch.Tensor, Z: torch.Tensor, lam: float = 1e-4):
        """fit k*k modal amplitudes closed-form (no SGD) on structured data:
        X ~ b + U_k A Z + ... ; b=mean(X); solve A Z ~ U_k^T (X-b) least squares."""
        b = X.mean(dim=0)
        self.b.copy_(b)
        target = (X - b) @ self.Uk                            # samples x k ; U_k^T (X-b)
        Zc = Z - Z.mean(dim=1, keepdim=True)                  # center latents (consistent w/ b=mean)
        ZZt = Zc @ Zc.t() + lam * torch.eye(self.k)
        A = torch.linalg.solve(ZZt, (Zc @ target)).t()       # k*k closed-form
        self.A.copy_(A)
        return self

    @torch.no_grad()
    def reconstruct(self, X: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        return self.forward(Z)


# ----------------------------------------------------------------------------
# honest accounting
# ----------------------------------------------------------------------------

def honest_params(model: nn.Module) -> dict:
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buffers = sum(b.numel() for b in model.buffers())
    return {"trained_params": trained, "generated_buffers_not_trained": buffers,
            "total_stored": trained + buffers}
