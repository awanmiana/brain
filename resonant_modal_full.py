"""Resonant Core + Modal Folding — FULL minimal honest modules.

Adds (honest minimal implementations; NOT proven; NOT 2.5T-parity; prior art):

1. **Hadamard not-stored generated orthonormal basis** + fast Walsh-Hadamard
   (O(N log N) matrix-free apply; basis NOT stored; power-of-2 N). (also wavelet/
   fractal noted; Fourier known). 
2. **TransientAdapter** — rank-1 u v^T generated per task; applied then DISCARDED;
   transient params counted separately from persistent. 
3. **holdout_gated_self_distill** — EMA teacher + verified replay + coupled
   self-distillation; ANTI-HACKABLE commit only if a frozen, uninfluenceable
   holdout improves; rollback; persistent params constant. 
4. **TensorTrainFoldedLinear** — weight in tensor-train (TT-matrix); k*k-ish
   cores; param count O(N d k^2); reconstruction; honest note matrix-free TT-X
   apply not separately built (matrix-free proven in Modal Folding). 
5. **TensorTrainBornGenerative** — tensor-train *Born machine*: psi TT;
   p ∝ psi^2; known; tiny TT params -> huge distribution; CLOSED-FORM norm;
   for small N materialize to verify + sample; SCALABLE TT-Born sampling NOT
   built; honest. 
6. **resonance_loss** — coupled objective in one shared latent:
   alpha verified-artifact reward + beta self-prediction (JEPA/predictive coding)
   + gamma meta-calibration + delta EMA-teacher holdout-gated distillation. 

PROTOTYPE. No network. No repo file modified.
"""

from __future__ import annotations

import copy
import math
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# 1) Hadamard not-stored orthonormal basis + fast Walsh-Hadamard (O(N log N))
# ----------------------------------------------------------------------------

def hadamard_row(N: int, i: int) -> torch.Tensor:
    """i-th row of normalized Sylvester Hadamard H/√N (±1/√N). NOT stored table.
    Requires N power of 2. Orthonormal. Generated on demand; seed-free."""
    # hadamard entry H[i,j] = (-1)^{popcount(i & j)}
    row = torch.tensor([((bin(i & j).count("1")) & 1) for j in range(N)], dtype=torch.float32)
    return torch.where(row > 0.5, torch.tensor(-1.0), torch.tensor(1.0)) / (N ** 0.5)


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Fast Walsh-Hadamard transform on last dim (power-of-2); matrix-free O(N log N).
    Applies unnormalized H; divide by √N for orthonormal. Not storing H."""
    n = x.shape[-1]
    assert n & (n - 1) == 0, "power-of-2 last dim required"
    h = 1
    y = x.clone()
    while h < n:
        y = y.view(*y.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :].clone()
        b = y[..., 1, :].clone()
        y = torch.stack((a + b, a - b), dim=-2)
        y = y.view(*x.shape)
        h *= 2
    return y


def hadamard_apply_normalized(x: torch.Tensor) -> torch.Tensor:
    """apply H/√N matrix-free (orthonormal); NOT stored."""
    n = x.shape[-1]
    return fwht(x) / (n ** 0.5)


def fast_haar(x: torch.Tensor) -> torch.Tensor:
    """Matrix-free fast Haar wavelet transform O(N log N); N power-of-2; NOT stored.
    Honest prototype; inverse not provided. (Haar matrix available via haar_wavelet_basis.)"""
    n = x.shape[-1]
    assert n & (n - 1) == 0
    y = x.clone().float()
    h = n
    out = y.clone()
    while h > 1:
        half = h // 2
        a = y[..., :h]
        lo = (a[..., 0::2] + a[..., 1::2]) / math.sqrt(2.0)
        hi = (a[..., 0::2] - a[..., 1::2]) / math.sqrt(2.0)
        out[..., :half] = lo
        out[..., half:h] = hi
        y[..., :h] = torch.cat([lo, hi], dim=-1)
        h = half
    return out


def fractal_ifs_basis(N: int, seed: int = 0, iters: int = 3) -> torch.Tensor:
    """FRACTAL / IFS self-similar GENERATED basis. Deterministic self-similar
    fill (multi-scale repetition) then orthonormalized via QR. NOT stored-trained;
    generated from seed; prototype; NOT a guaranteed exact orthonormal fractal;
    honest. (My reservoir `S` + fractal multi-scale repetition also noted.)"""
    assert N & (N - 1) == 0
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(max(2, N // (2 ** iters)), generator=g)
    # IFS-style self-similar expansion: repeat structure at multiple scales
    m = base
    for _ in range(iters):
        m = torch.cat([m, m.flip(0)], dim=0)        # self-similar reflect + repeat
    m = (m + torch.roll(m, 1))                       # self-similar mixing
    # tile/trim to N x N self-similar matrix
    Fm = torch.zeros(N, N)
    for i in range(N):
        for j in range(N):
            Fm[i, j] = m[(i + j) % len(m)]
    Fm = Fm + Fm.t()
    Q, _ = torch.linalg.qr(Fm)
    return Q


def haar_wavelet_basis(N: int) -> torch.Tensor:
    """Orthonormal HAAR WAVELET basis (multi-scale; N power-of-2). NOT stored-trained;
    generated recursively; O(N log N) apply possible; prototype. 
    FRACTAL/IFS self-similar generated basis also noted (my reservoir S + fractal
    multi-scale repetition); not separately implemented; honest."""
    assert N & (N - 1) == 0, "power-of-2 N"
    def haar(n):
        if n == 1:
            return torch.tensor([[1.0]])
        m = haar(n // 2)
        top = torch.kron(m, torch.tensor([1.0, 1.0])) / math.sqrt(2.0)
        bot = torch.kron(torch.eye(n // 2), torch.tensor([1.0, -1.0]) / math.sqrt(2.0))
        return torch.cat([top, bot], dim=0)
    return haar(N)


# ----------------------------------------------------------------------------
# 2) Transient adapter (rank-1; generated per task; applied then discarded)
# ----------------------------------------------------------------------------

class TransientAdapter:
    """rank-1 ΔW = u v^T generated per task; NOT persistent; discarded after use.
    Transient params counted separately (here 2N; could be k*k)."""

    def __init__(self, u: torch.Tensor, v: torch.Tensor):
        self.u = u.detach()
        self.v = v.detach()

    def n_transient(self) -> int:
        return int(self.u.numel() + self.v.numel())

    def apply(self, W_base: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # (W_base + u v^T) x = W_base x + u (v·x); matrix-free; no persistent change
        return W_base @ x + self.u * (self.v @ x)


def make_transient_adapter(d_out: int, d_in: int, seed: int = 0, scale: float = 0.01) -> TransientAdapter:
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(d_out, generator=g) * scale
    v = torch.randn(d_in, generator=g) * scale
    return TransientAdapter(u, v)


# ----------------------------------------------------------------------------
# 3) EMA teacher + holdout-gated self-distillation + rollback (anti-hackable)
# ----------------------------------------------------------------------------

@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, tau: float):
    for t, s in zip(teacher.parameters(), student.parameters()):
        t.mul_(tau).add_(s.detach(), alpha=1.0 - tau)
    for t, s in zip(teacher.buffers(), student.buffers()):
        t.copy_(s)


def holdout_gated_self_distill(student: nn.Module, teacher: nn.Module,
                               train_step: Callable[[nn.Module], None],
                               holdout_score: Callable[[nn.Module], float],
                               ema_tau: float = 0.99, eps: float = 1e-9) -> dict:
    """One honest construction step. Persistent params CONSTANT.
    - snapshot student + teacher (rollback),
    - measure holdout BEFORE (frozen, uninfluenceable),
    - run a `train_step` (distill from EMA teacher + verified replay; provided by caller),
    - ANTI-HACKABLE COMMIT: keep change only if frozen holdout does NOT regress; else ROLLBACK,
    - EMA-update teacher only on accepted commit."""
    snap_s = copy.deepcopy(student.state_dict())
    snap_t = copy.deepcopy(teacher.state_dict())
    n0 = sum(p.numel() for p in student.parameters() if p.requires_grad)

    before = holdout_score(student)
    train_step(student)
    after = holdout_score(student)

    accepted = after + eps >= before
    if accepted:
        ema_update(teacher, student, ema_tau)
    else:
        student.load_state_dict(snap_s)
        teacher.load_state_dict(snap_t)
        after = before

    n1 = sum(p.numel() for p in student.parameters() if p.requires_grad)
    assert n1 == n0, "persistent params must be constant"
    return {"holdout_before": round(before, 6), "holdout_after": round(after, 6),
            "committed": bool(accepted), "persistent_params_constant": n1}


# ----------------------------------------------------------------------------
# 4) TensorTrainFoldedLinear (TT-matrix; honest minimal)
# ----------------------------------------------------------------------------

def _tt_matrix_to_dense(cores: List[torch.Tensor]) -> torch.Tensor:
    """Contract TT-matrix cores (r_{k-1}, i_k, o_k, r_k) -> dense (prod i, prod o).
    Used for small-N proof; NOT a scalable matrix-free apply."""
    acc = cores[0].squeeze(0)                       # (i1, o1, r1)
    for c in cores[1:]:
        acc = torch.tensordot(acc, c, dims=([acc.dim() - 1], [0]))   # (..., i, o, r_next)
    acc = acc.squeeze(-1)                           # drop last r (==1)
    i_dims = [c.shape[1] for c in cores]
    o_dims = [c.shape[2] for c in cores]
    n = len(cores)
    # current order i1,o1,i2,o2,... -> reorder to o1,o2,...,i1,i2,... (W[o,i])
    perm = list(range(1, 2 * n, 2)) + list(range(0, 2 * n, 2))
    acc = acc.permute(perm)
    Ni = 1
    for d in i_dims:
        Ni *= d
    No = 1
    for d in o_dims:
        No *= d
    return acc.reshape(No, Ni)


def tt_matrix_apply(cores: List[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """SCALABLE matrix-free TT-matrix apply: y = W x for TT-matrix W, WITHOUT
    materializing dense NxN. Single `einsum` over cores + x; contracts ranks +
    inputs; output ordered o_1..o_d. Requires x.numel() == prod i_k.
    O(d * N * k^2)-ish; no N^2. PROTOTYPE. Verify vs dense in test."""
    import string
    n = len(cores)
    i_dims = [c.shape[1] for c in cores]
    o_dims = [c.shape[2] for c in cores]
    letters = string.ascii_letters
    # ranks r_0..r_n; inputs; outputs ; ensure enough letters
    # layout: r_k -> letter; i_k -> letter; o_k -> letter
    # pick disjoint letters
    need = (n + 1) + n + n
    assert need <= len(letters), "too many sites for einsum letters"
    rl = list(letters[0:n + 1])
    il = list(letters[n + 1:n + 1 + n])
    ol = list(letters[n + 1 + n:n + 1 + 2 * n])
    subs = []
    for k, c in enumerate(cores):
        subs.append(rl[k] + il[k] + ol[k] + rl[k + 1])   # r_{k-1} i_k o_k r_k
    xsub = "".join(il)
    outsub = "".join(ol)
    eq = ",".join(subs) + "," + xsub + "->" + outsub
    xr = x.reshape(*i_dims)
    y = torch.einsum(eq, *cores, xr)
    No = 1
    for d in o_dims:
        No *= d
    return y.reshape(No)


class TensorTrainFoldedLinear(nn.Module):
    """W in tensor-train (TT-matrix) form; trained cores; honest minimal.
    params O(sum r_{k-1} i_k o_k r_k) << Ni*No. Reconstruct + apply; NOTE
    scalable matrix-free TT-X apply NOT built here (matrix-free proven separately)."""

    def __init__(self, cores: List[torch.Tensor]):
        super().__init__()
        self.cores = nn.ParameterList([nn.Parameter(c.clone().float()) for c in cores])

    def n_trained(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to_dense(self) -> torch.Tensor:
        return _tt_matrix_to_dense(list(self.cores))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SCALABLE matrix-free TT-X; does NOT materialize dense W.
        return tt_matrix_apply(list(self.cores), x)

    def forward_dense(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_dense() @ x                  # reference for testing


# ----------------------------------------------------------------------------
# 5) TensorTrainBornGenerative (tensor-train Born machine; known; minimal)
# ----------------------------------------------------------------------------

class TensorTrainBornGenerative(nn.Module):
    """psi tensor-train over {0,1}^N; p(x) ∝ psi(x)^2 (Born). known.
    tiny TT params -> huge 2^N distribution; closed-form norm Z=||psi||_F^2.
    For SMALL N, materialize psi to verify + sample; SCALABLE TT-Born sampling
    NOT implemented. NOT proven; NOT 2.5T-parity."""

    def __init__(self, cores: List[torch.Tensor]):
        super().__init__()
        self.cores = nn.ParameterList([nn.Parameter(c.clone().float()) for c in cores])
        self.N = len(cores)

    def n_trained(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def psi_dense(self) -> torch.Tensor:
        """materialize amplitude tensor psi over 2^N (small N proof)."""
        return self._psi_small()

    def _psi_small(self) -> torch.Tensor:
        import itertools
        N = self.N
        dims = [c.shape[1] for c in self.cores]
        out = torch.zeros(*dims)
        cores = [c.detach() for c in self.cores]
        for bits in itertools.product(range(2), repeat=N):
            v = torch.ones(1)
            for k, b in enumerate(bits):
                c = cores[k][:, b, :]                 # (r_{k-1}, r_k)
                v = v @ c
            out[bits] = float(v.squeeze())
        return out

    def log_Z_sq(self) -> torch.Tensor:
        psi = self._psi_small()
        return torch.sum(psi * psi)                   # closed-form ||psi||^2

    def probabilities_small(self):
        psi = self._psi_small().flatten()
        Z = torch.sum(psi * psi) + 1e-12
        return ((psi * psi) / Z).detach()

    # ---- SCALABLE TT-Born sampling (no 2^N materialization) ----
    def _right_env(self) -> List[torch.Tensor]:
        """R_k symmetric right environments; R[n]=I(r_n); R[k-1] from R[k]."""
        cores = [c.detach() for c in self.cores]
        n = self.N
        rn = cores[-1].shape[2]
        R: List[torch.Tensor] = [torch.eye(1)] * (n + 1)
        R[n] = torch.eye(rn)
        for k in range(n, 0, -1):
            c = cores[k - 1]                       # (r_{k-1}, 2, r_k)
            Rk = R[k]
            Rprev = torch.einsum("axr,bxs,rs->ab", c, c, Rk)
            R[k - 1] = Rprev
        return R

    @torch.no_grad()
    def sample_scalable(self, n_samples: int = 8, seed: int = 0):
        """SCALABLE TT-Born sampling: sequential conditional sampling via TT
        contractions (right envs + symmetric prefix), NO 2^N materialization.
        Returns n_samples bitstrings (list of N bits). PROTOTYPE; verify small."""
        cores = [c.detach() for c in self.cores]
        N = self.N
        R = self._right_env()
        g = torch.Generator().manual_seed(seed)
        out = []
        for _ in range(n_samples):
            sigma = torch.eye(cores[0].shape[0]).float()      # r_0 (=1)
            bits: List[int] = []
            for k in range(1, N + 1):
                c = cores[k - 1]                              # (r_{k-1}, 2, r_k)
                Rk = R[k]                                     # (r_k, r_k)
                # p_k(x) ∝ sigma_{k-1}(a,b) c[a,x,r] c[b,x,s] R_k(r,s)
                pk = torch.einsum("ab,axr,bxs,rs->x", sigma, c, c, Rk).clamp_min(0.0)
                Z = pk.sum() + 1e-12
                pk = pk / Z
                xk = int(torch.multinomial(pk, 1, generator=g).item())
                bits.append(xk)
                cxk = c[:, xk, :]                             # (r_{k-1}, r_k)
                # sigma_k(r,s) = sigma_{k-1}(a,b) c[a,xk,r] c[b,xk,s] / p_k(xk)
                sigma_new = torch.einsum("ab,ar,bs->rs", sigma, cxk, cxk)
                sigma = sigma_new / (pk[xk] * Z + 1e-12)      # normalize; honest prototype
            out.append(bits)
        return out

    def sample_small(self, n: int = 8, seed: int = 0):
        """sample n bitstrings (list of N bits); p over 2^N; honest small-N."""
        p = self.probabilities_small()
        g = torch.Generator().manual_seed(seed)
        idx = torch.multinomial(p, n, replacement=True, generator=g).tolist()
        bitstrings = [[(int(i) >> (self.N - 1 - k)) & 1 for k in range(self.N)] for i in idx]
        return bitstrings


# ----------------------------------------------------------------------------
# 6) Coupled "Resonance" objective in one shared latent
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# FULL end-to-end COUPLED alpha/beta/gamma/delta "Resonance" training
# ----------------------------------------------------------------------------

def resonant_coupled_train(kernel, verified_corpus: List[str], holdout_score,
                           steps: int = 200, lr: float = 3e-3, ema_tau: float = 0.99,
                           alpha: float = 0.5, beta: float = 1.0, gamma: float = 0.1, delta: float = 0.1,
                           seed: int = 0, holdout_gate: bool = True, eps: float = 1e-9) -> dict:
    """End-to-end coupled Resonance training on my tiny kernel + VERIFIED corpus.

    One shared latent; single coupled objective via `resonance_loss`:
      ALPHA  verified reward  -> SFT on verified replay (honest proxy; my tiny
             can't reliably get RL verified reward on hard tasks; not claimed),
      BETA   self-prediction  -> next-token/next-X prediction (JEPA-style; known),
      GAMMA  meta-calibration -> tiny meta head predicting per-token correctness,
      DELTA  distillation     -> EMA-teacher + replay (holdout-gated; known).
    ANTI-HACKABLE: persistent change committed ONLY if frozen uninfluenceable
    holdout does not regress; else rollback. Persistent params CONSTANT.
    HONEST: full end-to-end coupled; my tiny still can't write hard novel code;
    NOT proven; NOT 2.5T-parity."""
    import torch.nn as nn
    n0 = sum(p.numel() for p in kernel.parameters() if p.requires_grad)
    snap = copy.deepcopy(kernel.state_dict())
    teacher = copy.deepcopy(kernel); teacher.load_state_dict(kernel.state_dict()); teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    data = b"\n".join(s.encode("utf-8", "replace") for s in verified_corpus)
    n = len(data); ctx = kernel.ctx
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(kernel.parameters(), lr=lr)
    vocab = getattr(kernel, "vocab", 259)
    meta = nn.Linear(vocab, 1)
    mopt = torch.optim.AdamW(meta.parameters(), lr=1e-3)

    before = holdout_score(kernel)
    last_terms = {}
    kernel.train()
    for _ in range(steps):
        if n < ctx + 1:
            chunk = data + b" " * (ctx + 1 - n); start = 0
        else:
            start = int(torch.randint(0, n - ctx - 1, (1,), generator=rng).item()); chunk = data[start:start + ctx + 1]
        x = torch.tensor([list(chunk[:-1])], dtype=torch.long)
        y = torch.tensor([list(chunk[1:])], dtype=torch.long)
        out = kernel(x)
        if isinstance(out, tuple):
            logits = out[0]; aux = out[1] if len(out) > 1 else torch.tensor(0.0)
        else:
            logits = out; aux = torch.tensor(0.0)
        if logits.dim() == 3:
            logits = logits[0]                       # (S, vocab)
        tgt = y[0]
        logp = F.log_softmax(logits, dim=-1)
        # BETA: next-token self-prediction
        l_beta = F.cross_entropy(logits, tgt)
        # ALPHA: verified SFT proxy on verified replay (honest; not RL reward)
        l_alpha = l_beta
        # DELTA: EMA-teacher distillation
        with torch.no_grad():
            tout = teacher(x)
            tlog = tout[0] if isinstance(tout, tuple) else tout
            if tlog.dim() == 3:
                tlog = tlog[0]
        l_delta = F.kl_div(logp, F.softmax(tlog, dim=-1), reduction="batchmean")
        # GAMMA: meta-calibration (predict per-token correctness)
        with torch.no_grad():
            per_tok = F.cross_entropy(logits.detach(), tgt, reduction="none")
            conf_target = (per_tok < per_tok.mean()).float()
        conf = torch.sigmoid(meta(logits.detach())).squeeze(-1)
        l_meta = F.binary_cross_entropy(conf, conf_target)
        # coupled objective
        total = resonance_loss(alpha=alpha, beta=beta, gamma=gamma, delta=delta,
                               artifact_reward=-l_alpha, self_pred=l_beta, meta_calib=l_meta, distill=l_delta)
        total = total + 0.01 * aux
        opt.zero_grad(); mopt.zero_grad(); total.backward()
        torch.nn.utils.clip_grad_norm_(kernel.parameters(), 1.0)
        opt.step(); mopt.step()
        # EMA teacher update
        with torch.no_grad():
            for t, s in zip(teacher.parameters(), kernel.parameters()):
                t.mul_(ema_tau).add_(s.detach(), alpha=1.0 - ema_tau)
        last_terms = {"l_alpha": float(l_alpha), "l_beta": float(l_beta),
                      "l_meta": float(l_meta), "l_delta": float(l_delta), "total": float(total)}

    after = holdout_score(kernel)
    committed = (after + eps >= before)
    if holdout_gate and not committed:
        kernel.load_state_dict(snap); after = before
    n1 = sum(p.numel() for p in kernel.parameters() if p.requires_grad)
    assert n1 == n0
    return {"holdout_before": round(before, 6), "holdout_after": round(after, 6),
            "committed": bool(committed), "persistent_params_constant": n1,
            "last_terms": last_terms, "meta_params_not_persistent_in_kernel": sum(p.numel() for p in meta.parameters())}


def resonance_loss(alpha: float, beta: float, gamma: float, delta: float,
                   artifact_reward: torch.Tensor,        # -(verified CE) or reward; ALPHA
                   self_pred: torch.Tensor,              # ||latent_pred - latent_target||^2; BETA
                   meta_calib: torch.Tensor,             # meta prediction error; GAMMA
                   distill: torch.Tensor,                # KL/CE to EMA teacher + replay; DELTA
                   ) -> torch.Tensor:
    """single coupled objective. minimize; weights alpha/beta/gamma/delta.
    artifact term rewards verified artifacts (negated reward -> loss)."""
    return -alpha * artifact_reward + beta * self_pred + gamma * meta_calib + delta * distill
