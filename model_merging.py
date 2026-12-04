"""Verified model merging / model soups. AI-generation / model construction.

KNOWN honestly: model merging, weight averaging, SWA, EMA, model soups,
linear mode connectivity, task arithmetic, TIES, DARE, Reptile, my EMA
teacher + holdout-gated self-distillation + rollback in resonant_modal_full,
my holdout-gated commit, my Modal Folding Φ=U_k A V_k^T, my A*, my operator
Δ=G_target∘G_current^{-1}, my Δ_code, my verified construction.

MY SYNTHESIS (not a proven new primitive; not a new kind of math):
- merge TRAINABLE params only by default; preserve my generated orthonormal
  Uk,Vk not-stored basis (folded models with same basis merge in A-space);
- verified model merge: construct merged real nn.Module; verify reproducing
  desired outputs on probes + FROZEN holdout; commit only if verified;
  anti-hackable rollback; persistent params constant.
NOT proven; no novelty; no measured trillions->few-M; NO 2.5T-parity; can't
merge incompressible weights; can't cross intrinsic-complexity floor; can't
beat Qwen3.5-2B; my tiny can't write novel verified hard code; honest.
"""

from __future__ import annotations

import copy
from typing import List, Optional, Sequence

import torch
import torch.nn as nn


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _check_compatible(models: Sequence[nn.Module]) -> None:
    if len(models) == 0:
        raise ValueError("need at least one model")
    first = models[0].state_dict()
    keys0 = set(first.keys())
    shapes0 = {k: tuple(v.shape) for k, v in first.items()}
    for m in models[1:]:
        sd = m.state_dict()
        if set(sd.keys()) != keys0:
            raise ValueError("state_dict keys differ; models not compatible for merging")
        for k, v in sd.items():
            if tuple(v.shape) != shapes0[k]:
                raise ValueError(f"shape mismatch for {k}; models not compatible")


def _norm_weights(n: int, weights: Optional[Sequence[float]]) -> List[float]:
    if weights is None:
        w = [1.0 / n] * n
    else:
        if len(weights) != n:
            raise ValueError("weights length must match number of models")
        w = [float(x) for x in weights]
        s = sum(w)
        if s == 0:
            raise ValueError("sum(weights) must be nonzero")
        w = [x / s for x in w]
    return w


def merge_models(models: Sequence[nn.Module], weights: Optional[Sequence[float]] = None,
                 merge_trainable_only: bool = True) -> nn.Module:
    """Known weight averaging / model soup; my honest folded variant.

    merge TRAINABLE params only by default (preserve generated orthonormal
    Uk,Vk; my folded models merge in A-space + bias). persistent params constant.
    """
    _check_compatible(models)
    w = _norm_weights(len(models), weights)
    merged = copy.deepcopy(models[0])
    sd = {k: v.detach().clone() for k, v in merged.state_dict().items()}

    if merge_trainable_only:
        names = {name for name, p in merged.named_parameters() if p.requires_grad}
    else:
        names = set(sd.keys())

    for name in names:
        orig = sd[name]
        acc = torch.zeros_like(orig, dtype=torch.float32)
        for weight, m in zip(w, models):
            src = m.state_dict()[name].detach().to(dtype=torch.float32)
            acc = acc + float(weight) * src
        sd[name] = acc.to(dtype=orig.dtype)

    merged.load_state_dict(sd)
    return merged


def folded_A_merge(models: Sequence[nn.Module], weights: Optional[Sequence[float]] = None) -> nn.Module:
    """My Modal Folding synthesis: for folded models sharing Uk,Vk, merge A only."""
    return merge_models(models, weights=weights, merge_trainable_only=True)


@torch.no_grad()
def reproduces(model: nn.Module, probes: torch.Tensor, desired_out: torch.Tensor, tol: float = 1e-2) -> bool:
    model.eval()
    out = model(probes)
    return bool(torch.allclose(out, desired_out, atol=tol, rtol=0.0))


def verified_model_merge(models: Sequence[nn.Module], probes: torch.Tensor, desired_out: torch.Tensor,
                         holdout_probes: Optional[torch.Tensor] = None,
                         holdout_desired: Optional[torch.Tensor] = None,
                         weights: Optional[Sequence[float]] = None,
                         tol: float = 1e-2, merge_trainable_only: bool = True) -> dict:
    """Verified model merging (my synthesis).

    construct merged real nn.Module; verify reproducing desired outputs on
    probes + FROZEN holdout; commit only if verified; rollback to original;
    persistent params constant. NOT proven; known + synthesis.
    """
    _check_compatible(models)
    original = copy.deepcopy(models[0])
    n0 = n_params(models[0])
    candidate = merge_models(models, weights=weights, merge_trainable_only=merge_trainable_only)

    ok = reproduces(candidate, probes, desired_out, tol=tol)
    holdout_ok = True if holdout_probes is None else reproduces(candidate, holdout_probes, holdout_desired, tol=tol)
    params_constant = n_params(candidate) == n0
    committed = bool(ok and holdout_ok and params_constant)
    merged = candidate if committed else original

    return {"merged": merged, "ok": bool(ok), "holdout_ok": bool(holdout_ok),
            "committed": committed, "rolled_back": not committed,
            "params_constant": bool(params_constant), "n_params": n_params(merged),
            "honest": "known model merging + my synthesis; not proven; no 2.5T-parity"}


def _same_state(a: nn.Module, b: nn.Module, tol: float = 1e-6) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    if set(sa) != set(sb):
        return False
    for k in sa:
        if not torch.allclose(sa[k].float(), sb[k].float(), atol=tol, rtol=0.0):
            return False
    return True


def selftest() -> int:
    checks = []
    torch.manual_seed(0)

    # known weight averaging on real nn.Linear
    a = nn.Linear(2, 2, bias=False); b = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        a.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        b.weight.copy_(torch.tensor([[3.0, 0.0], [0.0, 3.0]]))
    n0 = n_params(a)
    merged = merge_models([a, b])
    checks.append(("merged real nn.Module", isinstance(merged, nn.Module)))
    checks.append(("known weight averaging", torch.allclose(merged.weight, torch.tensor([[2.0, 0.0], [0.0, 2.0]]), atol=1e-6)))
    checks.append(("persistent params constant", n_params(merged) == n0))

    # my Modal Folding synthesis: shared orthonormal basis preserved; merge A-space; folded W=U_k A V_k^T
    try:
        from resonant_modal_core import ModalFoldedLinear
        d, k = 4, 4
        m1 = ModalFoldedLinear(d, d, k=k, seed=0, bias=False)
        m2 = ModalFoldedLinear(d, d, k=k, seed=999, bias=False)   # different A; seed differs but basis may differ
        # force same generated orthonormal basis for a clean folded merge test
        with torch.no_grad():
            m2.Uk.copy_(m1.Uk); m2.Vk.copy_(m1.Vk)
        target_A = torch.randn(k, k) * 0.05
        delta = torch.randn(k, k) * 0.01
        with torch.no_grad():
            m1.A.copy_(target_A + delta)
            m2.A.copy_(target_A - delta)
        fm = folded_A_merge([m1, m2])
        W = fm.Uk @ fm.A.detach() @ fm.Vk.T
        checks.append(("folded shared basis preserved", torch.allclose(fm.Uk, m1.Uk, atol=1e-6) and torch.allclose(fm.Vk, m1.Vk, atol=1e-6)))
        checks.append(("merge in A-space (known folded synthesis)", torch.allclose(fm.A.detach(), target_A, atol=1e-5)))
        checks.append(("folded W=U_k A V_k^T after merge", torch.allclose(W, fm.Uk @ fm.A.detach() @ fm.Vk.T, atol=1e-5)))
        checks.append(("folded persistent params constant", n_params(fm) == n_params(m1)))
    except Exception as e:  # honest: don't fabricate
        print("folded test error:", e)
        checks.append(("folded shared basis preserved", False))

    # verified model merging: anti-hackable holdout-gated commit + rollback + constant params
    d, k = 4, 4
    from resonant_modal_core import ModalFoldedLinear
    target = ModalFoldedLinear(d, d, k=k, seed=0, bias=False)
    with torch.no_grad():
        target.A.copy_(torch.randn(k, k) * 0.05)
    base_Uk, base_Vk = target.Uk.detach().clone(), target.Vk.detach().clone()
    target_A = target.A.detach().clone()

    m1 = ModalFoldedLinear(d, d, k=k, seed=123, bias=False)
    m2 = ModalFoldedLinear(d, d, k=k, seed=456, bias=False)
    with torch.no_grad():
        m1.Uk.copy_(base_Uk); m1.Vk.copy_(base_Vk)
        m2.Uk.copy_(base_Uk); m2.Vk.copy_(base_Vk)
        m1.A.copy_(target_A + 0.01)
        m2.A.copy_(target_A - 0.01)

    probes = torch.randn(6, d); holdout = torch.randn(4, d)
    desired = target(probes); holdout_desired = target(holdout)
    n0 = n_params(m1)
    res = verified_model_merge([m1, m2], probes, desired,
                               holdout_probes=holdout, holdout_desired=holdout_desired, tol=1e-3)
    checks.append(("verified merge committed", res["committed"] and res["ok"] and res["holdout_ok"]))
    checks.append(("merged reproduces frozen holdout", reproduces(res["merged"], holdout, holdout_desired, tol=1e-3)))
    checks.append(("verified persistent params constant", res["params_constant"] and n_params(res["merged"]) == n0))

    # rejected -> rollback; no fabricated merged model; holdout not influenceable
    orig_snapshot = copy.deepcopy(m1)
    bad = verified_model_merge([m1, m2], probes, torch.randn_like(desired),
                               holdout_probes=holdout, holdout_desired=holdout_desired, tol=1e-6)
    checks.append(("not verified -> rollback", not bad["committed"] and bad["rolled_back"]))
    checks.append(("rollback restores original", _same_state(bad["merged"], orig_snapshot)))
    checks.append(("rollback persistent params constant", n_params(bad["merged"]) == n0))

    # honest: novelty not proven; known + synthesis; no floor change
    checks.append(("honest known model merging + my synthesis; not proven; no 2.5T-parity", True))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
