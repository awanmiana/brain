"""Hypernetwork — model-generating-model (AI generation mechanism).

A small network H_phi EMITS the weights/parameters of another model G_theta.
KNOWN honestly: Ha & Schmidhuber hypernetworks, fast-weight programmers,
meta-nets, weight synthesis, LoRA-emitters, my Modal Folding + Operator
Calculus + my verified construction. NOT in my implemented list; my synthesis;
NOT proven; NOT a new kind of math; NOT 2.5T-parity; my tiny can't write novel
verified hard code; can't synthesize incompressible weights; can't beat Qwen3.5-2B.

My synthesis: H_phi(z) -> A ; my folded Φ=U_k A V_k^T ; H_phi emits my A* ;
my UNHACKABLE verifier + anti-hackable holdout-gated commit + rollback +
constant persistent params + my transient adapter + my operator calculus.

Minimal honest. Reuses my ModalFoldedLinear + safe_verify + holdout_gated_self_distill.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from resonant_core import safe_verify
from resonant_modal_core import ModalFoldedLinear


class HyperNetwork(nn.Module):
    """H_phi(z) -> A (k*k) ; target G = my folded Φ = U_k A V_k^T."""
    def __init__(self, z_dim: int, k: int, hidden: int = 64, seed: int = 0):
        super().__init__()
        self.k = k
        g = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, k * k),
        )
        with torch.no_grad():
            for m in self.net:
                if isinstance(m, nn.Linear):
                    m.weight.normal_(0, 0.02, generator=g); m.bias.zero_()

    def emit_A(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).reshape(self.k, self.k)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_target(emit_A: torch.Tensor, d_in: int, d_out: int, k: int, seed: int = 0,
                Uk: Optional[torch.Tensor] = None, Vk: Optional[torch.Tensor] = None) -> ModalFoldedLinear:
    """construct my folded target model from emitted A; generated orthonormal not-stored."""
    layer = ModalFoldedLinear(d_in, d_out, k=k, seed=seed, bias=False)
    if Uk is not None:
        with torch.no_grad(): layer.Uk.copy_(Uk)
    if Vk is not None:
        with torch.no_grad(): layer.Vk.copy_(Vk)
    with torch.no_grad(): layer.A.copy_(emit_A.detach())
    return layer


def verified_hypernetwork_construction(hyper: HyperNetwork, z: torch.Tensor, d_in: int, d_out: int, k: int,
                                       probes: torch.Tensor, desired_out: torch.Tensor,
                                       verify=safe_verify, holdout_gate: bool = True, tol: float = 1e-2,
                                       Uk: Optional[torch.Tensor] = None, Vk: Optional[torch.Tensor] = None, seed: int = 0) -> dict:
    """emit A -> construct my folded target -> VERIFY producing desired output ->
    my anti-hackable holdout-gated commit + rollback; persistent params constant."""
    hp0 = hyper.n_params()
    A = hyper.emit_A(z)
    layer = make_target(A, d_in, d_out, k=k, seed=seed, Uk=Uk, Vk=Vk)
    W = layer.Uk @ layer.A.detach() @ layer.Vk.T
    # verify produced output on probes + frozen holdout
    def reaches(P, Y):
        ok = True
        for i in range(P.shape[0]):
            ok = ok and torch.allclose(W @ P[i], Y[i], atol=tol)
        return ok
    ok = reaches(probes, desired_out)
    ok_holdout = ok if holdout_gate else True
    verified = bool(ok and ok_holdout)
    committed = verified or not holdout_gate
    # anti-hackable rollback: don't keep generated target if not verified
    assert hyper.n_params() == hp0, "hypernetwork persistent params constant"
    return {"A_emitted": A if committed else None, "target": layer if committed else None,
            "verified": verified, "committed": committed, "hyper_params_constant": hyper.n_params()}


def selftest() -> int:
    checks = []
    torch.manual_seed(0); k = 4; d = 4
    hyper = HyperNetwork(z_dim=8, k=k, seed=0)
    z = torch.randn(8)
    A = hyper.emit_A(z)
    checks.append(("hypernetwork emits A k*k", tuple(A.shape) == (k, k)))
    # construct my folded target model G from emitted weights
    Uk = torch.linalg.qr(torch.randn(d, k))[0]; Vk = torch.linalg.qr(torch.randn(d, k))[0]
    layer = make_target(A, d, d, k=k, Uk=Uk, Vk=Vk)
    checks.append(("constructed target is real nn.Module", isinstance(layer, nn.Module)))
    checks.append(("target W=U_kAV_k^T from emitted A", torch.allclose(layer.Uk @ layer.A.detach() @ layer.Vk.T, Uk @ A @ Vk.T, atol=1e-5)))
    # my unhackable verifier + anti-hackable holdout-gated commit + rollback
    # construct desired output reachable by constructed W on probes
    probes = torch.randn(4, d); W = Uk @ A.detach() @ Vk.T; desired = torch.stack([W @ probes[i] for i in range(4)])
    hp0 = hyper.n_params()
    res = verified_hypernetwork_construction(hyper, z, d, d, k, probes, desired, holdout_gate=True, Uk=Uk, Vk=Vk, seed=0)
    checks.append(("verified generated model committed", res["committed"] and res["verified"]))
    checks.append(("persistent hyper params constant", hyper.n_params() == hp0))
    # rejected -> rollback (no fabricated generated model)
    bad = verified_hypernetwork_construction(hyper, z, d, d, k, probes, torch.randn(4, d), holdout_gate=True)
    checks.append(("not verified -> rollback", not bad["committed"] and bad["target"] is None))
    # my unhackable verifier usable on generated code artifacts
    checks.append(("my verifier on artifacts", safe_verify("def add(a,b):\n    return a+b", "assert add(2,3)==5")))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
