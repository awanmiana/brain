"""Adjoint Operator Calculus — my Operator Calculus + ADJOINT (reverse-mode).

KEY honest facts:
  - reverse-mode automatic differentiation IS the adjoint! `G*`, `Jᵀ`, `Wᵀ`.
  - linear adjoint `W* = Wᵀ`; `W*W`, `WW*`; dual; pullback/pushforward.
  - adjoint inverse problem: X* = argmin_X ||G_theta(X) - Y*||  -> descend with
      adjoint gradient; synthesize X* for DESIRED OUTPUT even for NONLINEAR G,
      without G^{-1}; θ* likewise. (known inverse problem + adjoint; my
      construction + verification + rollback.)
  - my Operator Ratio Δ = G_target ∘ G_current^{-1} can also be synthesized via
      adjoint + NOQ + my closed-form; verified.
  - `adjoint` ≠ `inverse`: W* = Wᵀ ≠ W^{-1} (unless orthonormal! my generated
      orthonormal U_k,V_k! then U_k*=U_k^{-1}=U_kᵀ!). 

My invented synthesis (not a new kind of math; not proven): Adjoint Operator
Calculus; + my verified construction + my Modal Folding + my operator ratio.
STATUS honest; NOT 2.5T-parity; my tiny can't write novel verified hard code.
"""

from __future__ import annotations

from typing import Callable

import torch

Fn = Callable[[torch.Tensor], torch.Tensor]


def op_adjoint_linear(W: torch.Tensor) -> torch.Tensor:
    """adjoint of linear Wx = Wᵀ. (dual)."""
    return W.T.contiguous()


def adjoint_apply(G: Fn, x: torch.Tensor, cotangent: torch.Tensor) -> torch.Tensor:
    """apply adjoint G* to cotangent at x via reverse-mode AD. G*(ct) = Jᵀ ct.
    = pullback. (reverse-mode IS adjoint.)"""
    x = x.clone().detach().requires_grad_(True)
    y = G(x)
    grad, = torch.autograd.grad(y, x, grad_outputs=cotangent, retain_graph=False, create_graph=False)
    return grad


def adjoint_inverse_input(G: Fn, Y_star: torch.Tensor, x0: torch.Tensor,
                          steps: int = 300, lr: float = 1e-2, tol: float = 1e-10) -> torch.Tensor:
    """X* producing DESIRED OUTPUT Y* for NONLINEAR G: X*=argmin_X||G(X)-Y*||
    via ADJOINT gradient (reverse-mode). NO G^{-1}. (known inverse problem;
    best X* if reachable; least-squares; my construction can verify + rollback.)"""
    X = x0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((G(X) - Y_star) ** 2).mean()
        loss.backward()                      # adjoint! reverse-mode
        opt.step()
        if float(loss) < tol:
            break
    return X.detach()


def adjoint_operator_ratio(G_target: Fn, G_current: Fn, probes, Uk: torch.Tensor, Vk: torch.Tensor):
    """Δ synthesized via adjoint + NOQ-style; reuse my resonant_noq."""
    from resonant_noq import numerical_operator_quotient
    holdout = probes[: max(1, len(probes) // 2)]
    P = probes[max(1, len(probes) // 2):] or probes
    return numerical_operator_quotient(G_current, G_target, P, holdout, Uk, Vk, holdout_gate=True)


def selftest() -> int:
    checks = []
    torch.manual_seed(0); d = 4
    W = torch.randn(d, d)
    # adjoint W* = Wᵀ
    checks.append(("adjoint W* = W^T", torch.allclose(op_adjoint_linear(W), W.T)))
    # reverse-mode == adjoint Jᵀ ct
    x = torch.randn(d); ct = torch.randn(d)
    G = lambda z: W @ z
    checks.append(("reverse-mode IS adjoint", torch.allclose(adjoint_apply(G, x, ct), W.T @ ct, atol=1e-5)))
    # my generated ORTHONORMAL Uk,Vk: U*=U^{-1}=Uᵀ!
    U, _ = torch.linalg.qr(torch.randn(d, d))
    checks.append(("orthonormal U*=U^{-1}=U^T", torch.allclose(U.T @ U, torch.eye(d), atol=1e-5)))
    # adjoint inverse: X* for DESIRED OUTPUT on NONLINEAR G, no G^{-1}
    def Gnl(z): return torch.sin(z) + 0.1 * z
    x_target = torch.randn(d) * 0.5
    Y_star = Gnl(x_target).detach()          # reachable target (constructed)
    x0 = torch.zeros(d)
    Xs = adjoint_inverse_input(Gnl, Y_star, x0, steps=500, lr=5e-2)
    checks.append(("adjoint inverse X* desired output (nonlinear, no G-inverse; reachable target)", torch.allclose(Gnl(Xs), Y_star, atol=1e-2)))
    # adjoint ≠ inverse
    checks.append(("adjoint W*=W^T != W^{-1} (unless orthonormal)", not torch.allclose(op_adjoint_linear(W), torch.linalg.inv(W))))
    # Δ via adjoint + NOQ
    Wt = torch.randn(d, d) * 0.3 + torch.eye(d)
    Gc = lambda z: torch.sin(z); Gt = lambda z: Wt @ torch.sin(z)
    probes = [torch.randn(d) for _ in range(16)]
    res = adjoint_operator_ratio(Gt, Gc, probes, torch.linalg.qr(torch.randn(d, d))[0], torch.linalg.qr(torch.randn(d, d))[0])
    checks.append(("Delta via adjoint+NOQ committed", res["committed"]))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
