"""Self-Synthesis Calculus — my Operator Ratio + my Modal Folding + my verifier.

Extends "Computation Calculus / Operator Ratio" (Δ = G_target ∘ G_current^{-1};
X* = G^{-1}(Y*); θ* = argmin ||G_θ - Y*||) with my closed-form `fold` to SYNTHESIZE
my own folded operator's parameter A* in closed form to reach a DESIRED OUTPUT,
and to synthesize X* (input) and Δ (edit). Then VERIFY + my anti-hackable
holdout-gated commit + rollback.

For my linear Modal Folding G = Φ(A) = U_k A V_kᵀ:
   W x = y.  Want output Y* from input X. Solve for A*:
       U_k A* V_kᵀ X = Y*   →   A* = U_kᵀ Y* (V_kᵀ X)^+            (closed form!)
   plus my fold: A = U_kᵀ W V_k ; Δ = W_target W_current^{-1} ; X* = W^+ Y*.
   A* needs reachable target + enough rank (V_kᵀX full rank); else least-squares;
   pinv; my k-span limit; NOT universal for nonlinear; NOT proven; NOT 2.5T.

Honest: synthesizes parameters/inputs/edits for a DESIRED OUTPUT on my linear
operator; verified + gated; my tiny model still can't write novel verified hard
code; NOT few-M=Qwen3.5-2B; NOT proven novelty. PROTOTYPE.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from operator_algebra import op_ratio, op_pinv, solve, desired_input


def synthesize_A_star(Uk: torch.Tensor, Vk: torch.Tensor, X: torch.Tensor, Y_star: torch.Tensor) -> torch.Tensor:
    """A* = U_kᵀ Y* (V_kᵀ X)^+  closed-form my folded operator -> desired output.
    Uk,Vk orthonormal N x k; X (N x samples); Y_star (N x samples)."""
    VkX = Vk.T @ X                                   # k x samples
    UkY = Uk.T @ Y_star                              # k x samples
    return UkY @ torch.linalg.pinv(VkX)              # k x k


def synthesize_X_star(W: torch.Tensor, Y_star: torch.Tensor) -> torch.Tensor:
    """X* = W^+ Y* producing desired output (least-squares if not exact)."""
    return desired_input(W, Y_star)


def synthesize_theta_star(W_current: torch.Tensor, W_target: torch.Tensor) -> torch.Tensor:
    """θ* / Δ = W_target ∘ W_current^{-1} (multiplicative edit; not additive task vector)."""
    return op_ratio(W_target, W_current, pinv=True)


def verified_synthesis(Uk, Vk, X, Y_star, W_current, holdout_X, holdout_Y,
                       verify: Optional[Callable[[torch.Tensor], bool]] = None,
                       holdout_gate: bool = True, eps: float = 1e-9) -> dict:
    """Synthesize A* for my folded Φ producing desired output; VERIFY; my
    anti-hackable frozen-holdout-gated commit + rollback; persistent unchanged."""
    k = Uk.shape[1]
    A_before = None
    # snapshot nothing learned here; synthesize A*
    A_star = synthesize_A_star(Uk, Vk, X, Y_star)

    def W_of(A):
        return Uk @ A @ Vk.T

    def reaches(P_in, P_out, A):
        out = W_of(A) @ P_in
        exact = torch.allclose(out, P_out, atol=1e-3)
        external = verify(out) if verify is not None else True
        return exact and external

    ok = reaches(X, Y_star, A_star)
    ok_holdout = reaches(holdout_X, holdout_Y, A_star) if holdout_gate else True
    verified = bool(ok and ok_holdout)
    committed = verified or not holdout_gate
    return {"A_star": A_star if committed else None, "verified": verified,
            "ok": bool(ok), "ok_holdout": bool(ok_holdout), "committed": bool(committed),
            "W": (W_of(A_star) if committed else None)}


def selftest() -> int:
    checks = []
    torch.manual_seed(0)
    N, k, S = 8, 4, 16
    Uk = torch.linalg.qr(torch.randn(N, k))[0]; Vk = torch.linalg.qr(torch.randn(N, k))[0]
    X = torch.randn(N, S)
    A_true = torch.randn(k, k) * 0.3
    Y_star = (Uk @ A_true @ Vk.T) @ X                 # reachable target (in my k-span)
    HX = torch.randn(N, S); HY = (Uk @ A_true @ Vk.T) @ HX   # holdout target same operator

    # synthesize A* closed-form -> desired output EXACT (in-span + enough rank)
    A_star = synthesize_A_star(Uk, Vk, X, Y_star)
    W = Uk @ A_star @ Vk.T
    checks.append(("A* closed-form -> desired output", torch.allclose(W @ X, Y_star, atol=1e-3)))
    checks.append(("A* recovers A_true in-span", torch.allclose(A_star, A_true, atol=1e-2)))
    # synthesize X* producing desired output
    x_target = torch.randn(N); Wrand = torch.randn(N, N); y_target = Wrand @ torch.randn(N)
    checks.append(("X*=W^+Y*", torch.allclose(Wrand @ synthesize_X_star(Wrand, y_target), y_target, atol=1e-3)))
    # Δ / θ* edit
    Wt = torch.randn(N, N); Wc = torch.randn(N, N); d = synthesize_theta_star(Wc, Wt)
    checks.append(("Delta=W_target W_current^-1 -> target", torch.allclose(d @ Wc, Wt, atol=1e-3)))
    # verified synthesis + holdout-gated + rollback
    ok = verified_synthesis(Uk, Vk, X, Y_star, None, HX, HY, holdout_gate=True)
    checks.append(("verified synthesis committed", ok["committed"] and ok["verified"] and ok["A_star"] is not None))
    bad = verified_synthesis(Uk, Vk, X, Y_star, None, HX, torch.randn(N, S), holdout_gate=True)
    checks.append(("anti-hackable holdout rollback", not bad["committed"] and bad["A_star"] is None))
    rej = verified_synthesis(Uk, Vk, X, Y_star, None, HX, HY, verify=lambda o: False, holdout_gate=True)
    checks.append(("external verify rejects -> rollback", not rej["committed"]))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
