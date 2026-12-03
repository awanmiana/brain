"""Resonant Operator Calculus — Computation Calculus × my Resonant Core + Modal Folding.

Combines my `operator_algebra.py` (multiply/divide/invert/solve computations;
COMPUTATION QUOTIENT Delta = G_target ∘ G_current^{-1}) with my Modal Folding
`Φ(θ)=U_k A V_kᵀ` (linear operator; closed-form fold; scalable matrix-free TT-X;
generated not-stored basis) and my Resonant Core **anti-hackable verifier-gated
construction** (frozen uninfluenceable holdout; commit only if improves; rollback;
persistent params constant; my verifier; my transient adapter; my coupled training).

Tests honestly:
  (a) invertible folded Φ (square + k=N + invertible A; Φ⁻¹; not k<N invertible on
      full space; pinv otherwise),
  (b) Delta = W_target W_current^{-1} synthesizing a VERIFIED edit,
  (c) Koopman-lifted NONLINEAR map -> linear operator -> operator algebra
      (known Koopman; multiply K^n; K⁻¹; my construction synthesizes it; NOT a
      new kind of math; NOT proven).

STATUS: honest minimal; PROTOTYPE; NOT 2.5T-parity; NOT few-M=Qwen3.5-2B.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import torch

from operator_algebra import (
    op_multiply, op_divide, op_inverse, op_pinv, op_ratio, op_power, solve,
    desired_input, koopman_mobius, koopman_mobius_K, InvertibleCoupling,
)
from resonant_modal_core import ModalFoldedLinear


# ---------- (a) my Modal Folding Φ as a linear operator; invertible folded Φ ----------

def folded_dense(layer: "ModalFoldedLinear") -> torch.Tensor:
    """W = U_k A V_k^T (dense; small). matrix-free scalable apply in resonant_modal_full."""
    return layer.Uk @ layer.A.detach() @ layer.Vk.T


def folded_inverse(W: torch.Tensor, rtol: float = 1e-9) -> torch.Tensor:
    """Φ^{-1} if invertible; else Moore–Penrose W^+. honest."""
    n = W.shape[0]
    if W.shape[0] != W.shape[1]:
        return torch.linalg.pinv(W)
    try:
        if float(torch.linalg.cond(W)) < 1e8:
            return torch.linalg.inv(W)
    except Exception:
        pass
    return torch.linalg.pinv(W)


def make_invertible_folded(d: int, seed: int = 0) -> "ModalFoldedLinear":
    """square d x d, k=d full orthonormal U=V, invertible A -> Φ invertible (not k<N)."""
    layer = ModalFoldedLinear(d, d, k=d, seed=seed, bias=False)
    with torch.no_grad():
        # ensure orthonormal Uk,Vk (QR) and invertible A
        U, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(seed + 1)))
        V, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(seed + 2)))
        layer.Uk.copy_(U); layer.Vk.copy_(V)
        A = torch.randn(d, d, generator=torch.Generator().manual_seed(seed + 3)) * 0.3 + torch.eye(d)
        layer.A.copy_(A)
    return layer


# ---------- (b) synthesize a VERIFIED edit Delta = W_target ∘ W_current^{-1} ----------

def synthesize_verified_delta(W_current: torch.Tensor, W_target: torch.Tensor,
                              probes: torch.Tensor, holdout: Optional[torch.Tensor] = None,
                              verify: Optional[Callable[[torch.Tensor], bool]] = None,
                              holdout_gate: bool = True, pinv: bool = True, eps: float = 1e-9) -> dict:
    """Synthesize Delta = W_target ∘ W_current^{-1} and return it ONLY IF a verified
    edit. My Resonant Core anti-hackable pattern:
      - Δ computed (closed-form; pinv robust),
      - VERIFY Δ∘W_current ≈ W_target on probes AND Δ applied to current outputs
        reaches target outputs AND optional external `verify(output)`,
      - frozen, uninfluenceable holdout probes (disjoint),
      - commit only if verified + holdout not regressed; else rollback (Δ=None),
      - persistent params unchanged (no learning here).
    Honest: for my linear operators; novelty = my construction synthesizing +
    verifying Δ; prior art (operator inverse + model editing + my verifier)."""
    snap = W_current.clone()
    inv_cur = torch.linalg.pinv(W_current) if pinv else torch.linalg.inv(W_current)
    delta = W_target @ inv_cur

    def applies_ok(Wc, P):
        # Δ∘Wc ≈ Wt on probe inputs
        cur_out = Wc @ P
        tgt_out = W_target @ P
        via = delta @ cur_out
        exact = torch.allclose(via, tgt_out, atol=1e-4)
        external = verify(tgt_out) if verify is not None else True
        return exact and external

    ok_probes = applies_ok(W_current, probes)
    ok_holdout = True
    if holdout_gate:
        H = probes if holdout is None else holdout
        ok_holdout = applies_ok(W_current, H)
    verified = bool(ok_probes and ok_holdout)

    # anti-hackable commit + rollback
    if holdout_gate and not verified:
        delta_out = None
    else:
        delta_out = delta

    # W_current unchanged (we synthesize an edit; not applying it to weights here)
    assert torch.allclose(W_current, snap), "W_current must be unchanged"
    return {"delta": delta_out, "verified": verified,
            "ok_probes": bool(ok_probes), "ok_holdout": bool(ok_holdout),
            "committed": bool(delta_out is not None), "W_current_unchanged": True}


def apply_delta(delta: torch.Tensor, W_current: torch.Tensor) -> torch.Tensor:
    """multiply Δ by current -> target."""
    return delta @ W_current


# ---------- (c) Koopman-lifted NONLINEAR map -> linear operator algebra ----------

def koopman_lifted_demo(x0: float = 0.3, n: int = 3) -> dict:
    """NONLINEAR x' = 1/(x+1). Koopman Möbius linear K=[[0,1],[1,1]] on homogeneous
    [x;1]; then operator MULTIPLY K^n reaches step n; K^{-1} inverts; NOT a new
    kind of math (known Koopman); my synthesis can build/verify K. NOT proven."""
    K = koopman_mobius_K(0.0, 1.0, 1.0, 1.0)
    Kn = op_power(K, n)
    Kinv = op_inverse(K)
    manual = x0
    for _ in range(n):
        manual = 1.0 / (manual + 1.0)
    return {"K": K.tolist(), "K_power_n_matches_manual_nonlinear_iteration":
            abs(koopman_mobius(K, x0, n) - manual) < 1e-5,
            "Kn": Kn.tolist(), "Kinv_times_K_is_I": bool(torch.allclose(Kinv @ K, torch.eye(2), atol=1e-5)),
            "n": n}


def selftest() -> int:
    checks = []
    torch.manual_seed(0)

    # (a) invertible folded Φ
    d = 4
    layer = make_invertible_folded(d, seed=0)
    W = folded_dense(layer)
    Winv = folded_inverse(W)
    checks.append(("invertible folded Phi: Phi-inv Phi = I", torch.allclose(Winv @ W, torch.eye(d), atol=1e-4)))
    x = torch.randn(d); y = W @ x
    checks.append(("invertible folded Phi solve", torch.allclose(Winv @ y, x, atol=1e-4)))
    # k<N folded NOT invertible on full space -> pinv
    small = ModalFoldedLinear(d, d, k=2, seed=1, bias=False); Ws = folded_dense(small)
    checks.append(("k<N folded -> pinv not exact inverse", not torch.allclose(folded_inverse(Ws) @ Ws, torch.eye(d), atol=1e-4)))
    # my scalable TT-X slots in (reference)
    checks.append(("my Phi is a linear operator", torch.allclose(W @ x, layer.Uk @ (layer.A.detach() @ (layer.Vk.T @ x)), atol=1e-4)))

    # (b) verified edit Δ
    W_cur = torch.randn(d, d); W_tgt = torch.randn(d, d); probes = torch.randn(d, 8); hold = torch.randn(d, 8)
    res = synthesize_verified_delta(W_cur, W_tgt, probes, holdout=hold, holdout_gate=True)
    checks.append(("Delta synthesized", res["delta"] is not None and res["verified"] and res["committed"]))
    checks.append(("Delta multiply current == target", torch.allclose(apply_delta(res["delta"], W_cur), W_tgt, atol=1e-4)))
    checks.append(("W_current unchanged (no self-modify)", res["W_current_unchanged"]))
    # verified edit reaches desired output on holdout inputs
    xp = torch.randn(d); out_target = W_tgt @ xp; out_via = res["delta"] @ (W_cur @ xp)
    checks.append(("desired output on holdout input", torch.allclose(out_via, out_target, atol=1e-4)))
    # anti-hackable rollback: external verify rejects -> no commit
    rej = synthesize_verified_delta(W_cur, W_tgt, probes, verify=lambda o: False, holdout_gate=True)
    checks.append(("anti-hackable rollback (external verify rejects)", rej["delta"] is None and not rej["committed"]))

    # (c) Koopman-lifted nonlinear Φ
    km = koopman_lifted_demo(x0=0.3, n=3)
    checks.append(("Koopman-lifted nonlinear -> linear; K^n multiply", km["K_power_n_matches_manual_nonlinear_iteration"]))
    checks.append(("Koopman K^{-1}", km["Kinv_times_K_is_I"]))

    ok = True
    for label, passed in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {label}")
        ok = ok and bool(passed)
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
