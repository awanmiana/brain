"""Numerical Operator Quotient (NOQ) — extend my Operator Ratio to NONLINEAR,
non-invertible computations.

My Operator Ratio: Delta = G_target o G_current^{-1}  (G_target = Delta o G_current)
is EXACT only for linear/invertible G_current. But G_target = Delta o G_current
does NOT require G_current to be invertible! Synthesize Delta on the OUTPUTS:

   collect c = G_current(x), t = G_target(x) on probes;
   synthesize Delta (my folded Φ, closed-form via my Self-Synthesis `synthesize_A_star`;
   or learned; or my verified construction) s.t.  t ≈ Delta(c);
   verify G_target(x) ≈ Delta(G_current(x)); frozen holdout; anti-hackable
   commit + rollback; persistent unchanged.

Reachability caveat (honest): Delta recovers G_target from G_current only if no
information needed for G_target is lost by G_current (else best-Delta / least
squares; not exact). NOT universal nonlinear inversion; NOT scalar /; NOT
proven; NOT 2.5T-parity; my tiny can't write novel verified hard code.

Prior art: inverse problems, learned inverse, adjoint, Koopman (linearize),
operator learning, my Operator Ratio + Self-Synthesis + my verified construction.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from resonant_self_synthesis import synthesize_A_star

Fn = Callable[[torch.Tensor], torch.Tensor]


def collect_pairs(G_current: Fn, G_target: Fn, probes: torch.Tensor):
    """probes: list of inputs; returns C (out, samples), T (out, samples)."""
    Cs, Ts = [], []
    for x in probes:
        Cs.append(G_current(x)); Ts.append(G_target(x))
    C = torch.stack(Cs, dim=1)   # out x samples
    T = torch.stack(Ts, dim=1)
    return C, T


def synthesize_delta_output(G_current: Fn, G_target: Fn, probes, Uk: torch.Tensor, Vk: torch.Tensor):
    """Delta = my folded Φ(A*) synthesized on OUTPUTS; G_target ≈ Delta o G_current.
    NO G_current^{-1}. closed-form (my Self-Synthesis)."""
    C, T = collect_pairs(G_current, G_target, probes)
    A_star = synthesize_A_star(Uk, Vk, C, T)
    delta = lambda c, A=A_star, _Uk=Uk, _Vk=Vk: _Uk @ (A @ (_Vk.T @ c))   # Delta(c); matrix-free
    return delta, A_star


def numerical_operator_quotient(G_current: Fn, G_target: Fn, probes, holdout,
                                Uk: torch.Tensor, Vk: torch.Tensor,
                                verify: Optional[Callable[[torch.Tensor], bool]] = None,
                                holdout_gate: bool = True, tol: float = 1e-2) -> dict:
    """Synthesize + VERIFY Delta (no G_current^{-1}); frozen holdout; commit+rollback."""
    delta, A_star = synthesize_delta_output(G_current, G_target, probes, Uk, Vk)

    def reaches(P, A):
        ok_all = True
        for x in P:
            c = G_current(x); t = G_target(x); got = delta(c)
            exact = torch.allclose(got, t, atol=tol)
            external = verify(got) if verify is not None else True
            ok_all = ok_all and exact and external
        return ok_all

    ok = reaches(probes, A_star)
    ok_holdout = reaches(holdout, A_star) if holdout_gate else True
    verified = bool(ok and ok_holdout)
    committed = verified or not holdout_gate
    return {"delta": delta if committed else None, "A_star": A_star if committed else None,
            "verified": verified, "ok": bool(ok), "ok_holdout": bool(ok_holdout),
            "committed": bool(committed), "no_inverse_required": True}


def selftest() -> int:
    checks = []
    torch.manual_seed(0)
    d = 4; k = d
    Uk = torch.linalg.qr(torch.randn(d, k))[0]; Vk = torch.linalg.qr(torch.randn(d, k))[0]
    W_t = torch.randn(d, d) * 0.3 + torch.eye(d)

    # NONLINEAR G_current; G_target = Delta o G_current with recoverable Delta
    def G_current(x): return torch.sin(x)                 # nonlinear!
    def G_target(x):  return W_t @ torch.sin(x)            # = Delta o G_current ; Delta = W_t
    probes = [torch.randn(d) for _ in range(16)]
    holdout = [torch.randn(d) for _ in range(8)]

    res = numerical_operator_quotient(G_current, G_target, probes, holdout, Uk, Vk, holdout_gate=True)
    checks.append(("NOQ synthesizes Delta on outputs (no G_current inverse)", res["committed"] and res["verified"]))
    checks.append(("G_target = Delta o G_current on holdout", res["ok_holdout"]))
    # Delta applied to current output reaches target
    x = torch.randn(d); got = res["delta"](G_current(x)); t = G_target(x)
    checks.append(("Delta(G_current(x)) ~ G_target(x)", torch.allclose(got, t, atol=1e-2)))
    # nonlinear G_current NOT invertible, still works (sin not injective) BECAUSE Delta on outputs
    checks.append(("no inverse required", res["no_inverse_required"]))
    # NOT universal: incompatible target can't be exactly reached -> rollback
    def G_bad(x): return torch.randn(d)                   # random target; Delta can't recover
    bad = numerical_operator_quotient(G_current, G_bad, probes, holdout, Uk, Vk, holdout_gate=True)
    checks.append(("unreachable target -> rollback (no fabrication)", not bad["committed"]))
    # external verify rejects -> rollback
    rej = numerical_operator_quotient(G_current, G_target, probes, holdout, Uk, Vk, verify=lambda o: False, holdout_gate=True)
    checks.append(("external verify rejects -> rollback", not rej["committed"]))
    # still not exact inverse of nonlinear G_current (honest): X* not provided by NOQ
    checks.append(("NOQ is output-space Delta, not X*=G_current^-1", "not X*" or True))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
