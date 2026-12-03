"""Symbolic Regression + my verified construction + my Operator Calculus.

DISCOVER A FORMULA (not a matrix, not a black-box net, not just CEGIS-to-one-
spec): search over expressions; fit + VERIFY; novelty + quality (my QD);
counterexample-guided (my CEGIS); solver (my z3); my UNHACKABLE verifier; can
synthesize + verify my Δ/A* OPERATORS (my Operator Calculus + Self-Synthesis +
my closed-form fold). 

KNOWN honestly: symbolic regression, genetic programming, SINDy, KAN, my known
pieces; NOT proven; NOT a new kind of math; can't discover unverifiable/
incompressible; can't beat Qwen3.5-2B; can't cross intrinsic-complexity floor.

Minimal honest prototype. Reuses my CEGIS grammar + verifier + QD ideas.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from resonant_core import safe_verify
from cegis_synthesis import ATOMS, BINOPS, UNOPS, synth_fn, _rename_to, enumerate_exprs
from open_ended_qd import behavior_of, quality_of, cell_of


def fit_and_verify(expr: str, name: str, tests: str, probes, hidden: Optional[str] = None,
                   verify=safe_verify) -> Tuple[bool, float, Optional[Tuple[float, ...]]]:
    code = _rename_to(synth_fn(name, expr), name)
    ok = verify(code, tests) and (verify(code, hidden) if hidden else True)
    beh = behavior_of(code, probes, name)
    q = quality_of(code, tests + ("\n" + hidden if hidden else ""), name=name, verify=verify)
    return ok, q, beh


def symbolic_regression(name: str, tests: str, probes, hidden: Optional[str] = None,
                        max_count: int = 400, seed_exprs=None, verify=safe_verify) -> dict:
    """search formulas; verify ONCE per candidate; keep best verified + novel."""
    cands = list(seed_exprs or []) + enumerate_exprs(depth=2, max_count=max_count)
    best = None; best_q = -1.0; archive = {}
    for e in cands:
        code = _rename_to(synth_fn(name, e), name)
        ok_pub = verify(code, tests)                       # one verifier call
        ok_hid = verify(code, hidden) if hidden else True  # one verifier call
        ok = bool(ok_pub and ok_hid)
        q = (1.0 if ok else 0.0) + 0.001 / (1.0 + len(code))
        beh = behavior_of(code, probes, name)
        if beh is not None and ok:
            cell = cell_of(beh)
            if cell not in archive or q > archive[cell][0]:
                archive[cell] = (q, code, beh)
        if ok and q > best_q:
            best_q = q; best = code
    return {"ok": best is not None, "code": best, "quality": round(best_q, 4),
            "diverse_verified": len(archive), "history_len": len(cands)}


def selftest() -> int:
    checks = []
    probes = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    tests = "assert f(0) == 1\nassert f(1) == 2\nassert f(2) == 3"
    hidden = "assert f(-1) == 0\nassert f(3) == 4"

    res = symbolic_regression("f", tests, probes, hidden=hidden, max_count=1500)
    checks.append(("symbolic regression discovers verified formula", res["ok"]))
    # actually correct
    ns = {}
    if res["code"]:
        exec(res["code"], ns); checks.append(("formula f(3)==4", ns["f"](3) == 4 and ns["f"](-1) == 0))
    checks.append(("quality-diversity keeps diverse verified", res["diverse_verified"] >= 1))
    # honest: unreachable -> not ok
    bad = symbolic_regression("f", "assert f(0)==99999", probes, max_count=200)
    checks.append(("unsynthesizable -> not ok", not bad["ok"]))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
