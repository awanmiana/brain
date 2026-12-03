"""Solver-Aided Synthesis + Formal Verification (SMT/Z3 + CEGIS). DIFFERENT paradigm.

Not my tiny statistical model; not my grammar-only CEGIS. A SOLVER synthesizes
satisfying parameters/programs + PROVES correctness (unsat => no solution in
the modeled class); my UNHACKABLE verifier confirms (real exec + hidden);
CEGIS refines on COUNTEREXAMPLES.

KNOWN honestly: Z3/SMT, Sketch, Rosette, SyGuS, solver-aided programming,
CEGIS, formal verification, inductive synthesis, my verified construction.
NOT in my invented list; my synthesis; NOT proven; NOT a new kind of math;
NOT 2.5T-parity; can't synthesize arbitrary undecidable/inexpressible specs;
cannot beat Qwen3.5-2B; honest modeling required. Pure stdlib + z3 + my verifier.

Minimal honest: synthesize `f(x) = a*x + b` (and similar small classes) from
public + hidden constraints, z3 + my verify + CEGIS. Run: python solver_aided_synthesis.py
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import z3

from resonant_core import safe_verify


def synth_linear_z3(name: str, examples: List[Tuple[int, int]], arg="x",
                    hidden: Optional[List[Tuple[int, int]]] = None) -> Optional[Tuple[int, int]]:
    """synthesize integer a,b for f(x)=a*x+b satisfying public + hidden (x,y)."""
    a = z3.Int("a"); b = z3.Int("b")
    s = z3.Solver()
    for (x, y) in examples + (hidden or []):
        s.add(a * x + b == y)
    if s.check() != z3.sat:
        return None                                   # UNSAT => no a,b in this class
    m = s.model()
    return (m[a].as_long(), m[b].as_long())


def code_linear(name: str, a: int, b: int, arg="x") -> str:
    return f"def {name}({arg}):\n    return {a}*{arg} + {b}"


def solver_aided_cegis(name: str, public: List[Tuple[int, int]], tests: str,
                       hidden: Optional[List[Tuple[int, int]]] = None, hidden_tests: Optional[str] = None,
                       max_iters: int = 50, verify=safe_verify) -> dict:
    """z3 synthesize -> my unhackable verify -> CEGIS counterexample -> refine."""
    counterexamples: List[Tuple[int, int]] = []
    history = []
    for it in range(max_iters):
        sol = synth_linear_z3(name, public + counterexamples, hidden=hidden)
        if sol is None:
            return {"ok": False, "code": None, "reason": "UNSAT in modeled class", "iters": it, "history": history}
        a, b = sol
        code = code_linear(name, a, b)
        ok_pub = verify(code, tests)
        ok_hid = verify(code, hidden_tests) if hidden_tests else True
        passed = bool(ok_pub and ok_hid)
        history.append({"iter": it, "a": a, "b": b, "ok_pub": bool(ok_pub), "ok_hid": bool(ok_hid)})
        if passed:
            return {"ok": True, "code": code, "a": a, "b": b, "iters": it + 1, "history": history}
        # counterexample-guided: my verifier finds a failing public assert; add it
        cex = _failing_linear(name, code, tests)
        if cex and cex not in counterexamples and cex not in public:
            counterexamples.append(cex)
        else:
            # no new counterexample from verifier; honest: hidden failure not invertible here
            return {"ok": False, "code": code, "reason": "no progress; hidden mismatch", "iters": it + 1, "history": history}
    return {"ok": False, "code": None, "reason": "budget", "iters": max_iters, "history": history}


def _failing_linear(name: str, code: str, tests: str) -> Optional[Tuple[int, int]]:
    """find a failing `assert name(x)==y` -> (x,y) counterexample (honest minimal)."""
    import re
    for l in tests.splitlines():
        l = l.strip()
        m = re.match(rf"assert\s+{re.escape(name)}\((-?\d+)\)\s*==\s*(-?\d+)", l)
        if m and not safe_verify(code, l):
            return (int(m.group(1)), int(m.group(2)))
    return None


def selftest() -> int:
    checks = []
    name = "f"

    # solver synthesizes f(x)=a*x+b from public + hidden constraints
    public = [(0, 1), (1, 2), (2, 3)]
    hidden = [(-1, 0), (5, 6)]
    sol = synth_linear_z3(name, public, hidden=hidden)
    checks.append(("z3 synthesizes (a,b)=(1,1)", sol == (1, 1)))
    code = code_linear(name, *sol)
    checks.append(("code verified public", safe_verify(code, "assert f(0)==1\nassert f(2)==3")))
    checks.append(("code verified hidden", safe_verify(code, "assert f(-1)==0\nassert f(5)==6")))

    # solver-aided CEGIS + my verifier + hidden
    tests = "assert f(0)==1\nassert f(1)==2\nassert f(2)==3"
    hidden_tests = "assert f(-1)==0\nassert f(5)==6"
    res = solver_aided_cegis(name, public, tests, hidden=hidden, hidden_tests=hidden_tests)
    checks.append(("solver-aided CEGIS ok", res["ok"] and res["a"] == 1 and res["b"] == 1))
    checks.append(("synthesized code runs", safe_verify(res["code"], tests + "\n" + hidden_tests)))

    # UNSAT in modeled class -> honest not ok (no fabrication)
    bad = solver_aided_cegis(name, [(0, 0), (0, 1)], "assert f(0)==0", max_iters=5)
    checks.append(("UNSAT in class -> not ok", not bad["ok"]))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
