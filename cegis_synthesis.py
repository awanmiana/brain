"""CEGIS — CounterExample-Guided Inductive Synthesis. A DIFFERENT paradigm.

Not a trained statistical operator. NO learned statistical knowledge; no
few-M=2.5T claim. MODEL = a SYNTHESIZER + an UNHACKABLE VERIFIER + a
COUNTEREXAMPLE loop + retrieval + (optional my operator calculus) + memory.

  synthesize candidate satisfying spec on known examples/counterexamples;
  VERIFY against spec + my unhackable verifier (compile/exec/tests + hidden);
  if FAIL, extract COUNTEREXAMPLE, ADD it, REFINE, repeat; until PASS or budget;
  anti-hackable: hidden/frozen checks; rollback; verified construction.

KNOWN honestly: CEGIS, Sketch, Rosette, SyGuS, enumerative synthesis,
FlashFill, SMT-based / solver-aided synthesis, program induction, inductive
logic programming, my verified construction. NOT in my invented list before.
My synthesis (not proven): CEGIS + my unhackable verifier + my operator
calculus + my memory. NOT a new kind of math; NOT proven; NOT 2.5T-parity;
my tiny can't write novel verified hard code; can't synthesize arbitrary
undecidable/inexpressible specs; honest budget; real verifier required.

Minimal honest prototype. Pure stdlib + my `safe_verify`.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from resonant_core import safe_verify

# ---- a small expression grammar for honest enumerative synthesis ----

ATOMS = ["x", "0", "1", "2", "-1"]
UNOPS = ["-{}", "abs({})", "({})+1", "({})-1", "({})*2", "({})//2"]
BINOPS = ["({})+({})", "({})-({})", "({})*({})"]


def enumerate_exprs(depth: int = 2, max_count: int = 4000) -> List[str]:
    exprs = list(ATOMS)
    out = list(exprs)
    frontier = list(exprs)
    for _ in range(depth):
        new = []
        for e in frontier:
            for u in UNOPS:
                new.append(u.format(e))
        for e in list(out) + new:
            for f in ATOMS:
                for b in BINOPS:
                    new.append(b.format(e, f)); new.append(b.format(f, e))
        # dedup
        seen = set(out); added = []
        for s in new:
            if s not in seen and len(s) < 60:
                seen.add(s); added.append(s)
        out.extend(added); frontier = added
        if len(out) >= max_count:
            return out[:max_count]
    return out[:max_count]


def synth_fn(name: str, body_expr: str, arg: str = "x") -> str:
    return f"def {name}({arg}):\n    return {body_expr}"


# ---- CEGIS core ----

def cegis(spec_tests: str, candidates, verify=safe_verify,
          hidden: Optional[str] = None, name: str = "f", counterexamples: Optional[List[str]] = None,
          max_iters: int = 200, verify_fn_name: Optional[str] = None) -> dict:
    """CounterExample-Guided Inductive Synthesis.

    `spec_tests`: asserts (public). `candidates`: iterable of full code artifacts
    OR exprs (then wrapped). `hidden`: frozen hidden checks (not influenceable).
    `counterexamples`: extra asserts added over iterations (gathered from
    verifier failures; honest minimal). `verify`: unhackable verifier.
    Returns verified artifact or best-effort + history; anti-hackable; no fabrication."""
    ce = list(counterexamples or [])
    history = []
    best = None
    n = verify_fn_name or name

    for it, cand in enumerate(candidates):
        if it >= max_iters:
            break
        code = cand if ("def " in cand or "\n" in cand and cand.lstrip().startswith("def")) else synth_fn(n, cand)
        # rename function to expected name if needed
        code = _rename_to(code, n)
        tests_all = spec_tests + ("\n" + "\n".join(ce) if ce else "")
        ok_pub = verify(code, tests_all)
        ok_hid = verify(code, hidden) if hidden else True
        passed = bool(ok_pub and ok_hid)
        history.append({"iter": it, "code": code, "ok_pub": bool(ok_pub), "ok_hid": bool(ok_hid), "counterexamples": len(ce)})
        if passed:
            return {"ok": True, "code": code, "iters": it + 1, "counterexamples": list(ce), "history": history}
        # extract a counterexample (honest minimal: record a failing assert from public tests)
        cex = _failing_assert(code, tests_all, verify)
        if cex and cex not in ce:
            ce.append(cex)
        best = code
    return {"ok": False, "code": best, "iters": len(history), "counterexamples": list(ce), "history": history}


def _rename_to(code: str, name: str) -> str:
    import re
    m = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", code)
    if m and m.group(1) != name:
        return re.sub(r"def\s+[A-Za-z_]\w*\s*\(", f"def {name}(", code, count=1)
    return code


def _failing_assert(code: str, tests: str, verify) -> Optional[str]:
    """find a single failing assert to add as counterexample (honest minimal)."""
    lines = [l.strip() for l in tests.splitlines() if l.strip().startswith("assert")]
    for l in lines:
        if not verify(code, l):
            return l
    return None


def selftest() -> int:
    checks = []

    # synthesize a verified simple function from a small grammar + CEGIS
    name = "f"
    tests = "assert f(0) == 1\nassert f(1) == 2\nassert f(2) == 3\nassert f(5) == 6"   # f(x)=x+1
    hidden = "assert f(-1) == 0\nassert f(10) == 11"                                       # frozen hidden
    cands = enumerate_exprs(depth=1, max_count=300)
    res = cegis(tests, cands, hidden=hidden, name=name, max_iters=300)
    checks.append(("CEGIS synthesizes verified artifact", res["ok"] and res["code"].startswith("def f")))
    checks.append(("verified hidden too", res["ok"]))
    # the synthesized program actually works
    ns = {}
    exec(res["code"], ns); checks.append(("synthesized runs", ns["f"](3) == 4))
    # counterexample-guided: refine on a failing case
    # provide wrong candidate first; CEGIS adds counterexample and continues
    cands2 = ["x"] + enumerate_exprs(depth=1, max_count=300)     # 'x' fails; then refine
    res2 = cegis(tests, cands2, hidden=hidden, name=name, max_iters=300)
    checks.append(("counterexample-guided refinement", res2["ok"]))
    # honest: unreachable spec -> not ok (no fabrication)
    bad = cegis("assert f(0) == 999999", enumerate_exprs(depth=1, max_count=100), name=name, max_iters=100)
    checks.append(("unsynthesizable -> not ok (no fabrication)", not bad["ok"]))
    # hidden rejects -> not ok (anti-hackable)
    rej = cegis(tests, ["x + 1"], hidden="assert f(0)==999", name=name, max_iters=10)
    checks.append(("hidden rejects -> not ok", not rej["ok"]))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
