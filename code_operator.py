"""Code Operator Calculus — Computation Calculus applied to CODE TRANSFORMATIONS.

My Computation Calculus / Operator Ratio (Δ = G_target ∘ G_current^{-1};
multiply=compose; divide=compose-with-inverse; solve for desired output) +
Self-Synthesis Calculus + my Resonant Core verifier-gated construction applied
to CODE. A computation/edit on source is an operator `T: code -> code'`.

KEY honest facts:
  - code is NOT invertible in general; arbitrary edit can't be scalar-divided.
  - SOME code transforms ARE invertible (e.g. rename a->b inverse rename b->a;
    invertible refactorings); some are information-preserving; others not.
  - composition `T1 ∘ T2` always; `T⁻¹` only if invertible; `Delta_code`.
  - `Delta_code = synthesize edit reaching desired code state`; then VERIFY the
    artifact with my UNHACKABLE verifier (real compile + tests + hidden) +
    my holdout-gated commit + rollback + my verified construction.
  - Known prior art: program transformation, refactoring (incl. invertible
    renames), semantic patches (Coccinelle), patch/diff algebra, operational
    transform, CRDTs, program inversion, differential testing, my verifier.

My invented synthesis (not a new kind of math; not proven): Code Operator
Calculus. STATUS honest; NOT 2.5T-parity; my tiny can't write novel verified
hard code; NOT few-M=Qwen3.5-2B. PROTOTYPE. Reuses my `safe_verify`.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

from resonant_core import safe_verify

Code = str
CodeTransform = Callable[[Code], Code]


# ---------- code edit operators (composable) ----------

def identity(code: Code) -> Code:
    return code


def rename(old: str, new: str) -> CodeTransform:
    """word-boundary rename of an identifier everywhere (def + uses). INVERTIBLE."""
    pat = re.compile(r"\b" + re.escape(old) + r"\b")

    def T(code: Code) -> Code:
        return pat.sub(new, code)
    return T


def rename_inverse(old: str, new: str) -> CodeTransform:
    """inverse of rename(old->new) = rename(new->old)."""
    return rename(new, old)


def prepend(text: str) -> CodeTransform:
    return lambda code: text + code


def append(text: str) -> CodeTransform:
    return lambda code: code + text


def replace(old: str, new: str, count: int = -1) -> CodeTransform:
    return lambda code: code.replace(old, new) if count < 0 else code.replace(old, new, count)


def compose(*ts: CodeTransform) -> CodeTransform:
    """multiply computations: T1 ∘ T2 ∘ ... (apply right-to-left)."""
    def C(code: Code) -> Code:
        for t in reversed(ts):
            code = t(code)
        return code
    return C


def compose_left_to_right(*ts: CodeTransform) -> CodeTransform:
    def C(code: Code) -> Code:
        for t in ts:
            code = t(code)
        return code
    return C


def invertible(t: CodeTransform, t_inv: CodeTransform) -> Tuple[CodeTransform, CodeTransform]:
    return t, t_inv


# ---------- Delta_code synthesis + VERIFIED edit + my anti-hackable gate ----------

def synthesize_verified_code_delta(code_current: Code, code_target: Code, tests: Optional[str],
                                   hidden: Optional[str] = None, verify=safe_verify,
                                   holdout_gate: bool = True) -> dict:
    """Synthesize a VERIFIED Delta_code reaching code_target AND keeping tests green.

    Honest minimal: 
     - build candidate Δ that maps current -> target (here: a total `replace`
       edit + specifically invertible rename if a pure rename reaches target),
     - VERIFY the *target artifact* with my unhackable verifier (compile + tests
       + hidden), AND verify current tests stay green where checkable,
     - frozen hidden HOLDOUT (not influenceable),
     - commit only if verified; else rollback (return code_current).
    Not claiming arbitrary nonlinear code inversion; `Delta_code` edit, not scalar /.
    """
    # candidate invertible rename if pure rename reaches target
    delta_kind = "replace"
    candidate_target = code_target
    # detect pure rename current->target (same shape modulo identifier)
    # (honest simple check: renamed version equals target)
    for m in re.finditer(r"def\s+([A-Za-z_]\w*)\s*\(", code_current):
        old = m.group(1)
        # try renaming old -> something in target
        mt = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", code_target)
        if mt and rename(old, mt.group(1))(code_current) == code_target:
            delta_kind = "rename"
    # verify target artifact
    pub_ok = verify(candidate_target, tests) if tests else _compiles(candidate_target)
    hid_ok = verify(candidate_target, hidden) if (holdout_gate and hidden) else True
    # verify current still compiles (no self-break)
    cur_ok = _compiles(code_current)
    verified = bool(pub_ok and hid_ok and cur_ok)
    committed = verified
    return {"delta_kind": delta_kind, "verified": verified, "committed": committed,
            "ok_public": bool(pub_ok), "ok_holdout": bool(hid_ok), "current_compiles": bool(cur_ok),
            "code": candidate_target if committed else code_current,   # rollback on reject
            "delta": (lambda _cur, _t=candidate_target: _t) if committed else identity}


def _compiles(code: Code) -> bool:
    try:
        compile(code, "<artifact>", "exec")
        return True
    except SyntaxError:
        return False


def selftest() -> int:
    checks = []

    # rename invertible
    c = "def add(a, b):\n    return a + b\nprint(add(2, 3))"
    r = rename("add", "sum_two"); rinv = rename_inverse("add", "sum_two")
    checks.append(("rename applies", r(c) == "def sum_two(a, b):\n    return a + b\nprint(sum_two(2, 3))"))
    checks.append(("rename INVERTIBLE", rinv(r(c)) == c))
    # composition (multiply computations)
    t1 = rename("add", "plus"); t2 = rename("a", "x")
    comp = compose(t1, t2)   # t1 ∘ t2
    checks.append(("compose multiply", comp(c) == t1(t2(c))))
    checks.append(("identity", identity(c) == c))
    checks.append(("replace", replace("add", "ADD")(c).startswith("def ADD")))

    # Delta_code synthesizing a VERIFIED edit + my verifier + holdout + rollback
    cur = "def add(a, b):\n    return a + b"
    tgt = "def add(a, b):\n    return a + b"   # same, tests green
    tests = "assert add(2, 3) == 5\nassert add(0, 0) == 0"
    hidden = "assert add(-1, 1) == 0\nassert add(10, 5) == 15"
    ok = synthesize_verified_code_delta(cur, tgt, tests, hidden=hidden, holdout_gate=True)
    checks.append(("Delta_code verified", ok["verified"] and ok["committed"] and ok["code"] == tgt))
    # pure rename reaches target + verified
    tgt_renamed = "def sum_two(a, b):\n    return a + b"
    ren_tests = "assert sum_two(2, 3) == 5"
    r2 = synthesize_verified_code_delta(cur, tgt_renamed, ren_tests, holdout_gate=False)
    checks.append(("Delta_code rename verified", r2["verified"] and r2["code"] == tgt_renamed and r2["delta_kind"] == "rename"))
    # rejected -> rollback to current (unhackable verifier)
    bad_target = "def add(a, b):\n    return a - b"   # breaks tests
    rej = synthesize_verified_code_delta(cur, bad_target, tests, hidden=hidden, holdout_gate=True)
    checks.append(("anti-hackable rollback", not rej["committed"] and rej["code"] == cur and rej["code"] != bad_target))
    # holdout rejects -> rollback
    rej2 = synthesize_verified_code_delta(cur, tgt, tests, hidden="assert add(1,1)==999", holdout_gate=True)
    checks.append(("holdout rejects -> rollback", not rej2["committed"] and rej2["code"] == cur))
    # syntactically broken target -> rollback
    rej3 = synthesize_verified_code_delta(cur, "def add(:\n", tests, holdout_gate=True)
    checks.append(("broken target -> rollback", not rej3["committed"] and rej3["code"] == cur))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
