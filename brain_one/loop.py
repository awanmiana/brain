"""Verifier-gated proposal loop: propose -> verify -> repair -> best-of-N.

The neural model only proposes. Correctness is decided by execution.
"""

from __future__ import annotations

import re
import time

from .verify import extract_code, run_error, safe_verify


def rename_fn(code: str, new_name: str) -> str:
    return re.sub(r"def\s+(\w+)\s*\(", "def %s(" % new_name, code, count=1)


def task_prompt(instruction: str, name: str, tests: str = "") -> str:
    p = "# task: write a Python function named %s\n# %s\n" % (name, instruction)
    if tests:
        p += "# public tests:\n" + tests.strip() + "\n"
    p += "def %s(" % name
    return p


def generate_candidates(model, vocab, prompt, n=8, max_new=192, temperature=0.8,
                        top_k=40, device=None):
    ids = vocab.encode(prompt)
    max_ctx = getattr(getattr(model, "cfg", None), "max_seq", 1024)
    ids = ids[-(max_ctx - max_new):] if len(ids) > max_ctx - max_new else ids
    outs = []
    for i in range(n):
        temp = 0.0 if i == 0 else temperature
        gen = model.generate(ids, n=max_new, temperature=temp, top_k=top_k)
        outs.append(vocab.decode(gen))
    return outs


def solve(task, name, tests, model, vocab, n=8, rounds=2, max_new=192,
          temperature=0.8, top_k=40, device=None):
    """Best-of-N + repair. `tests` are the tests the solver is allowed to see."""
    t0 = time.time()
    attempts = 0
    seen = set()
    last_err = ""
    for rnd in range(max(1, rounds)):
        prompt = task_prompt(task, name, tests if rnd == 0 else "")
        if rnd > 0 and last_err:
            prompt += (
                "# previous attempt failed with:\n# "
                + last_err.replace("\n", "\n# ")[:800]
                + "\n# fix it and emit ONLY the function\n"
            )
        for raw in generate_candidates(model, vocab, prompt, n=n, max_new=max_new,
                                       temperature=temperature, top_k=top_k,
                                       device=device):
            attempts += 1
            code = extract_code(raw)
            if not code or "def " not in code:
                continue
            code = rename_fn(code, name)
            key = code.strip()
            if key in seen:
                continue
            seen.add(key)
            if safe_verify(code, tests):
                return dict(ok=True, code=code, attempts=attempts,
                            seconds=time.time() - t0, rounds=rnd + 1)
            last_err = run_error(code, tests)
    return dict(ok=False, code="", attempts=attempts,
                seconds=time.time() - t0, rounds=rounds)
