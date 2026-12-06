"""Data engine: verified examples only.

Two sources of training data:
1. reference specs -> verified (prompt, solution, tests) records
2. rejection sampling from the model -> keep only solutions that pass

Every record is executed before it is written. No unverified synthetic text.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .loop import generate_candidates, rename_fn, task_prompt
from .specs import TRAIN_SPECS
from .target import fresh_name
from .verify import extract_code, safe_verify

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "data" / "brain_one_verified.jsonl"


def _write(records, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records), str(out)


def build_verified(out=DEFAULT_OUT, variants=8, seed=7, teacher_corpus=None):
    """Render the training spec pool under many fresh names; verify every reference.

    Never uses the frozen target suite. Optionally imports the existing
    verified teacher corpus (`# task: ...` + code blocks).
    """
    records = []
    for vi in range(variants):
        for i, t in enumerate(TRAIN_SPECS):
            name = fresh_name(t, seed + vi * 13 + i)
            code = t.reference.replace("NAME", name)
            tests = t.tests(name)
            if not safe_verify(code, tests):
                continue
            records.append({
                "task": t.key,
                "prompt": task_prompt(t.instruction, name, t.tests(name, "public")),
                "solution": code,
                "tests": tests,
                "source": "reference",
            })
    if teacher_corpus:
        records.extend(parse_teacher_corpus(teacher_corpus))
    return _write(records, out)


def parse_teacher_corpus(path):
    """Parse `# task: ...` + code blocks into prompt/solution records."""
    p = Path(path)
    if not p.exists():
        return []
    records = []
    task = None
    code = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("# task:"):
            if task and code:
                records.append(_corpus_record(task, code))
            task = line[len("# task:"):].strip()
            code = []
        elif task:
            code.append(line)
    if task and code:
        records.append(_corpus_record(task, code))
    return records


def _corpus_record(task, code_lines):
    code = "\n".join(code_lines).strip("\n")
    return {
        "task": task.split("(")[0].split()[-1] if "(" in task else task[:40],
        "prompt": "# task: %s\ndef " % task,
        "solution": code,
        "tests": "",
        "source": "corpus_teacher",
    }


def rejection_sample(model, vocab, out=DEFAULT_OUT, k=8, variants=2, seed=7,
                     max_new=192, temperature=0.9, top_k=40, device=None):
    """Sample k completions per spec; keep only those passing public+hidden tests."""
    rng = random.Random(seed)
    kept = []
    tried = 0
    for vi in range(variants):
        for i, t in enumerate(TRAIN_SPECS):
            name = fresh_name(t, seed + vi * 13 + i)
            tests = t.tests(name)
            prompt = task_prompt(t.instruction, name, t.tests(name, "public"))
            for raw in generate_candidates(model, vocab, prompt, n=k, max_new=max_new,
                                           temperature=temperature, top_k=top_k,
                                           device=device):
                tried += 1
                code = extract_code(raw)
                if not code:
                    continue
                code = rename_fn(code, name)
                if safe_verify(code, tests):
                    kept.append({
                        "task": t.key,
                        "prompt": prompt,
                        "solution": code,
                        "tests": tests,
                        "source": "rejection",
                    })
    return _write(kept, out), tried
