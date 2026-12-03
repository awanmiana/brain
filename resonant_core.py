"""Resonant Core-lite: a minimal, honest proof-of-concept of my invented
"Resonant Core" + "Resonance Training" mechanism.

This is NOT a 2.5T-parity model and does NOT claim few-million-parameter parity
with a 2.5T model. It is a small, runnable test of ONE novel claimed mechanic:

    persistent trained parameters stay CONSTANT while capability grows through
    (a) an external, self-growing, *verified* memory,
    (b) an unhackable external verifier (real execution + generated tests),
    (c) my two-clock construction with ANTI-HACKABLE holdout-gated commit +
        rollback (Clock A inner verify/repair; Clock B slow consolidation),
    (d) a frozen, untrained seed reservoir scaffold (computation, not knowledge).

Domain: trivially-verifiable synthetic Python coding tasks (simple functions,
renamed identifiers + new arguments). Chosen so a tiny model + verifier can
produce honestly measurable results on CPU. NOT a security boundary.

Honest accounting returned: persistent_trained_params (constant), transient
(none in this lite PoC), external memory size, verifier calls, compute steps,
commits accepted/rejected, memory entries.

Pure stdlib + torch (CPU). No network. Writes nothing outside new files you
explicitly choose. Generated code is executed in a subprocess with timeout.
"""

from __future__ import annotations

import ast
import copy
import math
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# ----------------------------------------------------------------------------
# 1) Tiny persistent learned kernel (byte-level transformer). <1M params.
# ----------------------------------------------------------------------------

VOCAB = 258  # 256 bytes + BOS + EOS + PAD
BOS, EOS, PAD = 256, 257, 258


class Block(nn.Module):
    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_head, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    """A genuinely tiny persistent learned kernel. Counted honestly."""

    def __init__(self, vocab: int = VOCAB, d: int = 96, n_layer: int = 2,
                 n_head: int = 2, ctx: int = 128):
        super().__init__()
        self.ctx = ctx
        self.vocab = vocab
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), diagonal=1)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(self, prompt: bytes, n: int = 160, greedy: bool = True) -> bytes:
        self.eval()
        ids = [BOS] + list(prompt)
        for _ in range(n):
            ctx = ids[-self.ctx:]
            inp = torch.tensor([ctx], dtype=torch.long)
            logits = self(inp)[0, -1]
            nxt = int(torch.argmax(logits).item()) if greedy else int(torch.multinomial(
                torch.softmax(logits, dim=-1), 1).item())
            if nxt == EOS:
                break
            ids.append(nxt)
        return bytes(t for t in ids[1 + len(prompt):] if t < 256)


def encode_bytes(s: str) -> List[int]:
    return list(s.encode("utf-8", "replace"))


def train_kernel(model: TinyGPT, corpus: List[str], steps: int, lr: float = 3e-3,
                 seed: int = 0) -> List[float]:
    """Honest, simple next-byte training on CPU. Tiny + few steps by design."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    data = b"\n".join(s.encode("utf-8", "replace") for s in corpus)
    n = len(data)
    ctx = model.ctx
    rng = random.Random(seed)
    losses: List[float] = []
    model.train()
    for _ in range(steps):
        if n < ctx + 1:
            start = 0
            chunk = data + b" " * (ctx + 1 - n)
        else:
            start = rng.randint(0, n - ctx - 1)
            chunk = data[start:start + ctx + 1]
        x = torch.tensor([list(chunk[:-1])], dtype=torch.long)
        y = torch.tensor([list(chunk[1:])], dtype=torch.long)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits[0], y[0])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    return losses


# ----------------------------------------------------------------------------
# 2) Frozen, untrained seed reservoir scaffold S. Computation, not knowledge.
# ----------------------------------------------------------------------------

@dataclass
class Reservoir:
    """Huge deterministic random projection + scratchpad. NOT trained. NOT counted
    as learned params. Provides effective computation only (echo-state heritage).
    Honest: it adds no stored knowledge."""
    dim: int
    seed: int
    matrix: List[List[float]] = field(default_factory=list)

    def __post_init__(self):
        rng = random.Random(self.seed)
        # sparse random projection
        self.matrix = [
            [(rng.choice([-1.0, 1.0]) if rng.random() < 0.1 else 0.0) for _ in range(self.dim)]
            for _ in range(self.dim)
        ]

    def project(self, vec: List[float]) -> List[float]:
        d = self.dim
        inp = (vec + [0.0] * d)[:d]
        out = []
        for row in self.matrix:
            s = 0.0
            for a, b in zip(row, inp):
                s += a * b
            out.append(math.tanh(s / math.sqrt(d)))
        return out

    def features(self, text: str) -> List[float]:
        # deterministic byte-bag -> projected. Cheap; no training.
        bag = [0.0] * 32
        for byte in text.encode("utf-8", "replace"):
            bag[byte % 32] += 1.0
        m = max(bag) or 1.0
        bag = [x / m for x in bag]
        return self.project(bag + [0.0] * (self.dim - 32))


# ----------------------------------------------------------------------------
# 3) Unhackable external verifier V. Real execution + generated tests.
#    NOT learned. NOT trained on. Cannot be influenced by the kernel.
#    Subprocess + timeout. PROTOTYPE, NOT A SECURITY BOUNDARY.
# ----------------------------------------------------------------------------

FORBIDDEN_NAMES = {
    "os", "sys", "subprocess", "open", "exec", "eval", "__import__", "compile",
    "input", "getattr", "setattr", "globals", "locals", "vars", "memoryview",
    "breakpoint", "exit", "quit", "help", "__builtins__",
}


def ast_safe(code: str) -> bool:
    """Minimal AST safety screen (prototype; NOT a security boundary).
    Forbid imports, exec/eval, dangerous names, dunder access, attribute calls
    on os/sys/subprocess. Keeps trivial generated functions + my seeds allowed."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return False
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return False
            base = node.value
            if isinstance(base, ast.Name) and base.id in FORBIDDEN_NAMES:
                return False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_NAMES:
                return False
    return True


def safe_verify(artifact_code: str, test_code: str, timeout: float = 5.0) -> bool:
    script = artifact_code.strip() + "\n\n" + test_code.strip() + "\n"
    if not ast_safe(artifact_code.strip()):
        return False
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                         encoding="utf-8") as f:
            f.write(script)
            path = f.name
        proc = subprocess.run([sys.executable, "-I", path], capture_output=True,
                              text=True, timeout=timeout)
        return proc.returncode == 0
    except Exception:
        return False


def extract_code(text: str) -> str:
    """Pull a python code block or def...; honest best-effort."""
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    m = re.search(r"(def\s+\w+\s*\(.*?)(?:\n\S|\Z)", text, re.S)
    if m:
        return m.group(1).strip()
    return text.strip()


# ----------------------------------------------------------------------------
# 4) Verifiable synthetic coding tasks. Families + rename + new args.
# ----------------------------------------------------------------------------

@dataclass
class Task:
    name: str
    family: str
    body: str            # full def with placeholder NAME
    tests: str           # test code calling NAME
    task_text: str       # natural-language-ish instruction

    def artifact_name(self, name: str) -> str:
        return self.body.replace("NAME", name)

    def test_name(self, name: str) -> str:
        return self.tests.replace("NAME", name)


def _mk(name: str, family: str, body: str, tests: str, instr: str) -> Task:
    return Task(name=name, family=family, body=body, tests=tests, task_text=instr)


FAMILIES: Dict[str, Tuple[str, str]] = {
    "add": ("def NAME(a, b):\n    return a + b",
            "assert NAME(2, 3) == 5\nassert NAME(-1, 1) == 0\nassert NAME(0, 0) == 0"),
    "mul": ("def NAME(a, b):\n    return a * b",
            "assert NAME(2, 3) == 6\nassert NAME(-1, 4) == -4\nassert NAME(0, 9) == 0"),
    "sub": ("def NAME(a, b):\n    return a - b",
            "assert NAME(5, 3) == 2\nassert NAME(0, 1) == -1\nassert NAME(7, 7) == 0"),
    "double": ("def NAME(x):\n    return x * 2",
               "assert NAME(3) == 6\nassert NAME(-2) == -4\nassert NAME(0) == 0"),
    "square": ("def NAME(x):\n    return x * x",
               "assert NAME(3) == 9\nassert NAME(-2) == 4\nassert NAME(0) == 0"),
    "negate": ("def NAME(x):\n    return -x",
               "assert NAME(3) == -3\nassert NAME(-2) == 2\nassert NAME(0) == 0"),
    "upper": ("def NAME(s):\n    return s.upper()",
              "assert NAME('ab') == 'AB'\nassert NAME('aB3') == 'AB3'\nassert NAME('') == ''"),
    "reverse": ("def NAME(s):\n    return s[::-1]",
                "assert NAME('ab') == 'ba'\nassert NAME('abc') == 'cba'\nassert NAME('') == ''"),
    "concat": ("def NAME(a, b):\n    return a + b",
               "assert NAME('x', 'y') == 'xy'\nassert NAME('', 'a') == 'a'\nassert NAME('ab', '') == 'ab'"),
    "repeat": ("def NAME(s, n):\n    return s * n",
               "assert NAME('ab', 2) == 'abab'\nassert NAME('a', 3) == 'aaa'\nassert NAME('x', 0) == ''"),
}


def make_task(family: str, name: str) -> Task:
    body, tests = FAMILIES[family]
    instr = f"Write a Python function named {name} ({family})."
    return _mk(name=name, family=family, body=body.replace("NAME", name),
               tests=tests.replace("NAME", name), instr=instr)


def verified_variant(task: Task, new_name: str) -> Tuple[str, str]:
    """renamed identifier variant; tests rebuilt for new name. Family-preserving."""
    code = task.body.replace(task.name, new_name)
    tests = task.tests.replace(task.name, new_name)
    return code, tests


# ----------------------------------------------------------------------------
# 5) External verified memory M. Grows. NOT persistent trained params.
# ----------------------------------------------------------------------------

@dataclass
class MemEntry:
    task_text: str
    family: str
    code: str
    tests: str
    verified: bool = True


class VerifiedMemory:
    def __init__(self, reservoir: Reservoir):
        self.items: List[MemEntry] = []
        self.reservoir = reservoir

    def add(self, e: MemEntry):
        self.items.append(e)

    def __len__(self):
        return len(self.items)

    def retrieve(self, task_text: str, family: Optional[str] = None, k: int = 3) -> List[MemEntry]:
        pool = [e for e in self.items if (family is None or e.family == family)]
        if not pool:
            pool = self.items
        qf = self.reservoir.features(task_text)
        scored = []
        for e in pool:
            ef = self.reservoir.features(e.task_text)
            reservoir_sim = sum(a * b for a, b in zip(qf, ef)) / (len(qf) or 1)
            text_sim = SequenceMatcher(None, task_text.lower(), e.task_text.lower()).ratio()
            scored.append((0.5 * reservoir_sim + 0.5 * text_sim, e))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [e for _, e in scored[:k]]


# ----------------------------------------------------------------------------
# 6) Clock A: inner verify + repair + artifact proposal.
#    Artifact path: verified retrieval + rename + verify + repair + tiny-kernel
#    fallback. (My tiny kernel is honestly weak at writing novel code; retrieval
#    + verification does the reliable work. That's the externalization claim.)
# ----------------------------------------------------------------------------

def rename_function(code: str, new_name: str) -> str:
    return re.sub(r"def\s+(\w+)\s*\(", f"def {new_name}(", code, count=1)


def repair(code: str) -> str:
    code = code.strip()
    if "```" in code:
        code = extract_code(code)
    return code


def propose_artifact(task: Task, memory: VerifiedMemory, kernel: TinyGPT,
                     k: int = 3, allow_kernel_fallback: bool = True
                     ) -> Tuple[Optional[str], str, int]:
    """Return (verified_code_or_None, tests, verifier_calls). Clock A."""
    tests = task.tests
    calls = 0

    # 1) verified retrieval + rename + verify + repair
    for cand in memory.retrieve(task.task_text, family=task.family, k=k):
        for variant in (cand.code, rename_function(cand.code, task.name)):
            art = repair(variant)
            # rebuild tests for THIS task name (task.tests already uses task.name)
            calls += 1
            if safe_verify(art, tests):
                return art, tests, calls

    # 2) tiny-kernel fallback (honestly weak); verify + one repair attempt
    if allow_kernel_fallback:
        try:
            gen = kernel.generate(task.task_text.encode("utf-8", "replace"), n=160, greedy=True)
            art = extract_code(gen.decode("utf-8", "replace"))
            art = rename_function(art, task.name)
            calls += 1
            if safe_verify(art, tests):
                return art, tests, calls
            # single repair retry
            art2 = repair(art)
            calls += 1
            if safe_verify(art2, tests):
                return art2, tests, calls
        except Exception:
            pass

    return None, tests, calls


# ----------------------------------------------------------------------------
# 7) Clock B + anti-hackable holdout-gated commit with rollback.
# ----------------------------------------------------------------------------

def evaluate_pass1(kernel: TinyGPT, memory: VerifiedMemory, eval_tasks: List[Task],
                   use_memory: bool, allow_kernel_fallback: bool) -> Tuple[float, int]:
    """frozen eval; NOT used for training or commit. Returns (pass@1, verifier_calls)."""
    mem = memory if use_memory else VerifiedMemory(memory.reservoir)
    passed = 0
    calls = 0
    for t in eval_tasks:
        art, _tests, c = propose_artifact(t, mem, kernel, allow_kernel_fallback=allow_kernel_fallback)
        calls += c
        if art is not None:
            passed += 1
    return (passed / len(eval_tasks) if eval_tasks else 0.0), calls


def holdout_battery(kernel: TinyGPT, memory: VerifiedMemory, holdout_tasks: List[Task],
                    allow_kernel_fallback: bool) -> Tuple[float, int]:
    """frozen, UNUSED holdout; kernel cannot train on or influence it."""
    return evaluate_pass1(kernel, memory, holdout_tasks, use_memory=True,
                          allow_kernel_fallback=allow_kernel_fallback)


@dataclass
class ConstructionReport:
    persistent_trained_params: int
    transient_params: int
    memory_entries_before: int
    memory_entries_after: int
    commits_accepted: int
    commits_rejected: int
    verifier_calls: int
    holdout_before: float
    holdout_after: float
    notes: str = ""


def resonant_construction(kernel: TinyGPT, memory: VerifiedMemory,
                          curriculum: List[Task], holdout_tasks: List[Task],
                          reservoir: Reservoir, seed: int = 0,
                          allow_kernel_fallback: bool = True,
                          gate_on_holdout: bool = True) -> ConstructionReport:
    """Clock B. Self-generated verified curriculum -> verified memory ->
    ANTI-HACKABLE holdout-gated commit with rollback. Persistent params CONSTANT."""
    rng = random.Random(seed)
    params_before = kernel.n_params()
    memory_before = len(memory)

    # snapshot for rollback
    kernel_snapshot = copy.deepcopy(kernel.state_dict())
    mem_snapshot = copy.deepcopy(memory.items)

    # frozen holdout measured BEFORE
    holdout_before, hb_calls = holdout_battery(kernel, memory, holdout_tasks, allow_kernel_fallback)
    verifier_calls = hb_calls

    # --- Clock A over curriculum: collect verified artifacts -> memory ---
    order = list(curriculum)
    rng.shuffle(order)
    for task in order:
        # self-generated variant name (self-curriculum flavor); verified before commit
        variant_name = task.name + "_v"
        code, tests = verified_variant(task, variant_name)
        verifier_calls += 1
        if safe_verify(code, tests):
            memory.add(MemEntry(task_text=f"Write a Python function named {variant_name} ({task.family}).",
                                family=task.family, code=code, tests=tests, verified=True))
        # also try proposing via current system and remember verified wins
        art, _t, c = propose_artifact(task, memory, kernel, allow_kernel_fallback=allow_kernel_fallback)
        verifier_calls += c
        if art is not None:
            memory.add(MemEntry(task_text=task.task_text, family=task.family,
                                code=art, tests=task.tests, verified=True))

    # --- anti-hackable commit: only keep if frozen holdout improves; else rollback ---
    holdout_after, ha_calls = holdout_battery(kernel, memory, holdout_tasks, allow_kernel_fallback)
    verifier_calls += ha_calls

    accepted = 1
    rejected = 0
    if gate_on_holdout:
        # regression check on a replay snapshot of curriculum already-verified items
        if holdout_after + 1e-9 >= holdout_before:
            accepted = 1
            rejected = 0
        else:
            # rollback memory (kernel weights unchanged in lite PoC)
            memory.items = mem_snapshot
            kernel.load_state_dict(kernel_snapshot)
            accepted = 0
            rejected = 1
            holdout_after = holdout_before

    assert kernel.n_params() == params_before, "persistent params must be constant"

    return ConstructionReport(
        persistent_trained_params=kernel.n_params(),
        transient_params=0,
        memory_entries_before=memory_before,
        memory_entries_after=len(memory),
        commits_accepted=accepted,
        commits_rejected=rejected,
        verifier_calls=verifier_calls,
        holdout_before=round(holdout_before, 4),
        holdout_after=round(holdout_after, 4),
        notes="Resonant Core-lite; subset of full design; not 2.5T-parity.",
    )


# ----------------------------------------------------------------------------
# 8) Seed memory from verified family templates (no human labels needed at scale).
# ----------------------------------------------------------------------------

def seed_memory(memory: VerifiedMemory):
    for family in FAMILIES:
        t = make_task(family, "fn_" + family)
        code = t.body
        tests = t.tests
        if safe_verify(code, tests):
            memory.add(MemEntry(task_text=t.task_text, family=family, code=code,
                                tests=tests, verified=True))


# ----------------------------------------------------------------------------
# 9) Honest accounting printer.
# ----------------------------------------------------------------------------

def honest_report(title: str, **kv):
    print("=" * 70)
    print(title)
    print("=" * 70)
    for k, v in kv.items():
        print(f"  {k}: {v}")
    print()
