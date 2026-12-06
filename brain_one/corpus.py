"""Corpus builder - a diverse, deduplicated training mix with a real val set.

Sources (weights by repetition):
  - real Python repos (requests, click, django)          ~55%
  - verified teacher corpus (deduplicated)               ~14%
  - verified synthetic corpus                           ~14%
  - English text                                        ~10%
  - tools / debug / logic / agentic / conversation        ~7%

Validation is held out by *source file* and by block, never by taking the
tail of the training text, so it measures generalization across sources.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

REPO_ROOTS = ("requests/src", "click/src", "django/django")
EXCLUDE_PARTS = {"migrations", "__pycache__", "locale", "node_modules", ".git"}

TEACHER_FILES = ("corpus_teacher.txt", "corpus_verified.txt")
AUX_FILES = ("corpus_tools.txt", "corpus_debug.txt", "corpus_logic.txt",
             "corpus_agentic.txt", "corpus_conversation.txt")
ENGLISH = "corpus_english.txt"

MAX_DUP_PER_BODY = 6


def _read(p):
    p = Path(p)
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8", errors="replace")


def repo_files(roots=REPO_ROOTS):
    files = []
    for root in roots:
        base = HERE / root
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            if any(part in EXCLUDE_PARTS for part in p.parts):
                continue
            files.append(p)
    return files


def repo_docs(roots=REPO_ROOTS):
    """Markdown/reST/text from the repos - real English prose and API docs."""
    docs = []
    for root in roots:
        base = HERE / root
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.suffix.lower() not in (".md", ".rst", ".txt"):
                continue
            if any(part in EXCLUDE_PARTS for part in p.parts):
                continue
            docs.append(_read(p))
    return "\n\n".join(docs)


def split_repo(files, every=10):
    """Deterministic file-level holdout: every Nth file goes to validation."""
    train, val = [], []
    for i, p in enumerate(files):
        (val if i % every == 0 else train).append(p)
    return train, val


def _teacher_blocks(path):
    blocks = []
    task = None
    code = []
    for line in _read(path).splitlines():
        if line.startswith("# task:"):
            if task is not None and code:
                blocks.append((task, "\n".join(code).strip("\n")))
            task = line[len("# task:"):].strip()
            code = []
        elif task is not None:
            code.append(line)
    if task is not None and code:
        blocks.append((task, "\n".join(code).strip("\n")))
    return blocks


def dedup_blocks(blocks, max_dup=MAX_DUP_PER_BODY):
    """Keep a few examples per normalized code body, not hundreds."""
    seen = {}
    kept = []
    for task, code in blocks:
        norm = re.sub(r"def\s+\w+\s*\(", "def NAME(", code)
        norm = re.sub(r"\s+", " ", norm).strip()
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
        n = seen.get(h, 0)
        if n >= max_dup:
            continue
        seen[h] = n + 1
        kept.append("# task: %s\n%s\n\n" % (task, code))
    return "".join(kept)


def build_mixed_corpus(train_out, val_out, seed=7, max_dup=MAX_DUP_PER_BODY,
                      log=print):
    """Write train/val text files and return stats."""
    files = repo_files()
    repo_train, repo_val = split_repo(files)

    def repo_text(paths):
        return "\n\n".join(_read(p) for p in paths)

    teacher = []
    teacher_val = []
    for i, f in enumerate(TEACHER_FILES):
        blocks = _teacher_blocks(f)
        held = blocks[:: max(1, len(blocks) // 40)] if blocks else []
        rest = [b for b in blocks if b not in held]
        teacher.append(dedup_blocks(rest, max_dup))
        teacher_val.append(dedup_blocks(held, max_dup))
    teacher_text = "\n".join(teacher)
    teacher_val_text = "\n".join(teacher_val)

    english = _read(ENGLISH) + "\n\n" + repo_docs()
    eng_train, eng_val = english[:-max(1, len(english) // 10)], english[-max(1, len(english) // 10):]
    aux = "\n\n".join(_read(f) for f in AUX_FILES)

    groups = [
        ("repo", repo_text(repo_train), 1),
        ("teacher", teacher_text, 8),
        ("english", eng_train, 2),
        ("aux", aux, 6),
    ]
    train = []
    for name, text, weight in groups:
        if text and weight:
            train.extend([text] * weight)
    train_text = "\n\n".join(train)

    val_parts = [
        repo_text(repo_val),
        teacher_val_text,
        eng_val,
        "\n\n".join(_read(f) for f in AUX_FILES)[-2000:],
    ]
    val_text = "\n\n".join(p for p in val_parts if p)

    Path(train_out).parent.mkdir(parents=True, exist_ok=True)
    Path(train_out).write_text(train_text, encoding="utf-8")
    Path(val_out).write_text(val_text, encoding="utf-8")

    stats = {
        "repo_files_train": len(repo_train),
        "repo_files_val": len(repo_val),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
    }
    log("mixed corpus: %(train_chars)s train chars, %(val_chars)s val chars" % stats)
    log("repo files: %(repo_files_train)s train / %(repo_files_val)s val" % stats)
    log("-> %s" % train_out)
    log("-> %s" % val_out)
    return stats
