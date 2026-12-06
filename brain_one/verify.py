"""Execution verifier and code extraction.

This is a correctness gate for generated Python, not a security sandbox:
it screens the AST for the obvious escape hatches and runs in a subprocess
with a timeout. Do not run untrusted code without an OS-level sandbox.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
from pathlib import Path

DENY_MODULES = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes",
    "multiprocessing", "threading", "importlib", "builtins", "pickle",
    "requests", "urllib", "http", "ftplib", "telnetlib", "smtplib",
}
DENY_NAMES = {"eval", "exec", "compile", "__import__", "open", "input", "globals", "locals", "vars"}


def screen(code: str):
    """Return (ok, reason). Rejects obvious escape hatches."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, "syntax: %s" % e
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif node.module:
                mods = [node.module.split(".")[0]]
            for m in mods:
                if m in DENY_MODULES:
                    return False, "denied import: %s" % m
        if isinstance(node, ast.Name) and node.id in DENY_NAMES:
            return False, "denied name: %s" % node.id
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "dunder attribute: %s" % node.attr
    return True, "ok"


def extract_code(text: str) -> str:
    """Pull the first Python function/class out of a model completion."""
    if not text:
        return ""
    if "```" in text:
        parts = text.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("python"):
                p = p[len("python"):].strip()
            if "def " in p or "class " in p:
                text = p
                break
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("def ", "class ")):
            start = i
            break
    if start is None:
        return ""
    out = []
    for line in lines[start:]:
        if out and line and not line[0].isspace() and not line.lstrip().startswith(("#", "def ", "class ", "@")):
            break
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


def safe_verify(code: str, tests: str, timeout: float = 5.0) -> bool:
    ok, _ = screen(code)
    if not ok:
        return False
    src = code + "\n\n" + tests + "\n"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "candidate.py"
        p.write_text(src, encoding="utf-8")
        try:
            r = subprocess.run(
                [sys.executable, "-I", str(p)],
                capture_output=True, timeout=timeout, cwd=td,
            )
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0


def run_error(code: str, tests: str, timeout: float = 5.0) -> str:
    """Like safe_verify but returns the captured error for the repair prompt."""
    ok, reason = screen(code)
    if not ok:
        return reason
    src = code + "\n\n" + tests + "\n"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "candidate.py"
        p.write_text(src, encoding="utf-8")
        try:
            r = subprocess.run(
                [sys.executable, "-I", str(p)],
                capture_output=True, timeout=timeout, cwd=td,
            )
        except subprocess.TimeoutExpired:
            return "timeout"
        if r.returncode == 0:
            return ""
        err = (r.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        return "\n".join(err[-8:]) if err else "non-zero exit"
