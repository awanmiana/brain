"""The target contract: a frozen hidden-test benchmark vs Qwen3.5-2B.

Win condition (pre-registered):
  On verifiable Python tasks, at equal per-task wall-clock,
    BrainOne + verifier/repair  >=  Qwen3.5-2B + the same scaffold
  and
    BrainOne + verifier/repair  >   Qwen3.5-2B one-shot.

Nothing broader is claimed. Hidden tests are never shown to any system.
Systems may use the public tests for repair. Fresh function names per run.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import List, Optional

from .loop import generate_candidates, rename_fn, solve, task_prompt
from .verify import extract_code, safe_verify

OLLAMA = "http://127.0.0.1:11434/api/generate"
QWEN_MODEL = "qwen3.5:2b"


@dataclass
class Task:
    key: str
    instruction: str
    reference: str
    public: List[str]
    hidden: List[str]

    def tests(self, name, which="all"):
        pub = [t.replace("NAME", name) for t in self.public]
        hid = [t.replace("NAME", name) for t in self.hidden]
        if which == "public":
            return "\n".join(pub)
        return "\n".join(pub + hid)


SUITE: List[Task] = [
    Task("is_anagram", "return True if strings a and b are anagrams (case-sensitive), else False",
         "def NAME(a, b):\n    return sorted(a) == sorted(b)",
         ["assert NAME('listen','silent')==True", "assert NAME('a','b')==False", "assert NAME('','')==True"],
         ["assert NAME('abc','cba')==True", "assert NAME('Ab','ab')==False", "assert NAME('aab','abb')==False"]),
    Task("word_count", "return a dict mapping each whitespace-separated word in s to its count",
         "def NAME(s):\n    d={}\n    for w in s.split():\n        d[w]=d.get(w,0)+1\n    return d",
         ["assert NAME('a b a')=={'a':2,'b':1}", "assert NAME('')=={}"],
         ["assert NAME('x')=={'x':1}", "assert NAME('a a a')=={'a':3}"]),
    Task("chunk", "split list xs into consecutive chunks of size n (last may be shorter); n>=1",
         "def NAME(xs, n):\n    return [xs[i:i+n] for i in range(0, len(xs), n)]",
         ["assert NAME([1,2,3,4,5],2)==[[1,2],[3,4],[5]]", "assert NAME([],2)==[]"],
         ["assert NAME([1],3)==[[1]]", "assert NAME([1,2],2)==[[1,2]]"]),
    Task("binary_search", "return the index of target in sorted list xs, or -1 if absent",
         "def NAME(xs, target):\n    lo, hi = 0, len(xs)-1\n    while lo <= hi:\n        mid=(lo+hi)//2\n        if xs[mid]==target:\n            return mid\n        if xs[mid]<target:\n            lo=mid+1\n        else:\n            hi=mid-1\n    return -1",
         ["assert NAME([1,3,5],3)==1", "assert NAME([1,3,5],4)==-1", "assert NAME([],1)==-1"],
         ["assert NAME([0,1,2,3,4],0)==0", "assert NAME([0,1,2,3,4],4)==4", "assert NAME([2,2,2],2) in (0,1,2)"]),
    Task("mode", "return the most frequent value in non-empty list xs (any value on a tie)",
         "def NAME(xs):\n    best=None; bc=-1\n    for x in xs:\n        c=xs.count(x)\n        if c>bc:\n            bc=c; best=x\n    return best",
         ["assert NAME([1,2,2])==2", "assert NAME([5])==5"],
         ["assert NAME([1,2,1,2]) in (1,2)", "assert NAME([7,7,8])==7"]),
    Task("caesar", "shift each letter of s by k positions in the alphabet, preserving case; leave non-letters unchanged",
         "def NAME(s, k):\n    out=[]\n    for c in s:\n        if 'a'<=c<='z': out.append(chr((ord(c)-97+k)%26+97))\n        elif 'A'<=c<='Z': out.append(chr((ord(c)-65+k)%26+65))\n        else: out.append(c)\n    return ''.join(out)",
         ["assert NAME('abc',1)=='bcd'", "assert NAME('xyz',3)=='abc'", "assert NAME('a b!',0)=='a b!'"],
         ["assert NAME('Hello',2)=='Jgnnq'", "assert NAME('Zz',1)=='Aa'"]),
    Task("lcm", "return the least common multiple of positive integers a and b",
         "def NAME(a, b):\n    x,y=a,b\n    while y:\n        x,y=y,x%y\n    return a*b//x",
         ["assert NAME(4,6)==12", "assert NAME(3,5)==15", "assert NAME(7,7)==7"],
         ["assert NAME(10,15)==30", "assert NAME(1,9)==9"]),
    Task("transpose", "return the transpose of a rectangular matrix m (list of rows)",
         "def NAME(m):\n    return [list(row) for row in zip(*m)]",
         ["assert NAME([[1,2],[3,4]])==[[1,3],[2,4]]", "assert NAME([[1,2,3]])==[[1],[2],[3]]"],
         ["assert NAME([])==[]", "assert NAME([[1],[2]])==[[1,2]]"]),
    Task("valid_ipv4", "return True if s is a valid IPv4 address (four parts, each 0-255, no leading zeros), else False",
         "def NAME(s):\n    parts=s.split('.')\n    if len(parts)!=4: return False\n    for p in parts:\n        if not p or not p.isdigit(): return False\n        if len(p)>1 and p[0]=='0': return False\n        if not 0<=int(p)<=255: return False\n    return True",
         ["assert NAME('1.2.3.4')==True", "assert NAME('256.1.1.1')==False", "assert NAME('1.2.3')==False"],
         ["assert NAME('01.2.3.4')==False", "assert NAME('0.0.0.0')==True", "assert NAME('a.b.c.d')==False"]),
    Task("rle_decode", "decode a run-length string like 'a2b3' into 'aabbb'; letters may repeat",
         "def NAME(s):\n    out=[]; i=0\n    while i < len(s):\n        c=s[i]; i+=1; n=''\n        while i < len(s) and s[i].isdigit():\n            n+=s[i]; i+=1\n        out.append(c*int(n or 1))\n    return ''.join(out)",
         ["assert NAME('a2b3')=='aabbb'", "assert NAME('')==''", "assert NAME('x1')=='x'"],
         ["assert NAME('a1a1')=='aa'", "assert NAME('z10')=='z'*10"]),
    Task("merge_intervals", "merge overlapping [start,end] intervals from xs and return them sorted by start",
         "def NAME(xs):\n    out=[]\n    for a,b in sorted(xs):\n        if out and a <= out[-1][1]:\n            out[-1][1]=max(out[-1][1], b)\n        else:\n            out.append([a,b])\n    return out",
         ["assert NAME([[1,3],[2,4]])==[[1,4]]", "assert NAME([[1,2],[4,5]])==[[1,2],[4,5]]", "assert NAME([])==[]"],
         ["assert NAME([[5,7],[1,2],[2,3]])==[[1,3],[5,7]]", "assert NAME([[1,10],[2,3]])==[[1,10]]"]),
    Task("roman_to_int", "convert a valid Roman numeral string to an integer (I,V,X,L,C,D,M; subtractive forms allowed)",
         "def NAME(s):\n    val={'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n    total=0\n    for i,c in enumerate(s):\n        v=val[c]\n        if i+1<len(s) and val[s[i+1]]>v: total-=v\n        else: total+=v\n    return total",
         ["assert NAME('IV')==4", "assert NAME('XIV')==14", "assert NAME('MMXXIV')==2024"],
         ["assert NAME('IX')==9", "assert NAME('LVIII')==58", "assert NAME('MCMXC')==1990"]),
]


def check_refs():
    bad = []
    for t in SUITE:
        name = "ref_" + t.key
        code = t.reference.replace("NAME", name)
        if not safe_verify(code, t.tests(name)):
            bad.append(t.key)
    if bad:
        raise SystemExit("broken references: %s" % ", ".join(bad))
    return len(SUITE)


def fresh_name(t: Task, seed: int) -> str:
    return "%s_v%d" % (t.key, seed % 97)


# ------------------------------------------------------------------ Qwen via Ollama

def qwen_generate(prompt, model=QWEN_MODEL, num_predict=256, timeout=120.0):
    body = json.dumps({
        "model": model, "prompt": prompt, "stream": False, "think": False,
        "options": {"temperature": 0, "num_predict": num_predict},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        j = json.loads(resp.read().decode("utf-8"))
    return j.get("response", ""), j.get("eval_count", 0) + j.get("prompt_eval_count", 0)


def qwen_available(model=QWEN_MODEL):
    try:
        qwen_generate("def f():\n    return 1\n", model=model, num_predict=1, timeout=90.0)
        return True, ""
    except Exception as e:
        return False, str(e)


def run_qwen(t: Task, name: str, scaffold: bool, model=QWEN_MODEL, time_cap=60.0):
    t0 = time.time()
    tests_pub = t.tests(name, "public")
    prompt = task_prompt(t.instruction, name, tests_pub)
    calls = tokens = 0
    try:
        resp, tok = qwen_generate(prompt, model=model)
        calls += 1; tokens += tok
        code = extract_code(resp)
        if code:
            code = rename_fn(code, name)
        ok = bool(code) and safe_verify(code, tests_pub)
        if scaffold and not ok and (time.time() - t0) < time_cap:
            retry = prompt + "\n# previous attempt failed its public tests. Retry and emit ONLY the function.\n"
            resp2, tok2 = qwen_generate(retry, model=model)
            calls += 1; tokens += tok2
            code2 = extract_code(resp2)
            if code2:
                code2 = rename_fn(code2, name)
            ok = bool(code2) and safe_verify(code2, tests_pub)
    except Exception as e:
        return dict(available=False, passed=False, seconds=time.time() - t0, calls=calls, tokens=tokens, error=str(e))
    return dict(available=True, passed=ok, seconds=time.time() - t0, calls=calls, tokens=tokens)


def run_brain(t: Task, name: str, model, vocab, scaffold: bool, n=8, rounds=2, device=None):
    tests_pub = t.tests(name, "public")
    if scaffold:
        r = solve(t.instruction, name, tests_pub, model, vocab, n=n, rounds=rounds, device=device)
        return dict(passed=r["ok"], seconds=r["seconds"], calls=r["attempts"], tokens=0)
    t0 = time.time()
    prompt = task_prompt(t.instruction, name, tests_pub)
    gens = generate_candidates(model, vocab, prompt, n=1, max_new=192, temperature=0.0, device=device)
    code = extract_code(gens[0]) if gens else ""
    ok = False
    if code:
        ok = safe_verify(rename_fn(code, name), tests_pub)
    return dict(passed=ok, seconds=time.time() - t0, calls=1, tokens=0)


def run_bench(model=None, vocab=None, qwen_model=QWEN_MODEL, limit=None,
              brain_n=8, brain_rounds=2, device=None, seed=7, out_json=None):
    check_refs()
    tasks = SUITE[:limit] if limit else SUITE
    q_ok, q_err = qwen_available(qwen_model)
    conditions = ["qwen_one", "qwen_scaffold"]
    if model is not None and vocab is not None:
        conditions += ["brain_one", "brain_scaffold"]
    results = {c: dict(passed=0, seconds=0.0, calls=0, tokens=0, available=True) for c in conditions}
    if not q_ok:
        for c in ("qwen_one", "qwen_scaffold"):
            results[c]["available"] = False
    rows = []
    for i, t in enumerate(tasks):
        name = fresh_name(t, seed + i)
        row = {"task": t.key, "name": name}
        if q_ok:
            r = run_qwen(t, name, scaffold=False, model=qwen_model)
            row["qwen_one"] = r["passed"]; _acc(results["qwen_one"], r)
            r = run_qwen(t, name, scaffold=True, model=qwen_model)
            row["qwen_scaffold"] = r["passed"]; _acc(results["qwen_scaffold"], r)
        if model is not None:
            r = run_brain(t, name, model, vocab, scaffold=False, device=device)
            row["brain_one"] = r["passed"]; _acc(results["brain_one"], r)
            r = run_brain(t, name, model, vocab, scaffold=True, n=brain_n,
                          rounds=brain_rounds, device=device)
            row["brain_scaffold"] = r["passed"]; _acc(results["brain_scaffold"], r)
        rows.append(row)
        print("[%2d/%2d] %-18s %s" % (i + 1, len(tasks), t.key,
              " ".join("%s=%s" % (k, ("P" if row.get(k) else ".") if results[k]["available"] else "-")
                       for k in conditions)))
    print()
    print("%-16s %8s %8s %8s %8s" % ("condition", "pass", "rate", "sec", "calls"))
    for c in conditions:
        r = results[c]
        n = len(tasks)
        if not r["available"]:
            print("%-16s %8s %8s %8.1f %8d" % (c, "n/a", "-", 0.0, 0))
            continue
        print("%-16s %8s %8.3f %8.1f %8d" % (
            c, "%d/%d" % (r["passed"], n), r["passed"] / max(1, n), r["seconds"], r["calls"]))
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"qwen_model": qwen_model, "qwen_available": q_ok,
                       "qwen_error": q_err, "results": results, "rows": rows}, f, indent=2)
        print("[json] %s" % out_json)
    return results


def _acc(agg, r):
    agg["passed"] += 1 if r.get("passed") else 0
    agg["seconds"] += r.get("seconds", 0.0)
    agg["calls"] += r.get("calls", 0)
    agg["tokens"] += r.get("tokens", 0)
