"""BrainOne CLI - the single entry point.

    python -m brain_one params   [--preset b1-30m]
    python -m brain_one smoke    [--preset b1-30m]
    python -m brain_one train    --corpus corpus_teacher.txt --steps 200
    python -m brain_one solve    --task "..." --tests "assert f(2)==4" --name f
    python -m brain_one bench    [--limit 12] [--no-qwen]
    python -m brain_one gen-data [--out data/...jsonl]
    python -m brain_one rft      --weights brain_one_weights.pt --k 8
    python -m brain_one check-refs
"""

from __future__ import annotations

import argparse
import sys

import torch

from bpe_tokenizer import Vocab, load_tokens

from .config import DEFAULT_PRESET, PRESETS, VOCAB_PATH, BrainOneConfig
from .data_engine import DEFAULT_OUT, build_verified, rejection_sample
from .loop import solve as solve_loop
from .model import BrainOne
from .target import check_refs, run_bench
from .train import load_checkpoint, train as train_fn


def _cfg(args):
    cfg = BrainOneConfig.from_dict(PRESETS[args.preset].to_dict())
    cfg.vocab_size = len(load_tokens(VOCAB_PATH))
    return cfg


def _load(args, weights=None, device=None):
    from pathlib import Path as _Path
    cfg = _cfg(args)
    model = BrainOne(cfg)
    w = weights or getattr(args, "weights", None)
    if w and _Path(w).exists():
        load_checkpoint(model, w, device or "cpu")
    elif w:
        print("[brain_one] no checkpoint at %s - using random init" % w)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return model, Vocab(load_tokens(VOCAB_PATH)), device


def cmd_params(args):
    for name in ([args.preset] if args.preset else list(PRESETS)):
        cfg = BrainOneConfig.from_dict(PRESETS[name].to_dict())
        cfg.vocab_size = len(load_tokens(VOCAB_PATH))
        model = BrainOne(cfg)
        print("%-8s %12s params  d=%d L=%d H=%d KV=%d ffn=%d" % (
            name, format(model.n_params(), ","), cfg.d, cfg.layers,
            cfg.heads, cfg.kv_heads, cfg.ffn))
    return 0


def cmd_smoke(args):
    model, vocab, device = _load(args, device="cpu")
    cfg = model.cfg
    print("params=%s device=%s vocab=%d" % (format(model.n_params(), ","), device, cfg.vocab_size))
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, loss = model(x, y)
    loss.backward()
    grad = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    print("logits=%s loss=%.4f grad_sum=%.3f" % (tuple(logits.shape), float(loss), grad))
    ids = vocab.encode("def add(a, b):\n    return ")
    out = model.generate(ids, n=8, temperature=0.0)
    print("sample:", repr(vocab.decode(out)))
    assert torch.isfinite(loss) and grad > 0
    print("SMOKE OK")
    return 0


def cmd_train(args):
    cfg = _cfg(args)
    train_fn(cfg, corpus_paths=args.corpus.split(",") if args.corpus else None,
             val_corpus_paths=args.val_corpus.split(",") if args.val_corpus else None,
             jsonl_path=args.jsonl, steps=args.steps, batch=args.batch,
             seq_len=args.seq_len, accum=args.accum, lr=args.lr,
             device=args.device, weights_path=args.weights,
             resume=args.resume, save_every=args.save_every,
             val_every=args.val_every, seed=args.seed)
    return 0


def cmd_build_corpus(args):
    from .corpus import build_mixed_corpus
    build_mixed_corpus(args.out, args.val_out, max_dup=args.max_dup)
    return 0


def cmd_train_tokenizer(args):
    from .tokenizer import train_tokenizer
    train_tokenizer(args.corpus.split(","), vocab_size=args.vocab_size, out=args.out)
    return 0


def cmd_new(args):
    from .wizard import scaffold
    scaffold(args.name, params=args.params, preset=args.preset,
             model_type=args.model_type, train_type=args.train,
             steps=args.steps, out_dir=args.out, python_exe=args.python,
             start=args.start)
    return 0


HELP_TEXT = """BrainOne - one Brain model, one source.

USAGE
  python -m brain_one                 open the setup menu (no args)
  python -m brain_one help            this overview
  python -m brain_one <command> -h    detailed help for one command

COMMANDS
  new               scaffold a named run folder (config, train.ps1, infer.py, api.py)
  params            show parameter counts for the presets
  status            training status + last validation score of a run or checkpoint
  resume            continue training from the last checkpoint after a restart
  start             start training for a run in the background
  stop              stop a running training process (--run / --weights / --pid)
  adopt             bring a standalone checkpoint under runs/
  smoke             forward/backward/generate sanity check
  train             train a model (resumable, atomic checkpoints)
  solve             propose -> verify -> repair on one task
  bench             frozen hidden-test target vs Qwen3.5-2B
  gen-data          write verified training records
  rft               rejection sampling: keep only verified samples
  build-corpus      build the mixed, deduplicated corpus + source-held-out val
  train-tokenizer   train the 8K byte-level BPE
  check-refs        verify the frozen benchmark references
  selftest          run the internal checks

EXAMPLES
  python -m brain_one
  python -m brain_one new --name mybrain --params 30m --train pretrain --start
  python -m brain_one status --run mybrain
  python -m brain_one resume --run mybrain --start
  python -m brain_one train --preset b1-30m --corpus data/brain_one_pretrain.txt
  python -m brain_one bench --weights brain_one_v2.pt --limit 12
  python -m brain_one solve --task "reverse s" --tests "assert f('ab')=='ba'" --name f

DOCS
  brain_one/README.md   command reference
  BRAIN_ONE.md          design decisions and phase status
"""


def cmd_help(args):
    print(HELP_TEXT)
    return 0


def _last_val(log_path):
    import re
    from pathlib import Path
    p = Path(log_path)
    if not p.exists():
        return ""
    last = ""
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if "[val]" in line:
            last = line.strip()
    m = re.search(r"\[val\]\s+step\s+(\d+)\s+loss=([\d.]+)\s+ppl=([\d.]+)", last)
    if m:
        return "step %s   loss %s   ppl %s" % (
            format(int(m.group(1)), ","), m.group(2), m.group(3))
    return last


def _pid_alive(pid):
    try:
        import os
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def _table(headers, rows, aligns=None):
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    aligns = aligns or ["l"] * len(headers)

    def render(cells):
        out = []
        for cell, width, align in zip(cells, widths, aligns):
            cell = str(cell)
            out.append(cell.rjust(width) if align == "r" else cell.ljust(width))
        return "| " + " | ".join(out) + " |"

    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [sep, render(headers), sep]
    lines.extend(render(row) for row in rows)
    lines.append(sep)
    return "\n".join(lines)


def _fmt_time(ts):
    import time
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _fmt_step(step):
    return format(step, ",") if isinstance(step, int) else str(step)


def cmd_status(args):
    from pathlib import Path

    def checkpoint(path, fallback=True):
        path = Path(path)
        if fallback and not path.exists() and path.with_name(path.stem + ".partial" + path.suffix).exists():
            path = path.with_name(path.stem + ".partial" + path.suffix)
        if not path.exists():
            return None
        info = {"path": path, "mb": path.stat().st_size / 1e6,
                "mtime": path.stat().st_mtime, "step": "?"}
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            info["step"] = ck.get("step", "?")
            info["config"] = ck.get("config", {})
        except Exception:
            pass
        return info

    title = "BrainOne status"
    print(title)
    print("=" * len(title))

    if args.weights:
        ck = checkpoint(args.weights)
        if not ck:
            print("\nNo checkpoint found at %s" % args.weights)
            return 1
        print("\nCheckpoint: %s" % ck["path"].name)
        print(_table(["field", "value"], [
            ["step", _fmt_step(ck["step"])],
            ["size", "%.1f MB" % ck["mb"]],
            ["saved", _fmt_time(ck["mtime"])],
        ]))
        if args.log:
            print("\nLast validation: %s" % (_last_val(args.log) or "none"))
        return 0

    base = Path(args.out or "runs")
    runs = [base / args.run] if args.run else (
        sorted([p for p in base.iterdir() if p.is_dir()]) if base.exists() else [])
    for run in runs:
        print("\nRun: %s" % run.name)
        meta, t = {}, {}
        cfg_path = run / "config.json"
        if cfg_path.exists():
            import json
            meta = json.loads(cfg_path.read_text(encoding="utf-8"))
            t = meta.get("training_args", {})
            print(_table(["field", "value"], [
                ["preset", meta.get("preset", "-")],
                ["parameters", format(meta.get("params", 0), ",")],
                ["training", meta.get("training", "-")],
            ]))
        final = checkpoint(run / "checkpoints" / "final.pt", fallback=False)
        partial = checkpoint(run / "checkpoints" / "final.partial.pt", fallback=False)
        best = final or partial
        state = "stopped"
        pid_file = run / "logs" / "train.pid"
        if pid_file.exists():
            pid = pid_file.read_text(encoding="utf-8").strip()
            if _pid_alive(pid):
                state = "running (PID %s)" % pid
        if best and isinstance(best["step"], int) and t.get("steps"):
            progress = "%s / %s steps (%.1f%%)" % (
                format(best["step"], ","), format(t["steps"], ","),
                100.0 * best["step"] / t["steps"])
        elif best:
            progress = "step %s" % _fmt_step(best["step"])
        else:
            progress = "-"
        print(_table(["status", "value"], [
            ["state", state],
            ["progress", progress],
            ["last val", _last_val(run / "logs" / "train.log") or "none"],
        ]))
        rows = []
        for label, ck in (("final", final), ("partial", partial)):
            if ck:
                rows.append([label, _fmt_step(ck["step"]), "%.1f MB" % ck["mb"],
                             _fmt_time(ck["mtime"])])
            else:
                rows.append([label, "-", "-", "-"])
        print(_table(["checkpoint", "step", "size", "saved"], rows,
                     ["l", "r", "r", "l"]))

    loose = sorted(p for p in Path(".").glob("*.pt") if p.is_file())
    if loose:
        print("\nStandalone checkpoints (inspect with --weights <file>)")
        rows = []
        for p in loose:
            ck = checkpoint(p)
            rows.append([p.name, _fmt_step(ck["step"]) if ck else "-",
                         "%.1f MB" % ck["mb"] if ck else "-",
                         _fmt_time(ck["mtime"]) if ck else "-"])
        print(_table(["file", "step", "size", "saved"], rows,
                     ["l", "r", "r", "l"]))
    if not runs and not loose:
        print("\nNothing found in %s or the current directory." % base)
        print("Create a run with: python -m brain_one new --name <name>")
        return 1
    return 0


def cmd_solve(args):
    model, vocab, device = _load(args)
    r = solve_loop(args.task, args.name, args.tests, model, vocab,
                   n=args.n, rounds=args.rounds, device=device)
    print("ok=%s attempts=%d rounds=%d seconds=%.1f" % (
        r["ok"], r["attempts"], r["rounds"], r["seconds"]))
    if r["code"]:
        print(r["code"])
    return 0 if r["ok"] else 1


def cmd_bench(args):
    from pathlib import Path as _Path
    model = vocab = None
    if not args.no_brain:
        if _Path(args.weights).exists():
            model, vocab, _ = _load(args, device=args.device)
        else:
            print("[bench] no checkpoint at %s - skipping brain conditions" % args.weights)
    if args.no_qwen:
        import brain_one.target as t
        t.qwen_available = lambda *a, **k: (False, "disabled by --no-qwen")
    run_bench(model=model, vocab=vocab, qwen_model=args.qwen_model,
              limit=args.limit, brain_n=args.n, brain_rounds=args.rounds,
              device=args.device, out_json=args.out)
    return 0


def cmd_gen_data(args):
    n, path = build_verified(out=args.out, variants=args.variants,
                             teacher_corpus=args.teacher_corpus)
    print("wrote %d verified records -> %s" % (n, path))
    return 0


def cmd_rft(args):
    model, vocab, device = _load(args)
    (n, path), tried = rejection_sample(model, vocab, out=args.out, k=args.k,
                                       variants=args.variants, device=device)
    print("kept %d/%d sampled completions -> %s" % (n, tried, path))
    return 0


def cmd_check_refs(args):
    n = check_refs()
    print("references OK: %d tasks" % n)
    return 0


def cmd_selftest(args):
    from .specs import TRAIN_SPECS
    from .verify import safe_verify

    n = check_refs()
    print("[ok] target references: %d" % n)
    print("[ok] training specs: %d (disjoint from target suite)" % len(TRAIN_SPECS))
    assert safe_verify("def f(x):\n    return x + 1", "assert f(1) == 2")
    assert not safe_verify("def f(x):\n    return x + 1", "assert f(1) == 3")
    assert not safe_verify("import os\ndef f():\n    return 1", "assert f() == 1")
    print("[ok] verifier accepts correct / rejects wrong / blocks imports")
    cfg = BrainOneConfig.from_dict(PRESETS["b1-11m"].to_dict())
    cfg.vocab_size = len(load_tokens(VOCAB_PATH))
    model = BrainOne(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 16))
    y = torch.randint(0, cfg.vocab_size, (1, 16))
    _, loss = model(x, y)
    loss.backward()
    assert torch.isfinite(loss)
    print("[ok] forward/backward: %s params, loss=%.3f" % (format(model.n_params(), ","), float(loss)))
    print("SELFTEST OK")
    return 0


def cmd_resume(args):
    """Continue training after a restart: from a run folder or an explicit checkpoint."""
    import json
    from pathlib import Path

    run_dir = Path(args.out or "runs") / args.run if args.run else None
    preset, steps = args.preset, args.steps
    batch, seq_len, accum = args.batch, args.seq_len, args.accum
    lr, save_every, val_every = args.lr, args.save_every, args.val_every
    weights = args.weights
    corpus, val_corpus, jsonl = args.corpus, args.val_corpus, args.jsonl

    if run_dir:
        if not (run_dir / "config.json").exists():
            print("no run at %s" % run_dir)
            return 1
        meta = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        t = meta.get("training_args", {})
        preset = preset or meta.get("preset")
        steps = steps or t.get("steps")
        batch = batch or t.get("batch")
        seq_len = seq_len or t.get("seq_len")
        accum = accum or t.get("accum")
        lr = lr or t.get("lr")
        save_every = save_every or t.get("save_every")
        val_every = val_every or t.get("val_every")
        weights = weights or str(run_dir / "checkpoints" / "final.pt")
        if meta.get("training", "pretrain") == "pretrain":
            corpus = corpus or "data/brain_one_pretrain.txt"
            val_corpus = val_corpus or "data/brain_one_val.txt"
        else:
            corpus = corpus or "data/brain_one_pretrain.txt"
            jsonl = jsonl or "data/brain_one_verified.jsonl"
        pid_file = run_dir / "logs" / "train.pid"
        if pid_file.exists():
            pid = pid_file.read_text(encoding="utf-8").strip()
            if _pid_alive(pid) and not args.force:
                print("training is still running (PID %s) - stop it first or use --force" % pid)
                return 1

    preset = preset or DEFAULT_PRESET
    steps = steps or 4000
    batch = batch or 8
    seq_len = seq_len or 512
    accum = accum or 4
    lr = lr or 3e-4
    save_every = save_every or 250
    val_every = val_every or 250
    weights = weights or "brain_one_weights.pt"

    argv = ["-m", "brain_one", "train", "--preset", preset,
            "--steps", str(steps), "--batch", str(batch),
            "--seq-len", str(seq_len), "--accum", str(accum),
            "--lr", str(lr), "--save-every", str(save_every),
            "--val-every", str(val_every), "--weights", weights, "--resume"]
    if corpus:
        argv += ["--corpus", corpus]
    if val_corpus:
        argv += ["--val-corpus", val_corpus]
    if jsonl:
        argv += ["--jsonl", jsonl]

    if args.dry_run:
        print(" ".join([args.python or sys.executable] + argv))
        return 0
    if args.start:
        from .wizard import spawn_training
        if run_dir:
            spawn_training(argv, run_dir, python_exe=args.python)
        else:
            w = Path(weights)
            spawn_training(argv, log_path=w.with_suffix(".log"),
                           pid_path=w.with_suffix(".pid"), python_exe=args.python)
        return 0
    parsed = build_parser().parse_args(argv[2:])
    return parsed.fn(parsed)


def _find_pids(needle):
    """Find python PIDs whose command line contains `needle` (Windows)."""
    import subprocess
    if sys.platform != "win32":
        return []
    ps = ("Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
          "Where-Object { $_.CommandLine -like '*%s*' } | "
          "Select-Object -ExpandProperty ProcessId" % needle.replace("'", "''"))
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=30)
        return [int(x) for x in out.stdout.split() if x.strip().isdigit()]
    except Exception:
        return []


def cmd_start(args):
    args.start = True
    return cmd_resume(args)


def cmd_stop(args):
    from pathlib import Path
    pids = set()
    if args.run:
        pid_file = Path(args.out or "runs") / args.run / "logs" / "train.pid"
        if not pid_file.exists():
            print("no PID file for run %s" % args.run)
            return 1
        pids.add(int(pid_file.read_text(encoding="utf-8").strip()))
    if args.weights:
        w = Path(args.weights)
        pid_file = w.with_suffix(".pid")
        if pid_file.exists():
            pids.add(int(pid_file.read_text(encoding="utf-8").strip()))
        pids.update(_find_pids(w.name))
    if args.pid:
        pids.add(int(args.pid))
    if not pids:
        print("no training process found")
        return 1
    for pid in sorted(pids):
        alive = _pid_alive(pid)
        if args.dry_run:
            print("would stop PID %d (%s)" % (pid, "running" if alive else "not running"))
            continue
        if not alive:
            print("PID %d not running" % pid)
            continue
        import os
        import signal
        try:
            os.kill(pid, signal.SIGTERM)
            print("stopped PID %d" % pid)
        except Exception as e:
            print("could not stop PID %d: %s" % (pid, e))
    return 0


def _add_resume_args(p):
    p.add_argument("--run", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--preset", default=None, choices=list(PRESETS))
    p.add_argument("--corpus", default=None)
    p.add_argument("--val-corpus", default=None)
    p.add_argument("--jsonl", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--weights", default=None)
    p.add_argument("--python", default=None, help="interpreter to use when spawning (e.g. a CUDA-enabled one)")
    p.add_argument("--start", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")


def cmd_adopt(args):
    """Bring a standalone checkpoint under runs/<name>/."""
    import shutil
    from pathlib import Path

    from .wizard import scaffold

    src = Path(args.weights)
    if not src.exists():
        print("no checkpoint at %s" % src)
        return 1
    run_dir = Path(args.out or "runs") / args.run
    needle = src.name.replace(".partial", "")
    pids = _find_pids(needle)
    if pids and not args.force:
        print("checkpoint is in use by PID(s) %s - stop training first or use --force" % pids)
        return 1
    if run_dir.exists() and not args.force:
        print("run %s already exists (use --force)" % run_dir)
        return 1
    if not run_dir.exists():
        scaffold(args.run, preset=args.preset, train_type=args.train, out_dir=args.out)
    target = run_dir / "checkpoints" / (
        "final.partial.pt" if ".partial." in src.name else "final.pt")
    if args.move:
        shutil.move(str(src), str(target))
    else:
        shutil.copy2(str(src), str(target))
    if args.log:
        log_src = Path(args.log)
        if log_src.exists():
            (run_dir / "logs" / "train.log").write_text(
                log_src.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
    print("adopted %s -> %s" % (src, target))
    print("  status: python -m brain_one status --run %s" % args.run)
    print("  resume: python -m brain_one resume --run %s --start" % args.run)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="brain_one", description="BrainOne - one Brain model, one source.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, preset=True):
        if preset:
            p.add_argument("--preset", default=DEFAULT_PRESET, choices=list(PRESETS))
        p.add_argument("--weights", default="brain_one_weights.pt")
        p.add_argument("--device", default=None)

    p = sub.add_parser("params"); common(p, False)
    p.add_argument("--preset", default=None, choices=list(PRESETS))
    p.set_defaults(fn=cmd_params)

    p = sub.add_parser("smoke"); common(p); p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("train"); common(p)
    p.add_argument("--corpus", default="corpus_teacher.txt")
    p.add_argument("--val-corpus", default=None)
    p.add_argument("--jsonl", default=None)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261206)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("solve"); common(p)
    p.add_argument("--task", required=True)
    p.add_argument("--tests", required=True)
    p.add_argument("--name", default="solution")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--rounds", type=int, default=2)
    p.set_defaults(fn=cmd_solve)

    p = sub.add_parser("bench"); common(p)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--qwen-model", default="qwen3.5:2b")
    p.add_argument("--no-qwen", action="store_true")
    p.add_argument("--no-brain", action="store_true")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("gen-data"); common(p, False)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--variants", type=int, default=8)
    p.add_argument("--teacher-corpus", default="corpus_teacher.txt")
    p.set_defaults(fn=cmd_gen_data)

    p = sub.add_parser("rft"); common(p)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--variants", type=int, default=1)
    p.set_defaults(fn=cmd_rft)

    p = sub.add_parser("check-refs"); p.set_defaults(fn=cmd_check_refs)
    p = sub.add_parser("selftest"); p.set_defaults(fn=cmd_selftest)

    p = sub.add_parser("build-corpus")
    p.add_argument("--out", default="data/brain_one_pretrain.txt")
    p.add_argument("--val-out", default="data/brain_one_val.txt")
    p.add_argument("--max-dup", type=int, default=6)
    p.set_defaults(fn=cmd_build_corpus)

    p = sub.add_parser("train-tokenizer")
    p.add_argument("--corpus", default="data/brain_one_pretrain.txt")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--out", default="brain_one_vocab.json")
    p.set_defaults(fn=cmd_train_tokenizer)

    p = sub.add_parser("new", help="scaffold a named run (menu when run with no args)")
    p.add_argument("--name", required=True)
    p.add_argument("--params", default="30m")
    p.add_argument("--preset", default=None, choices=list(PRESETS))
    p.add_argument("--model-type", default="dense")
    p.add_argument("--train", default="pretrain", choices=["pretrain", "sft", "rft"])
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--python", default=None)
    p.add_argument("--start", action="store_true")
    p.set_defaults(fn=cmd_new)

    p = sub.add_parser("help", help="overview of every command")
    p.set_defaults(fn=cmd_help)

    p = sub.add_parser("status", help="training status and last score")
    p.add_argument("--run", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--weights", default=None)
    p.add_argument("--log", default=None)
    p.set_defaults(fn=cmd_status)

    for name, fn, helptext in (
        ("resume", cmd_resume, "continue training after a restart"),
        ("start", cmd_start, "start training for a run in the background"),
    ):
        p = sub.add_parser(name, help=helptext)
        _add_resume_args(p)
        p.set_defaults(fn=fn)

    p = sub.add_parser("stop", help="stop a running training process")
    p.add_argument("--run", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--weights", default=None)
    p.add_argument("--pid", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_stop)

    p = sub.add_parser("adopt", help="bring a standalone checkpoint under runs/")
    p.add_argument("--weights", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--preset", default=DEFAULT_PRESET, choices=list(PRESETS))
    p.add_argument("--train", default="pretrain", choices=["pretrain", "sft", "rft"])
    p.add_argument("--log", default=None)
    p.add_argument("--move", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_adopt)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        from .wizard import menu
        return menu()
    args = build_parser().parse_args(argv)
    return args.fn(args)
