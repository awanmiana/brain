"""Interactive setup wizard - one entry point, a menu, a named run folder.

`python -m brain_one` with no arguments opens the menu. It asks for a name,
a parameter budget, a model type and a training type, then creates:

    runs/<name>/
      config.json      the exact model + training configuration
      README.md        what this run is and how to use it
      train.ps1        the training command (PowerShell)
      infer.py         load the checkpoint and generate
      api.py           minimal HTTP inference API (/health, /generate)
      checkpoints/     weights land here
      logs/            training output

and optionally starts training in the background.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from bpe_tokenizer import Vocab, load_tokens  # noqa: F401  (used by generated code docs)

from .config import DEFAULT_PRESET, PRESETS, VOCAB_PATH, BrainOneConfig

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

MODEL_TYPES = ("dense",)
TRAIN_TYPES = ("pretrain", "sft", "rft")

TRAIN_DEFAULTS = {
    "batch": 8,
    "seq_len": 512,
    "accum": 4,
    "lr": 3e-4,
    "save_every": 250,
    "val_every": 250,
}


def default_steps(train_type):
    return 4000 if train_type == "pretrain" else 1000


def _ask(prompt, default=""):
    try:
        v = input("%s%s: " % (prompt, " [%s]" % default if default else "")).strip()
    except EOFError:
        v = ""
    return v or default


def parse_params(s):
    """'30m' / '33M' / '30000000' -> int."""
    s = str(s).strip().lower().replace("_", "").replace(",", "")
    mult = 1
    if s.endswith("m"):
        mult, s = 1_000_000, s[:-1]
    elif s.endswith("k"):
        mult, s = 1_000, s[:-1]
    elif s.endswith("b"):
        mult, s = 1_000_000_000, s[:-1]
    return int(float(s) * mult)


def nearest_preset(target):
    """Pick the validated preset closest to the requested parameter count."""
    vocab = len(load_tokens(VOCAB_PATH))
    best, best_d = DEFAULT_PRESET, None
    for name, cfg0 in PRESETS.items():
        cfg = BrainOneConfig.from_dict(cfg0.to_dict())
        cfg.vocab_size = vocab
        n = _param_count(cfg)
        d = abs(n - target)
        if best_d is None or d < best_d:
            best, best_d = name, d
    return best


def _param_count(cfg):
    # embedding + per-layer attention + SwiGLU + norms (exact enough for choice)
    d, hd, kv = cfg.d, cfg.d // cfg.heads, cfg.kv_heads
    attn = d * d + 2 * d * kv * hd + d * d
    ffn = 3 * d * cfg.ffn
    return cfg.vocab_size * d + cfg.layers * (attn + ffn + 2 * d) + d


def _config_json(name, preset, train_type, steps):
    cfg = BrainOneConfig.from_dict(PRESETS[preset].to_dict())
    cfg.vocab_size = len(load_tokens(VOCAB_PATH))
    return {
        "name": name,
        "preset": preset,
        "model_type": "dense",
        "training": train_type,
        "config": cfg.to_dict(),
        "params": _param_count(cfg),
        "vocab": VOCAB_PATH,
        "training_args": dict(TRAIN_DEFAULTS, steps=steps),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _train_args(preset, train_type, run_dir, steps):
    ckpt = run_dir / "checkpoints" / "final.pt"
    if train_type == "pretrain":
        data = ["--corpus", "data/brain_one_pretrain.txt",
                "--val-corpus", "data/brain_one_val.txt"]
    elif train_type == "sft":
        data = ["--corpus", "data/brain_one_pretrain.txt",
                "--jsonl", "data/brain_one_verified.jsonl"]
    else:  # rft: start from a checkpoint, train on verified samples
        data = ["--corpus", "data/brain_one_pretrain.txt",
                "--jsonl", "data/brain_one_verified.jsonl", "--resume"]
    t = TRAIN_DEFAULTS
    return (["-m", "brain_one", "train", "--preset", preset] + data +
            ["--steps", str(steps), "--batch", str(t["batch"]),
             "--seq-len", str(t["seq_len"]), "--accum", str(t["accum"]),
             "--lr", str(t["lr"]), "--save-every", str(t["save_every"]),
             "--val-every", str(t["val_every"]), "--weights", str(ckpt)])


def spawn_training(args, run_dir=None, python_exe=None, log=print,
                   log_path=None, pid_path=None):
    """Start a training command in the background, logging to a file."""
    py = python_exe or sys.executable
    if log_path is None:
        log_path = run_dir / "logs" / "train.log"
        pid_path = run_dir / "logs" / "train.pid"
    log_path = Path(log_path)
    pid_path = Path(pid_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    with open(log_path, "ab") as fh:
        p = subprocess.Popen([py] + args, cwd=str(ROOT), stdout=fh,
                             stderr=subprocess.STDOUT, creationflags=flags)
    pid_path.write_text(str(p.pid), encoding="utf-8")
    log("  started training: PID %d -> %s" % (p.pid, log_path))
    return p.pid


README = """# Run `{name}`

Created {created} by `python -m brain_one`.

| field | value |
|---|---|
| preset | `{preset}` |
| model | {model_type}, {params:,} parameters |
| training | `{training}` |
| vocab | `{vocab}` |

## Layout

```
config.json      exact configuration
train.ps1        training command
infer.py         generate from a checkpoint
api.py           HTTP inference API
checkpoints/     weights
logs/            training output
```

## Use

```powershell
# train (or: .\\train.ps1)
{command}

# generate
python infer.py --prompt "def add(a, b):" --n 64

# API
python api.py --port 8766
```

Checkpoints are resumable with `--resume`. The frozen target benchmark lives in
`brain_one/target.py` (`python -m brain_one bench --weights checkpoints/final.pt`).
"""

INFER_PY = '''#!/usr/bin/env python3
"""Inference for run {name}."""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch
from bpe_tokenizer import Vocab, load_tokens
from brain_one.config import BrainOneConfig
from brain_one.model import BrainOne
from brain_one.train import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--weights", default=str(HERE / "checkpoints" / "final.pt"))
    a = ap.parse_args()

    meta = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    cfg = BrainOneConfig.from_dict(meta["config"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BrainOne(cfg)
    load_checkpoint(model, a.weights, device)
    model.to(device).eval()

    vocab = Vocab(load_tokens(str(ROOT / meta["vocab"])))
    ids = vocab.encode(a.prompt)
    out = model.generate(ids, n=a.n, temperature=a.temperature)
    print(a.prompt + vocab.decode(out))


if __name__ == "__main__":
    main()
'''

API_PY = '''#!/usr/bin/env python3
"""Minimal HTTP inference API for run {name} (/health, /generate)."""
import argparse, json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch
from bpe_tokenizer import Vocab, load_tokens
from brain_one.config import BrainOneConfig
from brain_one.model import BrainOne
from brain_one.train import load_checkpoint

META = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
CFG = BrainOneConfig.from_dict(META["config"])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = BrainOne(CFG)
W = HERE / "checkpoints" / "final.pt"
if W.exists():
    load_checkpoint(MODEL, W, DEVICE)
MODEL.to(DEVICE).eval()
VOCAB = Vocab(load_tokens(str(ROOT / META["vocab"])))


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {{"ok": True, "run": META["name"]}})
        self._json(404, {{"error": "not found"}})

    def do_POST(self):
        if self.path != "/generate":
            return self._json(404, {{"error": "not found"}})
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{{}}")
        ids = VOCAB.encode(req.get("prompt", ""))
        out = MODEL.generate(ids, n=int(req.get("n", 64)),
                             temperature=float(req.get("temperature", 0.0)))
        self._json(200, {{"text": VOCAB.decode(out)}})

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    print("serving %s on :%d" % (META["name"], a.port))
    HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
'''


def scaffold(name, params=None, preset=None, model_type="dense", train_type="pretrain",
             steps=None, out_dir=None, python_exe=None, start=False, log=print):
    if model_type not in MODEL_TYPES:
        raise SystemExit("model type %r not supported (available: %s)" % (model_type, ", ".join(MODEL_TYPES)))
    if train_type not in TRAIN_TYPES:
        raise SystemExit("training type %r not supported (available: %s)" % (train_type, ", ".join(TRAIN_TYPES)))
    if not preset:
        preset = nearest_preset(parse_params(params or "30m"))
    if steps is None:
        steps = default_steps(train_type)

    run_dir = Path(out_dir or RUNS) / name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    meta = _config_json(name, preset, train_type, steps)
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    py = python_exe or sys.executable
    args = _train_args(preset, train_type, run_dir, steps)
    command = '"%s" %s' % (py, " ".join(args))
    (run_dir / "train.ps1").write_text("& %s\n" % command, encoding="utf-8")
    (run_dir / "README.md").write_text(
        README.format(name=name, created=meta["created"], preset=preset,
                      model_type=model_type, params=meta["params"],
                      training=train_type, vocab=VOCAB_PATH, command=command),
        encoding="utf-8")
    (run_dir / "infer.py").write_text(INFER_PY.format(name=name), encoding="utf-8")
    (run_dir / "api.py").write_text(API_PY.format(name=name), encoding="utf-8")

    log("created %s" % run_dir)
    log("  preset=%s  params=%s  training=%s" % (preset, format(meta["params"], ","), train_type))
    log("  train: %s" % command)

    if start:
        if train_type == "rft":
            log("  rft needs a base checkpoint - not auto-started; run the pipeline manually")
            return run_dir
        try:
            import torch
            if not torch.cuda.is_available():
                log("  warning: CUDA not available in this interpreter - training will use CPU")
        except Exception:
            pass
        spawn_training(args, run_dir, python_exe=py, log=log)
    return run_dir


def menu():
    print("BrainOne setup")
    name = _ask("1. Name", "mybrain")
    params = _ask("2. Parameter budget (11m / 30m / 33m / number)", "30m")
    model_type = _ask("3. Model type (%s)" % "/".join(MODEL_TYPES), "dense")
    train_type = _ask("4. Training type (%s)" % "/".join(TRAIN_TYPES), "pretrain")
    start = _ask("5. Start training now? (y/N)", "n").lower().startswith("y")
    scaffold(name, params=params, model_type=model_type, train_type=train_type,
             start=start)
    return 0
