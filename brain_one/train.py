"""Training loop for BrainOne - resumable, atomic checkpoints, val PPL."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import BrainOneConfig
from .data import TokenData, jsonl_to_text, read_texts
from .model import BrainOne


def _atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def save_checkpoint(model, opt, step, path: Path):
    _atomic_save(
        {
            "config": model.cfg.to_dict(),
            "state_dict": model.state_dict(),
            "optimizer": opt.state_dict() if opt is not None else None,
            "step": step,
        },
        path,
    )


def load_checkpoint(model, path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    state = ck.get("state_dict", ck)
    model.load_state_dict(state)
    return ck


@torch.no_grad()
def evaluate(model, data: TokenData, seq, batches=8, device="cpu", rng=None):
    model.eval()
    losses = []
    rng = rng or random
    for _ in range(max(1, batches)):
        x, y = data.get_batch(1, seq, "val", rng, device)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    mean = sum(losses) / len(losses)
    return mean, math.exp(min(20.0, mean))


def train(
    cfg: BrainOneConfig,
    corpus_text=None,
    corpus_paths=None,
    val_corpus_paths=None,
    jsonl_path=None,
    steps=200,
    batch=2,
    seq_len=256,
    accum=1,
    lr=3e-4,
    weight_decay=0.01,
    device=None,
    weights_path="brain_one_weights.pt",
    resume=False,
    save_every=100,
    val_every=50,
    seed=20261206,
    log=print,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    _print = log
    log = lambda *a, **k: _print(*a, **dict(k, flush=True))
    torch.manual_seed(seed)
    rng = random.Random(seed)

    text = corpus_text or ""
    if corpus_paths:
        text += "\n\n" + read_texts(corpus_paths)
    if jsonl_path:
        text += "\n\n" + jsonl_to_text(jsonl_path)
    if not text.strip():
        raise SystemExit("no training text: pass --corpus and/or --jsonl")

    val_text = read_texts(val_corpus_paths) if val_corpus_paths else None
    data = TokenData(text, val_frac=0.05, val_text=val_text)
    log("tokens: %d train / %d val" % (len(data.train), len(data.val)))

    model = BrainOne(cfg).to(device)
    log("BrainOne: %s params, device=%s" % (format(model.n_params(), ","), device))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    start = 0
    wp = Path(weights_path)
    resume_path = wp
    if resume and not resume_path.exists():
        alt = wp.with_name(wp.stem + ".partial" + wp.suffix)
        if alt.exists():
            resume_path = alt
    if resume and resume_path.exists():
        ck = load_checkpoint(model, resume_path, device)
        if ck.get("optimizer") is not None:
            try:
                opt.load_state_dict(ck["optimizer"])
            except Exception:
                pass
        start = int(ck.get("step", 0))
        log("resumed <- %s at step %d" % (resume_path, start))

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, (start + s) / max(1, steps))))
    )
    use_amp = device == "cuda"
    if use_amp:
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=True)  # torch >= 2.4
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=True)
    else:
        scaler = None
    t0 = time.time()
    model.train()

    for step in range(start + 1, steps + 1):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(accum):
            x, y = data.get_batch(batch, seq_len, "train", rng, device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    _, loss = model(x, y)
                scaler.scale(loss / accum).backward()
            else:
                _, loss = model(x, y)
                (loss / accum).backward()
            tot += float(loss.item())
        if use_amp:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if step == 1 or step % 10 == 0 or step == steps:
            log("[train] step %d/%d loss=%.4f lr=%.2e elapsed=%.0fs"
                % (step, steps, tot / accum, sched.get_last_lr()[0], time.time() - t0))
        if val_every and step % val_every == 0:
            vl, ppl = evaluate(model, data, seq_len, device=device, rng=rng)
            log("[val] step %d loss=%.4f ppl=%.2f" % (step, vl, ppl))
        if save_every and step % save_every == 0 and step != steps:
            save_checkpoint(model, opt, step, wp.with_name(wp.stem + ".partial" + wp.suffix))
        if step == steps:
            save_checkpoint(model, opt, step, wp)
            log("[save] %s" % wp)

    vl, ppl = evaluate(model, data, seq_len, device=device, rng=rng)
    log("[val] final loss=%.4f ppl=%.2f" % (vl, ppl))
    return model, {"val_loss": vl, "val_ppl": ppl}
