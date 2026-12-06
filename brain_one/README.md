# BrainOne

One Brain model, one source: a dense decoder-only transformer in the millions
of parameters, plus a verifier-gated proposal loop. The model proposes; code
execution decides.

```
brain_one/
  config.py       presets and paths
  model.py        dense decoder: RMSNorm, RoPE, GQA, SwiGLU, tied embeddings
  train.py        training loop, atomic checkpoints, validation
  data.py         corpora + verified JSONL -> batches
  corpus.py       mixed, deduplicated corpus with source-held-out validation
  tokenizer.py    8K byte-level BPE -> brain_one_vocab.json
  specs.py        training task pool (disjoint from the target suite)
  data_engine.py  verified records + rejection sampling
  verify.py       AST screen + subprocess execution
  loop.py         propose -> verify -> repair -> best-of-N
  target.py       frozen hidden-test target contract vs Qwen3.5-2B
  wizard.py       menu / run scaffolding
  cli.py          the single entry point
```

## Quick start

```powershell
cd C:\Users\zubair\analysis\brain

# menu: name, parameter budget, model type, training type, start?
python -m brain_one

# or non-interactive
python -m brain_one new --name mybrain --params 30m --train pretrain --start

# overview of everything
python -m brain_one help
```

`python -m brain_one` with no arguments always opens the menu.

## What `new` creates

```
runs/<name>/
  config.json      exact model + training configuration
  README.md        what the run is
  train.ps1        the training command
  infer.py         load the checkpoint and generate
  api.py           HTTP API: GET /health, POST /generate
  checkpoints/     weights (final.pt)
  logs/            training output + train.pid
```

`api.py` example:

```powershell
python runs/mybrain/api.py --port 8766
Invoke-RestMethod http://127.0.0.1:8766/health
Invoke-RestMethod -Method Post http://127.0.0.1:8766/generate `
  -ContentType "application/json" -Body '{"prompt":"def add(a, b):","n":32}'
```

## Commands

| command | what it does |
|---|---|
| `new` | scaffold `runs/<name>/` with config, training command, inference and API |
| `params` | parameter counts for the presets (with the active vocab) |
| `status` | training status + last validation score of a run or checkpoint |
| `resume` | continue training from the last checkpoint after a restart |
| `start` | start training for a run in the background |
| `stop` | stop a running training process (`--run`, `--weights` or `--pid`) |
| `adopt` | bring a standalone checkpoint under `runs/<name>/` |
| `smoke` | forward/backward/generate sanity check |
| `train` | train a model; resumable with `--resume`, atomic checkpoints |
| `solve` | one task through propose -> verify -> repair |
| `bench` | frozen hidden-test target vs Qwen3.5-2B |
| `gen-data` | write verified training records (reference + teacher corpus) |
| `rft` | rejection sampling: keep only model samples that pass tests |
| `build-corpus` | mixed corpus + source-held-out validation files |
| `train-tokenizer` | train the 8K byte-level BPE |
| `check-refs` | verify the frozen benchmark references |
| `selftest` | references, spec disjointness, verifier, forward/backward |
| `help` | overview of everything |

Every command also supports `-h`, e.g. `python -m brain_one train -h`.

## Model presets

| preset | d | layers | heads | kv heads | ffn | params (8K vocab) |
|---|---:|---:|---:|---:|---:|---:|
| `b1-11m` | 384 | 6 | 6 | 3 | 1024 | 12,882,816 |
| `b1-30m` | 512 | 10 | 8 | 4 | 1408 | 33,696,256 |
| `b1-33m` | 512 | 11 | 8 | 4 | 1408 | 36,646,400 |

Dense, not MoE: at this scale every parameter should learn on every token.

## Data pipeline

```powershell
python -m brain_one build-corpus      # -> data/brain_one_pretrain.txt + data/brain_one_val.txt
python -m brain_one train-tokenizer   # -> brain_one_vocab.json (8192 tokens)
python -m brain_one gen-data         # -> data/brain_one_verified.jsonl
```

- The corpus mixes real repo code, deduplicated teacher data, verified
  synthetic code, English/docs, and tool/logic corpora.
- Validation is held out by source file and block, never by the tail of the
  training text.
- The training spec pool (`specs.py`) is disjoint from the frozen target suite
  (`target.py`); importing the package fails if they ever overlap.
- Every training record is executed before it is written.

## Training

```powershell
# pretrain
python -m brain_one train --preset b1-30m `
  --corpus data/brain_one_pretrain.txt --val-corpus data/brain_one_val.txt `
  --steps 4000 --batch 8 --seq-len 512 --accum 4 --save-every 250 --val-every 250

# resume
python -m brain_one train ... --resume
```

Checkpoints are written atomically (`*.tmp` then replace) and a `.partial`
checkpoint is saved every `--save-every` steps. `--val-corpus` is optional but
recommended: without it, validation is the tail of the training text.

## After a restart

Training stops when the machine restarts. The last saved checkpoint is
`checkpoints/final.partial.pt` (or `final.pt` if the run finished). Resume with:

```powershell
python -m brain_one status                 # what exists, last val score
python -m brain_one resume --run mybrain --start

# GPU: point --python at an interpreter with CUDA torch
python -m brain_one resume --run mybrain --start `
  --python "C:\Users\zubair\AppData\Local\Programs\Python\Python313\python.exe"
```

`resume --run` reads the run's `config.json` (including training
hyperparameters), finds `final.pt` or `final.partial.pt`, and continues from the
saved step. It refuses to resume while the old training PID is still alive
(use `--force` to override). `--dry-run` prints the exact command instead of
running it. For a standalone checkpoint:

```powershell
python -m brain_one resume --weights brain_one_v2.pt --preset b1-30m `
  --corpus data/brain_one_pretrain.txt --val-corpus data/brain_one_val.txt
```

## Start / stop / adopt

```powershell
python -m brain_one start --run mybrain            # launch in the background
python -m brain_one stop --run mybrain             # stop it
python -m brain_one stop --weights myrun.pt --dry-run   # show matching PIDs only

# bring a loose checkpoint under runs/ (copy, or --move)
python -m brain_one adopt --weights myrun.partial.pt --run myrun --preset b1-30m --move
```

`adopt` creates the run folder (config, `infer.py`, `api.py`), places the
checkpoint as `checkpoints/final.pt` or `final.partial.pt`, and can import the
training log. `status`, `resume`, `start` and `stop` then work on it by name.

## Evaluation

```powershell
python -m brain_one check-refs
python -m brain_one bench --weights brain_one_v2.pt --limit 12
```

The pre-registered win condition: on the frozen 12-task hidden-test suite, at
equal per-task wall-clock, `BrainOne + verifier/repair` >= `Qwen3.5-2B + the
same scaffold`, and `BrainOne + verifier/repair` > `Qwen3.5-2B one-shot`.
Hidden tests are never shown to any system. If Ollama with `qwen3.5:2b` is not
running, the Qwen columns report `n/a` instead of a fake score.

## Environment

- Python 3.9+ and `torch` are required. `tokenizers` is only needed for
  `train-tokenizer`; inference is stdlib.
- On this machine the default `python` is 3.9 with CPU-only torch. Python 3.13
  has CUDA torch. Point the wizard at it with
  `--python "C:\Users\zubair\AppData\Local\Programs\Python\Python313\python.exe"`.

## Troubleshooting

| symptom | cause / fix |
|---|---|
| `No module named brain_one` | run from the repo root, or `pip install -e .` |
| `Missing expression after unary operator '--'` | PowerShell: use one line or a backtick, not `\` |
| `device=cpu` when you wanted GPU | the interpreter has CPU torch; use the Python 3.13 path |
| Qwen columns show `n/a` | start Ollama with `qwen3.5:2b`, or pass `--no-qwen` |

## Honest limits

A 10-34M model does not match a 2B model at open-ended chat or broad
knowledge. The measurable target is verifiable code: propose many candidates,
execute, repair, and only claim a win when the frozen hidden-test benchmark
shows one. Parameter counts, external memory and training-time teachers are
reported separately - see `BRAIN_ONE.md` for the design decisions.
