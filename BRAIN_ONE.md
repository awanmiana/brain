# BrainOne - one model, one source

`brain_one/` is the single consolidated Brain model going forward. It replaces
the scatter of purpose variants with one dense code model plus a verifier-gated
loop. The old artifacts (`brain.py`, `brain11_*`, the 1M variants, the lattice,
the resonant/modal experiments) stay in the repo as reference; nothing is
deleted. The lattice remains a tool the loop can call - it is not a separate
"brain".

```bash
python -m brain_one            # no args: the setup menu
python -m brain_one params      # 10.5M / 30.5M / 33.5M presets
python -m brain_one smoke       # forward/backward/generate sanity
python -m brain_one train ...   # resumable, atomic checkpoints
python -m brain_one bench       # frozen hidden-test target vs qwen3.5:2b
python -m brain_one gen-data    # verified records only
python -m brain_one rft ...     # rejection sampling: keep only verified samples
python -m brain_one new ...     # scaffold a named run folder
python -m brain_one status      # training status + last score
python -m brain_one resume ...  # continue after a restart
python -m brain_one help        # overview of every command
```

## One entry point: the menu

`python -m brain_one` with no arguments opens the setup menu:

1. name
2. parameter budget (`11m` / `30m` / `33m` / any number - matched to the nearest validated preset)
3. model type (`dense`)
4. training type (`pretrain` / `sft` / `rft`)
5. start training now?

It creates `runs/<name>/` with `config.json`, `train.ps1`, `infer.py`, `api.py`,
`checkpoints/` and `logs/`, and optionally starts training in the background.
Non-interactive equivalent:

```powershell
python -m brain_one new --name mybrain --params 30m --train pretrain --start `
  --python "C:\...\Python313\python.exe"
```

`infer.py` loads the checkpoint and generates; `api.py` serves `/health` and
`POST /generate` (verified end-to-end). Use `--python` to point at an
interpreter with CUDA torch, or training runs on CPU.

## What was built

| file | role |
|---|---|
| `config.py` | presets: `b1-11m` (10,523,520), `b1-30m` (30,550,528), `b1-33m` (33,500,672) |
| `model.py` | dense decoder: RMSNorm, RoPE, GQA, SwiGLU, tied embeddings |
| `train.py` | AdamW + cosine, gradient accumulation/clipping, AMP on CUDA, atomic checkpoints, val PPL |
| `data.py` | text corpora + verified JSONL -> token batches |
| `verify.py` | AST screen + subprocess execution with timeout |
| `loop.py` | propose -> verify -> repair -> best-of-N |
| `target.py` | the frozen target contract vs Qwen3.5-2B |
| `specs.py` | training spec pool, checked disjoint from the target suite |
| `data_engine.py` | verified reference records + rejection sampling |
| `corpus.py` | mixed, deduplicated corpus + source-held-out validation |
| `tokenizer.py` | trains an 8K byte-level BPE, exports `brain_one_vocab.json` |
| `wizard.py` | menu / `new` command: scaffolds a named run folder and can start training |
| `cli.py` | the single entry point |

## Decisions

**Dense, not MoE.** At 10-33M parameters every parameter must learn on every
token. MoE routing adds overhead and failure modes with no capacity benefit at
this size.

**30M is the starting point.** `b1-11m` is for fast iteration and smoke tests.
`b1-30m` is the default first target: enough capacity for real code, still
fits an 8 GB GPU with room for a decent batch. Use `b1-33m` only if the 30M
run saturates the target. Spend the next budget on data, not parameters.

**Code first, English mixed in - Urdu out for now.** Code alone is not enough:
task instructions, docstrings and comments are English, and the model must
read them to follow a prompt. Recommended mix: ~80% code / ~20% English text
for pretraining, then 100% task->solution for SFT. Urdu stays out of this model;
if it is a product goal later, add it as a separate adapter/model rather than
diluting the code model.

**The model proposes; execution decides.** Correctness comes from the verifier,
repair and best-of-N, not from the weights. This is the only honest way a
millions-scale model competes with a 2B model.

**No contamination.** Training specs (`specs.py`) are a separate pool from the
frozen target suite (`target.py`); the import fails if the two ever overlap.
Every training record is executed before it is written. The data engine also
imports the existing teacher corpus (`# task:` + code blocks) as prompt/solution
records.

**Data and tokenizer.** `python -m brain_one build-corpus` builds a mixed,
deduplicated corpus (real repo code + deduplicated teacher data + English/docs
+ tool/logic corpora) with validation held out by source file, not by tail.
`python -m brain_one train-tokenizer --vocab-size 8192` trains a byte-level BPE
on that corpus and exports `brain_one_vocab.json` (round-trip verified): 0.261
tokens/char on code vs 0.634 for the old 2K vocab - 2.4x longer effective
context. The default preset with the 8K vocab is 33.7M parameters.

## The target contract (`brain_one/target.py`)

Win condition, pre-registered:

> On the frozen 12-task hidden-test suite, at equal per-task wall-clock:
> `BrainOne + verifier/repair` >= `Qwen3.5-2B + the same scaffold`,
> and `BrainOne + verifier/repair` > `Qwen3.5-2B one-shot`.

Hidden tests are never shown to any system; public tests may be used for
repair. Fresh function names per run. References are verified before the
benchmark runs (`python -m brain_one check-refs`). Nothing broader than this
is claimed: not chat, not general knowledge, not "2.5T parity".

Honest expectation: one-shot code quality will lose to a 2B model. The
realistic win is the scaffolded comparison on simple verifiable functions;
the same-scaffold comparison is the hard one. The benchmark exists so the
claim is measured, not asserted.

## Phases

| phase | deliverable | status |
|---|---|---|
| 0 | frozen harness + honest baseline table | **done** - `target.py`, `check-refs` green |
| 1 | verified data engine (10M+ samples) | **started** - `data_engine.py`; needs repo mining + more specs |
| 2 | 30M proposer trained | **done** - `runs/brain-one-v2` (33.7M, 4000 steps); overfits after step 2000 |
| 3 | verifier + repair + best-of-N | **done** - `loop.py` exercised end-to-end |
| 4 | beat Qwen3.5-2B one-shot on the suite | **measured - not yet**: 3/12 vs 7/12 one-shot |
| 5 | test synthesis / mutation | not started |
| 6 | tool-call + agentic suites | not started |
| 7 | lattice QA + abstention suite | not started |

## Measured results and next steps (2026-12-06)

`runs/brain-one-v2` - 33.7M params, 8K BPE, 7.9M train tokens, 4,000 steps:

| metric | value |
|---|---|
| best val | **PPL 14.50 at step 2000** |
| val at step 4000 | PPL 23.27 (overfit after 2000) |
| BrainOne one-shot (12 hidden-test tasks) | 3/12 (25%) |
| BrainOne + verifier/repair | 4/12 (33%) |
| Qwen3.5-2B one-shot | 7/12 (58%) |
| Qwen3.5-2B + the same scaffold | 10/12 (83%) |

Verdict: it does not beat Qwen3.5-2B yet. What would move it most, in order:

1. **Keep the best checkpoint by validation** (and early-stop) - step 2000 was
   clearly better than step 4000; the trainer currently overwrites the only
   checkpoint, so the best weights were lost.
2. **More and more diverse verified data** - the 7.9M-token corpus is still
   small; mine repos, generate verified tasks, grow the spec pool.
3. **Rejection-sampling fine-tuning** (`rft`) on the verified task pool - keep
   only samples that pass tests, then fine-tune on them.
4. **More inference compute in the loop** - `--n 16-32` and 2-3 repair rounds;
   this benchmark used `n=4, rounds=1`.

After each change, re-run `python -m brain_one bench --weights <ckpt> --limit 12`
and compare against the table above. No win is claimed without it.

## Environment note

The default `python` on this machine is 3.9 with CPU-only torch; Python 3.13 has
torch with CUDA (RTX 3050). Use `--python <path>` with `start`/`resume`, or run
the command with that interpreter. Training and inference otherwise run on CPU.
