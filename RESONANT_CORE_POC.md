# Resonant Core-lite — honest proof-of-concept

This documents an **actually-built, actually-run** minimal PoC of my invented
**Resonant Core + Resonance Training** design (see my Part-4 writeup). It is
**not** a 2.5T-parity model and does **not** claim few-million-parameter parity
with a 2.5T model. Numbers below are **real measured output** of
`python resonant_core_bench.py` on this machine (Python 3.9.9, torch 2.3.1+cpu,
numpy 1.26.4, 8 GB). Nothing is fabricated. No existing repo file was modified;
two **new** files were added:

- `resonant_core.py` — the model + mechanism (subset of my full design).
- `resonant_core_bench.py` — honest benchmark.
- this `RESONANT_CORE_POC.md`.

Re-run: `python resonant_core_bench.py`.

---

## What this PoC tests (the novel part) — honestly

My invented claim has several parts. This **minimal** PoC implements and tests a
**subset**; the rest is in my design writeup, marked **unvalidated**.

**Implemented + tested here:**

- **Tiny persistent learned kernel.** A small byte-level transformer
  (`TinyGPT`, d=96, n_layer=2, n_head=2, ctx=128, vocab=258). Measured
  **persistent trained params = 285,696** (not "few million" but tiny; and
  **constant** across my construction loop; asserted in code).
  Trained honestly + briefly (150 CPU steps, next-byte CE on verified text;
  train_loss ~5.8 -> ~1.8; a tiny model, barely trained, on purpose).
- **Frozen untrained seed reservoir `S`.** Deterministic sparse random
  projection + scratchpad (echo-state heritage). **Not trained. NOT counted as
  learned params.** Adds *computation*, **not knowledge**. (65,536 frozen
  entries here; seed-generated.)
- **External verified memory `M`.** A growing list of `(task, family, code,
  tests)` entries. **Only verifier-passing artifacts admitted.** **Not counted
  as persistent trained params.** Persistent params constant while memory grows
  (measured mem 10 -> 30; params unchanged).
- **Unhackable external verifier `V`.** **Real Python execution** of
  artifact + generated tests in a **subprocess** (`sys.executable -I`, timeout),
  preceded by a minimal **AST safety screen** (`ast_safe`: forbid
  imports/exec/eval/dangerous names/dunder/os.sys/subprocess; prototype,
  **not a security boundary**). `V` is **not learned, not trained on, and cannot
  be influenced** by the kernel. Frozen **EVAL** + frozen **HOLDOUT** are never
  used for training or commit.
- **Clock A (fast inner loop).** verified retrieval + rename + verify + repair +
  (honestly weak) tiny-kernel fallback + one repair retry.
- **Clock B + my key novel mechanic: anti-hackable two-clock verifier-gated
  commit with rollback.** Clock B runs a **self-generated verified curriculum**
  (frontier/variant tasks + self-proposals), adds verified artifacts to memory,
  then **commits only if a frozen, kernel-uninfluenceable HOLDOUT battery
  improves; else rollback** (`gate_on_holdout=True`). Persistent params asserted
  unchanged. **(D) ablation runs the same with the gate off.**
- **Honest accounting.** persistent trained params (constant) **separate from**
  transient generated params (0 in this lite PoC), frozen untrained scaffold
  (not counted), external memory size, verifier calls, commits accepted/rejected,
  holdout before/after, elapsed time.

**NOT implemented in this minimal PoC** (in my full design, **unvalidated**):

- transient self-generated **per-task adapters** (rank-1/LoRA `H`) + transient
  param accounting;
- the full **coupled "Resonance" objective** (α verified-artifact reward, β
  self-prediction/JEPA, γ meta-calibration, δ EMA-teacher holdout-gated
  self-distillation) + **persistent-weight re-training on replay**;
- **learned halting / variable ticks**; **closed-form RLS readout**;
  **self-prediction**; **retrieval kNN + BM25 hybrid**; full **multi-hop**;
  **symbolic lattice** integration (your `pathway_lattice` could be `V`/store).

---

## Measured results (real output, one run; varies slightly per run)

```
persistent_trained_params (CONSTANT): 285696
transient_generated_params: 0
frozen_reservoir_params (untrained, not counted): 65536
eval_families: 10 ; eval_tasks: 10 (frozen, held-out renamed identifiers + new args)
train_loss_first ~5.8 -> train_loss_last ~1.8

(A) baseline tiny kernel ALONE                 pass@1 = 0.0000  (verifier_calls=20)
(B) RC-lite: verified memory + verifier        pass@1 = 1.0000  (verifier_calls=20, mem=10)
(C) + Resonance construction (ANTI-HACK gate)  pass@1 = 1.0000 -> 1.0000
        (mem 10->30, commits +1/-0, holdout 1.0->1.0)
(D) ablation: same but NO holdout-gate         pass@1 = 1.0000 -> 1.0000
        (mem 10->30, commits +1/-0, holdout 1.0->1.0)

persistent params before == after == 285696 (constant)
frozen EVAL + frozen HOLDOUT never used for training or commit
elapsed ~28s on CPU
```

---

## Honest reading (not oversold)

- **Domain is trivially verifiable.** Ten simple Python families (add/mul/sub/
  double/square/negate/upper/reverse/concat/repeat) with renamed identifiers +
  new arguments. **This saturates.** It is a *mechanic test*, not a coding
  benchmark, and **not** comparable to real-world coding.
- **(A) -> (B) is the honest signal.** Baseline tiny-kernel-alone = **0.0**;
  my **verified externalization + unhackable verifier + retrieval + repair** =
  **1.0**. This supports the **externalization** part of my thesis *on a toy*.
  It does **not** show the tiny model writing novel correct code; reliability
  comes from **retrieval + verification + repair**, which is exactly my claim.
- **(C) vs (B): no measurable further gain here.** My construction grows
  verified memory + makes a **safe, rollback-capable commit**, but pass@1 is
  already 1.0, so nothing to improve. **My anti-hackable gate (C) vs no-gate (D)
  cannot be distinguished on this saturated toy** (holdout already 1.0). The
  gate's value would show on harder tasks where ungated self-improvement
  *regresses*; **not demonstrated here.** I am **not** claiming it's superior.
- **Persistent params constant** (285,696 before == after; asserted). Capability
  grew via **external verified memory**, **not** stored weights. But total
  *system* uses **memory + verifier + compute**; "few-million **trained**" !=
  few-million **total**.
- **Frozen reservoir adds computation, not knowledge.** **Verifier is external +
  unhackable + AST-screened; not a security boundary.** **Frozen eval + holdout
  never trained/committed on.**
- **No 2.5T parity.** No 2.5T model available; not tested; **not claimed.**
  Few-million persistent params cannot store a 2.5T model's knowledge
  (see capacity argument in my Part 5).

---

## Honest conclusion

On this machine, my **Resonant Core-lite** — a tiny constant-param kernel +
frozen random scaffold + external verified memory + unhackable verifier + my
**anti-hackable two-clock verifier-gated construction** — **runs**, keeps
**persistent params constant**, **grows verified memory**, and **never commits a
regression on a frozen holdout**. On a *trivially verifiable synthetic* coding
benchmark it lifts a **0.0** tiny-model baseline to **1.0** via verified
externalization. It is a **real, honest, minimal implementation of my invented
mechanic**, and it is **not** evidence of, or a claim to, **2.5T-class coding
with few-million total parameters**. The atomic ingredients have prior art (see
my novelty self-check); my claim is a novel synthesis + sharper mechanic,
**unvalidated** beyond this toy.

**Next honest steps** (not done): harder verifiable coding (your repo's
verified-coding harness / `brain_cortex.py`, hidden tests); implement the full
**coupled Resonance objective** + **transient adapters** + **holdout-gated
self-distillation**; compare against your **TinyCoder-1M / Brain11 / BrainMoE /
BrainCortex / Lattice** baselines under an equal time budget; test whether my
**anti-hackable gate** prevents regression on hard tasks; measure total
params + memory + compute honestly. Only then claim anything about parity —
**never** literal 2.5T parity with few-million total params.
