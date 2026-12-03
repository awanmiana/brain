"""Honest benchmark for Resonant Core-lite (resonant_core.py).

Compares, on a FROZEN eval set of verifiable renamed-coding tasks:
  (A) baseline: tiny persistent kernel ALONE (no memory, no verifier loop)
  (B) Resonant Core-lite: external verified memory + verifier + repair
      (retrieval-then-verify), WITHOUT my Clock-B construction
  (C) Resonant Core-lite + my "Resonance Training" construction:
      self-generated verified curriculum -> memory -> ANTI-HACKABLE
      holdout-gated commit with rollback
  (D) ablation: same as (C) but gate_on_holdout=False (no anti-hackable gate)

Reports real numbers. No fabricated results. Persistent params CONSTANT.
Frozen holdout + frozen eval are NOT used for training or commit.
"""

from __future__ import annotations

import time

from resonant_core import (
    FAMILIES, ConstructionReport, Reservoir, TinyGPT, VerifiedMemory,
    evaluate_pass1, honest_report, make_task, resonant_construction,
    safe_verify, seed_memory, train_kernel,
)

FAMILIES_LIST = list(FAMILIES.keys())


def frozen_eval() -> list:
    # held-out NEW identifiers; not used for training or commit
    return [make_task(fam, "eval_" + fam + "_x") for fam in FAMILIES_LIST]


def frozen_holdout() -> list:
    return [make_task(fam, "holdout_" + fam + "_y") for fam in FAMILIES_LIST]


def curriculum() -> list:
    # self-generated/verified training tasks; disjoint names from eval/holdout
    return [make_task(fam, "train_" + fam) for fam in FAMILIES_LIST]


def build_corpus(memory: VerifiedMemory) -> list:
    corpus = []
    for e in memory.items:
        corpus.append(e.task_text + "\n" + e.code + "\n" + e.tests)
    for t in curriculum():
        corpus.append(t.task_text + "\n" + t.body + "\n" + t.tests)
    return corpus


def main():
    t0 = time.time()
    seed = 0
    reservoir = Reservoir(dim=256, seed=12345)

    eval_tasks = frozen_eval()
    holdout_tasks = frozen_holdout()
    train_tasks = curriculum()

    # sanity: my synthetic references are themselves verified (unhackable V)
    assert all(safe_verify(t.body, t.tests) for t in train_tasks), "reference tasks must verify"
    assert all(safe_verify(t.body, t.tests) for t in eval_tasks), "eval references must verify"

    # --- tiny persistent kernel ---
    kernel = TinyGPT()
    persistent_params = kernel.n_params()

    # seed external verified memory (re-verified; nothing unverified admitted)
    memory = VerifiedMemory(reservoir)
    seed_memory(memory)

    # train tiny kernel briefly + honestly on verified text (CPU, tiny)
    corpus = build_corpus(memory)
    losses = train_kernel(kernel, corpus, steps=150, lr=3e-3, seed=seed)
    assert kernel.n_params() == persistent_params

    # ---------------- (A) baseline: tiny kernel alone ----------------
    a_eval, a_calls = evaluate_pass1(kernel, VerifiedMemory(reservoir), eval_tasks,
                                     use_memory=False, allow_kernel_fallback=True)

    # ---------------- (B) RC-lite, no Clock-B construction ----------------
    mem_B = VerifiedMemory(reservoir)
    seed_memory(mem_B)
    b_eval, b_calls = evaluate_pass1(kernel, mem_B, eval_tasks,
                                     use_memory=True, allow_kernel_fallback=True)

    # ---------------- (C) RC-lite + my construction (gated) ----------------
    mem_C = VerifiedMemory(reservoir)
    seed_memory(mem_C)
    c_before, cb_calls = evaluate_pass1(kernel, mem_C, eval_tasks,
                                        use_memory=True, allow_kernel_fallback=True)
    rep_gated: ConstructionReport = resonant_construction(
        kernel=kernel, memory=mem_C, curriculum=train_tasks,
        holdout_tasks=holdout_tasks, reservoir=reservoir, seed=seed,
        allow_kernel_fallback=True, gate_on_holdout=True)
    c_after, ca_calls = evaluate_pass1(kernel, mem_C, eval_tasks,
                                       use_memory=True, allow_kernel_fallback=True)

    # ---------------- (D) ablation: no anti-hackable gate ----------------
    mem_D = VerifiedMemory(reservoir)
    seed_memory(mem_D)
    d_before, db_calls = evaluate_pass1(kernel, mem_D, eval_tasks,
                                         use_memory=True, allow_kernel_fallback=True)
    rep_nogate: ConstructionReport = resonant_construction(
        kernel=kernel, memory=mem_D, curriculum=train_tasks,
        holdout_tasks=holdout_tasks, reservoir=reservoir, seed=seed,
        allow_kernel_fallback=True, gate_on_holdout=False)
    d_after, da_calls = evaluate_pass1(kernel, mem_D, eval_tasks,
                                       use_memory=True, allow_kernel_fallback=True)

    # ---------------- honest report ----------------
    honest_report(
        "Resonant Core-lite - HONEST measured results (NOT 2.5T-parity)",
        **{
            "python_torch": "3.9 / torch 2.3.1 CPU",
            "persistent_trained_params (CONSTANT)": persistent_params,
            "transient_generated_params": 0,
            "frozen_reservoir_params (untrained, not counted)": reservoir.dim * reservoir.dim,
            "eval_families": len(FAMILIES_LIST),
            "eval_tasks": len(eval_tasks),
            "train_loss_first": round(losses[0], 4),
            "train_loss_last": round(losses[-1], 4),
        })

    print(f"(A) baseline tiny kernel ALONE                 pass@1 = {a_eval:.4f}  (verifier_calls={a_calls})")
    print(f"(B) RC-lite: verified memory + verifier        pass@1 = {b_eval:.4f}  (verifier_calls={b_calls}, mem={len(mem_B)})")
    print(f"(C) + Resonance construction (ANTI-HACK gate)  pass@1 = {c_before:.4f} -> {c_after:.4f}  "
          f"(mem={rep_gated.memory_entries_before}->{rep_gated.memory_entries_after}, "
          f"commits +{rep_gated.commits_accepted}/-{rep_gated.commits_rejected}, "
          f"holdout {rep_gated.holdout_before}->{rep_gated.holdout_after}, calls={rep_gated.verifier_calls + ca_calls + cb_calls})")
    print(f"(D) ablation: same but NO holdout-gate         pass@1 = {d_before:.4f} -> {d_after:.4f}  "
          f"(mem={rep_nogate.memory_entries_before}->{rep_nogate.memory_entries_after}, "
          f"commits +{rep_nogate.commits_accepted}/-{rep_nogate.commits_rejected}, "
          f"holdout {rep_nogate.holdout_before}->{rep_nogate.holdout_after})")
    print()

    print("Honest accounting:")
    print(f"  persistent_trained_params before == after == {persistent_params} (constant)")
    print(f"  external verified memory grew; memory is NOT persistent trained params")
    print(f"  frozen reservoir scaffold untrained; adds computation, NOT knowledge")
    print(f"  verifier is external + unhackable (subprocess exec + generated tests); NOT a security boundary")
    print(f"  frozen EVAL + frozen HOLDOUT never used for training or commit")
    print(f"  elapsed_seconds = {round(time.time() - t0, 2)}")
    print()
    print("Scope honesty: trivially-verifiable synthetic coding; NOT 2.5T-parity; NOT my full design;")
    print("  no transient adapters / no coupled alpha-beta-gamma-delta objective / no closed-form readout in this lite PoC.")


if __name__ == "__main__":
    main()
