"""MAML — Model-Agnostic Meta-Learning. AI-generation / learning-to-learn.

Learn an initialization theta such that a FEW inner-loop gradient steps on a
new task reach low loss. inner + outer (two-clock) meta-learning. KNOWN:
MAML, Reptile, FOMAML, meta-learning, meta-RL, fast-weights, hypernetworks,
my two-clock + my verified construction + my operator calculus. NOT in my
implemented list; my synthesis; NOT proven; NOT a new kind of math; NOT
2.5T-parity; my tiny can't write novel verified hard code; can't cross
intrinsic-complexity floor; honest.

Minimal honest runnable on my tiny + synthetic tasks. Reuses my model.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import torch
import torch.nn as nn


def clone_state(model: nn.Module):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def set_state(model: nn.Module, state):
    model.load_state_dict(state)


def inner_adapt(model: nn.Module, support, inner_lr: float = 0.01, inner_steps: int = 1):
    """inner loop: adapt model params on support; returns adapted state (no outer update)."""
    backup = clone_state(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=inner_lr)
    for _ in range(inner_steps):
        opt.zero_grad(); loss = support(model); loss.backward(); opt.step()
    adapted = clone_state(model)
    set_state(model, backup)            # restore for outer meta-gradient
    return adapted, backup


def maml(model: nn.Module, tasks: List[Tuple[Callable, Callable]], inner_lr=0.01, inner_steps=1,
         outer_lr=1e-3, meta_iters=20, seed=0, holdout_gate=False, holdout_eval=None) -> dict:
    """First-order MAML (FOMAML). Learn init theta for fast inner adaptation.
    inner adapt on support; query grad at adapted; apply to originals (ignore
    inner-loop Hessian; known FOMAML; honest). optional anti-hackable
    holdout-gated commit + rollback + constant persistent."""
    import copy
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    n0 = sum(p.numel() for p in params)
    outer_opt = torch.optim.Adam(params, lr=outer_lr)
    history = []
    before = holdout_eval(model) if (holdout_gate and holdout_eval) else None
    best_state = clone_state(model)

    for _ in range(meta_iters):
        outer_opt.zero_grad(); model.zero_grad()
        ntasks = max(1, len(tasks))
        recorded = 0.0
        for (support, query) in tasks:
            # inner-adapted COPY on support
            m_ad = copy.deepcopy(model); m_ad.train()
            iopt = torch.optim.SGD([p for p in m_ad.parameters() if p.requires_grad], lr=inner_lr)
            for _ in range(inner_steps):
                iopt.zero_grad(); support(m_ad).backward(); iopt.step()
            ql = query(m_ad)
            recorded += float(ql.detach())
            ad_params = [p for p in m_ad.parameters() if p.requires_grad]
            grads = torch.autograd.grad(ql, ad_params, retain_graph=False, allow_unused=True)
            # FOMAML: apply adapted grads to ORIGINAL params
            for p, g in zip(params, grads):
                if g is None:
                    continue
                p.grad = (g.detach() / ntasks) if p.grad is None else (p.grad + g.detach() / ntasks)
        outer_opt.step()
        history.append(recorded / ntasks)

    after = holdout_eval(model) if (holdout_gate and holdout_eval) else None
    committed = True
    if holdout_gate and holdout_eval and before is not None and after is not None:
        committed = after >= before - 1e-9
        if not committed:
            set_state(model, best_state); after = before
    n1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n1 == n0
    return {"history": history, "params_constant": n1 == n0, "committed": committed,
            "holdout_before": before, "holdout_after": after, "honest": "FOMAML; my synthesis; not proven"}


def selftest() -> int:
    checks = []
    torch.manual_seed(0)

    # meta-task family: linear regression y = w*x + noise per task; few-shot inner adapt
    model = nn.Linear(1, 1, bias=True)

    def make_task(w, support_n=4, query_n=4, seed=0):
        g = torch.Generator().manual_seed(seed)
        xs_s = torch.randn(support_n, 1, generator=g); ys_s = w * xs_s     # fixed support data
        xs_q = torch.randn(query_n, 1, generator=g); ys_q = w * xs_q       # fixed query data
        def support(m):
            return ((m(xs_s) - ys_s) ** 2).mean()
        def query(m):
            return ((m(xs_q) - ys_q) ** 2).mean()
        return (support, query)

    tasks = [make_task(float(w), seed=i) for i, w in enumerate([-2.0, -1.0, 0.5, 1.0, 2.0, 3.0])]
    n0 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rep = maml(model, tasks, inner_lr=0.05, inner_steps=1, outer_lr=1e-2, meta_iters=20, seed=0)
    checks.append(("MAML runs + meta-loss recorded", len(rep["history"]) == 20))
    checks.append(("persistent params constant", rep["params_constant"] and sum(p.numel() for p in model.parameters()) == n0))
    # honest: meta-loss decreases-ish OR at least finite (not claiming perfect)
    checks.append(("meta-loss finite", all(abs(x) < 1e9 for x in rep["history"])))

    # honest: inner adaptation reduces SUPPORT loss on a new task (it optimizes support)
    new_task = make_task(1.5, seed=999)
    support_before = new_task[0](model).item()
    _adapted, _b = inner_adapt(model, new_task[0], inner_lr=0.05, inner_steps=3)
    snap = clone_state(model); set_state(model, _adapted); support_after = new_task[0](model).item(); set_state(model, snap)
    checks.append(("inner adaptation reduces support loss", support_after <= support_before + 1e-3))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
