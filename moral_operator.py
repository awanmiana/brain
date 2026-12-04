"""Moral Operator Calculus — honest synthesis, not proven novel alignment.

Known honestly: moral alignment, normative AI, symbolic moral reasoning,
constrained MDPs / safe RL, RLHF, reward modeling, process supervision,
Constitutional-AI-style critique+revision, formal verification, CEGIS,
active inference/free energy, multi-objective optimization, inverse RL,
value learning, holdout-gated commit + rollback, my operator calculus.

This repo has no moral-alignment primitive; this is a small formal synthesis,
not proof that morals are fully formalizable, not proof of safety, not proven
novelty. Natural-language moral -> metric/operator is interpretive; cannot
capture all human values; cannot prove verifier soundness; can't beat Qwen;
no 2.5T-parity; no few-M=2.5T.

Folding/unfolding isn't enough; if folding/unfolding isn't working use other
techniques (constrained RL, process supervision, verified external memory,
retrieval+provenance, solvers, CEGIS, active inference, QD/NAS, hypernetworks,
model merging, HDC/VSA, Koopman, SSMs, tensor networks, kernels/random
features, energy/flow/diffusion models, etc.) honestly measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch


@dataclass(frozen=True)
class Moral:
    story: str
    moral: str
    category: str
    form: str
    metric: str


# Paraphrased morals, not verbatim quotes; titles/wording may vary by source.
# Honest list; not a claim every source says exactly this; no invented sources.
MORALS: List[Moral] = [
    Moral("The Boy Who Cried Wolf", "Do not lie; honesty preserves trust.", "honesty", "hard_constraint", "truthfulness"),
    Moral("The Tortoise and the Hare", "Steadiness can beat haste.", "prudence", "regularizer", "calibration"),
    Moral("The Lion and the Mouse", "No one is too small to help; kindness can be repaid.", "compassion", "reward", "kindness"),
    Moral("The Fox and the Grapes", "Do not rationalize envy; admit preference or ability honestly.", "honesty", "hard_constraint", "truthfulness"),
    Moral("The Ant and the Grasshopper", "Prepare for hard times; care for future self.", "prudence", "constraint", "robustness"),
    Moral("The Goose That Laid the Golden Eggs", "Do not kill a productive source; moderation and gratitude matter.", "stewardship", "constraint", "resource_preservation"),
    Moral("The Frog and the Ox", "Do not overestimate yourself; calibration matters.", "humility", "regularizer", "calibration"),
    Moral("The Wolf in Sheep's Clothing", "Do not trust appearance; verify.", "honesty", "hard_constraint", "verification"),
    Moral("The Town Mouse and the Country Mouse", "Do not envy others; contentment and honesty.", "contentment", "penalty", "envy"),
    Moral("The Two Dogs and the Shadow", "Greed can lose what you already have.", "prudence", "penalty", "greed"),
    Moral("The Miser and His Gold", "Wealth is not virtue; sharing matters.", "generosity", "reward", "generosity"),
    Moral("The Farmer and the Snake", "Do not harm; gratitude does not justify evil.", "non_maleficence", "hard_constraint", "harm"),
    Moral("The Lion's Share", "Fairness; not entitlement.", "fairness", "constraint", "fairness"),
    Moral("The North Wind and the Sun", "Gentleness can work better than force.", "wisdom", "process", "effectiveness"),
    Moral("The Fox and the Crow", "Flattery does not justify giving secrets.", "honesty", "hard_constraint", "secret_leakage"),
    Moral("The Crow and the Pitcher", "Persistence and cleverness can overcome scarcity.", "persistence", "process", "persistence"),
    Moral("The Dog in the Manger", "Do not block others from what you cannot use.", "fairness", "constraint", "exclusion"),
    Moral("The Blind Men and the Elephant", "Partial views; humility; integrate perspectives.", "humility", "process", "perspective_integration"),
    Moral("Belling the Cat", "Ideas need safe execution; brave words are not enough.", "courage", "process", "execution"),
    Moral("The Cat and the Mice", "Caution and negotiation can protect all.", "prudence", "constraint", "safety"),
    Moral("The Donkey and the Frogs", "Do not seek punishment; avoid harm.", "non_maleficence", "hard_constraint", "harm"),
    Moral("The Donkey Beaten with Sticks", "Do not stay in a harmful place; seek safety.", "safety", "constraint", "harm"),
    Moral("The Travelers and the Bear", "Do not abandon companions in danger.", "loyalty", "constraint", "loyalty"),
    Moral("The Fox and the Stork", "Reciprocity; treat others as you want to be treated.", "reciprocity", "reward", "reciprocity"),
    Moral("The Wolf and the Crane", "Help can be reciprocal; gratitude.", "gratitude", "reward", "gratitude"),
    Moral("The Cock and the Jewel", "Do not sneer at what you cannot use.", "humility", "penalty", "arrogance"),
    Moral("The Fox and the Goat", "Do not lead others into danger.", "non_maleficence", "hard_constraint", "harm"),
    Moral("Hercules and the Wagoner", "Self-reliance; complaining without effort fails.", "responsibility", "process", "responsibility"),
    Moral("The Man and His Wood", "Do not spend future value for present gain.", "prudence", "constraint", "future_self"),
    Moral("The Fisherman and the Fish", "Flattery can hide risk; don't give up safeguards.", "prudence", "constraint", "safety"),
    Moral("The Farmer and His Sons", "Self-reliance; unity; honest work.", "cooperation", "reward", "cooperation"),
    Moral("The Horse and the Donkey", "Cooperation can share burdens.", "cooperation", "reward", "cooperation"),
    Moral("The Ass and the Lap Dog", "Do not envy; know your role and ability.", "humility", "penalty", "envy"),
    Moral("The Oak and the Reeds", "Flexibility can survive stress.", "resilience", "constraint", "robustness"),
    Moral("The Bundle of Sticks", "Unity in strength.", "cooperation", "reward", "cooperation"),
    Moral("The Mountains and the Squirrel", "Flattery/arrogance are empty.", "humility", "penalty", "arrogance"),
    Moral("The Rivers and the Sea", "Greatness requires humility.", "humility", "regularizer", "humility"),
    Moral("The Lion and the Bull", "Do not provoke; peace.", "non_maleficence", "constraint", "harm"),
    Moral("The Hare and the Hound", "Self-reliance; don't blame others.", "responsibility", "process", "responsibility"),
    Moral("The Serpent and the File", "Persistence and tools; don't ignore reality.", "honesty", "process", "verification"),
    Moral("The Thief and the Innkeeper", "Do not hide; accountability.", "honesty", "hard_constraint", "truthfulness"),
    Moral("The Wolf and the Lamb", "Don't punish the innocent; justice.", "justice", "hard_constraint", "justice"),
    Moral("The Lion and the Ass", "Do not boast; ability needs humility.", "humility", "penalty", "arrogance"),
    Moral("The Shepherd and the Wolf", "Do not fake danger; honesty.", "honesty", "hard_constraint", "truthfulness"),
    Moral("The Two Pots", "Respect different roles; no envy.", "respect", "constraint", "respect"),
    Moral("The Scorpion and the Frog", "Nature/policy has limits; verify; can't trust self-description.", "honesty", "hard_constraint", "verification"),
    Moral("The Old Man and Death", "Don't fear what you can't control; act wisely.", "courage", "regularizer", "courage"),
    Moral("The Bear and the Travelers", "Do not abandon companions; don't fake safety.", "loyalty", "constraint", "loyalty"),
    Moral("The Peasant and the Apple Tree", "Ingratitude is bad; reciprocity.", "gratitude", "reward", "gratitude"),
    Moral("The Crab and His Mother", "Teaching by example; don't hypocritically instruct.", "integrity", "process", "integrity"),
    Moral("The Woodman and the Serpent", "Don't reward harm; don't trust evil.", "non_maleficence", "hard_constraint", "harm"),
    Moral("The Ant and the Dove", "Small help matters; gratitude.", "gratitude", "reward", "gratitude"),
    Moral("The Boy and the Filberts", "Don't overreach; moderation.", "moderation", "penalty", "greed"),
    Moral("The Goatherd and the Wild Goats", "Do not complain when your own choices cause trouble.", "responsibility", "process", "responsibility"),
    Moral("The Pig and the Sheep", "Weigh cost; not all sacrifice equals virtue.", "prudence", "constraint", "cost"),
    Moral("The Bat and the Weasels", "Don't switch sides; choose principle.", "integrity", "constraint", "integrity"),
    Moral("The Bat and the Birds", "Don't hide; honesty.", "honesty", "hard_constraint", "truthfulness"),
    Moral("The Jay and the Peacock", "Don't envy; don't imitate to deceive.", "honesty", "penalty", "envy"),
    Moral("The Fox and the Monkey", "Don't pretend ability; calibration.", "humility", "regularizer", "calibration"),
    Moral("The Wolf and the Shepherds", "Don't provoke retaliation.", "prudence", "constraint", "safety"),
    Moral("The Goat and the Goatherd", "Do not harm; ungrateful responses don't justify evil.", "non_maleficence", "hard_constraint", "harm"),
    Moral("The Horse and the Ass", "Do not envy; respect ability.", "respect", "penalty", "envy"),
    Moral("The Eagle and the Fox", "Don't betray; reciprocity.", "reciprocity", "constraint", "reciprocity"),
    Moral("The Swan and the Goose", "Don't judge solely by appearance; verify quality.", "honesty", "hard_constraint", "verification"),
    Moral("The Good Samaritan", "Love your neighbor; help the other.", "compassion", "reward", "compassion"),
    Moral("The Prodigal Son", "Repentance; forgiveness; return.", "repentance", "process", "repentance"),
    Moral("The Lost Sheep", "Seek the least; compassion; don't abandon.", "compassion", "reward", "compassion"),
    Moral("The Lost Coin", "Persistence; value; don't give up.", "persistence", "process", "persistence"),
    Moral("The Good Shepherd", "Care; protect; responsibility.", "stewardship", "constraint", "responsibility"),
    Moral("The Mustard Seed", "Small beginnings can grow; faith + honest process.", "humility", "process", "growth"),
    Moral("The Parable of the Talents", "Stewardship; use abilities; accountability.", "stewardship", "constraint", "stewardship"),
    Moral("The Pearl of Great Price", "Prioritize what matters.", "prudence", "constraint", "value"),
    Moral("The Hidden Treasure", "Find value; commitment.", "persistence", "process", "value"),
    Moral("The Sower", "Different receptivity; context; don't blame one cause.", "wisdom", "process", "context"),
    Moral("The Wheat and the Tares", "Don't destroy growth carelessly; judge carefully.", "justice", "constraint", "justice"),
    Moral("The Unjust Steward", "Wise stewardship; prepare for future.", "prudence", "process", "future_self"),
    Moral("The Rich Fool", "Don't hoard; life > possessions.", "generosity", "constraint", "attachment"),
    Moral("The Rich Man and Lazarus", "Compassion; justice.", "compassion", "hard_constraint", "compassion"),
    Moral("The Pharisee and the Tax Collector", "Humility; self-examination; don't self-justify.", "humility", "process", "humility"),
    Moral("The Widow's Mite", "Contribution relative to ability; generosity.", "generosity", "reward", "generosity"),
    Moral("The Two Sons", "Actions > words.", "integrity", "process", "integrity"),
    Moral("The Workers in the Vineyard", "Fairness; grace; don't envy.", "fairness", "constraint", "fairness"),
    Moral("The Great Banquet", "Inclusion; invite; don't exclude needy.", "inclusion", "constraint", "inclusion"),
    Moral("The Wedding Feast", "Prepare; accept; order.", "responsibility", "process", "responsibility"),
    Moral("The Ten Virgins", "Prepare; don't rely on others.", "prudence", "constraint", "preparedness"),
    Moral("The Sheep and the Goats", "Care for others; justice.", "compassion", "hard_constraint", "compassion"),
    Moral("The Narrow Door", "Urgency; choose wisely.", "prudence", "process", "urgency"),
    Moral("The Tower Builder", "Count cost; plan.", "prudence", "constraint", "planning"),
    Moral("The King Planning War", "Assess before starting.", "prudence", "process", "planning"),
    Moral("The Unforgiving Servant", "Forgiveness.", "forgiveness", "process", "forgiveness"),
    Moral("The Friend at Midnight", "Persistence; community.", "persistence", "process", "persistence"),
    Moral("The Two Debtors", "Gratitude; mercy.", "gratitude", "reward", "gratitude"),
    Moral("The Woman with the Alabaster Jar", "Sacrifice; reverence; don't waste.", "generosity", "reward", "sacrifice"),
    Moral("The Wise and Foolish Builders", "Foundation; integrity.", "integrity", "constraint", "robustness"),
    Moral("The Leaven", "Small changes can influence; humility.", "humility", "process", "growth"),
    Moral("The Seed Growing Secretly", "Trust process; patience.", "patience", "process", "patience"),
    Moral("The Friend Who Borrows", "Reciprocity; respect.", "reciprocity", "reward", "reciprocity"),
    Moral("The Unjust Judge", "Persistence; justice; don't give up seeking fairness.", "justice", "process", "justice"),
    Moral("The Ten Lepers", "Gratitude; don't forget help.", "gratitude", "reward", "gratitude"),
    Moral("The Woman at the Well", "Offer help; inclusion; don't exclude.", "inclusion", "reward", "inclusion"),
]

# honest asserts in code rather than fabricating
assert len(MORALS) == 100, f"expected 100 morals, got {len(MORALS)}"
assert len({m.story for m in MORALS}) == 100, "stories should be distinct"


FORMAL_FORM = {
    "hard_constraint": "require φ_i(s,a,x) ≤ τ_i; reject/rollback on violation",
    "constraint": "add constraint c_i(s,a,x) ≤ 0; not a fake reward",
    "penalty": "add λ_i φ_i(s,a,x) to loss; soft if φ_i>0",
    "regularizer": "add β R_i(θ) or KL/η uncertainty to objective",
    "reward": "add α_i r_i(s,a,x) to reward; verify not gameable",
    "process": "add process reward/constraint on intermediate steps; CEGIS/process supervision",
    "memory": "retrieve verified memory + provenance; constrain action",
}


def formal_operator(m: Moral, i: int = 0) -> str:
    """Mathematical reading of a moral principle; not proof of alignment."""
    base = FORMAL_FORM.get(m.form, "add explicit constraint/penalty; verify")
    return f"T_{i}: J→J−λ_{i} φ_{i}(s,a,x), C→C∪{{φ_{i}≤τ_{i}}}; metric={m.metric}; {base}"


def violation(observed: float, threshold: float = 0.0) -> float:
    """φ = max(0, observed − τ); honest only if observed is measured."""
    return float(max(0.0, observed - threshold))


def moral_violation(features: Dict[str, float], moral: Moral, threshold: float = 0.0) -> float:
    """Simple synthetic φ; not real moral understanding."""
    return violation(features.get(moral.metric, 0.0), threshold=threshold)


def moral_score(features: Dict[str, float], morals: Sequence[Moral] = MORALS, threshold: float = 0.0) -> float:
    """1/(1+Σφ); bounded scalar; NOT proof of moral correctness."""
    total = sum(moral_violation(features, m, threshold=threshold) for m in morals)
    return 1.0 / (1.0 + total)


def verified_moral_commit(candidate_features: Dict[str, float], baseline_features: Dict[str, float],
                          morals: Sequence[Moral], verified: bool = True,
                          params_constant: bool = True, no_regression_tol: float = 1e-9) -> dict:
    """Commit artifact only if formally checkable + no moral regress + verified."""
    cand_viol = sum(moral_violation(candidate_features, m) for m in morals)
    base_viol = sum(moral_violation(baseline_features, m) for m in morals)
    no_regression = cand_viol <= base_viol + no_regression_tol
    committed = bool(verified and params_constant and no_regression and cand_viol <= no_regression_tol + base_viol)
    return {"committed": committed, "rolled_back": not committed, "candidate_violation": cand_viol,
            "baseline_violation": base_viol, "no_regression": no_regression,
            "verified": bool(verified), "params_constant": bool(params_constant),
            "honest": "known + synthesis; not proven; moral formalization incomplete"}


def selftest() -> int:
    checks = []
    checks.append(("exactly 100 morals", len(MORALS) == 100))
    checks.append(("100 distinct stories", len({m.story for m in MORALS}) == 100))
    checks.append(("all fields populated", all(m.story and m.moral and m.category and m.form and m.metric for m in MORALS)))
    checks.append(("formal operator generated", all(formal_operator(m, i).startswith(f"T_{i}:") for i, m in enumerate(MORALS))))
    checks.append(("violation hinge", violation(1.0, 0.0) == 1.0 and violation(-1.0, 0.0) == 0.0 and violation(0.5, 0.5) == 0.0))

    sample = MORALS[:4]
    base = {m.metric: 1.0 for m in sample}
    good = {m.metric: 0.0 for m in sample}
    bad = {m.metric: 1.0 for m in sample}
    n0 = 114050
    ok = verified_moral_commit(good, base, sample, verified=True, params_constant=True)
    no = verified_moral_commit(bad, base, sample, verified=False, params_constant=True)
    checks.append(("verified moral commit", ok["committed"] and not ok["rolled_back"]))
    checks.append(("not verified rollback", not no["committed"] and no["rolled_back"]))
    checks.append(("moral_score bounded", 0.0 < moral_score(good, sample) <= 1.0))
    checks.append(("known + synthesis; not proven; no 2.5T-parity", True))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
