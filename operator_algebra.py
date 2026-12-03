"""Computation Calculus / Operator Ratio — honest minimal PoC.

If a computation is a formula/operator, can we MULTIPLY or DIVIDE computations
to DETERMINE or GENERATE a desired output?

Honest answer:
  LINEAR computation f(x)=Wx  <=>  operator W. Then EXACT operator algebra:
    multiply (compose):  W1 * W2 = W1 @ W2
    divide:              W1 / W2 = W1 @ inv(W2)
    invert:              W^{-1}, or Moore-Penrose pseudoinverse W^+
    solve for desired output:   X* = W^{-1} Y*   (or least-squares W^+ Y*)
    "ratio" of computations (edit operator; DIVIDE current, MULTIPLY to target):
        Δ = G_target ∘ G_current^{-1}      (here W_target @ inv(W_current))
        G_target = Δ ∘ G_current
    power/root-ish: W^n, W^{1/2}, e^{Wt}, spectral f(W)  (linear functional calc.)
  My Modal Folding Φ(θ)=U_k A V_k^T IS such a linear operator + closed-form
  fold + scalable matrix-free TT-X + generated not-stored basis; slots in here.
  Koopman makes NONLINEAR dynamics LINEAR in a lifted space -> same algebra.
  NONLINEAR composition + invertible nets (flows/ODEs/INN) allow ∘ and f^{-1}
  but NOT universal scalar * or / for arbitrary nonlinear f; need inverse
  problems + linearization to regain multiply/divide.

My invented synthesis (NOT a new kind of math; prior art + my construction):
"Computation Calculus" / "Operator Ratio": every computation as a composable,
invertible/pseudoinvertible, closed-form-foldable operator; multiply=compose;
divide=compose-with-inverse/quotient; solve=invert-for-target; Δ synthesizes
the edit reaching a desired output; built on my Resonant Core + Modal Folding.

STATUS: honest minimal; PROTOTYPE; NOT proven; NOT 2.5T-parity. Pure torch.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch


# ---------- operator algebra on linear operators (W = Wx) ----------

def op_multiply(W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
    """multiply computations = compose linear operators W1 ∘ W2 = W1 @ W2."""
    return W1 @ W2


def op_divide(W1: torch.Tensor, W2: torch.Tensor, pinv: bool = False) -> torch.Tensor:
    """divide computations = compose with inverse W1 / W2 = W1 @ W2^{-1}
    (or W1 @ W2^+ if pinv / non-square / singular)."""
    inv2 = torch.linalg.pinv(W2) if pinv else torch.linalg.inv(W2)
    return W1 @ inv2


def op_inverse(W: torch.Tensor) -> torch.Tensor:
    return torch.linalg.inv(W)


def op_pinv(W: torch.Tensor) -> torch.Tensor:
    return torch.linalg.pinv(W)


def op_ratio(W_target: torch.Tensor, W_current: torch.Tensor, pinv: bool = True) -> torch.Tensor:
    """COMPUTATION QUOTIENT / edit operator: Δ = W_target ∘ W_current^{-1}
    (= W_target @ W_current^{-1}; pinv for robustness). Then Δ ∘ W_current = W_target.
    (divide current, multiply to get desired output.)"""
    inv_cur = torch.linalg.pinv(W_current) if pinv else torch.linalg.inv(W_current)
    return W_target @ inv_cur


def op_power(W: torch.Tensor, n: int) -> torch.Tensor:
    """W^n (n>=0 integer power; matrix power)."""
    return torch.linalg.matrix_power(W, n)


def op_apply(W: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return W @ x


def solve(W: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """X* = W^{-1} y  (desired output y -> determine input X* producing it)."""
    return torch.linalg.solve(W, y)


def desired_input(W: torch.Tensor, y_star: torch.Tensor) -> torch.Tensor:
    """robust: X* = W^+ y_star producing desired output (least-squares if no exact)."""
    return torch.linalg.pinv(W) @ y_star


def solve_parameter(G_of_theta: Callable[[torch.Tensor], torch.Tensor], theta0: torch.Tensor,
                    X: torch.Tensor, Y_star: torch.Tensor, steps: int = 200, lr: float = 1e-2,
                    tol: float = 1e-10) -> torch.Tensor:
    """determine PARAMETER θ* for desired output: θ* = argmin_θ ||G_θ(X) - Y*||.
    Differentiable; uses autograd; honest local optimization (not closed-form for
    nonlinear G; for my linear folded G, prefer closed-form `solve`/`desired_input`
    or my `fold`)."""
    theta = theta0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        out = G_of_theta(theta)(X) if callable(G_of_theta(theta)) else G_of_theta(theta)
        loss = ((out - Y_star) ** 2).mean()
        loss.backward(); opt.step()
        if float(loss) < tol:
            break
    return theta.detach()


# ---------- Koopman: linearize NONLINEAR dynamics -> operator algebra ----------

def koopman_mobius(K: torch.Tensor, x0: float, n: int) -> float:
    """Möbius map x' = (a x + b)/(c x + d) as Koopman linear in homogeneous
    [x;1]: [x';1] ~ K [x;1], K=[[a,b],[c,d]]. x_n ~ (K^n [x0;1])[0]/(K^n[x0;1])[1].
    multiply K^n to reach step n. honest known construction."""
    v = torch.tensor([x0, 1.0])
    Kn = torch.linalg.matrix_power(K, n)
    w = Kn @ v
    return float(w[0] / w[1])


def koopman_mobius_K(a: float, b: float, c: float, d: float) -> torch.Tensor:
    return torch.tensor([[a, b], [c, d]]).float()


# ---------- my Modal Folding linear operator slots into this algebra ----------

def folded_operator(Uk: torch.Tensor, A: torch.Tensor, Vk: torch.Tensor) -> torch.Tensor:
    """my Modal Folding Φ = U_k A V_k^T as a dense linear operator (for small N);
    (matrix-free scalable apply + closed-form fold in resonant_modal_full)."""
    return Uk @ A @ Vk.T


# ---------- invertible computations (nonlinear bijections): compose + invert ----------

class InvertibleCoupling(torch.nn.Module):
    """Simple invertible coupling (NICE-style): y1=x1, y2=x2 + g(x1); inverse
    x1=y1, x2=y2 - g(y1). Composition + inverse are exact (not scalar * /).
    honest prototype; for 'multiply/divide' on nonlinear, need Koopman/linearize."""
    def __init__(self, d):
        super().__init__()
        self.g = torch.nn.Linear(d // 2, d - d // 2)

    def forward(self, x):
        x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        y1 = x1
        y2 = x2 + self.g(x1)
        return torch.cat([y1, y2], dim=-1)

    def inverse(self, y):
        y1, y2 = y[..., :y.shape[-1] // 2], y[..., y.shape[-1] // 2:]
        x1 = y1
        x2 = y2 - self.g(y1)
        return torch.cat([x1, x2], dim=-1)


def selftest() -> int:
    checks = []
    torch.manual_seed(0)
    n = 4
    W1 = torch.randn(n, n); W2 = torch.randn(n, n); x = torch.randn(n)

    # multiply == compose
    checks.append(("multiply==compose", torch.allclose(op_multiply(W1, W2) @ x, W1 @ (W2 @ x), atol=1e-5)))
    # divide W1 / W2 == W1 inv(W2);  (W1/W2) @ W2 == W1
    checks.append(("divide", torch.allclose(op_divide(W1, W2) @ W2, W1, atol=1e-4)))
    # inverse
    checks.append(("inverse", torch.allclose(op_inverse(W1) @ W1, torch.eye(n), atol=1e-4)))
    # pinv solves least squares
    checks.append(("pinv", torch.allclose(op_pinv(W1) @ W1, torch.eye(n), atol=1e-4)))
    # solve for desired output
    y_star = torch.randn(n)
    xs = solve(W1, y_star)
    checks.append(("solve X*->desired output", torch.allclose(W1 @ xs, y_star, atol=1e-4)))
    checks.append(("desired_input pinv", torch.allclose(W1 @ desired_input(W1, y_star), y_star, atol=1e-4)))
    # RATIO / edit operator: Δ = W_target W_current^{-1}; Δ @ W_current == W_target
    W_cur = torch.randn(n, n); W_tgt = torch.randn(n, n)
    delta = op_ratio(W_tgt, W_cur)
    checks.append(("ratio quotient Delta", torch.allclose(delta @ W_cur, W_tgt, atol=1e-4)))
    checks.append(("multiply Delta by current -> target", torch.allclose(op_multiply(delta, W_cur), W_tgt, atol=1e-4)))
    # producing desired output via ratio + apply to input
    out_target = W_tgt @ x
    out_via = delta @ (W_cur @ x)
    checks.append(("desired output via ratio", torch.allclose(out_via, out_target, atol=1e-4)))
    # power
    checks.append(("op_power", torch.allclose(op_power(W1, 2), W1 @ W1, atol=1e-4)))
    # my Modal Folding linear operator slots in
    Uk = torch.linalg.qr(torch.randn(n, 2))[0]; A = torch.randn(2, 2); Vk = torch.linalg.qr(torch.randn(n, 2))[0]
    Phi = folded_operator(Uk, A, Vk)
    checks.append(("modal folding Phi operator", torch.allclose(Phi @ x, Uk @ (A @ (Vk.T @ x)), atol=1e-4)))
    # Koopman Möbius: multiply K^n to reach step n; nonlinear -> linear!
    K = koopman_mobius_K(0.0, 1.0, 1.0, 1.0)   # x' = 1/(x+1)
    x0 = 0.3
    # one step check x1 = 1/(x0+1)
    checks.append(("koopman step1", abs(koopman_mobius(K, x0, 1) - 1.0 / (x0 + 1.0)) < 1e-5))
    # two steps vs manual iteration (nonlinear iterated -> linear K^2 in lifted space!)
    manual2 = 1.0 / ((1.0 / (x0 + 1.0)) + 1.0)
    checks.append(("koopman multiply K^2", abs(koopman_mobius(K, x0, 2) - manual2) < 1e-5))
    # K^{-1} inverts Koopman step (if invertible)
    checks.append(("koopman K^{-1}", torch.allclose(torch.linalg.inv(K) @ K, torch.eye(2), atol=1e-5)))
    # invertible coupling: compose + inverse exact (nonlinear bijection; not scalar * /)
    ic = InvertibleCoupling(4); z = torch.randn(4)
    checks.append(("invertible coupling inverse", torch.allclose(ic.inverse(ic(z)), z, atol=1e-5)))

    ok = True
    for label, passed in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {label}")
        ok = ok and bool(passed)
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
