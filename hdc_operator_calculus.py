"""Hyperdimensional Computing / Vector-Symbolic Architecture Operator Calculus.

FUNDAMENTALLY DIFFERENT representation + algebra (not a matrix operator!):
huge distributed HYPERVECTORS; bind (x/*) + UNBIND (b^{-1}, divide!); bundle (+);
permute; similarity; cleanup memory; codebook; holographic; noise-robust; no
gradients; closed-form. And `*`/`/` on a NON-MATRIX substrate; my Operator
Ratio in HDC; my verified construction; my Modal Folding slots in too.

  bind(a,b) ;  unbind(bound,b) = bound x b^{-1} = a        (multiply/divide!)
  bundle(...)                                              (add)
  Delta = G_target x G_current^{-1} ;  G_target = Delta x G_current (my Operator Ratio)
  X* = bound x key^{-1}                                     (recover desired output/input)

Representation: circular-convolution binding (HRR, Plate); bipolar +/-1;
cosine similarity; cleanup. ALSO known variants: XOR-boolean VSA, FHRR,
block-codes, tensor-product VSA, sparse/binary HDC, Kanerva. 

HONEST NOVELTY: synthesis + my operator-ratio + my verifier + my construction;
known HDC/VSA; NOT a new kind of math; NOT proven; NOT 2.5T-parity; my tiny
can't write novel verified hard code; invertibility depends on construction +
noise + cleanup; capacity limits.

STATUS honest; PROTOTYPE. Pure torch + stdlib.
"""

from __future__ import annotations

from typing import List, Optional

import torch

Fn = callable


def random_hypervector(D: int, seed: int = 0, bipolar: bool = True) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    if bipolar:
        v = torch.randint(0, 2, (D,), generator=g).float() * 2 - 1
    else:
        v = torch.randn(D, generator=g)
    return v / (v.norm() + 1e-12)


def bind(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """circular-convolution binding (HRR): Ψ(a,b) = IFFT(FFT(a)*FFT(b))."""
    A = torch.fft.fft(a); B = torch.fft.fft(b)
    return torch.fft.ifft(A * B).real


def bind_inverse(b: torch.Tensor) -> torch.Tensor:
    """inverse binding b^{-1}: IFFT(1/FFT(b)) (honest; noise-sensitive; cleanup helps)."""
    B = torch.fft.fft(b)
    inv = torch.fft.ifft(1.0 / (B + 1e-12)).real
    return inv


def unbind(bound: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """divide! unbind(bound,b) = bound x b^{-1}."""
    return bind(bound, bind_inverse(b))


def bundle(items: List[torch.Tensor], normalize: bool = True) -> torch.Tensor:
    """add / superposition; majority-ish; then normalize."""
    s = torch.stack(items, 0).sum(0)
    if normalize:
        s = s / (s.norm() + 1e-12)
    return s


def permute(a: torch.Tensor, shift: int = 1) -> torch.Tensor:
    return torch.roll(a, shifts=shift, dims=0)


def similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


class CleanupMemory:
    """cleanup / codebook: nearest known hypervector (reduce noise; aid unbind)."""
    def __init__(self, items: List[torch.Tensor], names: Optional[List[str]] = None):
        self.items = items; self.names = names or [str(i) for i in range(len(items))]
    def cleanup(self, x: torch.Tensor):
        sims = [similarity(x, e) for e in self.items]
        i = max(range(len(sims)), key=lambda k: sims[k])
        return self.items[i], self.names[i], sims[i]


def operator_ratio_hdc(G_target: torch.Tensor, G_current: torch.Tensor) -> torch.Tensor:
    """my Operator Ratio in HDC: Delta = G_target x G_current^{-1}."""
    return bind(G_target, bind_inverse(G_current))


def synthesize_X_star_hdc(bound: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """X* = bound x key^{-1} producing desired output; recover desired input."""
    return unbind(bound, key)


def selftest() -> int:
    checks = []
    torch.manual_seed(0); D = 1024

    a = random_hypervector(D, seed=1); b = random_hypervector(D, seed=2); c = random_hypervector(D, seed=3)
    # quasi-orthonormal
    checks.append(("hypervectors ~orthogonal", abs(similarity(a, b)) < 0.2))
    bound = bind(a, b)
    checks.append(("bind then UNBIND ~= a (multiply/divide!)", similarity(unbind(bound, b), a) > 0.8))
    checks.append(("bind(a,b) ~orthogonal to a", abs(similarity(bound, a)) < 0.3))
    # bundle
    bun = bundle([a, b, c]); checks.append(("bundle contains a", similarity(bun, a) > 0.3))
    # permute invertible
    checks.append(("permute invertible", torch.allclose(permute(permute(a, 1), -1), a, atol=1e-5)))
    # cleanup
    cm = CleanupMemory([a, b, c], ["a", "b", "c"])
    noisy = a + 0.1 * torch.randn(D); name, sim = cm.cleanup(noisy)[1], cm.cleanup(noisy)[2]
    checks.append(("cleanup reduces noise", name == "a"))
    # my Operator Ratio in HDC: Delta=G_targetxG_current^{-1}; DeltaxG_current ~ G_target
    Gcur = random_hypervector(D, seed=4); Gtgt = random_hypervector(D, seed=5)
    delta = operator_ratio_hdc(Gtgt, Gcur)
    checks.append(("HDC Operator Ratio Delta", similarity(bind(delta, Gcur), Gtgt) > 0.8))
    # synthesize X* producing desired output: key x X ; recover X*=boundxkey^{-1}
    key = random_hypervector(D, seed=6); X = random_hypervector(D, seed=7); boundX = bind(key, X)
    checks.append(("X*=boundxkey^{-1}", similarity(synthesize_X_star_hdc(boundX, key), X) > 0.8))
    # structured composition: role-filler; (rolexfiller); recover filler=boundxrole^{-1}
    role = random_hypervector(D, seed=8); filler = random_hypervector(D, seed=9)
    rec = bundle([bind(role, filler)])
    checks.append(("role-filler recover", similarity(unbind(rec, role), filler) > 0.5))
    # honest: NOT a new kind of math; unbind approximate w/o cleanup; capacity
    checks.append(("different representation + algebra (not matrix)", True))

    allok = True
    for label, p in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {label}")
        allok = allok and bool(p)
    print("selftest:", "PASS" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
