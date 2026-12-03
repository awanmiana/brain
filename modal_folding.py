"""Modal Folding (minimal honest PoC).

A concrete "fold/unfold parameters + read computation as matrix + closed-form
formula + matrix-free, without processing billions of parameters" mechanism.

Virtual operator W in R^{N x N}. Instead of storing N*N trained numbers, store
k*k trained modal amplitudes A (k << N). A structured ORTHONORMAL basis U_k is
NOT stored as trained data; it is generated on demand from a seed (here: a
random orthonormal via QR from a PRNG seed; structured Fourier/Hadamard/wavelet/
fractal are valid drop-ins for O(N log N)/O(N) apply). We never materialize W.

  unfold :  W(theta) = U_k @ A @ U_k.T                       (k*k params)
  apply  :  y = W x = U_k @ (A @ (U_k.T @ x))   matrix-free  O(N*k + k^2)
  fold   :  A = U_k.T @ W @ U_k                 closed-form projection
             exact if W in span(U_k); else best-k approximation + residual R
             (Eckart-Young for the right norm/basis)

HONEST STATUS:
- Every atom has prior art: truncated SVD/low-rank, structured matrices
  (Fourier/Hadamard/Toeplitz/circulant/butterfly/Kronecker), tensor-train/MERA,
  hypernetworks, procedural/reservoir, matrix-free, kernel trick, Koopman,
  closed-form, Kolmogorov-Arnold theorem + KAN, Barron, externalization,
  and this repo's own rank-1 lattice + closed-form + tied weights + no-SGD.
- Not a new kind of math; a specific synthesis. NOT validated for 2.5T-parity.
- Cannot beat the information-theoretic floor (Kolmogorov/MDL/pigeonhole).
- Reduces STORED params + COMPUTE for STRUCTURED operators; cannot store more
  intrinsic knowledge; cannot remove the need for data/compute to learn `A`;
  total system still uses memory + compute + tools.
- PROTOTYPE.

Run: python modal_folding.py
"""

from __future__ import annotations

import numpy as np


def random_orthonormal(n: int, seed: int) -> np.ndarray:
    """Generated orthonormal basis from a seed. NOT trained, NOT counted.
    (Dense QR here for the proof; Fourier/Hadamard/wavelet/fractal are valid
    not-stored + O(N log N)/O(N) apply drop-ins for the structured case.)"""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Q


def unfold_apply(Uk: np.ndarray, A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """matrix-free W x with W = Uk A Uk^T. Never materializes NxN."""
    return Uk @ (A @ (Uk.T @ x))


def unfold_dense(Uk: np.ndarray, A: np.ndarray) -> np.ndarray:
    """materialize virtual W = Uk A Uk^T (for the honest comparison only)."""
    return Uk @ A @ Uk.T


def fold(W: np.ndarray, Uk: np.ndarray) -> np.ndarray:
    """closed-form projection onto span(Uk). A = Uk^T W Uk. Exact if W in span."""
    return Uk.T @ W @ Uk


def main():
    N = 512          # huge virtual operator size (N x N = 262,144 virtual)
    k = 8            # tiny trained modal count (k*k = 64 trained)
    seed = 12345

    U = random_orthonormal(N, seed=999)      # generated orthonormal; NOT stored-trained
    Uk = U[:, :k].copy()                     # first k modes (k x N basis slice for apply)
    rng = np.random.default_rng(seed)

    # trained modal matrix A (k*k) -- the ONLY trained parameters in folded form
    A_true = rng.standard_normal((k, k))
    A_true = 0.5 * (A_true + A_true.T)       # any k*k; symmetric not required

    # virtual huge W in-span (constructed for the test; NOT stored in folded model)
    W_in_span = unfold_dense(Uk, A_true)     # N x N = 262,144 numbers

    # random probe vector
    x = rng.standard_normal(N)

    # ---- (1) matrix-free apply == dense W @ x ----
    y_mf = unfold_apply(Uk, A_true, x)
    y_dense = W_in_span @ x
    apply_err = float(np.linalg.norm(y_mf - y_dense) / (np.linalg.norm(y_dense) + 1e-12))

    # ---- (2) closed-form fold recovers A in-span (exact) ----
    A_recovered = fold(W_in_span, Uk)
    fold_err_in_span = float(np.linalg.norm(A_recovered - A_true) / (np.linalg.norm(A_true) + 1e-12))

    # ---- (3) out-of-span: best-k + residual R (Eckart-Young-ish; honest) ----
    W_rand = rng.standard_normal((N, N))     # arbitrary W NOT in span
    A_proj = fold(W_rand, Uk)
    W_folded = unfold_dense(Uk, A_proj)
    R = W_rand - W_folded                    # residual externalized; NOT squeezed into k*k
    rel_residual = float(np.linalg.norm(R, 'fro') / (np.linalg.norm(W_rand, 'fro') + 1e-12))

    # ---- honest accounting ----
    full_params = N * N
    folded_trained = k * k
    virtual = N * N
    dense_mults = N * N
    mf_mults = 2 * N * k + k * k             # O(Nk + k^2), vs O(N^2); + basis-gen
    apply_time_reduction = dense_mults / mf_mults

    print("=" * 70)
    print("Modal Folding - HONEST measured results (NOT 2.5T-parity)")
    print("=" * 70)
    print(f"  N={N}  k={k}")
    print(f"  full dense trained params (N*N)      : {full_params}")
    print(f"  folded TRAINED params (k*k)          : {folded_trained}   ({full_params/folded_trained:.0f}x smaller stored)")
    print(f"  virtual effective params (N*N)       : {virtual}")
    print(f"  generated orthonormal basis          : not stored, seed-generated, not counted (not trained)")
    print(f"  W materialized in folded model?      : no (matrix-free)")
    print("-" * 70)
    print(f"  (1) matrix-free apply vs dense W@x   rel_err = {apply_err:.3e}")
    print(f"  (2) closed-form FOLD recovers A      rel_err = {fold_err_in_span:.3e}   (exact in-span)")
    print(f"  (3) out-of-span arbitrary W          best-k residual rel_F = {rel_residual:.4f}   (residual R externalized; NOT compressed below intrinsic complexity)")
    print("-" * 70)
    print(f"  compute per apply: dense O(N^2)={dense_mults}  vs  matrix-free O(Nk+k^2)={mf_mults}   ~{apply_time_reduction:.0f}x fewer mults")
    print("  (structured Fourier/Hadamard/wavelet basis would make basis-apply O(N log N)/O(N), not stored)")
    print()
    print("Honest accounting:")
    print("  stored TRAINED params reduced N*N -> k*k ; virtual size unchanged")
    print("  matrix-free: no N*N materialization, no streaming billions of weights")
    print("  closed-form fold (projection); exact only in-span; residual externalized")
    print("  NOT a new kind of math; novel synthesis; prior art everywhere; NOT validated; NOT 2.5T-parity")
    print("  cannot beat Kolmogorov/MDL/pigeonhole; cannot store incompressible knowledge in k*k")
    print("  reduces STORED params + COMPUTE for STRUCTURED ops; total system still uses memory+compute+tools")
    print("  capability != stored bits; externalized knowledge + my Resonant Core verification still needed")


if __name__ == "__main__":
    main()
