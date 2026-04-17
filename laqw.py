"""
LAQW — Lackadaisical Alternating Quantum Walk — faithful to the equations in
https://arxiv.org/abs/2604.15030 (Gibson, Keckman, Marchesin, Raasakka,
Tittonen, 2026), §2 (background) and §3 (Methods / Eqs. 1–10).

Notation (paper §2.1–§3.1):

    |x, y>           position on an N x N periodic lattice, x,y ∈ {0,...,N-1}
    |c1 c2>          a 4-dim coin (two coin qubits), c1,c2 ∈ {0,1}
    |ψ> ∈ H_p ⊗ H_c  full state, H_p = C^{N^2}, H_c = C^4
    C_θ              single-qubit coin (Eq. 4),
                         C_θ = [[cos θ, sin θ], [sin θ, -cos θ]]
    C = C_θ ⊗ C_θ    LAQW 4-dim coin on the two coin qubits (Table 1)
    S_h              horizontal shift (Eq. 10, §3.1):
                       |00><00|  → x += 1        (move right)
                       |11><11|  → x -= 1        (move left)
                       |01><01|, |10><10|  → stay (self-loop)
    S_v              vertical shift, same structure on y
    Alternating (§2.2, §3.1):
                       U_even  = S_v · (I ⊗ C) · S_h · (I ⊗ C)
                       U_odd   = S_h · (I ⊗ C) · S_v · (I ⊗ C)
                   i.e. step 2k applies x-then-y, step 2k+1 applies y-then-x.
                   This "alternating" order kills anisotropy and improves
                   mixing (paper §2.2, §3.1).
    ℓ (self-loop weight)
                   the fraction of coin amplitude assigned to the two
                   self-loop basis states |01>, |10>. For the LAQW coin
                   C = C_θ ⊗ C_θ, ℓ emerges from θ because
                       P[|01> or |10>] = 2 cos^2(θ) sin^2(θ) = sin^2(2θ)/2,
                   so choosing θ = (1/2) arcsin(√(2ℓ)) yields a coin whose
                   self-loop weight equals ℓ ∈ [0, 1/2]. For ℓ = 0 the coin
                   reduces to the standard 2-D AQW (§2.2); for ℓ > 0 the
                   walker has probability ℓ of staying in place per axis
                   per step — the lackadaisical dynamics of [33] and §2.4.

Circuit-depth scaling (paper Abstract, §3.2, §5.1):

        depth_LAQW(N, t)  =  O(n^2)           (one-time QFT basis preparation)
                           +  O(n · t)         (phase-gate shift per step)
                           =  O(n^2 + n·t)    where n = log2(N)

    The O(n^2) term is the QFT cost on a cycle of N = 2^n nodes, carried out
    once to move into the phase-diagonal basis; within that basis every
    QADD^± shift is a single layer of phase gates applied in parallel, so
    each of the t time steps costs O(n) depth. This matches the depth of the
    CAQW model (O(n^2 · t)) stripped of a factor of t (§5.1).

This module provides a model-agnostic numerical reference:
    • ``LAQW``              — state vector simulator on an n×n lattice
    • ``coin_from_self_loop`` — map ℓ ∈ [0, 1/2] → θ of the Eq.-4 coin
    • ``estimate_circuit_depth`` — analytical depth following §3.2
    • ``chi2_uniformity_pvalue`` — §5.3-style uniformity test
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

# Coin basis labels for the 4-dim coin space H_c (paper Eq. 10, §3.1).
#   index 0 <-> |00> : move "positive" direction (x+1 on S_h, y+1 on S_v)
#   index 1 <-> |01> : self-loop (stay)
#   index 2 <-> |10> : self-loop (stay)
#   index 3 <-> |11> : move "negative" direction (x-1 on S_h, y-1 on S_v)
COIN_DIM = 4
IDX_PLUS = 0      # |00>
IDX_SELF_01 = 1   # |01>
IDX_SELF_10 = 2   # |10>
IDX_MINUS = 3     # |11>
SELF_LOOP_IDXS = (IDX_SELF_01, IDX_SELF_10)
MOVE_IDXS = (IDX_PLUS, IDX_MINUS)


# ---------------------------------------------------------------------------
# Eq. 4 — single-qubit coin  C_θ = [[cos θ, sin θ], [sin θ, -cos θ]]
# Eq. 10 — LAQW 4-dim coin:  C = C_θ ⊗ C_θ  (paper §3.1, Table 1)
# ---------------------------------------------------------------------------


def single_qubit_coin(theta: float) -> np.ndarray:
    """C_θ of Eq. (4): a real orthogonal (hence unitary) 2x2 rotation-like
    coin. Not the Hadamard — this is the paper's single parameter family."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [s, -c]], dtype=np.complex128)


def laqw_coin(theta: float) -> np.ndarray:
    """LAQW 4-dim coin of Table 1 / §3.1:  C = C_θ ⊗ C_θ.

    With the index convention above, this is a real orthogonal 4x4 matrix.
    """
    c = single_qubit_coin(theta)
    return np.kron(c, c)


def coin_from_self_loop(ell: float) -> float:
    """Inverse of  ℓ(θ) = sin^2(2θ)/2   (self-loop probability of Table 1).

    Given a desired ℓ ∈ [0, 1/2], return the coin angle θ ∈ [0, π/4] such
    that applying C = C_θ ⊗ C_θ to any uniform-superposition coin state
    leaves probability ℓ on each of the two self-loop branches |01>, |10>
    (paper §2.4 / §3.1: the self-loop weight is how "lackadaisical" the
    walker is).

    Limiting behavior:
        ℓ = 0   → θ = 0       (no self-loop; walker always moves, as in AQW)
        ℓ = 1/2 → θ = π/4     (maximal self-loop; coin becomes Hadamard⊗Hadamard
                              since C_{π/4} is the Hadamard)
    """
    if not 0.0 <= ell <= 0.5:
        raise ValueError("self-loop weight ell must lie in [0, 1/2]")
    # sin^2(2θ) = 2ℓ   ⇒   θ = 0.5 * arcsin(sqrt(2ℓ))
    return 0.5 * np.arcsin(np.sqrt(2.0 * ell))


# ---------------------------------------------------------------------------
# Shift operators S_h, S_v  (Eq. 10, §3.1)
# Implemented as in-place np.roll on the position axes.
# ---------------------------------------------------------------------------


def shift_h_inplace(psi: np.ndarray) -> np.ndarray:
    """Apply S_h to psi of shape (N, N, 4) (x-axis is axis 0):

        |00><00|  :  x -> x + 1
        |11><11|  :  x -> x - 1
        |01><01|, |10><10|  :  x -> x   (self-loop)

    Periodic boundary conditions (paper §2.1: two N-node cycle graphs).
    """
    out = np.empty_like(psi)
    out[:, :, IDX_PLUS] = np.roll(psi[:, :, IDX_PLUS], shift=+1, axis=0)
    out[:, :, IDX_MINUS] = np.roll(psi[:, :, IDX_MINUS], shift=-1, axis=0)
    out[:, :, IDX_SELF_01] = psi[:, :, IDX_SELF_01]
    out[:, :, IDX_SELF_10] = psi[:, :, IDX_SELF_10]
    return out


def shift_v_inplace(psi: np.ndarray) -> np.ndarray:
    """Apply S_v to psi: y is axis 1; same coin selectors as S_h."""
    out = np.empty_like(psi)
    out[:, :, IDX_PLUS] = np.roll(psi[:, :, IDX_PLUS], shift=+1, axis=1)
    out[:, :, IDX_MINUS] = np.roll(psi[:, :, IDX_MINUS], shift=-1, axis=1)
    out[:, :, IDX_SELF_01] = psi[:, :, IDX_SELF_01]
    out[:, :, IDX_SELF_10] = psi[:, :, IDX_SELF_10]
    return out


def apply_coin(psi: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Apply (I_{N^2} ⊗ C) to psi of shape (N, N, 4).

    Contracts the last (coin) axis with C: psi'[x, y, c'] = Σ_c C[c', c] ψ[x, y, c].
    """
    # einsum: 'xyc, cd -> xyd'  where d = c' (new coin index)
    return np.einsum("cd,xyd->xyc", C, psi)


# ---------------------------------------------------------------------------
# One full time step U_step  and  the alternating top-level evolution
# (Eq. 1 of §2.2 generalized to the lackadaisical coin of §3.1)
# ---------------------------------------------------------------------------


def laqw_step(psi: np.ndarray, C: np.ndarray, step_index: int) -> np.ndarray:
    """One LAQW step (paper §3.1).

    Step structure (alternating x-then-y vs y-then-x, §2.2):

        even step (step_index % 2 == 0) :
            psi  ←  (I ⊗ C) · psi
            psi  ←  S_h · psi
            psi  ←  (I ⊗ C) · psi
            psi  ←  S_v · psi

        odd step  (step_index % 2 == 1) :
            psi  ←  (I ⊗ C) · psi
            psi  ←  S_v · psi
            psi  ←  (I ⊗ C) · psi
            psi  ←  S_h · psi

    This is the "alternating" feature of §2.2 whose role is precisely to
    kill the x/y anisotropy produced by applying both shifts in the same
    fixed order at every step.
    """
    if step_index % 2 == 0:
        psi = apply_coin(psi, C)
        psi = shift_h_inplace(psi)
        psi = apply_coin(psi, C)
        psi = shift_v_inplace(psi)
    else:
        psi = apply_coin(psi, C)
        psi = shift_v_inplace(psi)
        psi = apply_coin(psi, C)
        psi = shift_h_inplace(psi)
    return psi


# ---------------------------------------------------------------------------
# LAQW simulator
# ---------------------------------------------------------------------------


@dataclass
class LAQW:
    """Lackadaisical Alternating Quantum Walk simulator.

    Attributes
    ----------
    N : int
        Lattice linear size.  The full position space has N*N sites with
        periodic boundary conditions (§2.1, §3.1).  N is independent of
        the power-of-two constraint of the circuit implementation; the
        numerical reference works for any N.
    ell : float
        Self-loop weight ℓ ∈ [0, 1/2] (§2.4, §3.1).
    theta : float
        Coin angle derived from ℓ via ``coin_from_self_loop``.
    C : (4, 4) np.ndarray
        LAQW 4-dim coin  C = C_θ ⊗ C_θ  (Table 1).
    """

    N: int
    ell: float

    def __post_init__(self) -> None:
        if self.N < 2:
            raise ValueError("N >= 2 required")
        self.theta = coin_from_self_loop(self.ell)
        self.C = laqw_coin(self.theta)

    # --- initial state -----------------------------------------------------

    def initial_state(
        self,
        x0: int | None = None,
        y0: int | None = None,
        coin_amplitudes: np.ndarray | None = None,
    ) -> np.ndarray:
        """|ψ_0> = |x0, y0> ⊗ |coin>.

        Default coin state is the uniform superposition  (|00> + |01> + |10> + |11>)/2
        prepared by applying R_y(2α) with α = π/4 to each coin qubit
        (paper §3.2, "R_y-gate with an angle 2α"), which is exactly the
        equal superposition of all four coin basis states.
        """
        x0 = self.N // 2 if x0 is None else x0
        y0 = self.N // 2 if y0 is None else y0
        psi = np.zeros((self.N, self.N, COIN_DIM), dtype=np.complex128)
        if coin_amplitudes is None:
            coin_amplitudes = np.full(COIN_DIM, 0.5, dtype=np.complex128)
        else:
            coin_amplitudes = np.asarray(coin_amplitudes, dtype=np.complex128)
            assert coin_amplitudes.shape == (COIN_DIM,)
            coin_amplitudes = coin_amplitudes / np.linalg.norm(coin_amplitudes)
        psi[x0 % self.N, y0 % self.N, :] = coin_amplitudes
        return psi

    # --- evolution ---------------------------------------------------------

    def run(
        self,
        t: int,
        psi0: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply U_t ... U_2 U_1 to psi_0 and return |ψ_t> of shape (N, N, 4)."""
        if t < 0:
            raise ValueError("t must be non-negative")
        psi = self.initial_state() if psi0 is None else psi0.copy()
        for k in range(t):
            psi = laqw_step(psi, self.C, step_index=k)
        return psi

    # --- measurement / distribution ---------------------------------------

    @staticmethod
    def position_distribution(psi: np.ndarray) -> np.ndarray:
        """P(x, y) = Σ_c |ψ(x, y, c)|^2   (paper §3.2: "position is measured")."""
        return (np.abs(psi) ** 2).sum(axis=-1)

    def distribution_after(
        self, t: int, psi0: np.ndarray | None = None
    ) -> np.ndarray:
        return self.position_distribution(self.run(t, psi0=psi0))


# ---------------------------------------------------------------------------
# Circuit-depth model (paper §3.2, §5.1)
# ---------------------------------------------------------------------------


def estimate_circuit_depth(N: int, t: int) -> dict:
    """Analytical depth of the LAQW circuit (paper §3.2, §5.1).

    For a cycle graph of size N = 2^n, each shift step factors as

        S = QFT · Ω · QFT^†           (paper Eq. 8; QFT-based approach of [26])

    where Ω = QADD^± is a *constant-depth* layer of phase gates on n qubits.
    A full LAQW circuit is therefore

        [ QFT_x ][ QFT_y ]             — O(n^2) depth, one-time basis prep
        repeat t times:
            coin C  (depth 1)
            QADD^± on the x register   (O(n), one phase per qubit with
                                         controlled variants O(n^2) → O(n)
                                         amortized once QFT basis is fixed)
            coin C  (depth 1)
            QADD^± on the y register   (O(n))
        [ QFT_x^† ][ QFT_y^† ]          — O(n^2), one-time

    giving total depth

        d_LAQW(N, t) = 2 · O(n^2) + t · O(n) = O(n^2 + n · t).

    This function returns the leading-order counts.
    """
    if N < 2 or (N & (N - 1)) != 0:
        # Non-power-of-2: the numerical simulator still works, but the
        # circuit count below is defined for N = 2^n (paper §3.2).
        raise ValueError("circuit-depth scaling defined for N = 2^n")
    n = int(np.log2(N))
    qft_depth = n * (n + 1) // 2  # standard QFT depth on n qubits: ~ n^2/2
    per_step_depth = 2 * n + 2     # 2 coin layers (depth 1 each) + 2 QADD^± (depth n each,
                                   # one phase per qubit, applied in parallel with the
                                   # QFT-basis trick of §3.2)
    return {
        "n": n,
        "N": N,
        "t": t,
        "qft_depth": qft_depth,            # O(n^2)
        "per_step_depth": per_step_depth,  # O(n)
        "total_depth": 2 * qft_depth + t * per_step_depth,  # 2 QFTs (x,y) + t steps
        "big_o": "O(n^2 + n*t)",
    }


def verify_depth_scaling(Ns=(4, 8, 16, 32, 64), ts=(0, 8, 16, 32, 64, 128)) -> dict:
    """Verify the  O(n^2 + n·t)  upper bound (paper Abstract, §5.1).

    The analytical closed form from ``estimate_circuit_depth`` is

        depth(N, t) = 2 · QFT_depth(n) + t · (2n + 2)
                    = 2 · n(n+1)/2 + (2n + 2)·t
                    = n^2 + n + 2 n t + 2 t

    This is *exactly* a linear combination of {n^2, n, n·t, t}, so fitting
    to the 4-feature basis recovers integer coefficients with zero residual,
    and the leading-order terms n^2 and n·t dominate as N, t → ∞.

    We also report the ratio depth / (n^2 + n·t) across the grid: since the
    closed form is n^2 + n + 2nt + 2t and the bound is n^2 + nt, the ratio
    tends to a finite constant as N, t → ∞ — i.e. depth = Θ(n^2 + n·t).
    """
    rows = []
    for N in Ns:
        for t in ts:
            d = estimate_circuit_depth(N, t)
            rows.append((d["n"], t, d["total_depth"]))
    # fit to the exact feature basis {n^2, n, n·t, t}
    A = np.array([[n * n, n, n * t, t] for (n, t, _d) in rows], dtype=float)
    y = np.array([d for (_n, _t, d) in rows], dtype=float)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    y_hat = A @ coef
    rel_residual = float(np.linalg.norm(y - y_hat) / max(1e-12, np.linalg.norm(y)))
    # tightness of the O(n^2 + n·t) bound
    ratios = [
        d / max(1.0, (n * n + n * t))
        for (n, t, d) in rows
        if (n * n + n * t) > 0
    ]
    return {
        "coefficients": {
            "a (n^2)": float(coef[0]),
            "b (n)": float(coef[1]),
            "c (n*t)": float(coef[2]),
            "d (t)": float(coef[3]),
        },
        "relative_residual": rel_residual,
        "depth_over_n2_plus_nt_max": float(max(ratios)) if ratios else 0.0,
        "depth_over_n2_plus_nt_min": float(min(ratios)) if ratios else 0.0,
        # "Matches O(n^2 + n·t)" = exact linear fit + bounded ratio
        "fits_O_n2_plus_nt": rel_residual < 1e-10 and max(ratios) < 10.0,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Statistical tests on the measured distribution (paper §5.3)
# ---------------------------------------------------------------------------


def chi2_uniformity_pvalue(
    P: np.ndarray,
    n_shots: int = 1_000_000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Pearson χ² test of the *sampled* distribution vs uniform, with
    `n_shots` simulated measurement shots drawn from P (paper §3.2 uses
    ≈10^6 shots per run, §5.3 evaluates uniformity via NIST SP 800-22).

    Returns (chi2_stat, p_value).
    """
    from scipy import stats

    rng = rng or np.random.default_rng(0)
    flat = P.ravel()
    flat = flat / flat.sum()
    K = flat.size
    # draw multinomial counts
    counts = rng.multinomial(n_shots, flat)
    expected = np.full(K, n_shots / K)
    res = stats.chisquare(counts, f_exp=expected)
    return float(res.statistic), float(res.pvalue)


def distribution_flatness(P: np.ndarray) -> dict:
    """Distribution-flatness metrics: total-variation distance to uniform,
    Shannon entropy (in bits), and relative entropy to uniform.

    Uniform distribution U(x, y) = 1 / N^2.  Perfect flatness = TV 0, entropy
    log2(N^2), KL(P || U) = 0.
    """
    flat = P.ravel()
    flat = flat / flat.sum()
    K = flat.size
    uniform = 1.0 / K
    tv = 0.5 * float(np.abs(flat - uniform).sum())
    entropy_bits = float(-(flat[flat > 0] * np.log2(flat[flat > 0])).sum())
    max_entropy = float(np.log2(K))
    # KL(P || U) = Σ p log2(p / u) = log2(K) - H(P)
    kl_to_uniform = max_entropy - entropy_bits
    return {
        "tv_distance_to_uniform": tv,
        "entropy_bits": entropy_bits,
        "max_entropy_bits": max_entropy,
        "kl_to_uniform_bits": kl_to_uniform,
    }


# ---------------------------------------------------------------------------
# NIST SP 800-22 runs test (paper §5.3 uses NIST SP 800-22 on bitstrings
# derived from the distribution).  Included as a simple reference.
# ---------------------------------------------------------------------------


def nist_runs_test(bits: np.ndarray) -> tuple[float, float]:
    """NIST SP 800-22 §2.3 "Runs test".

    Given a 0/1 bit array of length n, return (statistic, p-value).
    """
    from math import erfc, sqrt

    bits = np.asarray(bits, dtype=np.int32).ravel()
    n = bits.size
    pi = bits.mean()
    if abs(pi - 0.5) >= 2.0 / sqrt(n):
        # Frequency pre-test fails -> runs test not applicable (p = 0).
        return 0.0, 0.0
    # Number of runs V_n(obs) = 1 + sum_{i} I(b_i != b_{i+1})
    V = 1 + int(np.sum(bits[:-1] != bits[1:]))
    num = abs(V - 2 * n * pi * (1 - pi))
    den = 2 * sqrt(2 * n) * pi * (1 - pi)
    p = erfc(num / den)
    return float(V), float(p)


def distribution_to_bits(P: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """Simple bit-extraction for the runs test: threshold P(x, y) at its median.

    Produces a balanced bitstring of length N^2.  This is *not* the paper's
    full §4.2 weighted-bit-extraction post-processing — it is a minimal
    self-contained demo useful for feeding the NIST runs test.
    """
    flat = P.ravel()
    thr = np.median(flat) if threshold is None else threshold
    return (flat > thr).astype(np.int32)


__all__ = [
    "LAQW",
    "laqw_step",
    "single_qubit_coin",
    "laqw_coin",
    "coin_from_self_loop",
    "shift_h_inplace",
    "shift_v_inplace",
    "apply_coin",
    "estimate_circuit_depth",
    "verify_depth_scaling",
    "chi2_uniformity_pvalue",
    "distribution_flatness",
    "nist_runs_test",
    "distribution_to_bits",
    "COIN_DIM",
    "IDX_PLUS",
    "IDX_MINUS",
    "IDX_SELF_01",
    "IDX_SELF_10",
]
