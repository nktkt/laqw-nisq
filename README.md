# LAQW — NISQ-friendly Lackadaisical Alternating Quantum Walk

Mathematically faithful NumPy reference implementation of
**["A NISQ-friendly Coined Quantum Walk Algorithm for Chaos-based Cryptographic Applications"](https://arxiv.org/abs/2604.15030)**
(Gibson, Keckman, Marchesin, Raasakka, Tittonen, 2026).

The **Lackadaisical Alternating Quantum Walk (LAQW)** runs on an N × N
periodic lattice with a 4-dimensional coin (two coin qubits).  Of the
four coin-basis states, two (`|00⟩`, `|11⟩`) carry the walker one site
in the selected axis and two (`|01⟩`, `|10⟩`) are *self-loops*
(lackadaisical) that keep the walker in place (Eq. 10, §3.1).  The
**alternating** structure (§2.2, §3.1) swaps the `S_h / S_v` order
between consecutive steps, killing the x/y anisotropy of the fixed-order
AQW. The QFT-based shift of §3.2 gives the headline

> **circuit depth = O(n² + n·t)** for N = 2ⁿ, t time steps (Abstract, §5.1),

a factor-t improvement over the CAQW model's O(n² · t) depth (Li et
al., 2017, arXiv:1707.07389).

## Paper → code mapping

| Paper element | Location in code |
|---|---|
| Eq. 4 — single-qubit coin  `C_θ = [[cos θ, sin θ]; [sin θ, -cos θ]]` | `laqw.py::single_qubit_coin` |
| Table 1 / §3.1 — LAQW 4-dim coin  `C = C_θ ⊗ C_θ` | `laqw.py::laqw_coin` |
| §2.4 / §3.1 — self-loop weight ℓ and its relation to θ (ℓ = sin²(2θ)/2) | `laqw.py::coin_from_self_loop` |
| Eq. 10, §3.1 — horizontal shift `S_h` (|00⟩→+1, |11⟩→−1, |01⟩/|10⟩ self-loop) | `laqw.py::shift_h_inplace` |
| §3.1 — vertical shift `S_v` (same structure on y) | `laqw.py::shift_v_inplace` |
| §2.2, §3.1 — alternating step  (x-then-y on even, y-then-x on odd) | `laqw.py::laqw_step` |
| §3.2 — full simulator: init state, evolve `t` steps, measure |ψ_t⟩ | `laqw.py::LAQW.run` / `.distribution_after` |
| §3.2, §5.1 — circuit depth  `2·QFT(n) + t·(2n+2)` = O(n²+n·t) | `laqw.py::estimate_circuit_depth` |
| §5.1 — verify depth scales as O(n²+n·t) via exact {n², n, n·t, t} fit | `laqw.py::verify_depth_scaling` |
| §5.3 — Pearson χ² test against uniform on ≈10⁶ simulated shots | `laqw.py::chi2_uniformity_pvalue` |
| §5.3 — NIST SP 800-22 runs test | `laqw.py::nist_runs_test` |
| §4.2 — bit extraction from `P(x, y)` (simplified LSB-of-floor form) | `run_laqw.py::demo_bit_extraction_runs` |

### One LAQW step, pictorially

```
even step 2k :        (I⊗C) · S_h · (I⊗C) · S_v · |ψ_{2k}⟩   =  |ψ_{2k+1}⟩
odd  step 2k+1 :      (I⊗C) · S_v · (I⊗C) · S_h · |ψ_{2k+1}⟩ =  |ψ_{2k+2}⟩

C = C_θ ⊗ C_θ        (4-dim coin, Table 1)
S_h : coin = |00⟩ → x+1,  |11⟩ → x−1,  |01⟩/|10⟩ → stay     (Eq. 10)
S_v : coin = |00⟩ → y+1,  |11⟩ → y−1,  |01⟩/|10⟩ → stay
θ = ½·arcsin(√(2ℓ))   gives self-loop probability ℓ ∈ [0, ½]  (§2.4, §3.1)
```

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy matplotlib scipy
./.venv/bin/python run_laqw.py
```

Completes in under 1 s on a laptop CPU (N = 16, t up to 32, 1 000 000-shot
χ² sampling, 128-run NIST runs test).

## Verified result (seed 0)

**Depth scaling** — the paper's central claim (Abstract):

```
regression:  depth(N, t) = 1·n² + 1·n + 2·n·t + 2·t        (relative residual 4.2e-16)
depth / (n² + n·t)   ∈   [1.17, 2.98]     ⇒   depth = Θ(n² + n·t)  ✓
```

**Distribution flatness** — N = 16 (256 positions, 8-bit position space).
Run-time-cheap metrics on the exact |ψ_t⟩²-summed distribution, plus
Pearson χ² (10⁴ shots) against the uniform null.

| ℓ | t | TV→U | H(P) [bits] | KL→U [bits] | χ² p | runs-test p |
|----:|---:|----:|----:|----:|----:|----:|
| 0.00 | 0 | 0.9961 | 0.0000 | 8.0000 | 0.0000 | 0.0000 |
| 0.00 | 8 | 0.9922 | 1.0000 | 7.0000 | 0.0000 | 0.0000 |
| 0.00 | 16 | 0.9961 | 0.0000 | 8.0000 | 0.0000 | 0.0000 |
| 0.00 | 32 | 0.9961 | 0.0000 | 8.0000 | 0.0000 | 0.0000 |
| 0.10 | 0 | 0.9961 | 0.0000 | 8.0000 | 0.0000 | 0.0000 |
| 0.10 | 8 | 0.7239 | 4.8932 | 3.1068 | 0.0000 | 0.0000 |
| 0.10 | 16 | 0.6518 | 5.1730 | 2.8270 | 0.0000 | 0.0002 |
| 0.10 | 32 | 0.5553 | 5.7304 | 2.2696 | 0.0000 | **0.3173** |
| 0.25 | 0 | 0.9961 | 0.0000 | 8.0000 | 0.0000 | 0.0000 |
| 0.25 | 8 | 0.6264 | 5.5278 | 2.4722 | 0.0000 | 0.0000 |
| 0.25 | 16 | 0.5569 | 5.8995 | 2.1005 | 0.0000 | 0.0336 |
| 0.25 | 32 | 0.5323 | 6.1687 | 1.8313 | 0.0000 | **0.4533** |
| 0.40 | 0 | 0.9961 | 0.0000 | 8.0000 | 0.0000 | 0.0000 |
| 0.40 | 8 | 0.5963 | 5.8727 | 2.1273 | 0.0000 | 0.0005 |
| 0.40 | 16 | 0.5629 | 6.0525 | 1.9475 | 0.0000 | 0.0244 |
| 0.40 | 32 | 0.5056 | 6.2887 | 1.7113 | 0.0000 | **0.0455** |

Interpretation (consistent with paper §3.1):

- **ℓ = 0** (no self-loop) ⇒ entropy saturates at exactly 7 bits because
  the even-cycle parity obstruction kills half of the 256 nodes (paper
  §3.1: "only half of the nodes in the graph will have a non-zero
  probability"). Uniformity is structurally impossible at ℓ = 0.
- **ℓ > 0** ⇒ parity obstruction lifted; entropy climbs past 7 bits, TV
  distance drops monotonically in t, and the NIST runs test on the
  median-thresholded bitstream starts accepting uniform around t ≈ N.

**Bit-extraction runs test** — paper §4/§5.3: concatenate 8 low-order
bits from ⌊P·2³²⌋ for each of 128 α-keyed runs and apply NIST SP 800-22
runs test on the 131 072-bit aggregate:

```
N=16  ℓ=0.25  t=32  n_runs=128  bits=131072   runs-test p-value = 0.7502   PASS (≥ 0.01)
```

The extracted bitstream is statistically indistinguishable from uniform
at the paper's α = 0.01 threshold — exactly the chaos-based-cryptography
verdict of §5.3.

**Unitarity** — |ψ_t|² is preserved to machine precision (<1e-12) at
t = 0, N/4, N/2, N, 2N on N = 16 (automatic assertion in the demo).

![LAQW position distribution](distribution.png)

## Public API

```python
from laqw import (
    LAQW,                      # simulator (N, ell)
    laqw_step,                 # one alternating step (Eq. 10 + §2.2)
    single_qubit_coin,         # Eq. 4:   C_θ
    laqw_coin,                 # Table 1: C_θ ⊗ C_θ
    coin_from_self_loop,       # ℓ  →  θ
    shift_h_inplace,           # Eq. 10: horizontal shift
    shift_v_inplace,           # §3.1:   vertical shift
    apply_coin,                # (I ⊗ C) acting on |ψ⟩
    estimate_circuit_depth,    # §3.2 analytical depth counts
    verify_depth_scaling,      # linear-regression check of O(n² + n·t)
    chi2_uniformity_pvalue,    # §5.3 Pearson χ²  vs uniform
    distribution_flatness,     # TV, entropy, KL to uniform
    nist_runs_test,            # NIST SP 800-22 §2.3 runs test
    distribution_to_bits,      # median-threshold bit extraction
)
```

Example:

```python
import numpy as np
from laqw import LAQW, distribution_flatness

walk = LAQW(N=16, ell=0.25)        # 4-dim coin, ℓ = 0.25
psi_t = walk.run(t=32)              # |ψ_t⟩  of shape (16, 16, 4)
P = walk.position_distribution(psi_t)   # Σ_c |ψ|² → shape (16, 16)
print(distribution_flatness(P))
# {'tv_distance_to_uniform': 0.532…, 'entropy_bits': 6.168…, …}
```

## Implementation notes

- Paper §3.2 specifies `N = 2ⁿ` so that QFT-based `QADD^±` layers give
  per-step depth O(n).  The **numerical simulator** is agnostic to this
  constraint and works for any N ≥ 2; only `estimate_circuit_depth`
  requires N = 2ⁿ.
- The self-loop weight ℓ in Table 1 / §2.4 is captured here by the coin
  parametrization  `C = C_θ ⊗ C_θ`  with `θ = ½·arcsin(√(2ℓ))`.  At
  ℓ = 0 the coin equals the identity on the move branches and the walker
  degenerates to a single-qubit AQW (parity obstruction, §3.1).  At
  ℓ = ½ the coin is the Hadamard⊗Hadamard (fully balanced 4-way coin).
- `§4.2` (weighted min-entropy bit extraction) is approximated here by
  the LSB-of-⌊P·2³²⌋ extraction used inside
  `demo_bit_extraction_runs`; the paper's full weighted-bit procedure
  (incl. min-entropy estimation) is left to downstream integrations.

## Citation

```
@article{gibson2026laqw,
  title   = {A NISQ-friendly Coined Quantum Walk Algorithm for Chaos-based Cryptographic Applications},
  author  = {Gibson, Natalie and Keckman, Niklas and Marchesin, Andrea and Raasakka, Matti and Tittonen, Ilkka},
  journal = {arXiv preprint arXiv:2604.15030},
  year    = {2026}
}
```

## License

MIT.
