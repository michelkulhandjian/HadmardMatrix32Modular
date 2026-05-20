# HadmardMatrix32Modular# HadamardMatrix32Modular

Verification scripts for the paper

> **An explicit half-flip family of 32-modular Hadamard matrices at
> L ≡ 3 (mod 8): structural placement and mod-tower analysis**
>
> Michel Kulhandjian, Rice University (Department of Electrical and
> Computer Engineering), 2026

This repository contains the four Python scripts that produce the
computational data underlying the main theorems of the paper.

## Files

| Script | Verifies / produces |
|---|---|
| `modtower_symbolic_lift_fast.py` | Theorems R.8, R.9, R.10, R.11 — the mod-tower verifier (mod-8 𝔽₂-linear constraints + exhaustive mod-16/32/true enumeration). Used to verify H4 falsification at *k* ∈ {9, 10, 11, 14} and the empirical YES-set bound *k* ≤ 7. |
| `williamson_paley_check.py` | Theorem R.3 — extends BACD 2019's row-sum invariant to R.2 matrices at every prime *L* ∈ {11, 19, 59} in the YES set, ruling out cocyclicity. |
| `q_variant_sweep.py` | Observation 8.12 (q-uniqueness) — sweeps 2,359 RLE-shaped *q* candidates at *L* = 27 and verifies that only the canonical *q* = (13, 2, 11, 1) produces true Hadamards. |
| `groebner_basis_L11.py` | Theorem 8.14 (variety-affine-L11) and Remark (even-T₀ block) — uses SymPy's Gröbner basis computation to show the true-Hadamard variety at *L* = 11 is exactly an 𝔽₂-affine subspace cut out by five linear identities, with no higher-degree polynomial constraints. |

## Quick start

### Requirements

- Python 3.10+
- NumPy
- Numba (for parallel enumeration in `modtower_symbolic_lift_fast.py`)
- SymPy (for `groebner_basis_L11.py`)

Install:

```
pip install numpy numba sympy
```

### Run the mod-tower verifier (the most computationally intensive)

```
python modtower_symbolic_lift_fast.py --Ls 11 19 27 35 43 51 59 67 75 83 91 99 107 115
```

At each *L* = 8*k* + 3, this enumerates the 2^(2*k*+3) mod-8 affine
solutions and reports the count of mod-16, mod-32, and true-Hadamard
solutions. At *k* = 14 (*L* = 115) the run takes roughly 30–40
minutes on a 20-thread machine; smaller *k* runs in seconds.

### Run the other verifications

```
python williamson_paley_check.py     # R.3 extension: ~1 minute
python q_variant_sweep.py            # q-uniqueness at L=27: ~75 minutes (numba-parallel)
python groebner_basis_L11.py         # Gröbner basis at L=11 (and brute force at L=19): seconds
```

### Reproducing specific theorems

| Theorem in paper | Run | Expected output |
|---|---|---|
| R.9 (mod-32 ceiling) | `python modtower_symbolic_lift_fast.py --Ls 11 19 27 ... 107` | mod-32 count equals true count at every L |
| R.10 (𝔽₂-linearity at mod-8) | `python modtower_symbolic_lift_fast.py --Ls 19` | reports "n_free_8 = 7" |
| R.11 (H4 falsified at k=14) | `python modtower_symbolic_lift_fast.py --Ls 115` | mod-32 = 0, true = 0 |
| R.3 (non-cocyclic at L=11, 19, 59) | `python williamson_paley_check.py` | "NOT cocyclic" at each |
| q-uniqueness at L=27 | `python q_variant_sweep.py` | only (13, 2, 11, 1) produces > 0 true Hadamards |
| Variety affine at L=11 | `python groebner_basis_L11.py` | 5 linear generators, 0 higher-degree |

## Outputs

Each script prints its summary to stdout. Large enumerations can take
minutes to hours; you can redirect to a log file as needed:

```
python modtower_symbolic_lift_fast.py --Ls 115 > L115_log.txt 2>&1
```

## Reproducibility

All scripts are deterministic — there is no random number generator
state to seed. Running on a different machine should give the same
counts and identical polynomial-system outputs (up to floating-point
ordering in the Gröbner basis lexicographic generator output, which
should be identical anyway since the system has rational coefficients).

The empirical results in the paper were produced with:
- Python 3.12
- NumPy 1.26+
- Numba 0.59+
- SymPy 1.14

## Citation

If you use any of this code, please cite the paper:

```bibtex
@article{Kulhandjian2026half-flip-Hadamard,
  author  = {Kulhandjian, Michel},
  title   = {An explicit half-flip family of 32-modular Hadamard matrices
             at L $\equiv$ 3 (mod 8): structural placement and mod-tower analysis},
  journal = {Designs, Codes and Cryptography},
  year    = {2026},
  note    = {Submitted}
}
```

## License

Released for academic use alongside the paper. Please contact the
author for other uses.

## Contact

Michel Kulhandjian
Department of Electrical and Computer Engineering, Rice University
mkulhandjian@outlook.com
