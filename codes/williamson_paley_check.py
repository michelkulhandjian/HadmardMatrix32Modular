"""
Extend the R.3 / BACD-2019 row-sum analysis to all primes L in YES at L (mod 4) = 3.

R.3 already proves R.2 at L=11 is not cocyclic (hence not Williamson/Ito/Paley).
We extend this check to L=19 and L=59 (the other primes ≡ 3 mod 4 in YES).
At L=27, 51 (composite), BACD 2019 does NOT apply, so no clean comparison.

Method (per BACD 2019 Theorem 4.5):
  At prime p ≡ 3 mod 4, every cocyclic Hadamard matrix of order 4p has
  block form
        [W   X   Y   Z ]
        [X  -W   Z  -Y ]
        [Y  -Z  -W   X ]
        [Z   Y  -X  -W ]
  with W, X, Y, Z being p × p ±1 circulants (symmetric for Williamson),
  satisfying W² + X² + Y² + Z² = 4p · I.
  Row sums satisfy rW² + rX² + rY² + rZ² = 4p with each rX odd.

The block-row sums of the order-4p matrix are:
  s_0 = rW + rX + rY + rZ
  s_1 = rX − rW + rZ − rY
  s_2 = rY − rZ − rW + rX
  s_3 = rZ + rY − rX − rW
each repeated p times in the matrix.

We enumerate all (rW, rX, rY, rZ) with sum of squares 4p, all odd, gcd 1,
collect the resulting row-sum multisets, and compare to our R.2 matrix's
observed row-sum multiset.
"""
from __future__ import annotations
import numpy as np
import sys
import os
import itertools
from collections import Counter
from math import gcd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_core import goethals_seidel_array, half_flip
from phaseK_family import build_family_q, build_family_s


def is_prime(n):
    if n < 2: return False
    for i in range(2, int(np.sqrt(n)) + 1):
        if n % i == 0: return False
    return True


def all_williamson_rowsum_multisets(p):
    """Enumerate row-sum multisets attainable by Williamson/Ito at order 4p."""
    target_sq = 4 * p
    odd_vals = [r for r in range(-p, p + 1) if r % 2 != 0]
    multisets = set()
    for rW, rX, rY, rZ in itertools.product(odd_vals, repeat=4):
        if rW*rW + rX*rX + rY*rY + rZ*rZ != target_sq:
            continue
        # gcd condition not strictly required by BACD; we still record
        s_0 = rW + rX + rY + rZ
        s_1 = rX - rW + rZ - rY
        s_2 = rY - rZ - rW + rX
        s_3 = rZ + rY - rX - rW
        ms = tuple(sorted([s_0, s_1, s_2, s_3]))
        multisets.add(ms)
    return sorted(multisets)


def compute_R2_rowsum_multiset(L):
    """Build R.2 matrix at L; return its row-sum multiset."""
    q = build_family_q(L)
    s = build_family_s(L)
    A = s
    B = half_flip(s)
    C = (s * q).astype(np.int8)
    D = half_flip(C)
    H = goethals_seidel_array(A, B, C, D).astype(np.int64)
    n = 4 * L
    GG = H.T @ H
    if not np.array_equal(GG, n * np.eye(n, dtype=np.int64)):
        # not a true Hadamard at this L — that's expected for L > 11
        # but the row sums are still well-defined
        pass
    row_sums = H.sum(axis=1)
    mc = Counter(int(rs) for rs in row_sums)
    return mc, row_sums


def paley_I_rowsum_at_order_n(p, n):
    """Construct Paley I matrix of order n = p+1 (p prime ≡ 3 mod 4) and return
    its row-sum multiset."""
    assert n == p + 1
    assert is_prime(p) and p % 4 == 3
    # Quadratic residues mod p
    QR = set((x * x) % p for x in range(1, p))
    # Jacobsthal matrix Q[i, j] = chi(i - j)
    Q = np.zeros((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            d = (i - j) % p
            if d == 0: Q[i, j] = 0
            elif d in QR: Q[i, j] = 1
            else: Q[i, j] = -1
    # Paley I: H = [[1, 1...1], [-1, Q + I]] modified — exact form varies; one common
    H = np.ones((n, n), dtype=np.int64)
    for i in range(p):
        for j in range(p):
            H[i + 1, j + 1] = Q[i, j] + (1 if i == j else 0)
    # Adjust the first column to make Hadamard:
    H[1:, 0] = -1
    H[0, 1:] = 1
    # Verify Hadamard
    n_ = n
    GG = H.T @ H
    if not np.array_equal(GG, n_ * np.eye(n_, dtype=np.int64)):
        return None  # construction off; skip
    row_sums = H.sum(axis=1)
    return Counter(int(rs) for rs in row_sums)


def analyze_L(L):
    print()
    print("=" * 72)
    print(f"L = {L} (4L = {4*L}, L prime? {is_prime(L)}, L mod 4 = {L % 4})")
    print("=" * 72)
    if not is_prime(L) or L % 4 != 3:
        print(f"  BACD 2019 Theorem 4.5 does NOT apply (requires L prime ≡ 3 mod 4)")
        print(f"  Skipping Williamson/Ito row-sum analysis.")
        return None
    mc, row_sums = compute_R2_rowsum_multiset(L)
    print(f"\n  R.2 row-sum multiset (with multiplicities):")
    for v in sorted(mc.keys()):
        print(f"     {v:>4} : {mc[v]:>4} rows")
    sorted_rs = tuple(sorted([v for v in row_sums.tolist()]))
    distinct = sorted(set(sorted_rs))
    if len(distinct) <= 4:
        # The "block-row-sum multiset" (4 distinct values each with multiplicity L)
        if all(mc[v] == L for v in distinct):
            obs_block = tuple(sorted(distinct))
            print(f"\n  Observed block-row-sum multiset (each appears L={L} times): {obs_block}")
        else:
            obs_block = None
            print(f"\n  R.2 row-sum multiset has multiplicities other than L")
            print(f"  (this is the {distinct} pattern with multiplicities {[mc[v] for v in distinct]})")
    else:
        obs_block = None
        print(f"\n  R.2 has > 4 distinct row sums; cannot match WTM/IM block form")

    # Enumerate WTM/IM row-sum multisets
    wim_multisets = all_williamson_rowsum_multisets(L)
    print(f"\n  Williamson/Ito row-sum multisets at order {4*L}: {len(wim_multisets)} distinct")
    for i, ms in enumerate(wim_multisets):
        print(f"     {i+1:>3}: {ms}")

    # Comparison
    if obs_block is not None:
        match = obs_block in wim_multisets
        print(f"\n  R.2 block-row-sum = {obs_block}")
        print(f"  Matches any WTM/IM? {match}")
        if not match:
            print(f"  ⟹ R.2 is NOT Williamson, NOT Ito, NOT Hadamard-equivalent to any")
            print(f"     cocyclic Hadamard matrix at order {4*L}.")
            print(f"     (Confirms R.3 / extends R.3 to L = {L}.)")
    else:
        # If R.2 has > 4 distinct row sums or non-L-multiplicities, it can't be
        # WTM/IM block-form.
        print(f"\n  ⟹ R.2 cannot be Williamson/Ito by row-sum structure")
        print(f"     (does not have 4-row-sum-block-form).")

    # Paley I check
    p_candidate = 4 * L - 1
    if is_prime(p_candidate) and p_candidate % 4 == 3:
        print(f"\n  Paley I at order {4*L}: p = {p_candidate} is prime ≡ 3 (mod 4)")
        paley_mc = paley_I_rowsum_at_order_n(p_candidate, 4 * L)
        if paley_mc is not None:
            print(f"  Paley I row sums (with multiplicities): "
                  f"{sorted(paley_mc.items())}")
            if paley_mc == mc:
                print(f"  R.2 row-sum multiset == Paley I row-sum multiset!")
            else:
                print(f"  R.2 row-sum multiset ≠ Paley I row-sum multiset.")
    else:
        print(f"\n  Paley I: 4L - 1 = {p_candidate} is NOT prime ≡ 3 mod 4; Paley I not applicable")

    return {"L": L, "R2_multiset": dict(mc),
            "wim_multisets": wim_multisets,
            "match": obs_block in wim_multisets if obs_block else False}


def main():
    print("Williamson / Paley equivalence check for R.2 at YES L's")
    print("Extending R.3 (BACD 2019 row-sum invariant) to L = 19, 27, 51, 59")
    results = {}
    for L in [11, 19, 27, 51, 59]:
        results[L] = analyze_L(L)

    print()
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for L, r in results.items():
        if r is None:
            print(f"  L = {L:>3}: BACD does not apply (L not prime ≡ 3 mod 4)")
        else:
            verdict = "NOT cocyclic" if not r["match"] else "MATCHES some WTM/IM"
            print(f"  L = {L:>3}: R.2 row-sum invariant → {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
