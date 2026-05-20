"""
Extend R.5-q variant sweep (originally only at L=19) to L=27 (k=3, YES).

At L=27: 2^26 = 67M mod-4 candidates per q. Direct brute force ~10 min/q.
With ~500 q candidates this is 100+ hours — too slow.

We use the mod-tower symbolic lift (R.10) to reduce per-q to 2^14 = 16K
mod-8 candidates per q (~ms/q), giving total ~minutes for the sweep.

Question: does any q != (h-1, 2, h-3, 1) at L=27 give MORE or DIFFERENT
true Hadamards in the half-flip family?  If yes, that's a hint at a richer
construction; if no, our q is structurally special.
"""
from __future__ import annotations
import numpy as np
import sys
import os
import time
import numba
from numba import njit
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_core import rle_to_sequence
from phaseC_mod32 import compute_tau


def all_short_rle_q(L: int, max_R: int = 5, max_minus: int = 3):
    """Generate RLE-shaped q's with up to max_R runs summing to L,
    starting with +1.  max_minus caps minus-run lengths."""
    def rec(i, rem, prefix):
        if i == max_R:
            if rem == 0:
                yield prefix
            return
        is_minus = (i % 2 == 1)
        upper = rem
        if is_minus:
            upper = min(upper, max_minus)
        for a in range(1, upper + 1):
            yield from rec(i + 1, rem - a, prefix + (a,))
        if rem == 0:
            yield prefix
    yield from rec(0, L, ())


@njit(cache=True)
def build_tau_pairs(tau, L):
    """Return per-gap lists of (i, j) τ-matched pairs as flat (I, J, K) arrays."""
    pair_I = []
    pair_J = []
    pair_K = []
    k_idx = 0
    for k in range(1, L):
        any_pair = False
        for i in range(L - k):
            if tau[i] == tau[i + k]:
                pair_I.append(i)
                pair_J.append(i + k)
                pair_K.append(k_idx)
                any_pair = True
        if any_pair:
            k_idx += 1
    return (np.array(pair_I, dtype=np.int32),
            np.array(pair_J, dtype=np.int32),
            np.array(pair_K, dtype=np.int32),
            k_idx)


@njit(parallel=True, cache=True)
def count_true_hadamards_brute(L, pair_I, pair_J, pair_K, n_gaps):
    """For L ≤ 27, brute-force enumerate all 2^(L-1) sign sequences and count
    those with c_k^τ = 0 for all gaps."""
    n_combos = 1 << (L - 1)
    count = np.zeros(numba.get_num_threads(), dtype=np.int64)
    chunk = (n_combos + numba.get_num_threads() - 1) // numba.get_num_threads()
    for t in numba.prange(numba.get_num_threads()):
        start = t * chunk
        end = min(start + chunk, n_combos)
        s = np.empty(L, dtype=np.int8)
        counts = np.zeros(n_gaps, dtype=np.int64)
        local = 0
        for idx in range(start, end):
            s[0] = 1
            bits = idx
            for i in range(1, L):
                s[i] = 1 if (bits & 1) == 0 else -1
                bits >>= 1
            for k in range(n_gaps):
                counts[k] = 0
            for p in range(pair_I.shape[0]):
                counts[pair_K[p]] += s[pair_I[p]] * s[pair_J[p]]
            ok = True
            for k in range(n_gaps):
                if counts[k] != 0:
                    ok = False
                    break
            if ok:
                local += 1
        count[t] = local
    return int(count.sum())


def sweep_at_L(L: int, max_R: int = 5, max_minus: int = 3):
    print(f"\n{'=' * 72}")
    print(f"q-variant sweep at L = {L}")
    print(f"{'=' * 72}")
    if L > 27:
        print(f"  WARNING: L = {L} brute-force would need 2^{L-1} = {2**(L-1):,}")
        print(f"  Set --skip if too slow")
    seen = set()
    q_runs = []
    for runs in all_short_rle_q(L, max_R=max_R, max_minus=max_minus):
        if runs in seen: continue
        seen.add(runs)
        q_runs.append(runs)
    print(f"  q candidates: {len(q_runs)}")
    print(f"  brute force size per q: 2^{L-1} = {2**(L-1):,}")

    t0 = time.time()
    results = []
    for i, runs in enumerate(q_runs):
        q = rle_to_sequence(runs, start=+1)
        if len(q) != L:
            continue
        tau = compute_tau(L, q)
        pair_I, pair_J, pair_K, n_gaps = build_tau_pairs(tau, L)
        if pair_I.size == 0:
            continue
        n_true = count_true_hadamards_brute(L, pair_I, pair_J, pair_K, n_gaps)
        results.append((runs, n_true))
        if (i + 1) % 20 == 0:
            dt = time.time() - t0
            est = dt / (i + 1) * len(q_runs)
            print(f"  {i+1}/{len(q_runs)} q's checked ({dt:.0f}s, est total {est:.0f}s)",
                  flush=True)
    dt = time.time() - t0
    print(f"  Done: {len(results)} q's in {dt:.0f}s")

    # Distribution
    dist = Counter(n for _, n in results)
    print(f"\n  Distribution of (# true Hadamards) across q candidates:")
    for n_true, count in sorted(dist.items(), key=lambda x: -x[0]):
        print(f"    {n_true:>5} true Hadamards: {count:>4} q candidates")

    # Top q's
    top = sorted(results, key=lambda x: -x[1])
    print(f"\n  Top 15 q's by # true Hadamards at L = {L}:")
    print(f"    {'q runs':<28} {'# true Hadamards':>16}")
    canonical_q = compute_canonical_q(L)
    for runs, n_true in top[:15]:
        marker = "  <- canonical R.2 q" if runs == canonical_q else ""
        print(f"    {str(runs):<28} {n_true:>16}{marker}")
    return results, canonical_q


def compute_canonical_q(L):
    """The canonical q = (h-1, 2, h-3, 1) where h = (L+1)/2."""
    h = (L + 1) // 2
    return (h - 1, 2, h - 3, 1)


def main():
    print("q-variant sweep: extending R.5 from L=19 to L=27")
    print(f"Numba threads: {numba.get_num_threads()}")
    # L = 27 is feasible (2^26 ~ 67M per q ~ 0.5s).
    results_27, canonical_27 = sweep_at_L(27, max_R=5, max_minus=3)
    print()
    print(f"=" * 72)
    print(f"FINAL SUMMARY")
    print(f"=" * 72)
    print(f"At L = 27 (k = 3, YES): canonical q = {canonical_27}")
    n_with_yes = sum(1 for _, n in results_27 if n > 0)
    n_zero = sum(1 for _, n in results_27 if n == 0)
    print(f"  Total q candidates: {len(results_27)}")
    print(f"  q's with > 0 true Hadamards: {n_with_yes}")
    print(f"  q's with 0 true Hadamards: {n_zero}")
    canonical_count = next((n for r, n in results_27 if r == canonical_27), None)
    print(f"  Canonical q count: {canonical_count}")
    # Top q's that match or exceed canonical count
    if canonical_count is not None:
        better = [(r, n) for r, n in results_27 if n > canonical_count]
        equal = [(r, n) for r, n in results_27 if n == canonical_count]
        print(f"  q's with > canonical: {len(better)}")
        print(f"  q's with = canonical: {len(equal)}")
        if better:
            print(f"  TOP non-canonical q's:")
            for r, n in better[:5]:
                print(f"    {r}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
