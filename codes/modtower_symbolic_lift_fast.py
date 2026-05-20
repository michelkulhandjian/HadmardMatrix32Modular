"""
Fast symbolic mod-tower lift with numba enumeration.

Same algorithm as modtower_symbolic_lift but uses numba for the inner
enumeration of the 2^(2k+3) mod-8 affine space.

Critical for L=67 (k=8 → 2^19) and L=75 (k=9 → 2^21).
"""
from __future__ import annotations
import numpy as np
import sys
import os
import time
import numba
from numba import njit, prange

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phaseK_family import build_family_q
from phaseC_mod32 import compute_tau
from modtower_numba import setup_F2_system
from modtower_polynomial import (
    compute_affine_basis, get_pair_data, extract_polynomial,
)
from modtower_symbolic_lift import solve_F2_system


@njit(parallel=True, cache=True)
def enumerate_mod8_and_check(
    x_offset_8: np.ndarray, basis_8: np.ndarray,
    L: int, n_free_8: int, n_combos: int,
    pair_I: np.ndarray, pair_J: np.ndarray, pair_K: np.ndarray,
    n_pairs: int, n_gaps: int,
):
    """For each of the 2^n_free_8 mod-8 solutions, compute c_k^τ
    and count those with all c == 0 (mod 16), (mod 32), and exactly 0.

    Returns (n_mod16, n_mod32, n_true) per chunk, plus the first 64 true
    solutions in a buffer.
    """
    CHUNK = 4096
    n_chunks = (n_combos + CHUNK - 1) // CHUNK
    out = np.zeros((n_chunks, 3), dtype=np.int64)
    # Pre-allocate buffer for up to 64 true solutions per chunk
    sol_buf = np.zeros((n_chunks, 16, L), dtype=np.int8)
    sol_cnt = np.zeros(n_chunks, dtype=np.int32)

    for cidx in prange(n_chunks):
        start = cidx * CHUNK
        end = min(start + CHUNK, n_combos)
        x = np.zeros(L, dtype=np.int8)
        s = np.zeros(L, dtype=np.int8)
        counts = np.zeros(n_gaps, dtype=np.int64)
        for idx in range(start, end):
            # Decode: x = x_offset_8 XOR Σ basis_8[j] for j with bit j set
            for i in range(L):
                x[i] = x_offset_8[i]
            for j in range(n_free_8):
                if (idx >> j) & 1:
                    for i in range(L):
                        x[i] ^= basis_8[j, i]
            for i in range(L):
                s[i] = 1 if x[i] == 0 else -1
            for k in range(n_gaps):
                counts[k] = 0
            for p in range(n_pairs):
                counts[pair_K[p]] += s[pair_I[p]] * s[pair_J[p]]
            ok16 = True
            ok32 = True
            ok_true = True
            for k in range(n_gaps):
                v = counts[k]
                if v % 16 != 0: ok16 = False
                if v % 32 != 0: ok32 = False
                if v != 0: ok_true = False
            if ok16: out[cidx, 0] += 1
            if ok32: out[cidx, 1] += 1
            if ok_true:
                out[cidx, 2] += 1
                if sol_cnt[cidx] < 16:
                    for i in range(L):
                        sol_buf[cidx, sol_cnt[cidx], i] = s[i]
                    sol_cnt[cidx] += 1
    return out, sol_buf, sol_cnt


def lift_at_L(L: int):
    k = (L - 3) // 8
    print(f"\n=== L = {L} (k = {k}, n = {4*L}) ===", flush=True)
    x_offset, basis, free_cols, tau = compute_affine_basis(L)
    pair_I, pair_J, pair_K, pair_N, n_gaps = get_pair_data(L, tau)
    n_free_4 = basis.shape[0]
    print(f"   mod-4: free = {n_free_4}, 2^{n_free_4} = {2**n_free_4:,}",
          flush=True)

    print(f"   extracting mod-8 linear constraints...")
    t0 = time.time()
    info_8 = extract_polynomial(L, mod_level=8)
    if info_8.get("n_quadratic", 0) > 0:
        print(f"   ABORT: mod-8 has quadratic constraints")
        return None
    constraints_8 = []
    for k_gap, r in info_8["gap_polys"].items():
        if r.get("is_trivial"): continue
        if "error" in r: continue
        if not r["is_linear"]:
            return None
        constraints_8.append((r["linear"], r["const"]))
    print(f"   {len(constraints_8)} linear constraints (extract: {time.time()-t0:.1f}s)")

    pivot_8, free_8, M_8 = solve_F2_system(constraints_8, n_free_4)
    if pivot_8 == "INFEASIBLE":
        print(f"   INFEASIBLE at mod-8 level — no true Hadamard at L={L}")
        return {"L": L, "n_true": 0, "infeasible_at": "mod-8"}
    n_free_8 = len(free_8)
    n_mod8 = 2 ** n_free_8
    print(f"   mod-8 affine: free = {n_free_8}, count = {n_mod8:,}")

    # Build mod-8 affine offset and basis
    if pivot_8 is None or len(pivot_8) == 0:
        x_offset_8 = x_offset.copy()
        basis_8 = basis.copy()
    else:
        y_part_offset = np.zeros(n_free_4, dtype=np.int8)
        for i, pc in enumerate(pivot_8):
            val = M_8[i, n_free_4]
            for j in range(pc + 1, n_free_4):
                if M_8[i, j] != 0 and y_part_offset[j] != 0:
                    val ^= 1
            y_part_offset[pc] = val
        x_offset_8 = x_offset.copy()
        for j in range(n_free_4):
            if y_part_offset[j] == 1:
                x_offset_8 = (x_offset_8 + basis[j]) % 2
        basis_8 = []
        for cf in free_8:
            y_part = np.zeros(n_free_4, dtype=np.int8)
            y_part[cf] = 1
            for i, pc in enumerate(pivot_8):
                val = 0
                for j in range(pc + 1, n_free_4):
                    if M_8[i, j] != 0 and y_part[j] != 0:
                        val ^= 1
                y_part[pc] = val
            b = np.zeros(L, dtype=np.int8)
            for j in range(n_free_4):
                if y_part[j] == 1:
                    b = (b + basis[j]) % 2
            basis_8.append(b)
        basis_8 = np.array(basis_8, dtype=np.int8)

    # Sanity: c at offset should be ≡ 0 mod 8
    s0 = np.where(x_offset_8 == 0, 1, -1).astype(np.int64)
    c0 = np.zeros(n_gaps, dtype=np.int64)
    for p in range(pair_I.size):
        c0[pair_K[p]] += s0[pair_I[p]] * s0[pair_J[p]]
    assert np.all(c0 % 8 == 0), f"mod-8 offset wrong: c0 = {c0}"

    print(f"   enumerating mod-8 affine + numba check...")
    t1 = time.time()
    out, sol_buf, sol_cnt = enumerate_mod8_and_check(
        x_offset_8.astype(np.int8), basis_8.astype(np.int8),
        L, n_free_8, n_mod8,
        pair_I, pair_J, pair_K, pair_I.size, n_gaps,
    )
    dt = time.time() - t1
    n_mod16 = int(out[:, 0].sum())
    n_mod32 = int(out[:, 1].sum())
    n_true = int(out[:, 2].sum())
    print(f"   enumeration: {dt:.1f}s ({n_mod8/dt/1e6:.2f}M/sec)")
    print(f"   mod-16: {n_mod16}, mod-32: {n_mod32}, true: {n_true}")
    # Verify mod-32 == true (R.9)
    if n_mod32 != n_true:
        print(f"   WARNING: mod-32 ({n_mod32}) != true ({n_true})")

    # Extract a few true solutions
    sols = []
    for ci in range(sol_buf.shape[0]):
        for j in range(int(sol_cnt[ci])):
            sols.append(sol_buf[ci, j].copy())
            if len(sols) >= 5:
                break
        if len(sols) >= 5:
            break

    return {
        "L": L, "k": k, "n": 4 * L,
        "n_free_4": n_free_4, "n_free_8": n_free_8,
        "n_mod4": 2**n_free_4, "n_mod8": n_mod8,
        "n_mod16": n_mod16, "n_mod32": n_mod32, "n_true": n_true,
        "first_few_true": [s.tolist() for s in sols[:3]],
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ls", type=int, nargs="+",
                    default=[35, 43, 51, 59, 67, 75])
    args = ap.parse_args()
    print(f"Numba threads: {numba.get_num_threads()}")
    results = []
    for L in args.Ls:
        r = lift_at_L(L)
        if r is not None:
            results.append(r)
    print()
    print("=" * 80)
    print("Summary:")
    print(f"{'L':>5} {'k':>3} {'n':>5} {'n_mod4':>15} {'n_mod8':>10} "
          f"{'mod-16':>10} {'mod-32':>10} {'true':>8}")
    for r in results:
        print(f"{r['L']:>5} {r['k']:>3} {r['n']:>5} {r['n_mod4']:>15,} "
              f"{r['n_mod8']:>10,} {r['n_mod16']:>10} "
              f"{r['n_mod32']:>10} {r['n_true']:>8}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
