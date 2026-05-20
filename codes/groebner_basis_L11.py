"""
Groebner basis on the c_k^tau = 0 system at L = 11 and L = 19.

For L = 11 (k=1), we have 4 type-matched gaps; each c_k^τ is a polynomial
in the 11 sign variables s_0, ..., s_10 ∈ {±1}.  Substituting y_i = (1-s_i)/2
gives a polynomial system in y_i ∈ {0, 1}.

Question: does the Groebner basis of this system (with y_i^2 - y_i added
to encode booleanity) reveal a "secondary invariant"?  Such an invariant
would be a polynomial identity that all true Hadamards in the family satisfy
beyond the explicit c_k^τ = 0 equations.

This is the algebraic-geometry analog of looking for "extra equations"
that the variety satisfies — for example, are there low-degree
polynomial identities relating the bits of canonical YES bases?

Note: at L=19 (k=2), the system has 8 gap-equations in 19 binary
variables; Groebner becomes computationally heavy. We try both.
"""
from __future__ import annotations
import numpy as np
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phaseC_mod32 import compute_tau
from phaseK_family import build_family_q


def build_polynomial_system(L: int):
    """For length L with canonical q = (h-1, 2, h-3, 1), build the system
    of polynomial equations c_k^τ(s) = 0 for s_i ∈ {±1}, and convert to
    y_i = (1 - s_i)/2 ∈ {0, 1}.

    Returns:
       symbols list [y_0, ..., y_{L-1}]
       list of polynomial expressions == 0
       list of boolean constraints (y_i^2 - y_i == 0)
       gap list
    """
    from sympy import symbols, Poly, expand, simplify

    q = build_family_q(L)
    tau = compute_tau(L, q)

    y_syms = symbols(f"y_:{L}")
    # s_i = 1 - 2 y_i
    s = [1 - 2 * y for y in y_syms]

    gap_polys = []
    gap_list = []
    for k in range(1, L):
        pairs = [(i, i + k) for i in range(L - k) if tau[i] == tau[i + k]]
        if not pairs:
            continue
        # c_k^τ = sum_{(i,j) ∈ pairs} s[i] * s[j]
        expr = 0
        for (i, j) in pairs:
            expr = expr + s[i] * s[j]
        # Expand
        expr = expand(expr)
        gap_polys.append(expr)
        gap_list.append(k)
    bool_constraints = [y * (y - 1) for y in y_syms]
    return y_syms, gap_polys, bool_constraints, gap_list


def normal_form_of_solutions(L: int, gap_polys, y_syms, bool_constraints):
    """Compute the variety of c_k^τ = 0 over F_2^L using brute force, then
    extract a basis of polynomial invariants of low degree that vanish
    on the variety (beyond y_i^2 - y_i).

    We sample all 2^L bit vectors, check c_k^τ = 0 (over Z), collect the
    canonical bases of the variety, and look for low-degree polynomials
    that vanish on all of them.
    """
    print(f"\n  Enumerating variety at L = {L} (brute force over 2^{L} = {2**L:,})...")
    import itertools

    # Substitute back to s vars
    from sympy import lambdify
    f_funcs = [lambdify(y_syms, p, modules='numpy') for p in gap_polys]

    true_solutions = []
    for mask in range(2 ** L):
        y_vec = [(mask >> i) & 1 for i in range(L)]
        ok = True
        for f in f_funcs:
            if f(*y_vec) != 0:
                ok = False
                break
        if ok:
            true_solutions.append(y_vec)
    print(f"  Found {len(true_solutions)} variety points (true Hadamards) at L = {L}")
    return true_solutions


def compute_groebner_basis(gap_polys, bool_constraints, y_syms,
                            order='lex', max_time_s=300):
    """Compute Groebner basis of {gap_polys, bool_constraints} over Q in y_syms."""
    from sympy import groebner

    print(f"\n  Computing Groebner basis ({len(gap_polys)} gap polys + "
          f"{len(bool_constraints)} bool, order={order})...")
    polys = gap_polys + bool_constraints
    t0 = time.time()
    try:
        G = groebner(polys, *y_syms, order=order)
        dt = time.time() - t0
        print(f"  Groebner basis computed in {dt:.1f}s; |G| = {len(G.polys)}")
        return G
    except Exception as e:
        print(f"  Groebner computation failed: {e}")
        return None


def main():
    print("Groebner basis on c_k^τ = 0 system at L = 11 (and L = 19 if tractable)")
    print("=" * 72)
    for L in [11, 19]:
        print(f"\n{'=' * 72}\nL = {L}\n{'=' * 72}")
        y_syms, gap_polys, bool_constraints, gap_list = build_polynomial_system(L)
        print(f"  {L} variables, {len(gap_polys)} gap polynomials, {len(bool_constraints)} bool constraints")
        print(f"  Active gaps (with τ-pairs): {gap_list}")
        # Show the gap polynomials
        print(f"\n  Gap polynomials (after expansion):")
        for k, p in zip(gap_list, gap_polys):
            terms = str(p)
            if len(terms) > 200: terms = terms[:200] + "..."
            print(f"    gap {k}: {terms}")
        # Enumerate the variety
        sols = normal_form_of_solutions(L, gap_polys, y_syms, bool_constraints)
        # Print the variety
        print(f"\n  Variety (first 5 solutions as y-vectors):")
        for sol in sols[:5]:
            print(f"    {sol}")
        # Look for low-degree relations
        print(f"\n  Checking degree-2 monomial relations on variety...")
        check_degree2_relations(sols, L)

        # Compute Groebner basis (only at L=11; L=19 may be too slow)
        if L <= 13:
            G = compute_groebner_basis(gap_polys, bool_constraints, y_syms)
            if G is not None:
                # Print ALL generators
                print(f"\n  Full Groebner basis ({len(G.polys)} generators):")
                for i, g in enumerate(G.polys):
                    print(f"    G[{i}] = {g.as_expr()}")
                # Classify each generator: linear (degree 1) or higher
                linear_gens = []
                higher_gens = []
                for g in G.polys:
                    expr = g.as_expr()
                    # Degree from monoms() tuples: each tuple is the exponent vector
                    deg = max((sum(mon) for mon in g.monoms()), default=0)
                    if deg <= 1:
                        linear_gens.append(expr)
                    else:
                        # Skip pure boolean y² - y identities
                        is_bool = (len(g.monoms()) == 2 and
                                    all(sum(mon) <= 2 for mon in g.monoms()))
                        if not is_bool:
                            higher_gens.append((deg, expr))
                higher_gens.sort()
                print(f"\n  Linear generators (LINEAR INVARIANTS):")
                for e in linear_gens:
                    print(f"    {e} = 0")
                print(f"\n  Non-boolean higher-degree generators:")
                if higher_gens:
                    for d, e in higher_gens[:10]:
                        es = str(e)
                        if len(es) > 200: es = es[:200] + "..."
                        print(f"    deg {d}: {es}")
                else:
                    print(f"    (none — only boolean y² - y and linear identities)")
        else:
            print(f"\n  L = {L} > 13: skipping Groebner (too slow)")


def check_degree2_relations(sols, L):
    """For each pair (i, j), check if y_i * y_j = constant on the variety.

    If for all sols, y_i * y_j has the same value, we have an algebraic
    relation y_i y_j = c.
    """
    sols = np.array(sols, dtype=np.int8)
    if len(sols) == 0:
        print(f"    No solutions; cannot test relations.")
        return
    pairwise = {}
    for i in range(L):
        for j in range(i + 1, L):
            vals = set()
            for s in sols:
                vals.add(int(s[i] * s[j]))
            if len(vals) == 1:
                pairwise[(i, j)] = vals.pop()
    if pairwise:
        print(f"    Found {len(pairwise)} pairs (i, j) with y_i·y_j constant on variety:")
        for (i, j), v in sorted(pairwise.items()):
            print(f"      y_{i} · y_{j} = {v}")
    else:
        print(f"    No pair y_i·y_j is constant across the variety.")

    # Check XOR / sum relations: y_i ⊕ y_j constant?
    xor_relations = {}
    for i in range(L):
        for j in range(i + 1, L):
            vals = set()
            for s in sols:
                vals.add(int(s[i]) ^ int(s[j]))
            if len(vals) == 1:
                xor_relations[(i, j)] = vals.pop()
    if xor_relations:
        print(f"    Found {len(xor_relations)} pairs (i, j) with y_i ⊕ y_j constant:")
        for (i, j), v in sorted(xor_relations.items()):
            print(f"      y_{i} ⊕ y_{j} = {v}")
    else:
        print(f"    No pair y_i ⊕ y_j is constant across the variety.")


if __name__ == "__main__":
    sys.exit(main())
