"""Exact checks for the one-sided theorem (configuration model, bisections).

(1) Derivative identity.  For a uniform set of r disjoint stub pairs with iid
labels (+ with probability q, - otherwise) let f_r(q) be the expected minimum,
over bisections, of the number of + edges cut plus - edges uncut.  Writing
f_r in the Bernstein basis, f_r(q) = sum_j C(r,j) q^j (1-q)^(r-j) b_j, the
identity f_r'(q) = r E_q[(h - sum_c v_c^2)/(h(h-1))], h = 2m-2r+2, is
equivalent to b_{j+1}-b_j = c_j, where c_j is the average of
(h - sum_c v_c^2)/(h(h-1)) over (r-1)-sets carrying exactly j positive labels.
Both sides are computed exactly with rationals.

(2) Exhaustive full-graph moments.  For small (n,d) every pairing is
enumerated; E[X], E[X_+] and Var X for X = MinBis+MaxBis-m are compared with
sqrt(dn), (1+1/sqrt2) sqrt(dn) and 2dn.

Usage: python3 -I onesided_identity.py
"""
from fractions import Fraction
from itertools import combinations
from math import comb, sqrt
import sys


def bisections(n):
    """Bitmasks of the bisections containing vertex 0 (one per complementary pair)."""
    return [sum(1 << v for v in S) for S in combinations(range(n), n // 2) if 0 in S]


def partial_sets(stubs, r):
    """Every set of r disjoint pairs of the given stubs, each once."""
    if r == 0:
        yield ()
        return
    if len(stubs) < 2 * r:
        return
    a, rest = stubs[0], stubs[1:]
    # a unpaired
    if len(rest) >= 2 * r:
        yield from partial_sets(rest, r)
    # a paired with b
    for i, b in enumerate(rest):
        for tail in partial_sets(rest[:i] + rest[i + 1:], r - 1):
            yield ((a, b),) + tail


def cut_pattern(pairs, vert, sigma):
    """Bit i is 1 iff pair i crosses the bisection sigma."""
    out = 0
    for i, (a, b) in enumerate(pairs):
        if ((sigma >> vert[a]) ^ (sigma >> vert[b])) & 1:
            out |= 1 << i
    return out


def check_identity(n, d, r):
    vert = [v for v in range(n) for _ in range(d)]
    S = len(vert)
    m = S // 2
    bis = bisections(n)
    stubs = tuple(range(S))
    # Bernstein coefficients of f_r.  Label bit i = 1 means "+" (want uncut).
    # cost(sigma) = #(+ and cut) + #(- and uncut) = popcount(cut XOR NOT plus)
    tot = [0] * (r + 1)
    nsets = 0
    full = (1 << r) - 1
    for pairs in partial_sets(stubs, r):
        nsets += 1
        pats = [cut_pattern(pairs, vert, s) for s in bis]
        for plus in range(1 << r):
            want = full ^ plus  # desired cut indicator
            best = min(bin(p ^ want).count("1") for p in pats)
            tot[bin(plus).count("1")] += best
    b = [Fraction(tot[j], nsets * comb(r, j)) for j in range(r + 1)]
    # class side: (r-1)-sets with labels, optimizer classes on free stubs
    h = S - 2 * (r - 1)
    acc = [Fraction(0)] * r
    cnt = 0
    full1 = (1 << (r - 1)) - 1
    for pairs in partial_sets(stubs, r - 1):
        cnt += 1
        used = set(x for e in pairs for x in e)
        free = [s for s in stubs if s not in used]
        pats = [cut_pattern(pairs, vert, s) for s in bis]
        for plus in range(1 << (r - 1)):
            want = full1 ^ plus
            costs = [bin(p ^ want).count("1") for p in pats]
            mn = min(costs)
            opt = [s for s, c in zip(bis, costs) if c == mn]
            # class of a vertex = its sign pattern across optimizers up to global flip;
            # epsilon = sign relative to the first optimizer's sign at vertex 0 class rep
            classes = {}
            for st in free:
                v = vert[st]
                col = tuple((s >> v) & 1 for s in opt)
                key = tuple(x ^ col[0] for x in col)
                eps = 1 - 2 * col[0]
                classes[key] = classes.get(key, 0) + eps
            sq = sum(x * x for x in classes.values())
            acc[bin(plus).count("1")] += Fraction(h - sq, h * (h - 1))
    c = [acc[j] / (cnt * comb(r - 1, j)) for j in range(r)]
    diffs = [b[j + 1] - b[j] for j in range(r)]
    ok = diffs == c
    gap = b[r] - b[0]  # = E[MinBis_r + MaxBis_r - r]
    bound = Fraction(r, h - 1)
    return ok, gap, bound, nsets


def all_pairings(stubs):
    if not stubs:
        yield ()
        return
    a = stubs[0]
    for i in range(1, len(stubs)):
        rest = stubs[1:i] + stubs[i + 1:]
        for tail in all_pairings(rest):
            yield ((a, stubs[i]),) + tail


def full_moments(n, d):
    vert = [v for v in range(n) for _ in range(d)]
    m = len(vert) // 2
    bis = bisections(n)
    N = 0
    s1 = s2 = sp = 0
    for pairs in all_pairings(tuple(range(len(vert)))):
        cuts = [bin(cut_pattern(pairs, vert, s)).count("1") for s in bis]
        x = min(cuts) + max(cuts) - m
        N += 1
        s1 += x
        s2 += x * x
        sp += max(x, 0)
    EX = Fraction(s1, N)
    return N, EX, Fraction(sp, N), Fraction(s2, N) - EX * EX


def main():
    cases = [(4, 2, range(1, 5)), (4, 3, range(1, 7)), (6, 2, range(1, 7)),
             (6, 3, range(1, 4)), (8, 1, range(1, 5))]
    allok = True
    print("Part 1: derivative identity b_{j+1}-b_j = c_j (exact rationals)")
    for n, d, rs in cases:
        for r in rs:
            ok, gap, bound, nsets = check_identity(n, d, r)
            allok &= ok and gap <= bound
            print(f"n={n} d={d} r={r} sets={nsets} identity={'ok' if ok else 'FAIL'} "
                  f"E[MinBis_r+MaxBis_r-r]={gap} ({float(gap):.6f}) <= r/(2m-2r+1)={bound} "
                  f"{'ok' if gap <= bound else 'FAIL'}")
            sys.stdout.flush()
    print("Part 2: exhaustive configuration-model moments of X = MinBis+MaxBis-m")
    for n, d in [(4, 2), (4, 3), (6, 2), (4, 4), (8, 2)]:
        N, EX, EXp, V = full_moments(n, d)
        b1 = sqrt(d * n)
        b2 = (1 + 1 / sqrt(2)) * sqrt(d * n)
        ok = float(EX) <= b1 and float(EXp) <= b2 and V <= 2 * d * n
        allok &= ok
        print(f"n={n} d={d} pairings={N} E[X]={float(EX):.6f} (<= sqrt(dn)={b1:.4f}) "
              f"E[X_+]={float(EXp):.6f} (<= {b2:.4f}) Var X={float(V):.6f} (<= 2dn={2*d*n}) "
              f"{'ok' if ok else 'FAIL'}")
        sys.stdout.flush()
    print("ALL CHECKS PASSED" if allok else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
