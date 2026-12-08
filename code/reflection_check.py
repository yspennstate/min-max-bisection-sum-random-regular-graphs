"""Checks for the reflection of two prescribed bisections (configuration model).

For random pairings with a uniformly random orientation of each pair:
  * the swap map is an involution on oriented matchings,
  * every swapped edge has both crossing indicators complemented,
  * on the event B the number u of unswapped right stubs is at most 6, and
    |C_l' - (m - C_l)| <= u for both coordinates,
  * conditional on the pairing, P(B) >= (m+1)^(-6) (computed exactly).
Exhaustive over all oriented pairings for (n,d) = (4,2); random otherwise.
Also checks the parity obstruction: every bisection cut is = m (mod 2).

Usage: python3 -I reflection_check.py
"""
import random
from itertools import combinations
from math import comb
from fractions import Fraction


def make_bisections(n, rng):
    verts = list(range(n))
    rng.shuffle(verts)
    s1 = set(verts[: n // 2])
    rng.shuffle(verts)
    s2 = set(verts[: n // 2])
    return [(1 if v in s1 else -1, 1 if v in s2 else -1) for v in range(n)]


def swap_map(oriented, stubtype):
    """oriented: list of (left, right) stub pairs. Returns the swapped list."""
    right_of = {}
    for idx, (l, r) in enumerate(oriented):
        right_of.setdefault(stubtype[r], []).append((r, idx))
    for k in right_of:
        right_of[k].sort()
    new = list(oriented)
    done = set()
    for typ in list(right_of):
        opp = (-typ[0], -typ[1])
        if typ in done or opp not in right_of:
            continue
        done.add(typ)
        done.add(opp)
        A, Bl = right_of[typ], right_of[opp]
        for (ra, ia), (rb, ib) in zip(A, Bl):
            new[ia] = (oriented[ia][0], rb)
            new[ib] = (oriented[ib][0], ra)
    return new


def cuts(edges, stubtype):
    c1 = sum(stubtype[a][0] != stubtype[b][0] for a, b in edges)
    c2 = sum(stubtype[a][1] != stubtype[b][1] for a, b in edges)
    return c1, c2


def in_B(oriented, stubtype):
    cnt = {}
    for l, r in oriented:
        key = (stubtype[l], stubtype[r])
        cnt[key] = cnt.get(key, 0) + 1
    types = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for i, j in combinations(types, 2):
        if abs(cnt.get((i, j), 0) - cnt.get((j, i), 0)) > 1:
            return False
    return True


def prob_B_given_pairing(pairs, stubtype):
    types = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    pr = Fraction(1)
    for i, j in combinations(types, 2):
        s = sum(1 for a, b in pairs if {stubtype[a], stubtype[b]} == {i, j})
        good = sum(comb(s, k) for k in range(s + 1) if abs(2 * k - s) <= 1)
        pr *= Fraction(good, 2 ** s)
    return pr


def check_one(pairs, orient, stubtype, m, stats):
    oriented = [(a, b) if o else (b, a) for (a, b), o in zip(pairs, orient)]
    new = swap_map(oriented, stubtype)
    assert swap_map(new, stubtype) == oriented, "not an involution"
    assert sorted(x for e in new for x in e) == sorted(x for e in oriented for x in e)
    c = cuts(oriented, stubtype)
    cn = cuts(new, stubtype)
    unswapped = 0
    for (l, r), (l2, r2) in zip(oriented, new):
        if r == r2:
            unswapped += 1
        else:
            for k in (0, 1):
                old = stubtype[l][k] != stubtype[r][k]
                nw = stubtype[l2][k] != stubtype[r2][k]
                assert old != nw, "swapped edge not complemented"
    dev = max(abs(cn[0] - (m - c[0])), abs(cn[1] - (m - c[1])))
    assert dev <= unswapped
    if in_B(oriented, stubtype):
        stats["B"] += 1
        assert unswapped <= 6, unswapped
        stats["maxdev"] = max(stats["maxdev"], dev)
        stats["maxu"] = max(stats["maxu"], unswapped)
    stats["n"] += 1


def all_pairings(stubs):
    if not stubs:
        yield []
        return
    a = stubs[0]
    for i in range(1, len(stubs)):
        for t in all_pairings(stubs[1:i] + stubs[i + 1:]):
            yield [(a, stubs[i])] + t


def main():
    rng = random.Random(20261208)
    # exhaustive (n,d) = (4,2), (4,3) with a fixed pair of bisections of overlap 1
    for n, d in ((4, 2), (4, 3)):
        sig = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        stubtype = [sig[v] for v in range(n) for _ in range(d)]
        m = n * d // 2
        stats = {"n": 0, "B": 0, "maxdev": 0, "maxu": 0}
        minPB = Fraction(1)
        for pairs in all_pairings(list(range(n * d))):
            minPB = min(minPB, prob_B_given_pairing(pairs, stubtype))
            for orient in range(1 << m):
                check_one(pairs, [(orient >> i) & 1 for i in range(m)], stubtype, m, stats)
        assert minPB >= Fraction(1, (m + 1) ** 6)
        print(f"exhaustive n={n} d={d}: {stats['n']} oriented pairings, {stats['B']} in B, "
              f"max unswapped on B={stats['maxu']}, max deviation on B={stats['maxdev']}, "
              f"min P(B|pairing)={minPB} >= (m+1)^-6")
    for n, d in ((8, 3), (12, 3), (10, 4), (20, 3), (40, 5), (64, 3)):
        m = n * d // 2
        stats = {"n": 0, "B": 0, "maxdev": 0, "maxu": 0}
        par_ok = True
        for _ in range(20000):
            sig = make_bisections(n, rng)
            stubtype = [sig[v] for v in range(n) for _ in range(d)]
            st = list(range(n * d))
            rng.shuffle(st)
            pairs = [(st[2 * i], st[2 * i + 1]) for i in range(m)]
            orient = [rng.randrange(2) for _ in range(m)]
            check_one(pairs, orient, stubtype, m, stats)
            c = cuts(pairs, stubtype)
            par_ok &= (c[0] - m) % 2 == 0 and (c[1] - m) % 2 == 0
        assert par_ok
        print(f"random n={n} d={d}: {stats['n']} draws, {stats['B']} in B, max unswapped on B="
              f"{stats['maxu']}, max deviation on B={stats['maxdev']}, cut = m mod 2: ok")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
