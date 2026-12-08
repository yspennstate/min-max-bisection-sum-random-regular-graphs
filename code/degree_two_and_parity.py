"""Degree-two checks and the odd-half inequality.

Part A (degree two, uniform simple 2-regular graphs):
  * every cycle type of size n = 6..14: brute force over all bisections confirms
    MaxBis = n - J (J = number of odd cycles) and MinBis = 0 if some subset of
    cycle lengths sums to n/2, else 2;
  * exact recurrences for a_n = [z^n] F(z,1) and e_k = [w^k] e^{-w/4}(1-w)^{-1/4}
    give n^{1/4} P(J=0) and sqrt(n) E[I] against their limits
    e^{1/2} 2^{3/4} sqrt(pi)/Gamma(1/4) and 2 e^{-3/4}/sqrt(pi);
  * exact law of J at n = 2000 from the bivariate recurrence, standardized moments.
Part B (odd half size): for random d-regular configuration multigraphs on 2N
  vertices with N odd, MinBis + (m - MaxBis) >= d; equality is attained.

Usage: python3 -I degree_two_and_parity.py
"""
from itertools import combinations
from math import exp, sqrt, pi, gamma, log
import random


def partitions(n, lo=3):
    if n == 0:
        yield ()
        return
    for first in range(lo, n + 1):
        for tail in partitions(n - first, first):
            yield (first,) + tail


def brute_extrema(edges, n):
    lo, hi = None, None
    for S in combinations(range(1, n), n // 2 - 1):
        left = set(S) | {0}
        c = sum((a in left) != (b in left) for a, b in edges)
        lo = c if lo is None else min(lo, c)
        hi = c if hi is None else max(hi, c)
    return lo, hi


def part_a():
    checked = 0
    for n in range(6, 15, 2):
        for parts in partitions(n):
            edges, start = [], 0
            for L in parts:
                edges += [(start + i, start + (i + 1) % L) for i in range(L)]
                start += L
            lo, hi = brute_extrema(edges, n)
            J = sum(L % 2 for L in parts)
            mask = 1
            for L in parts:
                mask |= mask << L
            rule_lo = 0 if (mask >> (n // 2)) & 1 else 2
            assert (lo, hi) == (rule_lo, n - J), (parts, lo, hi)
            checked += 1
    print(f"A1: {checked} cycle types (n=6..14) agree with MaxBis=n-J and the MinBis rule")

    top = 100000
    a = [1.0, 0.0, 0.0]
    for n in range(3, top + 1):
        a.append(((n - 1) * a[n - 1] + 0.5 * a[n - 3]) / n)
    e = [1.0, 0.0]
    for k in range(2, top // 2 + 1):
        e.append(((k - 1) * e[k - 1] + 0.25 * e[k - 2]) / k)
    const = exp(0.5) * 2 ** 0.75 * sqrt(pi) / gamma(0.25)
    lim_I = 2 * exp(-0.75) / sqrt(pi)
    print(f"A2: limits {const:.9f} (n^(1/4) P(J=0)) and {lim_I:.9f} (sqrt(n) E[I]); "
          f"check 6! a_6 = {round(720 * a[6])} (labeled 2-regular graphs on 6 vertices)")
    for n in (100, 1000, 10000, 100000):
        print(f"    n={n}: n^(1/4) P(J=0) = {n ** 0.25 * e[n // 2] / a[n]:.9f}, "
              f"sqrt(n) E[I] = {sqrt(n) * a[n // 2] ** 2 / a[n]:.9f}")

    # exact law of J: F(z,u) = exp(-uz/2 - z^2/4)(1-z)^{-(1+u)/4}(1+z)^{(u-1)/4};
    # coefficients c_n(j) of z^n u^j via z dF/dz = z (dlogF/dz) F with
    # dlogF/dz = -u/2 - z/2 + (1+u)/(4(1-z)) + (u-1)/(4(1+z)).
    # (1-z^2) dlogF/dz = (-u/2 - z/2)(1-z^2) + (1+u)(1+z)/4 + (u-1)(1-z)/4
    #                  = (u/2)z^2 + (z^3 - z)/2 ... computed as polynomial below.
    N = 2000
    # polynomial R(z,u) = (1-z^2) dlogF/dz, as dict {(zpow,upow): coeff}
    R = {}

    def add(zp, up, c):
        R[(zp, up)] = R.get((zp, up), 0.0) + c
    # (-u/2 - z/2)(1 - z^2)
    add(0, 1, -0.5); add(2, 1, 0.5); add(1, 0, -0.5); add(3, 0, 0.5)
    # (1+u)(1+z)/4
    add(0, 0, 0.25); add(1, 0, 0.25); add(0, 1, 0.25); add(1, 1, 0.25)
    # (u-1)(1-z)/4
    add(0, 1, 0.25); add(1, 1, -0.25); add(0, 0, -0.25); add(1, 0, 0.25)
    R = {k: v for k, v in R.items() if abs(v) > 1e-15}
    # (1-z^2) F' = R F  ->  (n+1) c_{n+1} - (n-1) c_{n-1} = sum_{(p,q)} R_pq c_{n-p} shifted by u^q
    rows = {0: [1.0]}
    for n in range(0, N):
        rhs = [0.0] * (n + 2)
        for (p, q), v in R.items():
            if n - p < 0:
                continue
            row = rows[n - p]
            for j, x in enumerate(row):
                if x and j + q < n + 2:
                    rhs[j + q] += v * x
        if n - 1 >= 0:
            for j, x in enumerate(rows[n - 1]):
                rhs[j] += (n - 1) * x
        rows[n + 1] = [x / (n + 1) for x in rhs]
        rows.pop(n - 3, None)
    c = rows
    row = c[N]
    tot = sum(row)
    assert abs(tot / a[N] - 1) < 1e-9
    mean = sum(j * x for j, x in enumerate(row)) / tot
    var = sum((j - mean) ** 2 * x for j, x in enumerate(row)) / tot
    L = log(N) / 4
    print(f"A3: n={N}: E J = {mean:.6f}, Var J = {var:.6f}, (log n)/4 = {L:.6f}; "
          f"P(J=0) = {row[0] / tot:.6e}")


def odd_half(n, d, rng, trials):
    m = n * d // 2
    best = None
    sharp = 0
    bis = [set(S) | {0} for S in combinations(range(1, n), n // 2 - 1)]
    for _ in range(trials):
        st = [v for v in range(n) for _ in range(d)]
        rng.shuffle(st)
        edges = [(st[2 * i], st[2 * i + 1]) for i in range(m)]
        cs = [sum((a in L) != (b in L) for a, b in edges) for L in bis]
        val = min(cs) + (m - max(cs))
        best = val if best is None else min(best, val)
        sharp += val == d
    return best, sharp


def part_b():
    rng = random.Random(8122026)
    for n, d, trials in ((6, 2, 3000), (6, 3, 3000), (6, 4, 3000), (10, 2, 2000), (10, 3, 2000),
                         (10, 4, 2000), (10, 5, 2000), (14, 3, 300)):
        best, sharp = odd_half(n, d, rng, trials)
        assert best >= d
        print(f"B: n={n} (N={n // 2} odd) d={d}: {trials} random pairings, "
              f"min of MinBis+m-MaxBis = {best} (>= d), attained d in {sharp} draws")
    # even N: two disjoint K_{3,3} give MinBis = 0 and MaxBis = m
    edges = [(a, b) for a in range(3) for b in range(3, 6)] + \
            [(a, b) for a in range(6, 9) for b in range(9, 12)]
    bis = [set(S) | {0} for S in combinations(range(1, 12), 5)]
    cs = [sum((a in L) != (b in L) for a, b in edges) for L in bis]
    print(f"B: even N example 2K_(3,3): MinBis = {min(cs)}, m - MaxBis = {18 - max(cs)}")


if __name__ == "__main__":
    part_a()
    part_b()
    print("ALL CHECKS PASSED")
