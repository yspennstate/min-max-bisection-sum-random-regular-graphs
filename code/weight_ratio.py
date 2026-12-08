"""Checks for the exact limiting ratio of reflected cut weights (two bisections).

Types 0=(+,+), 1=(+,-), 2=(-,+), 3=(-,-); J swaps 0<->3 and 1<->2.
W_ij = s^[i1 != j1] t^[i2 != j2]  (so the graph weight is s^C1 t^C2) and
W'_ij = W_{i,Jj} (the graph weight is s^(m-C1) t^(m-C2)).

(1) Predicted limits: configuration log ratio 0.5*log(det(I-K_o)/det(I+K_o)),
    which equals 0.5*log(st) for every interior overlap, and the simple-graph
    correction -(d-1) tr K_o.  Also the identity D_minus = st * D_plus.
(2) Exact configuration log ratios at d = 3, proportions (1,3,3,1)/8:
    n = 8, 16 by direct enumeration of edge tables (exact integers), and
    n = 16, 32, 64 by Fourier inversion of the endpoint-count law (floats).
(3) Exact simple-graph log ratios at d = 2 from the weighted cycle EGF
    det(I-WZ)^(-1/2) exp(-tr(WZ)/2 - tr((WZ)^2)/4), n = 8..40, and a brute-force
    enumeration of all simple 2-regular graphs on 8 typed vertices.

Usage: python3 -I weight_ratio.py
"""
from fractions import Fraction
from itertools import product, combinations
from math import log, factorial, cos, sin, pi, isclose
import cmath
import random
import sys

TYPES = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
JMAP = [3, 2, 1, 0]


def weights(s, t):
    W = [[(s if a[0] != b[0] else 1) * (t if a[1] != b[1] else 1) for b in TYPES] for a in TYPES]
    Wp = [[W[i][JMAP[j]] for j in range(4)] for i in range(4)]
    return W, Wp


def scaling(W, p, iters=20000):
    x = [1.0] * 4
    for _ in range(iters):
        y = [p[i] / sum(W[i][j] * x[j] for j in range(4)) for i in range(4)]
        x = [(x[i] * y[i]) ** 0.5 for i in range(4)]
    return x


def kernel(W, p):
    x = scaling(W, p)
    P = [[x[i] * W[i][j] * x[j] for j in range(4)] for i in range(4)]
    K = [[P[i][j] / p[i] for j in range(4)] for i in range(4)]
    return x, P, K


def odd_block(K):
    """Matrix of K on the odd basis f=e0-e3, g=e1-e2."""
    f = [1, 0, 0, -1]
    g = [0, 1, -1, 0]
    Kf = [sum(K[i][j] * f[j] for j in range(4)) for i in range(4)]
    Kg = [sum(K[i][j] * g[j] for j in range(4)) for i in range(4)]
    # Kf = a f + b g  -> a = Kf[0], b = Kf[1]
    return [[Kf[0], Kg[0]], [Kf[1], Kg[1]]]


def det2(M):
    return M[0][0] * M[1][1] - M[0][1] * M[1][0]


def predicted(s, t, p, d):
    W, _ = weights(s, t)
    x, P, K = kernel(W, p)
    Ko = odd_block(K)
    Ip = [[1 + Ko[0][0], Ko[0][1]], [Ko[1][0], 1 + Ko[1][1]]]
    Im = [[1 - Ko[0][0], -Ko[0][1]], [-Ko[1][0], 1 - Ko[1][1]]]
    conf = 0.5 * log(det2(Im) / det2(Ip))
    trKo = Ko[0][0] + Ko[1][1]
    # cross-check tr K - tr KJ = 2 tr K_o
    trK = sum(K[i][i] for i in range(4))
    trKJ = sum(K[i][JMAP[i]] for i in range(4))
    assert abs(trK - trKJ - 2 * trKo) < 1e-12
    return conf, conf - (d - 1) * trKo, x, p


# ---------- exact configuration counts by edge tables ----------
def table_sum(W, h):
    """sum over pairings of prod W = prod h_i! * sum_tables prod W^e / (prod e_ij! prod e_ii! 2^e_ii)."""
    tot = Fraction(0)
    h0, h1, h2, h3 = h
    for e01 in range(min(h0, h1) + 1):
        for e02 in range(min(h0, h2) + 1):
            for e03 in range(min(h0, h3) + 1):
                r0 = h0 - e01 - e02 - e03
                if r0 < 0 or r0 % 2:
                    continue
                e00 = r0 // 2
                for e12 in range(min(h1 - e01, h2 - e02) + 1):
                    for e13 in range(min(h1 - e01 - e12, h3 - e03) + 1):
                        r1 = h1 - e01 - e12 - e13
                        if r1 < 0 or r1 % 2:
                            continue
                        e11 = r1 // 2
                        for e23 in range(min(h2 - e02 - e12, h3 - e03 - e13) + 1):
                            r2 = h2 - e02 - e12 - e23
                            r3 = h3 - e03 - e13 - e23
                            if r2 < 0 or r2 % 2 or r3 < 0 or r3 % 2:
                                continue
                            e22, e33 = r2 // 2, r3 // 2
                            e = {(0, 0): e00, (1, 1): e11, (2, 2): e22, (3, 3): e33,
                                 (0, 1): e01, (0, 2): e02, (0, 3): e03, (1, 2): e12,
                                 (1, 3): e13, (2, 3): e23}
                            w = 1
                            den = 1
                            for (i, j), k in e.items():
                                w *= W[i][j] ** k
                                den *= factorial(k) * (2 ** k if i == j else 1)
                            tot += Fraction(w, den)
    mult = 1
    for x in h:
        mult *= factorial(x)
    return tot * mult


# ---------- Fourier inversion of the endpoint-count law ----------
def endpoint_prob(P, h):
    """P(S_m = h) for S_m = sum of m iid e_a + e_b, (a,b) ~ P; reduced coords 0,1,2."""
    m = sum(h) // 2
    N = 2 * m + 1
    roots = [cmath.exp(2j * pi * k / N) for k in range(N)]
    total = 0j
    for k0 in range(N):
        w0 = roots[k0]
        for k1 in range(N):
            w1 = roots[k1]
            # phi(w2) = A + B w2 + C w2^2 with w = (w0, w1, w2, 1)
            wv = [w0, w1, None, 1.0]
            A = B = C = 0j
            for a in range(4):
                for b in range(4):
                    pa = P[a][b]
                    ca = (a == 2) + (b == 2)
                    rest = (wv[a] if a != 2 else 1.0) * (wv[b] if b != 2 else 1.0)
                    if ca == 0:
                        A += pa * rest
                    elif ca == 1:
                        B += pa * rest
                    else:
                        C += pa * rest
            ph = roots[(-(k0 * h[0] + k1 * h[1])) % N]
            for k2 in range(N):
                w2 = roots[k2]
                total += (A + B * w2 + C * w2 * w2) ** m * ph * roots[(-k2 * h[2]) % N]
    return (total / N ** 3).real


def conf_log_ratio_fourier(s, t, n, d):
    p = [Fraction(1, 8), Fraction(3, 8), Fraction(3, 8), Fraction(1, 8)]
    pf = [float(v) for v in p]
    W, Wp = weights(s, t)
    x, P, K = kernel(W, pf)
    PJ = [[P[i][JMAP[j]] for j in range(4)] for i in range(4)]
    h = [int(d * n * v) for v in p]
    return log(endpoint_prob(P, h) / endpoint_prob(PJ, h))


# ---------- degree-two simple graphs: weighted cycle EGF ----------
def detF(M):
    k = len(M)
    if k == 0:
        return Fraction(1)
    if k == 1:
        return Fraction(M[0][0])
    tot = Fraction(0)
    for j in range(k):
        minor = [row[:j] + row[j + 1:] for row in M[1:]]
        tot += (-1) ** j * M[0][j] * detF(minor)
    return tot


def simple_deg2_coefficient(W, target):
    """[z^target] det(I-WZ)^(-1/2) exp(-sum W_ii z_i/2 - sum_ij W_ij^2 z_i z_j/4)."""
    box = [range(k + 1) for k in target]
    monos = sorted(product(*box), key=sum)
    # D = det(I - WZ)
    D = {}
    for S in range(16):
        idx = [i for i in range(4) if S >> i & 1]
        sub = [[W[i][j] for j in idx] for i in idx]
        mono = tuple(1 if (S >> i & 1) else 0 for i in range(4))
        D[mono] = (-1) ** len(idx) * detF(sub)
    Q = {}
    for i in range(4):
        e = [0] * 4
        e[i] = 1
        Q[tuple(e)] = Q.get(tuple(e), 0) - Fraction(W[i][i], 2)
    for i in range(4):
        for j in range(4):
            e = [0] * 4
            e[i] += 1
            e[j] += 1
            Q[tuple(e)] = Q.get(tuple(e), 0) - Fraction(W[i][j] ** 2, 4)
    alpha = Fraction(-1, 2)
    f = {}
    g = {}
    Dn = [(nu, c) for nu, c in D.items() if sum(nu) > 0 and c != 0]
    Qn = [(nu, c) for nu, c in Q.items() if c != 0]
    for mu in monos:
        k = sum(mu)
        if k == 0:
            f[mu] = Fraction(1)
            g[mu] = Fraction(1)
            continue
        sf = Fraction(0)
        for nu, c in Dn:
            rest = tuple(a - b for a, b in zip(mu, nu))
            if min(rest) < 0:
                continue
            sf += c * (alpha * sum(nu) - k + sum(nu)) * f[rest]
        f[mu] = sf / k
        sg = Fraction(0)
        for nu, c in Qn:
            rest = tuple(a - b for a, b in zip(mu, nu))
            if min(rest) < 0:
                continue
            sg += sum(nu) * c * g[rest]
        g[mu] = sg / k
    tot = Fraction(0)
    for mu in monos:
        rest = tuple(a - b for a, b in zip(target, mu))
        tot += f[mu] * g[rest]
    return tot


def brute_simple_deg2(W, Wp, counts):
    types = [i for i, c in enumerate(counts) for _ in range(c)]
    n = len(types)
    stubs = [v for v in range(n) for _ in range(2)]
    tot = totp = 0
    graphs = 0

    def rec(free, edges):
        nonlocal tot, totp, graphs
        if not free:
            graphs += 1
            w = wp = 1
            for a, b in edges:
                w *= W[types[a]][types[b]]
                wp *= Wp[types[a]][types[b]]
            tot += w
            totp += wp
            return
        a = free[0]
        for i in range(1, len(free)):
            b = free[i]
            va, vb = stubs[a], stubs[b]
            if va == vb:
                continue
            if (min(va, vb), max(va, vb)) in edges:
                continue
            rec(free[1:i] + free[i + 1:], edges | {(min(va, vb), max(va, vb))})

    rec(list(range(2 * n)), frozenset())
    # each simple graph corresponds to (2!)^n pairings
    return graphs // (2 ** n), Fraction(tot, totp)


def main():
    s, t = 2, 3
    print("(1) predicted limits, (s,t) = (2,3)")
    for p in ([1/8, 3/8, 3/8, 1/8], [1/4, 1/4, 1/4, 1/4], [0.4, 0.1, 0.1, 0.4], [0.05, 0.45, 0.45, 0.05]):
        conf, simp2, x, _ = predicted(s, t, p, 2)
        _, simp3, _, _ = predicted(s, t, p, 3)
        print(f"  p={p}: conf log ratio={conf:.12f} (0.5 log st={0.5*log(s*t):.12f}) "
              f"simple d=2: {simp2:.9f}  simple d=3: {simp3:.9f}")
        assert abs(conf - 0.5 * log(s * t)) < 1e-10
    rng = random.Random(1)
    worst = 0.0
    for _ in range(1000):
        S, T, u, v = (rng.uniform(0.1, 5) for _ in range(4))
        H = (S + T) * u * v
        Dp = (2 * u * u + H) * (2 * v * v + H) - (S - T) ** 2 * u * u * v * v
        Dm = (2 * S * T * u * u + H) * (2 * S * T * v * v + H) - (S - T) ** 2 * u * u * v * v
        worst = max(worst, abs(Dm - S * T * Dp) / abs(S * T * Dp))
    print(f"  D_minus = st D_plus at 1000 random points: max relative error {worst:.2e}")
    # closed-form simple correction (d-1)(st-1)(u^2/p0 + v^2/p1)
    p = [1/8, 3/8, 3/8, 1/8]
    W, _ = weights(s, t)
    x, P, K = kernel(W, p)
    Ko = odd_block(K)
    trKo = Ko[0][0] + Ko[1][1]
    closed = (s * t - 1) * (x[0] ** 2 / p[0] + x[1] ** 2 / p[1])
    print(f"  -tr K_o = {-trKo:.12f}, (st-1)(u^2/p+v^2/q) = {closed:.12f}")
    assert abs(-trKo - closed) < 1e-10
    sys.stdout.flush()

    print("(2) exact configuration log ratios, d = 3, proportions (1,3,3,1)/8")
    W, Wp = weights(s, t)
    for n in (8, 16):
        h = [3 * n // 8, 9 * n // 8, 9 * n // 8, 3 * n // 8]
        r = table_sum(W, h) / table_sum(Wp, h)
        print(f"  n={n} tables: {log(r.numerator) - log(r.denominator):.9f}")
        sys.stdout.flush()
    for n in (16, 32, 64):
        print(f"  n={n} Fourier: {conf_log_ratio_fourier(s, t, n, 3):.9f}")
        sys.stdout.flush()
    print(f"  limit 0.5*log 6 = {0.5*log(6):.9f}")

    print("(3) exact simple log ratios, d = 2, proportions (1,3,3,1)/8")
    g8, r8 = brute_simple_deg2(W, Wp, [1, 3, 3, 1])
    print(f"  n=8 brute force over {g8} simple graphs: {log(r8.numerator)-log(r8.denominator):.9f}")
    for n in (8, 16, 24, 32, 40):
        target = (n // 8, 3 * n // 8, 3 * n // 8, n // 8)
        a = simple_deg2_coefficient(W, target)
        b = simple_deg2_coefficient(Wp, target)
        r = a / b
        print(f"  n={n} EGF: {log(r.numerator)-log(r.denominator):.9f}")
        sys.stdout.flush()
    conf, simp2, _, _ = predicted(s, t, [1/8, 3/8, 3/8, 1/8], 2)
    print(f"  limit: {simp2:.9f}")


if __name__ == "__main__":
    main()
