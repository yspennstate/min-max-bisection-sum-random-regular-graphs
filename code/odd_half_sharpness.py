"""Search for simple d-regular graphs on 2N vertices, N odd, with MinBis + (m - MaxBis) = d.

Random simple d-regular graphs are drawn by rejection from the configuration
model; the first graph attaining equality is printed with its edge list.
Usage: python3 -I odd_half_sharpness.py
"""
import random
from itertools import combinations


def simple_pairing(n, d, rng):
    while True:
        st = [v for v in range(n) for _ in range(d)]
        rng.shuffle(st)
        edges = set()
        ok = True
        for i in range(0, len(st), 2):
            a, b = st[i], st[i + 1]
            e = (min(a, b), max(a, b))
            if a == b or e in edges:
                ok = False
                break
            edges.add(e)
        if ok:
            return sorted(edges)


def main():
    rng = random.Random(1208)
    for n, d in ((10, 3), (14, 3), (10, 4)):
        m = n * d // 2
        bis = [set(S) | {0} for S in combinations(range(1, n), n // 2 - 1)]
        found = None
        for trial in range(20000):
            E = simple_pairing(n, d, rng)
            cs = [sum((a in L) != (b in L) for a, b in E) for L in bis]
            val = min(cs) + m - max(cs)
            assert val >= d
            if val == d:
                found = (trial, min(cs), m - max(cs), E)
                break
        print(f"n={n} d={d}: " + (f"equality after {found[0]+1} graphs, MinBis={found[1]}, "
                                   f"m-MaxBis={found[2]}, edges={found[3]}" if found else "no equality found"))


if __name__ == "__main__":
    main()
