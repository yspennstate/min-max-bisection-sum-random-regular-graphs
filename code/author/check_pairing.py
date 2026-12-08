"""Exact checks for the comparison of two balanced cuts. Standard library only."""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import log


def pairings(stubs):
    if not stubs:
        yield ()
        return
    a, *rest = stubs
    for j, b in enumerate(rest):
        for tail in pairings(rest[:j] + rest[j + 1:]):
            yield ((a, b),) + tail


def cuts(edges, colors):
    return tuple(sum(((colors[a] ^ colors[b]) >> bit) & 1 for a, b in edges)
                 for bit in range(2))


def reflect(edges, colors):
    rights = [[] for _ in range(4)]
    for _, b in edges:
        rights[colors[b]].append(b)
    swap = {}
    for i in [0, 1]:
        for a, b in zip(sorted(rights[i]), sorted(rights[3-i])):
            swap[a], swap[b] = b, a
    return tuple((a, swap.get(b, b)) for a, b in edges), len(edges) - len(swap)


def check_involution(vertex_colors, degree):
    colors = [color for color in vertex_colors for _ in range(degree)]
    oriented = 0
    worst_error = 0
    good_total = 0
    for edges in pairings(list(range(len(colors)))):
        favorable = 0
        for bits in product([0, 1], repeat=len(edges)):
            directed = tuple((b, a) if rev else (a, b) for (a, b), rev in zip(edges, bits))
            row_counts = Counter((colors[a], colors[b]) for a, b in directed)
            good = all(abs(row_counts[i,j] - row_counts[j,i]) <= 1
                       for i in range(4) for j in range(i))
            changed, missing = reflect(directed, colors)
            assert reflect(changed, colors)[0] == directed
            error = max(abs(x + y - len(edges)) for x,y in zip(cuts(directed, colors), cuts(changed, colors)))
            assert error <= missing
            if good:
                assert missing <= 6
                worst_error = max(error, worst_error)
            favorable += good
            oriented += 1
        assert favorable >= 1
        good_total += favorable
    print('orientations', len(vertex_colors), degree, oriented, good_total, worst_error)


def weighted_pairings(counts, complement):
    """Distinguishable stubs. The first remaining stub chooses its partner."""
    @lru_cache(None)
    def visit(counts):
        if not any(counts):
            return 1
        rem = list(counts)
        i = next(i for i,r in enumerate(rem) if r)
        rem[i] -= 1
        total = 0
        for j, choices in enumerate(rem):
            if choices:
                diff = (i ^ j) ^ (3 if complement else 0)
                weight = (2 if diff & 1 else 1) * (3 if diff & 2 else 1)
                rem[j] -= 1
                total += choices * weight * visit(tuple(rem))
                rem[j] += 1
        return total
    val = visit(tuple(counts))
    visit.cache_clear()
    return val


if __name__ == '__main__':
    check_involution([0,1,2,3], 2)
    check_involution([0,0,1,2,3,3], 1)
    for n in [8,16,32,48,64]:
        a = n // 8
        b = n // 2 - a
        counts = [3*x for x in (a,b,b,a)]
        up = weighted_pairings(counts, False)
        down = weighted_pairings(counts, True)
        print('log_weight_ratio', n, format(log(up)-log(down), '.9f'))
