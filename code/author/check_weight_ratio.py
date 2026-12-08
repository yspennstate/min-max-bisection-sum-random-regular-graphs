"""Independent exact weighted count of labeled simple 2-regular graphs by type."""
from functools import lru_cache
from itertools import combinations, permutations
from math import exp, log, prod, sqrt


DIM = 4
ORIGIN = (0,) * DIM
WEIGHT = (1, 2, 3, 6)


def term(*indices):
    return tuple(indices.count(i) for i in range(DIM))


def determinant(matrix, subset):
    result = 0
    for order in permutations(subset):
        inversions = sum(a > b for a, b in combinations(order, 2))
        result += (-1)**inversions * prod(matrix[i][j] for i, j in zip(subset, order))
    return result


def count_simple(max_counts, reflect):
    # F = det(I-T)^(-1/2) exp(-tr(T)/2 - tr(T^2)/4), T=diag(z)W.
    W = [[WEIGHT[i ^ j ^ (3 if reflect else 0)] for j in range(DIM)] for i in range(DIM)]
    det_poly = {}
    for k in range(DIM+1):
        for subset in combinations(range(DIM), k):
            det_poly[term(*subset)] = (-1)**k * determinant(W, subset)
    trace = {}
    for i in range(DIM):
        trace[term(i)] = W[i][i]
        for j in range(DIM):
            ij = term(i, j)
            trace[ij] = trace.get(ij, 0) + W[i][j]*W[j][i]
    # 2D E(F) = F (-E(D) - D (tr(T)+tr(T²))), with Euler operator E.
    rhs = {v: -sum(v)*a for v, a in det_poly.items()}
    for v, a in det_poly.items():
        for w, b in trace.items():
            vw = tuple(x+y for x, y in zip(v, w))
            rhs[vw] = rhs.get(vw, 0) - a*b
    transitions = [(v, rhs.get(v, 0), det_poly.get(v, 0)) for v in set(rhs) | set(det_poly)
                   if v != ORIGIN and (rhs.get(v) or det_poly.get(v))]

    @lru_cache(None)
    def visit(c):
        n = sum(c)
        if n == 0:
            return 1
        val = 0
        for v, r, a in transitions:
            coeff = r - 2*(n-sum(v))*a
            if not coeff or any(x < y for x,y in zip(c, v)):
                continue
            prev = tuple(x-y for x,y in zip(c, v))
            falling = prod(t for x,y in zip(c, v) for t in range(x-y+1, x+1))
            val += coeff*falling*visit(prev)
        result, rem = divmod(val, 2*n)
        assert rem == 0 and result >= 0
        return result

    vals = [visit(c) for c in max_counts]
    visit.cache_clear()
    return vals


def predicted(d):
    # The symmetric scaling has two unknowns u,v with
    # 7u²+5uv=p and 7v²+5uv=q. K on odd functions is 2 by 2.
    p, q = 1/8, 3/8
    t = (-5*(q-p)+sqrt((5*(q-p))**2+196*p*q))/(14*q)
    v2 = q/(7+5*t)
    u2, uv = t*t*v2, t*v2
    trace = -5*(u2/p+v2/q)
    det = (25*u2*v2-uv*uv)/(p*q)
    config_log = .5*log((1-trace+det)/(1+trace+det))
    return config_log, config_log-(d-1)*trace


if __name__ == '__main__':
    sizes = [8, 16, 24, 32, 40]
    counts = [(n//8, 3*n//8, 3*n//8, n//8) for n in sizes]
    # Three labeled vertices support one triangle and four support three cycles.
    for refl in [False, True]:
        w = WEIGHT[3 if refl else 0]
        assert count_simple([(3,0,0,0),(4,0,0,0)], refl) == [w**3, 3*w**4]
    up, down = (count_simple(counts, refl) for refl in [False, True])
    conf, simple = predicted(2)
    print('predicted config and simple log ratios', conf, simple)
    for n, a, b in zip(sizes, up, down):
        print(n, 'exact simple log ratio', format(log(a)-log(b), '.9f'))
