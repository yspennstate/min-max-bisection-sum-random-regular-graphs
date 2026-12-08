"""Independent integer enumeration of the reservoir differentiation identity."""
from fractions import Fraction
from itertools import combinations
from math import comb, exp, log


def partial_pairs(stubs, r):
    """Generate each partial matching once; unpaired stubs are distinguishable."""
    if r == 0:
        yield ()
        return
    if len(stubs) > 2*r:
        yield from partial_pairs(stubs[1:], r)
    a, rest = stubs[0], stubs[1:]
    for i, b in enumerate(rest):
        for later in partial_pairs(rest[:i]+rest[i+1:], r-1):
            yield ((a,b),)+later


def patterns(pairs, vertices, family):
    return [sum((((s >> vertices[a]) ^ (s >> vertices[b])) & 1) << i
                for i, (a,b) in enumerate(pairs)) for s in family]


def bernstein(r, vertices, family):
    totals = [0]*(r+1)
    matchings = 0
    for pairs in partial_pairs(tuple(range(len(vertices))), r):
        matchings += 1
        choices = set(patterns(pairs, vertices, family))
        for negative in range(1 << r):
            positives = r-negative.bit_count()
            totals[positives] += r-min((negative ^ x).bit_count() for x in choices)
    return [Fraction(v, matchings*comb(r,j)) for j,v in enumerate(totals)]


def direct_class_squares(r, vertices, family):
    stubs = tuple(range(len(vertices)))
    expected = [0]*r
    matchings = 0
    h = len(stubs) - 2*(r-1)
    for pairs in partial_pairs(stubs,r-1):
        matchings += 1
        free = set(stubs).difference(x for edge in pairs for x in edge)
        labels = patterns(pairs, vertices, family)
        for neg in range(1 << (r-1)):
            costs = [(neg ^ x).bit_count() for x in labels]
            minimum = min(costs)
            optimizers = [s for s,c in zip(family,costs) if c==minimum]
            classes = {}
            for stub in free:
                column = tuple((s >> vertices[stub]) & 1 for s in optimizers)
                representative = tuple(b ^ column[0] for b in column)
                classes[representative] = classes.get(representative,0) + 1-2*column[0]
            expected[r-1-neg.bit_count()] += sum(v*v for v in classes.values())
    return [Fraction(r*(total-matchings*comb(r-1,j)*h),matchings*comb(r-1,j)*h*(h-1))
            for j,total in enumerate(expected)]


def finite_temperature():
    # A direct energy log-ratio, tested against the independent tensor-power series.
    family = [s for s in range(1 << 6) if s.bit_count()==3]
    edges = ((0,1),(4,2),(4,3),(1,5),(0,2))
    desired = (1,-1,-1,1,-1)
    beta = 1.3
    from math import tanh
    weights = [exp(beta*sum((-1)**(((s>>a)^(s>>b))&1)==p for (a,b),p in zip(edges,desired)))
               for s in family]
    z = sum(weights)
    largest = 0.
    for a in range(6):
        for b in range(6):
            zpos = zneg = c = 0.
            for s,w in zip(family,weights):
                spin = 1-2*(((s>>a)^(s>>b))&1)
                zpos += w*exp(beta*(spin==1))
                zneg += w*exp(beta*(spin==-1))
                c += spin*w/z
            result = (log(zpos)-log(zneg))/beta
            x = tanh(beta/2)*c
            series = 2/beta * sum(x**k/k for k in range(1,151,2))
            largest = max(largest,abs(result-series))
    assert largest < 1e-12
    print(f"Positive-temperature one-edge log-ratio and odd-power series: 36 pairs, max_error={largest:.3g}.")


def main():
    degrees_cases = ((2,2,2,2),(3,3,1,1),(1,1,1,1,1,1,1,1),(3,2,2,1),(2,2,2,2,2))
    cells = negative = sharp = 0
    for deg in degrees_cases:
        vertices = tuple(i for i,d in enumerate(deg) for _ in range(d))
        n = len(deg)
        balanced = tuple(s for s in range(1<<n) if s.bit_count()==n//2)
        sparse = balanced[:min(4,len(balanced))]
        for family in (balanced,sparse,balanced[:1]):
            m = len(vertices)//2
            for r in range(1,m+1):
                raw = bernstein(r,vertices,family)
                diff = [r*(b-a) for a,b in zip(raw,raw[1:])]
                classes = direct_class_squares(r,vertices,family)
                assert diff == classes, (deg,r,diff,classes)
                floor = Fraction(-r,2*(m-r)+1)
                assert min(diff)>=floor, (deg,r,diff,floor)
                cells += len(diff)
                negative += sum(x<0 for x in diff)
                sharp += sum(x==floor for x in diff)
    print(f"Exact Bernstein derivative coefficients: {cells} matched the independent signed class calculation, {negative} negative, {sharp} attained the finite lower bound.")
    finite_temperature()


if __name__=='__main__':
    main()
