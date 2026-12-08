"""Exact labeled-cycle enumeration and exhaustive cut checks."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import factorial, prod, sqrt, log, pi, gamma, exp


def partitions(n, lo=3):
    if n == 0:
        yield ()
        return
    for first in range(lo, n+1):
        for tail in partitions(n-first, first):
            yield (first,) + tail


def cycle_extrema(parts):
    mask = 1
    for length in parts:
        mask |= mask << length
    n = sum(parts)
    return (0 if mask & (1 << (n//2)) else 2), n - sum(j % 2 for j in parts)


def brute(parts):
    edges = []
    start = 0
    for length in parts:
        edges += [(start+i, start+(i+1) % length) for i in range(length)]
        start += length
    values = []
    for group in combinations(range(start), start//2):
        left = set(group)
        values.append(sum((a in left) != (b in left) for a,b in edges))
    return min(values), max(values)


def labeled_count(n, parts):
    return factorial(n) // prod((2*j)**mult * factorial(mult)
                                 for j,mult in Counter(parts).items())


def exact(n):
    total = min_zero = overshoot = deficit = odd_total = checked = 0
    for parts in partitions(n):
        low, high = cycle_extrema(parts)
        if n <= 14:
            assert (low, high) == brute(parts)
            checked += 1
        count = labeled_count(n, parts)
        odd_total += (n-high) * count
        total += count
        min_zero += (low == 0) * count
        overshoot += (low + high > n) * count
        deficit += (n-low-high) * count
    assert deficit == odd_total - 2*(total-min_zero)
    return total, min_zero, overshoot, checked


def coefficient_checks(sizes):
    """a_n = [z^n] F(z,1); e_k = [z^(2k)] F(z,0). Log derivatives yield linear recurrences."""
    highest = max(sizes)
    a = [1.,0.,0.]
    for n in range(3,highest+1):
        a.append(((n-1)*a[n-1]+0.5*a[n-3])/n)
    e = [1.,0.]
    for k in range(2,highest//2+1):
        e.append(((k-1)*e[k-1]+0.25*e[k-2])/k)
    const = exp(.5) * 2**.75 * sqrt(pi) / gamma(.25)
    for n in sizes:
        all_even = e[n//2] / a[n]
        first_moment = a[n//2]**2 / a[n]
        print('coefficients', n, format(n**.25 * all_even, '.9f'),
              format(const, '.9f'), format(sqrt(n)*first_moment, '.9f'))


if __name__ == '__main__':
    for n in [6,8,10,12,14,20,30,40,50]:
        total, zero, over, checked = exact(n)
        print('enumeration', n, total, Fraction(zero,total), Fraction(over,total), checked)
    coefficient_checks([100,1000,10000,100000])
