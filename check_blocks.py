"""Small exact checks for Proof.md, using Python's standard library only."""

from collections import defaultdict
from fractions import Fraction as F
from math import comb, factorial, prod


def length(d, m):
    return comb(d + m, m) + (comb(d + m - 1, m - 1) if m else 0)


def weights(d, m, w):
    """w=1 for homogeneous, w=2 for weighted."""
    L = m + F(d, 2)
    k = m // w
    if w == 1:
        return [F(0)] * (k + 1), [F(0)] + [
            j * (2 * L - j + 1) / (4 * (L - j) * (L - j + 1))
            for j in range(1, m + 1)
        ]
    diag = [
        ((j + 1) ** 2 / (L - 2 * j - 1) - j**2 / (L - 2 * j + 1)) / 2
        if 2 * j + 1 <= m else F(0)
        for j in range(k + 1)
    ]
    off = [F(0)] + [
        j**2 * (L - j + 1) ** 2
        / (4 * (L - 2 * j) * (L - 2 * j + 1) ** 2 * (L - 2 * j + 2))
        for j in range(1, k + 1)
    ]
    return diag, off


def normal(a):
    return prod(range(1, a, 2)) if a % 2 == 0 else 0


def check_moments(d, m, w):
    a, b = weights(d, m, w)
    k = m // w
    assert all(x > 0 for x in b[1:])
    assert sum(length(d, m - w * j) for j in range(k + 1)) == (
        length(d + 1, m) if w == 1 else comb(d + m + 1, m)
    )
    v = [F(1)] + [F(0)] * k
    for n in range(2 * m // w + 1):
        h = n * w // 2
        factor = prod(d + 2 * (m - t) for t in range(1, h + 1))
        assert v[0] * factor == (normal(n) if w == 1 else factorial(n))
        v = [
            a[j] * v[j] + (v[j - 1] if j else 0)
            + (b[j + 1] * v[j + 1] if j < k else 0)
            for j in range(k + 1)
        ]


def check_coefficients(d, m):
    """Test the homogeneous pairing (10) on each potentially nonzero test."""
    def compositions(n, size):
        if size == 1:
            yield (n,)
        else:
            for j in range(n + 1):
                for tail in compositions(n - j, size - 1):
                    yield (j,) + tail

    for n in range(m + 1):
        for h in compositions(m - n, d):
            c = F(factorial(m), factorial(n) * 2**sum(h)
                  * prod(factorial(i) for i in h))
            exact = c * factorial(n)**2 * prod(factorial(2 * i) for i in h)
            predicted = factorial(m) * factorial(n) * prod(normal(2 * i) for i in h)
            assert exact == predicted


def rank(cols):
    """Column elimination over the rationals."""
    basis = {}
    for v in cols:
        v = dict(v)
        while v:
            pivot = min(v)
            factor = v[pivot]
            if pivot not in basis:
                basis[pivot] = {x: y / factor for x, y in v.items()}
                break
            for x, y in basis[pivot].items():
                z = v.get(x, 0) - y * factor
                if z:
                    v[x] = z
                else:
                    v.pop(x, None)
    return len(basis)


def check_blocks(m, w):
    """D=1. Build every block map directly in C[X]/(X^(2r+1))."""
    a, b = weights(1, m, w)
    sizes = [2 * (m - w * j) + 1 for j in range(len(a))]
    unit = lambda j: {(j, 0): F(1)}
    loc = [j + 1 for j in range(len(a))]

    def X(v):
        return {(j, h + 1): x for (j, h), x in v.items() if h + 1 < sizes[j]}

    def Y(v, eps=1, shift=0):
        out = defaultdict(F)
        for (j, h), x in v.items():
            out[j, h] += (eps * loc[j] - shift) * x
            if h + 2 < sizes[j]:
                out[j, h + 2] += a[j] * x
            if j + 1 < len(a) and h < sizes[j + 1]:
                out[j + 1, h] += x
            if j:
                out[j - 1, h + 2 * w] += b[j] * x
        return {p: x for p, x in out.items() if x}

    for eps in (0, 1):
        columns = []
        ypow = unit(0)
        for j, size in enumerate(sizes):
            v = ypow
            for h in range(size):
                assert Y(X(v), eps) == X(Y(v, eps))
                columns.append(v)
                v = X(v)
            ypow = Y(ypow, eps)
        assert rank(columns) == sum(sizes)

    # Special fiber moment test, including grades beyond the socle.
    v = unit(0)
    for n in range(2 * m + 3):
        u = v
        for h in range(2 * m + 3):
            got = u.get((0, 2 * m), 0) * normal(2 * m)
            want = normal(h) * (normal(n) if w == 1 else factorial(n))
            assert got == (want if h + w * n == 2 * m else 0)
            u = X(u)
        v = Y(v, 0)

    # Nonzero fiber. Kill other generalized eigenspaces by CRT factors.
    columns = []
    for j, size in enumerate(sizes):
        u = unit(j)
        for i, k in enumerate(sizes):
            if i != j:
                for _ in range(k):
                    u = Y(u, 1, loc[i])
        v = u
        for _ in range(size):
            columns.append(u)
            u = X(u)
            v = Y(v, 1, loc[j])
        assert not u and not v
    assert rank(columns) == sum(sizes)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    for d in (1, 2, 3, 4, 11):
        for m in range(13):
            for w in (1, 2):
                check_moments(d, m, w)
    print("130 exact moment and length tests passed for D in {1,2,3,4,11}, m=0..12")
    for d in range(1, 6):
        for m in range(7):
            check_coefficients(d, m)
    print("35 homogeneous coefficient tests passed for D=1..5, m=0..6")
    for m in range(6):
        for w in (1, 2):
            check_blocks(m, w)
    print("12 full matrix checks passed for D=1, m=0..5, both constructions")
