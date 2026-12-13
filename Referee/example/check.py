"""Exact check of the d=5, m=3 smoothing. Run without -O. Only python-flint is required."""
from functools import cache
from itertools import product, combinations
from math import factorial as fac, comb, prod
from flint import fmpq as Q, fmpq_poly as Poly, fmpq_mat as Mat

if not __debug__:
    raise RuntimeError("Run without -O to enable exact checks")
t = Poly([0, 1])


def weight(a):                   # B, X1,...,Xk
    return a[0] + sum(a)


def indices(k, d):
    return (a for a in product(range(d + 1), repeat=k + 1) if sum(a) <= d)


def moment(a, r):
    if weight(a) != 2*r or any(i % 2 for i in a[1:]):
        return 0
    return fac(a[0]) * prod(prod(range(1, i, 2)) for i in a[1:])


def orbit(mats, basis):
    unit = Mat([[int(i == 0)] for i in range(mats[0].nrows())])
    cols = []
    for a in basis:
        v = unit
        for i, M in zip(a, mats):
            v = M**i * v
        cols.append(v.entries())
    return Mat(cols).transpose()


@cache
def quotient(k, r):
    # Full truncated Hankel rank and a separately chosen principal minor.
    full = [a for a in indices(k, 2*r) if weight(a) <= 2*r]
    basis = sorted(indices(k, r), key=weight)
    def gram(rows, y=-1):
        return Mat([[moment(tuple(x+z+(i == y) for i, (x, z) in enumerate(zip(a, b))), r)
                     for a in rows] for b in rows])
    assert gram(full).rank() == len(basis) == comb(k+r+1, r)
    inv = gram(basis).inv()
    M = [inv * gram(basis, y) for y in range(k+1)]
    assert all(x*y == y*x for x, y in combinations(M, 2))
    assert orbit(M, basis) == M[0]**0
    return basis, M


def recurrence(k, r):
    # R = sum of k+1 Gaussian squares. The moment at t^a is E[Z^a R^(r-a/2)].
    def inner(f, g):
        p = f*g
        return sum(p[2*i] * prod(range(1, 2*i, 2)) *
                   prod(k+1+2*j for j in range(r-i)) for i in range(r+1))
    p, norms, beta = [Poly([1])], [], [Q(0)]
    for i in range(r+1):
        assert all(inner(p[i], q) == 0 for q in p[:i])
        norms.append(inner(p[i], p[i]))
        if i:
            beta.append(norms[i] / norms[i-1])
        p.append(t*p[i] - beta[i]*p[i-1])
    return beta


def graph(beta, j):
    # t denotes R only in this function. Lift the simple root j at R=0.
    r = len(beta)-1
    def residual(z):
        a, b = Poly(), Poly([1])
        for i, coeff in enumerate(beta):
            a, b = b, (z-i)*b - coeff*t*a
        return b
    h = Poly([j])
    slope = prod(j-i for i in range(r+1) if i != j)
    for a in range(1, r-j+1):
        h -= (residual(h)[a] / slope) * t**a
    assert residual(h) % (t**(r-j+1)) == 0
    return h


@cache
def split(k, r):
    basis, M = quotient(k, r)
    if not k:
        # At t=1 the companion algebra evaluates on B=0,...,r.
        return Mat([[a**i for i in range(r+1)] for a in range(r+1)]).inv(), []
    beta = recurrence(k, r)
    I, Z = M[0]**0, M[-1]
    R = sum((x*x for x in M[1:-1]), 2*M[0])
    prev, cur, cols, labels, graphs, children = 0*I, I, [], [], [], []
    for j, coeff in enumerate(beta):
        old_basis, old = quotient(k-1, r-j)
        block = cur * orbit(M[:-1], old_basis)
        assert all(x*block == block*y for x,y in zip(M[:-1],old))
        cols.extend(block.transpose().tolist())
        labels.extend([j]*len(old_basis))
        prev, cur = cur, Z*cur - coeff*R*prev
        h = graph(beta, j)
        radial = sum((x*x for x in old[1:]), 2*old[0])
        assert radial**(r-j+1) == 0*radial
        children.append(old + [sum((c * radial**i for i, c in enumerate(h.coeffs())), 0*radial)])
        graphs.append(h)
    assert cur == 0*I
    C = Mat(cols).transpose()
    D = C * Mat([[j*I[a,b] for b in range(len(basis))] for a,j in enumerate(labels)]) * C.inv()
    assert all(D*x == x*D for x in M[:-1])
    assert all(not D[i,j] or weight(a) == weight(b)
               for i,a in enumerate(basis) for j,b in enumerate(basis))
    U = M[:-1] + [Z+D]
    P = orbit(U, basis)
    assert P.det() == 1
    assert all(P[i,j] == I[i,j] or weight(a) < weight(b)
               for i,a in enumerate(basis) for j,b in enumerate(basis))
    values = Mat([row for child in children for row in orbit(child, basis).tolist()])
    W = values * P.inv()
    pos = 0
    for child in children:
        size = child[0].nrows()
        block = Mat(W.tolist()[pos:pos+size])
        assert all(block[a,0] == int(a == 0) for a in range(size))
        assert all(block*x == y*block for x, y in zip(U, child))
        pos += size
    print(f'k={k} r={r} dim={pos}   h_j(R) in ascending coefficients',
          [list(map(str,h.coeffs())) or ['0'] for h in graphs])
    return W.inv(), graphs


def evaluate_tree(k, r, row, e=1, pole=0):
    # Current parameter is t^e. Carry the covector down using H^(-1) W^(-1).
    # Keep a common pole for each path separately. Lift points on the way up.
    basis, _ = quotient(k, r)
    V, graphs = split(k, r)
    # The companion leaf has roots a*t^e (B^i scales by t^(ei), not t^(2ei)).
    scaled = [p*t**(e*(2*r-weight(a) if k else r-a[0])) for p,a in zip(row,basis)]
    pole += (2 if k else 1)*r*e
    new = [sum((p*V[i,j] for i,p in enumerate(scaled) if V[i,j]), Poly())
           for j in range(len(row))]
    if k == 0:
        for a, p in enumerate(new):
            yield [a*t**e], p, pole
        return
    pos = 0
    for j, h in enumerate(graphs):
        size = len(quotient(k-1, r-j)[0])
        for x, p, d in evaluate_tree(k-1, r-j, new[pos:pos+size], e*(2*r+1), pole):
            # Work modulo t^(D+1) for both the point comparison and the limit.
            R = sum((y*y for y in x[1:]), 2*x[0]) % modulus
            z = Poly()
            for c in reversed(h.coeffs()):
                z = (z*R+c) % modulus
            yield [x[0]*t**(2*e)] + [y*t**e for y in x[1:]+[z]], p, d
        pos += size


D = 6*(1+7+7**2)+3*7**3
modulus = t**(D+1)
basis, _ = quotient(3, 3)
points = list(evaluate_tree(3, 3, [Poly([moment(a,3)]) for a in basis]))
assert len(points) == 35 and max(d for _,_,d in points) == D
assert all(len(x) == 4 and p != 0 for x,p,_ in points)
assert all(any((u-v) % modulus != 0 for u,v in zip(x,y))
           for (x,_,_), (y,_,_) in combinations(points,2))
sums = {a: Poly() for a in indices(3,6)}
for x, p, d in points:
    powers = [[y**i % modulus for i in range(7)] for y in x]
    for a in sums:
        q = p * t**(D-d)
        for i, table in zip(a,powers):
            if i:
                q = (q * table[i]) % modulus
        sums[a] += q
for a, total in sums.items():
    b, *v = a
    u = 6-sum(a)
    observed = total * Q(fac(3), fac(u)*prod(map(fac,a)))
    expected = Q(0)
    if b == u and all(i%2 == 0 for i in v):
        expected = Q(fac(3), fac(b)*2**(3-b)*prod(fac(i//2) for i in v))
    assert observed % modulus == expected*t**D, a
assert len(sums) == 210
print('PASS: 35 distinct point jets, 210 sextic coefficients, all negative powers cancel.')
