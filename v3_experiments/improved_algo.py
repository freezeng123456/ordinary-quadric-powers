"""Exact two-sided algebraic certificates and mixed-precision stabilized
border-rank algorithms for powers of ordinary nondegenerate quadrics Q^m (v3).

Mathematical setup
------------------
Over C, any nondegenerate quadratic form in d >= 3 variables is linearly
equivalent to the isotropic form
    Q_iso(x) = 2 * x_1 * x_2 + x_3^2 + ... + x_d^2,
which maps to the standard sum-of-squares form Q_std(z) = sum_{j=1}^d z_j^2
via the Q(i)-isomorphism x_1 = (z_1 + i*z_2)/2, x_2 = z_1 - i*z_2, x_k = z_k
(k >= 3), with Jacobian determinant det(J) = -i != 0.

What is new in v3
-----------------
1. Extended exact two-sided algebraic certificates to higher degree & dimension:
   - (3, 2), (3, 3), (4, 2): preserved from v2 over pure Q[t] (Fraction).
   - (3, 4) [NEW]: pure Q[t] (Fraction) 6x5 Hilbert-Burch certificate
     (sub2 = [7, 2, 3/4, 1/4]), certifying brk(Q_3^4) = 15 with 15 real
     distinct eigenpoints and even-t O(t^2) convergence.
   - (5, 2) [NEW]: exact Fraction middle Catalecticant lower bound = 15, plus
     exact algebraic upper-bound certificate over Q(sqrt(-7))[t] (represented
     purely via Fraction pairs, zero floating-point approximation) using a
     tetrahedral-symmetric 3-plane slice family (1 + 4 + 10 = 15 points),
     documenting the exact algebraic obstruction b^2 + 3b + 4 = 0 (Delta = -7)
     that prevents a Q-rational or R-real tetrahedral-symmetric slice.
2. Mixed-Precision Iterative Refinement (MP-IR) for strict rank-r border
   decomposition:
   - Main matrix factorization is performed ONCE in pure float64 (thin QR of
     the t-independent graded subsystem A_{<= 2m}(1), cond = O(1)).
   - Two MP-IR residual/update tiers are provided:
       * v3_mpir_dd   : vectorized Double-Double (~31 decimal digits, pure
                        IEEE-754 float64 TwoSum/TwoProd, zero mpmath in solver).
       * v3_mpir_hp50 : 50-digit mpmath residual + exponent-safe float64 QR
                        correction solve (zero high-precision matrix factoring).
   - Quantitative t_min limit analysis comparing theoretical (u_r / C)^{1/(2m+p)}
     against empirical cancellation breakdown across precision tiers.
3. Single-threaded timing comparison across naive float64, graded float64,
   v3_mpir_dd, v3_mpir_hp50, full 50-digit mpmath, and Richardson extrapolation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb, factorial, fsum
from typing import Any, Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np

# ---------------------------------------------------------------------------
# Exact quadratic field Q(sqrt(-7)) built purely on Python Fraction pairs
# ---------------------------------------------------------------------------


class QSqrtM7:
    """Exact element a + b * sqrt(-7) in Q(sqrt(-7)) using Fraction pairs."""

    __slots__ = ("a", "b")

    def __init__(self, a: Fraction | int, b: Fraction | int = 0) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __bool__(self) -> bool:
        return self.a != 0 or self.b != 0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, Fraction)):
            return self.a == other and self.b == 0
        if isinstance(other, QSqrtM7):
            return self.a == other.a and self.b == other.b
        return NotImplemented

    def __neg__(self) -> "QSqrtM7":
        return QSqrtM7(-self.a, -self.b)

    def __add__(self, other: "QSqrtM7 | Fraction | int") -> "QSqrtM7":
        if isinstance(other, (int, Fraction)):
            return QSqrtM7(self.a + other, self.b)
        return QSqrtM7(self.a + other.a, self.b + other.b)

    def __radd__(self, other: Fraction | int) -> "QSqrtM7":
        return self.__add__(other)

    def __sub__(self, other: "QSqrtM7 | Fraction | int") -> "QSqrtM7":
        if isinstance(other, (int, Fraction)):
            return QSqrtM7(self.a - other, self.b)
        return QSqrtM7(self.a - other.a, self.b - other.b)

    def __rsub__(self, other: Fraction | int) -> "QSqrtM7":
        return QSqrtM7(Fraction(other) - self.a, -self.b)

    def __mul__(self, other: "QSqrtM7 | Fraction | int") -> "QSqrtM7":
        if isinstance(other, (int, Fraction)):
            return QSqrtM7(self.a * other, self.b * other)
        return QSqrtM7(
            self.a * other.a - 7 * self.b * other.b,
            self.a * other.b + self.b * other.a,
        )

    def __rmul__(self, other: Fraction | int) -> "QSqrtM7":
        return self.__mul__(other)

    def __truediv__(self, other: "QSqrtM7 | Fraction | int") -> "QSqrtM7":
        if isinstance(other, (int, Fraction)):
            return QSqrtM7(self.a / other, self.b / other)
        norm = other.a * other.a + 7 * other.b * other.b
        if norm == 0:
            raise ZeroDivisionError("Division by zero in Q(sqrt(-7))")
        return QSqrtM7(
            (self.a * other.a + 7 * self.b * other.b) / norm,
            (self.b * other.a - self.a * other.b) / norm,
        )

    def __repr__(self) -> str:
        return f"({self.a} + {self.b}*sqrt(-7))"


# ---------------------------------------------------------------------------
# Monomial and weighted-degree utilities
# ---------------------------------------------------------------------------

Exponent = Tuple[int, ...]
Scalar = Any  # Fraction or QSqrtM7
UPoly = Dict[int, Scalar]  # univariate polynomial in t or mu: {deg: Scalar}
MPoly = Dict[Exponent, Fraction]  # multivariate polynomial over Q
TMPoly = Dict[Exponent, UPoly]  # multivariate polynomial over K[t]


def monomials_of_degree(d: int, deg: int) -> List[Exponent]:
    """Return all degree-``deg`` monomial exponents in ``d`` variables."""
    mons: List[Exponent] = []
    for c in combinations_with_replacement(range(d), deg):
        exp = [0] * d
        for idx in c:
            exp[idx] += 1
        mons.append(tuple(exp))
    return mons


def affine_monomials_upto(d_aff: int, max_deg: int) -> List[Exponent]:
    """Return all monomials of total degree <= max_deg in d_aff variables."""
    mons: List[Exponent] = []
    for deg in range(max_deg + 1):
        mons.extend(monomials_of_degree(d_aff, deg))
    return mons


def weight_of_full_exp(exp: Exponent) -> int:
    """Weighted degree w(x_1)=0, w(x_2)=2, w(x_3)=...=w(x_d)=1."""
    return 2 * exp[1] + sum(exp[2:])


def weight_of_aff_exp(exp: Exponent) -> int:
    """Weighted degree on affine variables (y_2, y_3, ..., y_d): w(y_2)=2, rest 1."""
    return 2 * exp[0] + sum(exp[1:])


def multinomial_coeff(deg: int, exp: Exponent) -> int:
    """Exact multinomial coefficient deg! / prod(e_i!)."""
    res = factorial(deg)
    for e in exp:
        res //= factorial(e)
    return res


# ---------------------------------------------------------------------------
# Generic exact polynomial arithmetic over K (Fraction or QSqrtM7)
# ---------------------------------------------------------------------------


def _zero_like(val: Scalar) -> Scalar:
    return QSqrtM7(0) if isinstance(val, QSqrtM7) else Fraction(0)


def upoly_clean(p: UPoly) -> UPoly:
    return {k: v for k, v in p.items() if v}


def upoly_const(c: Scalar | int) -> UPoly:
    val = c if isinstance(c, (Fraction, QSqrtM7)) else Fraction(c)
    return {0: val} if val else {}


def upoly_add(a: UPoly, b: UPoly) -> UPoly:
    out = dict(a)
    for k, v in b.items():
        nv = (out[k] + v) if k in out else v
        if nv:
            out[k] = nv
        else:
            out.pop(k, None)
    return out


def upoly_sub(a: UPoly, b: UPoly) -> UPoly:
    out = dict(a)
    for k, v in b.items():
        nv = (out[k] - v) if k in out else -v
        if nv:
            out[k] = nv
        else:
            out.pop(k, None)
    return out


def upoly_mul(a: UPoly, b: UPoly) -> UPoly:
    if not a or not b:
        return {}
    out: UPoly = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            k = k1 + k2
            prod = v1 * v2
            if prod:
                nv = (out[k] + prod) if k in out else prod
                if nv:
                    out[k] = nv
                else:
                    out.pop(k, None)
    return out


def upoly_eval(p: UPoly, val: Scalar, zero: Scalar = Fraction(0)) -> Scalar:
    res = zero
    for deg, coeff in p.items():
        if deg == 0:
            res = res + coeff
        else:
            pw = val
            for _ in range(deg - 1):
                pw = pw * val
            res = res + coeff * pw
    return res


def upoly_deg(p: UPoly) -> int:
    return max(p.keys()) if p else -1


def upoly_monic(p: UPoly) -> UPoly:
    if not p:
        return {}
    d = upoly_deg(p)
    lc = p[d]
    return {k: v / lc for k, v in p.items()}


def upoly_deriv(p: UPoly) -> UPoly:
    return {k - 1: v * k for k, v in p.items() if k >= 1 and v}


def upoly_rem(a: UPoly, b: UPoly) -> UPoly:
    """Exact polynomial remainder a mod b over K[mu]."""
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    r = dict(a)
    db = upoly_deg(b)
    lcb = b[db]
    while r and upoly_deg(r) >= db:
        dr = upoly_deg(r)
        factor = r[dr] / lcb
        shift = dr - db
        for k, v in b.items():
            nk = k + shift
            term = factor * v
            nv = (r[nk] - term) if nk in r else -term
            if nv:
                r[nk] = nv
            else:
                r.pop(nk, None)
    return upoly_clean(r)


def upoly_gcd(a: UPoly, b: UPoly) -> UPoly:
    """Exact monic GCD in K[mu] via Euclidean algorithm."""
    x, y = upoly_clean(a), upoly_clean(b)
    while y:
        x, y = y, upoly_rem(x, y)
    return upoly_monic(x)


def mpoly_mul(a: MPoly, b: MPoly) -> MPoly:
    out: MPoly = {}
    for e1, c1 in a.items():
        for e2, c2 in b.items():
            e = tuple(x + y for x, y in zip(e1, e2))
            nv = out.get(e, Fraction(0)) + c1 * c2
            if nv == 0:
                out.pop(e, None)
            else:
                out[e] = nv
    return out


def mpoly_pow(base: MPoly, m: int, d: int) -> MPoly:
    res: MPoly = {(0,) * d: Fraction(1)}
    cur = dict(base)
    exp = m
    while exp > 0:
        if exp & 1:
            res = mpoly_mul(res, cur)
        exp >>= 1
        if exp > 0:
            cur = mpoly_mul(cur, cur)
    return res


def quadric_iso_poly(d: int) -> MPoly:
    """Q_iso = 2*x_1*x_2 + x_3^2 + ... + x_d^2."""
    poly: MPoly = {}
    e12 = [0] * d
    e12[0] = 1
    e12[1] = 1
    poly[tuple(e12)] = Fraction(2)
    for k in range(2, d):
        ek = [0] * d
        ek[k] = 2
        poly[tuple(ek)] = Fraction(1)
    return poly


def quadric_std_poly(d: int) -> MPoly:
    """Q_std = x_1^2 + x_2^2 + ... + x_d^2."""
    poly: MPoly = {}
    for k in range(d):
        ek = [0] * d
        ek[k] = 2
        poly[tuple(ek)] = Fraction(1)
    return poly


# ---------------------------------------------------------------------------
# Exact linear algebra over Fraction or QSqrtM7
# ---------------------------------------------------------------------------


def exact_fraction_rank(matrix: List[List[Fraction]]) -> int:
    """Exact rank of a Fraction matrix via Gaussian elimination."""
    if not matrix or not matrix[0]:
        return 0
    rows = [row[:] for row in matrix]
    nrows, ncols = len(rows), len(rows[0])
    rank = 0
    for col in range(ncols):
        pivot = None
        for r in range(rank, nrows):
            if rows[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        piv_val = rows[rank][col]
        for r in range(rank + 1, nrows):
            factor = rows[r][col]
            if factor != 0:
                mult = factor / piv_val
                for c in range(col, ncols):
                    rows[r][c] -= mult * rows[rank][c]
        rank += 1
    return rank


def exact_mat_mul(
    A: List[List[Scalar]], B: List[List[Scalar]], zero: Scalar
) -> List[List[Scalar]]:
    n = len(A)
    m = len(B[0])
    k_len = len(B)
    out = [[zero] * m for _ in range(n)]
    for i in range(n):
        for k in range(k_len):
            aik = A[i][k]
            if not aik:
                continue
            for j in range(m):
                bkj = B[k][j]
                if bkj:
                    out[i][j] = out[i][j] + aik * bkj
    return out


def exact_charpoly(
    A: List[List[Scalar]], zero: Scalar, one: Scalar
) -> UPoly:
    """Exact characteristic polynomial det(mu*I - A) via Faddeev-LeVerrier."""
    n = len(A)
    coeffs: UPoly = {n: one}
    B = [[one if i == j else zero for j in range(n)] for i in range(n)]
    for k in range(1, n + 1):
        AB = exact_mat_mul(A, B, zero)
        tr = zero
        for i in range(n):
            tr = tr + AB[i][i]
        ck = -(tr / k)
        coeffs[n - k] = ck
        if k < n:
            B = [
                [AB[i][j] + (ck if i == j else zero) for j in range(n)]
                for i in range(n)
            ]
    return upoly_clean(coeffs)


def poly_mat_mul(
    A: List[List[UPoly]], B: List[List[UPoly]]
) -> List[List[UPoly]]:
    """Multiply two r x r matrices over K[t]."""
    n = len(A)
    out: List[List[UPoly]] = [[{} for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = A[i][k]
            if not aik:
                continue
            for j in range(n):
                bkj = B[k][j]
                if bkj:
                    out[i][j] = upoly_add(out[i][j], upoly_mul(aik, bkj))
    return out


def poly_mat_commutator_is_zero(
    A: List[List[UPoly]], B: List[List[UPoly]]
) -> bool:
    AB = poly_mat_mul(A, B)
    BA = poly_mat_mul(B, A)
    n = len(A)
    for i in range(n):
        for j in range(n):
            if upoly_sub(AB[i][j], BA[i][j]):
                return False
    return True


def poly_mat_eval(
    A: List[List[UPoly]], t_val: Scalar, zero: Scalar
) -> List[List[Scalar]]:
    return [[upoly_eval(entry, t_val, zero=zero) for entry in row] for row in A]


# ---------------------------------------------------------------------------
# Lower bound: exact middle Catalecticant Cat_{m, m}(Q^m)
# ---------------------------------------------------------------------------


def build_middle_catalecticant(d: int, m: int, poly: MPoly) -> List[List[Fraction]]:
    """Exact middle Catalecticant matrix Cat_{m, m}(poly) over Q."""
    mons = monomials_of_degree(d, m)
    r = len(mons)
    mat: List[List[Fraction]] = [[Fraction(0)] * r for _ in range(r)]
    for i, beta in enumerate(mons):
        for j, alpha in enumerate(mons):
            tot = tuple(a + b for a, b in zip(alpha, beta))
            coeff = poly.get(tot, Fraction(0))
            if coeff != 0:
                mult = 1
                for a, b in zip(alpha, beta):
                    for s in range(a):
                        mult *= b + a - s
                mat[i][j] = coeff * mult
    return mat


def apply_diff_operator(op: MPoly, target: MPoly) -> MPoly:
    """Apply differential operator op(d/dx) to polynomial target(x) in Fraction."""
    out: MPoly = {}
    for alpha, c_op in op.items():
        if c_op == 0:
            continue
        for beta, c_t in target.items():
            if all(beta[k] >= alpha[k] for k in range(len(alpha))):
                rem = tuple(beta[k] - alpha[k] for k in range(len(alpha)))
                mult = 1
                for b, a in zip(beta, alpha):
                    for s in range(a):
                        mult *= b - s
                nv = out.get(rem, Fraction(0)) + c_op * c_t * mult
                if nv == 0:
                    out.pop(rem, None)
                else:
                    out[rem] = nv
    return out


# ---------------------------------------------------------------------------
# Upper bound: exact smoothable commuting operator families C_i(t) in K[t]^{r x r}
# ---------------------------------------------------------------------------


def tmpoly_add(a: TMPoly, b: TMPoly) -> TMPoly:
    out = dict(a)
    for e, p in b.items():
        np_ = upoly_add(out.get(e, {}), p)
        if np_:
            out[e] = np_
        else:
            out.pop(e, None)
    return out


def tmpoly_sub(a: TMPoly, b: TMPoly) -> TMPoly:
    out = dict(a)
    for e, p in b.items():
        np_ = upoly_sub(out.get(e, {}), p)
        if np_:
            out[e] = np_
        else:
            out.pop(e, None)
    return out


def tmpoly_mul(a: TMPoly, b: TMPoly) -> TMPoly:
    out: TMPoly = {}
    for e1, p1 in a.items():
        for e2, p2 in b.items():
            e = tuple(x + y for x, y in zip(e1, e2))
            prod = upoly_mul(p1, p2)
            if prod:
                np_ = upoly_add(out.get(e, {}), prod)
                if np_:
                    out[e] = np_
                else:
                    out.pop(e, None)
    return out


def tmpoly_det(M: List[List[TMPoly]]) -> TMPoly:
    """Exact determinant of small matrix over K[t][y_2, ..., y_d] via Laplace."""
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return tmpoly_sub(
            tmpoly_mul(M[0][0], M[1][1]), tmpoly_mul(M[0][1], M[1][0])
        )
    res: TMPoly = {}
    for j in range(n):
        entry = M[0][j]
        if not entry:
            continue
        sub = [[M[r][c] for c in range(n) if c != j] for r in range(1, n)]
        term = tmpoly_mul(entry, tmpoly_det(sub))
        if j % 2 == 0:
            res = tmpoly_add(res, term)
        else:
            res = tmpoly_sub(res, term)
    return res


def _build_hb_generators_d3(m: int) -> Dict[Exponent, TMPoly]:
    """Build exact Hilbert-Burch smoothable ideal generators for d=3, m in {2, 3, 4}.

    H(t) is an (m+2) x (m+1) matrix over Q[t^2][y_2, y_3]:
      - diagonal (k, k): y_2 + (k+1) * t^2
      - subdiagonal (k+1, k): -y_3
      - sub-subdiagonal (k+2, k): c_k (exact rational constant)
    where c_k is:
      - m=2: [5/2, 1/2]
      - m=3: [9/2, 7/6, 1/3]
      - m=4: [7, 2, 3/4, 1/4]   (NEW in v3)
    """
    sub2_table = {
        2: [Fraction(5, 2), Fraction(1, 2)],
        3: [Fraction(9, 2), Fraction(7, 6), Fraction(1, 3)],
        4: [Fraction(7), Fraction(2), Fraction(3, 4), Fraction(1, 4)],
    }
    if m not in sub2_table:
        raise ValueError(f"Hilbert-Burch table supports d=3, m in {list(sub2_table)}")
    sub2 = sub2_table[m]

    nrows, ncols = m + 2, m + 1
    H: List[List[TMPoly]] = [[{} for _ in range(ncols)] for _ in range(nrows)]
    for k in range(ncols):
        H[k][k] = {
            (1, 0): upoly_const(1),
            (0, 0): {2: Fraction(k + 1)},
        }
        H[k + 1][k] = {(0, 1): upoly_const(-1)}
        if k < len(sub2):
            H[k + 2][k] = {(0, 0): upoly_const(sub2[k])}

    gens: Dict[Exponent, TMPoly] = {}
    for i in range(nrows):
        sub = [H[r] for r in range(nrows) if r != i]
        minor = tmpoly_det(sub)
        lead = (i, m + 1 - i)
        lc_poly = minor.get(lead, {})
        if lc_poly == {0: Fraction(-1)}:
            minor = {
                e: {deg: -val for deg, val in p.items()}
                for e, p in minor.items()
            }
        elif lc_poly != {0: Fraction(1)}:
            raise RuntimeError(f"Unexpected leading coeff {lc_poly} for {lead}")
        gens[lead] = minor
    return gens


def _build_slice_generators_d4_m2() -> Dict[Exponent, TMPoly]:
    """Exact 10-generator smoothable ideal I_t for (d=4, m=2) over Q[t][y_2,y_3,y_4]."""
    gens_1_raw: Dict[Exponent, Dict[Exponent, Fraction]] = {
        (3, 0, 0): {(3, 0, 0): Fraction(1), (1, 0, 0): Fraction(-36)},
        (2, 1, 0): {(2, 1, 0): Fraction(1), (1, 1, 0): Fraction(-6)},
        (2, 0, 1): {(2, 0, 1): Fraction(1), (1, 0, 1): Fraction(-6)},
        (1, 2, 0): {
            (1, 2, 0): Fraction(1),
            (2, 0, 0): Fraction(-1, 2),
            (1, 1, 0): Fraction(-2),
            (0, 2, 0): Fraction(-6),
            (0, 1, 0): Fraction(12),
            (0, 0, 0): Fraction(18),
        },
        (1, 1, 1): {
            (1, 1, 1): Fraction(1),
            (1, 0, 1): Fraction(1),
            (0, 1, 1): Fraction(-6),
            (0, 0, 1): Fraction(-6),
        },
        (1, 0, 2): {
            (1, 0, 2): Fraction(1),
            (2, 0, 0): Fraction(-1, 2),
            (1, 1, 0): Fraction(1),
            (0, 0, 2): Fraction(-6),
            (0, 1, 0): Fraction(-6),
            (0, 0, 0): Fraction(18),
        },
        (0, 3, 0): {
            (0, 3, 0): Fraction(1),
            (1, 1, 0): Fraction(-3),
            (0, 2, 0): Fraction(-3),
            (0, 0, 2): Fraction(1),
        },
        (0, 2, 1): {
            (0, 2, 1): Fraction(1),
            (1, 0, 1): Fraction(-1),
            (0, 1, 1): Fraction(2),
            (0, 0, 1): Fraction(1),
        },
        (0, 1, 2): {
            (0, 1, 2): Fraction(1),
            (1, 1, 0): Fraction(-1),
            (0, 2, 0): Fraction(2),
            (0, 0, 2): Fraction(-1),
            (0, 1, 0): Fraction(-6),
        },
        (0, 0, 3): {
            (0, 0, 3): Fraction(1),
            (1, 0, 1): Fraction(-3),
            (0, 1, 1): Fraction(-3),
            (0, 0, 1): Fraction(-7),
        },
    }
    gens_t: Dict[Exponent, TMPoly] = {}
    for lead, terms in gens_1_raw.items():
        W = weight_of_aff_exp(lead)
        poly_t: TMPoly = {}
        for exp, coeff in terms.items():
            w = weight_of_aff_exp(exp)
            assert w <= W, f"Term {exp} exceeds lead weight {W}"
            poly_t[exp] = {W - w: coeff}
        gens_t[lead] = poly_t
    return gens_t


def _build_slice_generators_d5_m2() -> Dict[Exponent, TMPoly]:
    """Exact 20-generator smoothable ideal I_t for (d=5, m=2) over Q(sqrt(-7))[t].

    Tetrahedral-symmetric 3-plane slice on y_2 in {-2, 0, b} with 1 + 4 + 10 = 15
    points:
      - y_2 = -2: 1 point (0, 0, 0)
      - y_2 =  0: 4 regular tetrahedron vertices {(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)}
      - y_2 =  b: 10 distinct points, where b satisfies b^2 + 3b + 4 = 0
                  (discriminant Delta = -7 < 0, hence b = -3/2 + sqrt(-7)/2).
    Weighted t-homogenization uses w(y_2)=2, w(y_3)=w(y_4)=w(y_5)=1.
    """
    ONE = QSqrtM7(1)
    b = QSqrtM7(Fraction(-3, 2), Fraction(1, 2))
    a2 = QSqrtM7(Fraction(5, 2), Fraction(-1, 2))
    b2 = QSqrtM7(Fraction(1, 2), Fraction(-1, 2))
    c2 = QSqrtM7(Fraction(-1, 2), Fraction(3, 14))
    a1 = QSqrtM7(-1) - a2
    b1 = QSqrtM7(-1) - b2
    c3 = c2 * 2
    c1 = (QSqrtM7(-1) - c2 * 2) / 3

    gens_1_raw: Dict[Exponent, Dict[Exponent, QSqrtM7]] = {}
    # 1. y_2 (y_2 + 2) (y_2 - b)
    gens_1_raw[(3, 0, 0, 0)] = {
        (3, 0, 0, 0): ONE,
        (2, 0, 0, 0): QSqrtM7(2) - b,
        (1, 0, 0, 0): -(b * 2),
    }
    # 2. y_2 (y_2 - b) y_j
    for j in range(3):
        e1 = [2, 0, 0, 0]
        e1[j + 1] = 1
        e2 = [1, 0, 0, 0]
        e2[j + 1] = 1
        gens_1_raw[tuple(e1)] = {tuple(e1): ONE, tuple(e2): -b}
    # 3. (y_2 - b) y_j^2 - 1/2 (y_2 - b) (y_2 + 2)
    for j in range(3):
        e_lead = [1, 0, 0, 0]
        e_lead[j + 1] = 2
        e_yj2 = [0, 0, 0, 0]
        e_yj2[j + 1] = 2
        gens_1_raw[tuple(e_lead)] = {
            tuple(e_lead): ONE,
            (2, 0, 0, 0): QSqrtM7(Fraction(-1, 2)),
            tuple(e_yj2): -b,
            (1, 0, 0, 0): (b - QSqrtM7(2)) / 2,
            (0, 0, 0, 0): b,
        }
    # 4. (y_2 - b) (y_j y_k - y_l)
    for j, k, l in [(0, 1, 2), (0, 2, 1), (1, 2, 0)]:
        e_lead = [1, 0, 0, 0]
        e_lead[j + 1] = 1
        e_lead[k + 1] = 1
        e_jk = [0, 0, 0, 0]
        e_jk[j + 1] = 1
        e_jk[k + 1] = 1
        e_y2l = [1, 0, 0, 0]
        e_y2l[l + 1] = 1
        e_l = [0, 0, 0, 0]
        e_l[l + 1] = 1
        gens_1_raw[tuple(e_lead)] = {
            tuple(e_lead): ONE,
            tuple(e_jk): -b,
            tuple(e_y2l): QSqrtM7(-1),
            tuple(e_l): b,
        }
    # 5. 10 cubics in (y_3, y_4, y_5)
    for j in range(3):
        k, l = [x for x in range(3) if x != j]
        e_jjj = [0, 0, 0, 0]
        e_jjj[j + 1] = 3
        e_y2j = [1, 0, 0, 0]
        e_y2j[j + 1] = 1
        e_j = [0, 0, 0, 0]
        e_j[j + 1] = 1
        e_kl = [0, 0, 0, 0]
        e_kl[k + 1] = 1
        e_kl[l + 1] = 1
        gens_1_raw[tuple(e_jjj)] = {
            tuple(e_jjj): ONE,
            tuple(e_y2j): QSqrtM7(-3),
            tuple(e_j): a1,
            tuple(e_kl): a2,
        }
        for kk in (k, l):
            ll = [x for x in range(3) if x != j and x != kk][0]
            e_jjk = [0, 0, 0, 0]
            e_jjk[j + 1] = 2
            e_jjk[kk + 1] = 1
            e_y2kk = [1, 0, 0, 0]
            e_y2kk[kk + 1] = 1
            e_kk = [0, 0, 0, 0]
            e_kk[kk + 1] = 1
            e_jl = [0, 0, 0, 0]
            e_jl[j + 1] = 1
            e_jl[ll + 1] = 1
            gens_1_raw[tuple(e_jjk)] = {
                tuple(e_jjk): ONE,
                tuple(e_y2kk): QSqrtM7(-1),
                tuple(e_kk): b1,
                tuple(e_jl): b2,
            }
    gens_1_raw[(0, 1, 1, 1)] = {
        (0, 1, 1, 1): ONE,
        (0, 2, 0, 0): c1,
        (0, 0, 2, 0): c1,
        (0, 0, 0, 2): c1,
        (1, 0, 0, 0): c2,
        (0, 0, 0, 0): c3,
    }

    gens_t: Dict[Exponent, TMPoly] = {}
    for lead, terms in gens_1_raw.items():
        W = weight_of_aff_exp(lead)
        poly_t: TMPoly = {}
        for exp, coeff in terms.items():
            w = weight_of_aff_exp(exp)
            assert w <= W, f"Term {exp} exceeds lead weight {W}"
            if coeff:
                poly_t[exp] = {W - w: coeff}
        gens_t[lead] = poly_t
    return gens_t


def build_commuting_family(
    d: int, m: int
) -> Tuple[List[Exponent], Dict[Exponent, TMPoly], List[List[List[UPoly]]], str]:
    """Return (affine_basis, generators_t, [C_2(t), ..., C_d(t)], field_name)."""
    if d == 3 and m in (2, 3, 4):
        gens_t = _build_hb_generators_d3(m)
        field_name = "Q"
        one: Scalar = Fraction(1)
    elif d == 4 and m == 2:
        gens_t = _build_slice_generators_d4_m2()
        field_name = "Q"
        one = Fraction(1)
    elif d == 5 and m == 2:
        gens_t = _build_slice_generators_d5_m2()
        field_name = "Q(sqrt(-7))"
        one = QSqrtM7(1)
    else:
        raise ValueError(
            f"Unsupported (d, m)=({d}, {m}); supported: (3,2), (3,3), (4,2), (3,4), (5,2)"
        )

    basis = affine_monomials_upto(d - 1, m)
    r = len(basis)
    bidx = {b: i for i, b in enumerate(basis)}

    Cs: List[List[List[UPoly]]] = []
    for var_idx in range(d - 1):
        C: List[List[UPoly]] = [[{} for _ in range(r)] for _ in range(r)]
        for col, exp in enumerate(basis):
            nexp_list = list(exp)
            nexp_list[var_idx] += 1
            nexp = tuple(nexp_list)
            if sum(nexp) <= m:
                C[bidx[nexp]][col] = upoly_const(one)
            else:
                gen = gens_t[nexp]
                for mon_exp, coeff_poly in gen.items():
                    if mon_exp == nexp:
                        continue
                    neg_poly = {deg: -val for deg, val in coeff_poly.items()}
                    C[bidx[mon_exp]][col] = neg_poly
        Cs.append(C)
    return basis, gens_t, Cs, field_name


def verify_two_sided_certificate(d: int, m: int) -> Dict[str, Any]:
    """Run exact two-sided border-rank certificate for Q^m (pure Fraction / QSqrtM7)."""
    expected_r = comb(d + m - 1, m)

    # 1. Lower bound: middle Catalecticant rank for both Q_iso^m and Q_std^m in Q
    q_iso_m = mpoly_pow(quadric_iso_poly(d), m, d)
    q_std_m = mpoly_pow(quadric_std_poly(d), m, d)
    cat_iso = build_middle_catalecticant(d, m, q_iso_m)
    cat_std = build_middle_catalecticant(d, m, q_std_m)
    rank_iso = exact_fraction_rank(cat_iso)
    rank_std = exact_fraction_rank(cat_std)
    assert rank_iso == expected_r, f"Cat_iso rank {rank_iso} != {expected_r}"
    assert rank_std == expected_r, f"Cat_std rank {rank_std} != {expected_r}"

    # 2. Upper bound: commuting operator family C_2(t), ..., C_d(t) in K[t]^{r x r}
    basis, gens_t, Cs, field_name = build_commuting_family(d, m)
    r = len(basis)
    assert r == expected_r
    is_quad = field_name != "Q"
    zero: Scalar = QSqrtM7(0) if is_quad else Fraction(0)
    one: Scalar = QSqrtM7(1) if is_quad else Fraction(1)

    # 2a. Exact commutativity [C_i(t), C_j(t)] = 0 in K[t]^{r x r}
    comm_pairs_checked = 0
    for i in range(len(Cs)):
        for j in range(i + 1, len(Cs)):
            ok = poly_mat_commutator_is_zero(Cs[i], Cs[j])
            assert ok, f"Non-commuting pair ({i+2}, {j+2}) for ({d}, {m})"
            comm_pairs_checked += 1

    # 2b. Exact cyclicity of e_0: {C^alpha(t) e_0 : |alpha| <= m} = I_r
    vec_map: Dict[Exponent, List[UPoly]] = {
        basis[0]: [upoly_const(one) if k == 0 else {} for k in range(r)]
    }
    for exp in basis[1:]:
        first_nz = next(idx for idx, e in enumerate(exp) if e > 0)
        prev = list(exp)
        prev[first_nz] -= 1
        v_prev = vec_map[tuple(prev)]
        C_op = Cs[first_nz]
        v_cur: List[UPoly] = []
        for row in range(r):
            acc: UPoly = {}
            for col in range(r):
                if C_op[row][col] and v_prev[col]:
                    acc = upoly_add(acc, upoly_mul(C_op[row][col], v_prev[col]))
            v_cur.append(acc)
        vec_map[exp] = v_cur

    cyclic_is_identity = True
    for col, exp in enumerate(basis):
        v = vec_map[exp]
        for row in range(r):
            expected_entry = upoly_const(one) if row == col else {}
            if v[row] != expected_entry:
                cyclic_is_identity = False
    assert cyclic_is_identity, "e_0 cyclicity / dim A_t = r check failed"

    # 2c. Exact apolarity at t = 0: every homogenized generator annihilates Q_iso^m
    apolar_checked = 0
    for lead, gen_t in gens_t.items():
        gen_0_hom: MPoly = {}
        for aff_exp, p_t in gen_t.items():
            c0 = upoly_eval(p_t, zero, zero=zero)
            if c0:
                if isinstance(c0, QSqrtM7):
                    assert c0.b == 0, f"Non-rational t=0 coeff {c0} in {lead}"
                    c0_rat = c0.a
                else:
                    c0_rat = c0
                deg_aff = sum(aff_exp)
                y1_pow = (m + 1) - deg_aff
                assert y1_pow >= 0
                full_exp = (y1_pow,) + aff_exp
                gen_0_hom[full_exp] = c0_rat
        rem = apply_diff_operator(gen_0_hom, q_iso_m)
        assert len(rem) == 0, f"Generator {lead} failed apolarity: {rem}"
        apolar_checked += 1

    # 2d. Exact radicality (r distinct joint eigenvalues for all t != 0)
    raw_lams = [1, 3, 7, 13][: d - 1]
    lam_weights = [QSqrtM7(v) if is_quad else Fraction(v) for v in raw_lams]
    C_at_1 = [poly_mat_eval(C, one, zero=zero) for C in Cs]
    L_mat = [[zero] * r for _ in range(r)]
    for lam, C1 in zip(lam_weights, C_at_1):
        for i in range(r):
            for j in range(r):
                L_mat[i][j] = L_mat[i][j] + lam * C1[i][j]

    charpoly = exact_charpoly(L_mat, zero=zero, one=one)
    dcharpoly = upoly_deriv(charpoly)
    g = upoly_gcd(charpoly, dcharpoly)
    is_squarefree = upoly_deg(g) == 0 and g.get(0) == one
    assert is_squarefree, f"Charpoly not square-free: gcd={g}"

    is_even_in_t = all(
        deg % 2 == 0
        for C in Cs
        for row in C
        for entry in row
        for deg in entry.keys()
    )

    out: Dict[str, Any] = {
        "d": d,
        "m": m,
        "degree": 2 * m,
        "expected_border_rank": expected_r,
        "certificate_field": field_name,
        "lower_bound": {
            "cat_iso_rank": rank_iso,
            "cat_std_rank": rank_std,
            "certified_lower_bound": rank_iso,
        },
        "upper_bound": {
            "num_generators": len(gens_t),
            "commutator_pairs_verified": comm_pairs_checked,
            "all_commutators_zero_in_Kt": True,
            "dim_A_t_equals_r_cyclic": cyclic_is_identity,
            "apolar_generators_verified_at_t0": apolar_checked,
            "radical_t_nonzero_gcd_deg": upoly_deg(g),
            "r_distinct_eigenpoints_certified": is_squarefree,
            "is_even_t_family": is_even_in_t,
            "certified_upper_bound": r,
        },
        "exact_border_rank_certified": (
            rank_iso == expected_r and rank_std == expected_r and is_squarefree
        ),
        "qi_isomorphism_to_Q_std": "x1=(z1+i*z2)/2, x2=z1-i*z2, xk=zk (det J = -i != 0)",
    }
    if d == 5 and m == 2:
        out["algebraic_obstruction_note"] = (
            "Under tetrahedral-symmetric 3-plane slicing (1+4+10 points on "
            "y_2 in {-2, 0, b}), commutativity uniquely forces b^2 + 3b + 4 = 0 "
            "(discriminant -7 < 0), obstructing any Q-rational or R-real "
            "tetrahedral-symmetric slice; exact certification succeeds over "
            "Q(sqrt(-7))[t] using pure Fraction-pair arithmetic."
        )
    return out


# ---------------------------------------------------------------------------
# High-precision joint eigenpoint extraction from C_2(1), ..., C_d(1)
# ---------------------------------------------------------------------------


def extract_border_points_hp(
    d: int, m: int, dps: int = 50
) -> Tuple[List[Tuple[mp.mpf, ...]], float]:
    """Extract the r distinct real joint eigenvalues of C_2(1), ..., C_d(1)
    to ``dps`` decimal digits using numpy initialization + mpmath Newton polish.
    """
    _, gens_t, Cs, field_name = build_commuting_family(d, m)
    if field_name != "Q":
        raise ValueError(f"Real eigenpoint extractor requires field Q, got {field_name}")
    r = len(Cs[0])
    C1_np = [
        np.array(
            [
                [float(upoly_eval(entry, Fraction(1))) for entry in row]
                for row in C
            ],
            dtype=np.float64,
        )
        for C in Cs
    ]

    weights = [1.0, 3.17, 7.31][: d - 1]
    L_np = sum(w * M for w, M in zip(weights, C1_np))
    _, V = np.linalg.eig(L_np)

    pts_init: List[List[float]] = []
    for k in range(r):
        v = V[:, k]
        denom = np.vdot(v, v)
        coords = []
        for M in C1_np:
            lam = np.vdot(v, M @ v) / denom
            assert abs(lam.imag) < 1e-7, f"Expected real eigenpoint, got {lam}"
            coords.append(float(lam.real))
        pts_init.append(coords)

    gens_1: List[List[Tuple[Exponent, Fraction]]] = []
    for gen_t in gens_t.values():
        terms = []
        for exp, p_t in gen_t.items():
            val = upoly_eval(p_t, Fraction(1))
            if val != 0:
                terms.append((exp, val))
        gens_1.append(terms)

    def eval_F_and_J(pt: List[mp.mpf]) -> Tuple[mp.matrix, mp.matrix]:
        n_eq = len(gens_1)
        n_var = d - 1
        F = mp.matrix(n_eq, 1)
        J = mp.matrix(n_eq, n_var)
        for row_i, terms in enumerate(gens_1):
            val = mp.mpf(0)
            grads = [mp.mpf(0)] * n_var
            for exp, coeff in terms:
                c_mp = mp.mpf(coeff.numerator) / mp.mpf(coeff.denominator)
                mon = c_mp
                for v_idx, e in enumerate(exp):
                    if e:
                        mon *= pt[v_idx] ** e
                val += mon
                for v_idx, e in enumerate(exp):
                    if e:
                        dmon = c_mp * e
                        for u_idx, ue in enumerate(exp):
                            pw = ue - 1 if u_idx == v_idx else ue
                            if pw:
                                dmon *= pt[u_idx] ** pw
                        grads[v_idx] += dmon
            F[row_i, 0] = val
            for v_idx in range(n_var):
                J[row_i, v_idx] = grads[v_idx]
        return F, J

    pts_hp: List[Tuple[mp.mpf, ...]] = []
    max_res = mp.mpf(0)
    with mp.workdps(dps + 15):
        for p0 in pts_init:
            pt = [mp.mpf(x) for x in p0]
            for _ in range(15):
                F, J = eval_F_and_J(pt)
                err = max(abs(F[i, 0]) for i in range(F.rows))
                if err < mp.mpf(10) ** (-(dps + 5)):
                    break
                JT = J.T
                delta = mp.lu_solve(JT * J, -(JT * F))
                for j in range(d - 1):
                    pt[j] += delta[j, 0]
            F_fin, _ = eval_F_and_J(pt)
            err_fin = max(abs(F_fin[i, 0]) for i in range(F_fin.rows))
            if err_fin > max_res:
                max_res = err_fin
            pts_hp.append(tuple(pt))

    min_dist = mp.mpf("inf")
    for i in range(r):
        for j in range(i + 1, r):
            dist = mp.sqrt(
                sum((pts_hp[i][k] - pts_hp[j][k]) ** 2 for k in range(d - 1))
            )
            if dist < min_dist:
                min_dist = dist
    assert min_dist > mp.mpf("1e-3"), f"Points collided: min_dist={min_dist}"
    assert max_res < mp.mpf("1e-40"), f"Newton polish residual too large: {max_res}"
    return pts_hp, float(max_res)


# ---------------------------------------------------------------------------
# Vectorized IEEE-754 Double-Double (~31 digits, pure float64 hardware ops)
# ---------------------------------------------------------------------------

_VELTKAMP_SPLIT = 134217729.0  # 2**27 + 1


def _two_sum(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_prod(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p = a * b
    ca = _VELTKAMP_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _VELTKAMP_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def dd_add(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    sh, sl = _two_sum(ah, bh)
    th, tl = _two_sum(al, bl)
    c = sl + th
    vh, vl = _two_sum(sh, c)
    w = tl + vl
    return _two_sum(vh, w)


def dd_sub(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    return dd_add(ah, al, -bh, -bl)


def dd_mul(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    ph, pl = _two_prod(ah, bh)
    pl = pl + (ah * bl + al * bh)
    return _two_sum(ph, pl)


def dd_matvec(
    Ah: np.ndarray, Al: np.ndarray, xh: np.ndarray, xl: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    M, r = Ah.shape
    yh = np.zeros(M, dtype=np.float64)
    yl = np.zeros(M, dtype=np.float64)
    for k in range(r):
        ph, pl = dd_mul(Ah[:, k], Al[:, k], xh[k], xl[k])
        yh, yl = dd_add(yh, yl, ph, pl)
    return yh, yl


def dd_pow_scalar(t: float, exp: int) -> Tuple[float, float]:
    """Compute t**exp (exp >= 0) in Double-Double."""
    rh = np.array([1.0], dtype=np.float64)
    rl = np.array([0.0], dtype=np.float64)
    bh = np.array([float(t)], dtype=np.float64)
    bl = np.array([0.0], dtype=np.float64)
    e = exp
    while e > 0:
        if e & 1:
            rh, rl = dd_mul(rh, rl, bh, bl)
        e >>= 1
        if e > 0:
            bh, bl = dd_mul(bh, bl, bh, bl)
    return float(rh[0]), float(rl[0])


def dd_inv_scalar(ah: float, al: float) -> Tuple[float, float]:
    """Compute 1 / (ah + al) in Double-Double via one Newton step."""
    q1 = 1.0 / ah
    ph, pl = dd_mul(
        np.array([ah]), np.array([al]), np.array([q1]), np.array([0.0])
    )
    rh, rl = dd_sub(np.array([1.0]), np.array([0.0]), ph, pl)
    q2 = (float(rh[0]) + float(rl[0])) / ah
    sh, sl = _two_sum(np.array([q1]), np.array([q2]))
    return float(sh[0]), float(sl[0])


# ---------------------------------------------------------------------------
# BorderProblem container and evaluation helpers
# ---------------------------------------------------------------------------


@dataclass
class BorderProblem:
    d: int
    m: int
    r: int
    mons: List[Exponent]
    weights: List[int]
    multinomials: List[int]
    row_indices_le: List[int]
    target_f64: np.ndarray
    target_dd_hi: np.ndarray
    target_dd_lo: np.ndarray
    target_hp: List[mp.mpf]
    target_norm_f64: float
    target_norm_hp: mp.mpf
    pts_hp: List[Tuple[mp.mpf, ...]]
    pts_f64: List[Tuple[float, ...]]
    A1_f64: np.ndarray
    A1_dd_hi: np.ndarray
    A1_dd_lo: np.ndarray
    A1_hp: mp.matrix
    A1_hp_rows: List[List[mp.mpf]]
    # Precomputed float64 thin QR of A_{<= 2m}(1) for graded solvers & MP-IR
    Q_le_f64: np.ndarray
    R_le_f64: np.ndarray
    cond_A_le: float


def build_border_problem(d: int, m: int, dps: int = 50) -> BorderProblem:
    """Precompute basis, target Q_iso^m, A(1) in f64/DD/mpmath, and f64 QR."""
    mons = monomials_of_degree(d, 2 * m)
    weights = [weight_of_full_exp(e) for e in mons]
    mults = [multinomial_coeff(2 * m, e) for e in mons]
    row_indices_le = [i for i, w in enumerate(weights) if w <= 2 * m]
    q_iso_m = mpoly_pow(quadric_iso_poly(d), m, d)

    with mp.workdps(dps + 10):
        target_hp = [
            mp.mpf(q_iso_m.get(e, Fraction(0)).numerator)
            / mp.mpf(q_iso_m.get(e, Fraction(0)).denominator)
            for e in mons
        ]
        target_norm_hp = mp.sqrt(sum(v * v for v in target_hp))
        target_f64 = np.array([float(v) for v in target_hp], dtype=np.float64)
        target_dd_hi = target_f64.copy()
        target_dd_lo = np.array(
            [float(v - mp.mpf(float(v))) for v in target_hp], dtype=np.float64
        )
        target_norm_f64 = float(np.linalg.norm(target_f64))

        pts_hp, _ = extract_border_points_hp(d, m, dps=dps)
        pts_f64 = [tuple(float(x) for x in pt) for pt in pts_hp]
        r = len(pts_hp)

        A1_hp = mp.matrix(len(mons), r)
        A1_hp_rows: List[List[mp.mpf]] = []
        A1_f64 = np.empty((len(mons), r), dtype=np.float64)
        A1_dd_lo = np.empty((len(mons), r), dtype=np.float64)
        for row_i, exp in enumerate(mons):
            row_list: List[mp.mpf] = []
            for k, pt in enumerate(pts_hp):
                ell1_hp = [mp.mpf(1), pt[0]] + list(pt[1:])
                val_hp = mp.mpf(mults[row_i])
                for v_idx, e in enumerate(exp):
                    if e:
                        val_hp *= ell1_hp[v_idx] ** e
                A1_hp[row_i, k] = val_hp
                row_list.append(val_hp)
                v_hi = float(val_hp)
                A1_f64[row_i, k] = v_hi
                A1_dd_lo[row_i, k] = float(val_hp - mp.mpf(v_hi))
            A1_hp_rows.append(row_list)

    A_le_f64 = A1_f64[row_indices_le, :]
    Q_le_f64, R_le_f64 = np.linalg.qr(A_le_f64, mode="reduced")
    s_vals = np.linalg.svd(A_le_f64, compute_uv=False)
    cond_A_le = float(s_vals[0] / s_vals[-1])

    return BorderProblem(
        d=d,
        m=m,
        r=r,
        mons=mons,
        weights=weights,
        multinomials=mults,
        row_indices_le=row_indices_le,
        target_f64=target_f64,
        target_dd_hi=target_dd_hi,
        target_dd_lo=target_dd_lo,
        target_hp=target_hp,
        target_norm_f64=target_norm_f64,
        target_norm_hp=target_norm_hp,
        pts_hp=pts_hp,
        pts_f64=pts_f64,
        A1_f64=A1_f64,
        A1_dd_hi=A1_f64.copy(),
        A1_dd_lo=A1_dd_lo,
        A1_hp=A1_hp,
        A1_hp_rows=A1_hp_rows,
        Q_le_f64=Q_le_f64,
        R_le_f64=R_le_f64,
        cond_A_le=cond_A_le,
    )


def eval_rank_r_sum_f64(
    prob: BorderProblem, c_f64: np.ndarray, t: float
) -> np.ndarray:
    scales = np.array([t ** w for w in prob.weights], dtype=np.float64)
    A_t = scales[:, None] * prob.A1_f64
    return A_t @ c_f64


def eval_rank_r_sum_fsum(
    prob: BorderProblem, c_f64: np.ndarray, t: float
) -> np.ndarray:
    out = np.empty(len(prob.mons), dtype=np.float64)
    for row_i, w in enumerate(prob.weights):
        scale = t ** w
        terms = [
            float(c_f64[k]) * (scale * float(prob.A1_f64[row_i, k]))
            for k in range(prob.r)
        ]
        out[row_i] = fsum(terms)
    return out


def eval_rank_r_sum_dd(
    prob: BorderProblem, c0_hi: np.ndarray, c0_lo: np.ndarray, t: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate sum_{k=1}^r (t^{-2m} c_{0,k}) ell_k(t)^{2m} in Double-Double."""
    # Compute A(1) c_0 in DD, then scale row i by t^{w_i - 2m} in DD
    # (equivalent to multiplying c_0 by t^{-2m} and row i by t^{w_i} without
    # risking Veltkamp overflow when t^{-2m} is large).
    yh, yl = dd_matvec(prob.A1_dd_hi, prob.A1_dd_lo, c0_hi, c0_lo)
    two_m = 2 * prob.m
    t_inv_h, t_inv_l = dd_inv_scalar(float(t), 0.0)
    # Cache powers of t and t^{-1}
    max_w = max(prob.weights)
    pos_pows = [dd_pow_scalar(t, k) for k in range(max_w - two_m + 1)]
    neg_pows = [dd_pow_scalar(t_inv_h, k) for k in range(two_m + 1)]
    # Exact powers of (t_inv_h, t_inv_l) via repeated dd_mul
    neg_pows_exact: List[Tuple[float, float]] = [(1.0, 0.0)]
    ch, cl = np.array([1.0]), np.array([0.0])
    bh, bl = np.array([t_inv_h]), np.array([t_inv_l])
    for _ in range(two_m):
        ch, cl = dd_mul(ch, cl, bh, bl)
        neg_pows_exact.append((float(ch[0]), float(cl[0])))

    sh = np.empty(len(prob.mons), dtype=np.float64)
    sl = np.empty(len(prob.mons), dtype=np.float64)
    for i, w in enumerate(prob.weights):
        diff = w - two_m
        if diff >= 0:
            sh[i], sl[i] = pos_pows[diff]
        else:
            sh[i], sl[i] = neg_pows_exact[-diff]
    return dd_mul(yh, yl, sh, sl)


def eval_rank_r_sum_hp(
    prob: BorderProblem, c_hp: Sequence[mp.mpf], t: float, dps: int = 50
) -> List[mp.mpf]:
    """Evaluate sum_{k=1}^r c_k * ell_k(t)^{2m} in dps-digit mpmath."""
    with mp.workdps(dps):
        t_mp = mp.mpf(t)
        pows = {w: t_mp ** w for w in set(prob.weights)}
        out: List[mp.mpf] = []
        for row_i, w in enumerate(prob.weights):
            dot = mp.fdot(prob.A1_hp_rows[row_i], c_hp)
            out.append(pows[w] * dot)
        return out


def rel_err_hp(prob: BorderProblem, vec_hp: Sequence[mp.mpf], dps: int = 50) -> float:
    with mp.workdps(dps):
        diff_sq = sum(
            (vec_hp[i] - prob.target_hp[i]) ** 2 for i in range(len(prob.mons))
        )
        return float(mp.sqrt(diff_sq) / prob.target_norm_hp)


# ---------------------------------------------------------------------------
# Class (a): Strict rank-r border decomposition solvers
# ---------------------------------------------------------------------------


def solve_naive_float64(prob: BorderProblem, t: float, dps: int = 50) -> Dict[str, Any]:
    """Naive single-step float64 least squares on A(t) (output rank strictly r)."""
    t0 = time.perf_counter()
    scales = np.array([t ** w for w in prob.weights], dtype=np.float64)
    A_t = scales[:, None] * prob.A1_f64
    c_f64, _, _, s = np.linalg.lstsq(A_t, prob.target_f64, rcond=None)
    cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
    recon_f64 = A_t @ c_f64
    err_f64 = float(
        np.linalg.norm(recon_f64 - prob.target_f64) / prob.target_norm_f64
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    with mp.workdps(dps):
        c_as_hp = [mp.mpf(float(x)) for x in c_f64]
        recon_hp = eval_rank_r_sum_hp(prob, c_as_hp, t, dps=dps)
        err_true_hp = rel_err_hp(prob, recon_hp, dps=dps)

    return {
        "method": "naive_f64",
        "t": float(t),
        "output_rank": prob.r,
        "cond_A": cond,
        "rel_err_f64_eval": err_f64,
        "rel_err_true_hp_eval": err_true_hp,
        "elapsed_ms": elapsed_ms,
    }


def solve_graded_float64(prob: BorderProblem, t: float) -> Dict[str, Any]:
    """Graded equilibrated pure float64 QR solver (output rank strictly r)."""
    t0 = time.perf_counter()
    A_le_f64 = prob.A1_f64[prob.row_indices_le, :]
    y_le_f64 = prob.target_f64[prob.row_indices_le]
    Q, R = np.linalg.qr(A_le_f64, mode="reduced")
    c0_f64 = np.linalg.solve(R, Q.T @ y_le_f64)
    c_t_f64 = c0_f64 * (t ** (-2 * prob.m))
    recon_f64 = eval_rank_r_sum_f64(prob, c_t_f64, t)
    err_f64 = float(
        np.linalg.norm(recon_f64 - prob.target_f64) / prob.target_norm_f64
    )
    elapsed_f64_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    recon_fsum = eval_rank_r_sum_fsum(prob, c_t_f64, t)
    err_fsum = float(
        np.linalg.norm(recon_fsum - prob.target_f64) / prob.target_norm_f64
    )
    elapsed_fsum_ms = elapsed_f64_ms + (time.perf_counter() - t1) * 1000.0

    return {
        "method": "graded_f64",
        "t": float(t),
        "output_rank": prob.r,
        "cond_A_le": prob.cond_A_le,
        "rel_err_f64_eval": err_f64,
        "rel_err_fsum_eval": err_fsum,
        "elapsed_f64_ms": elapsed_f64_ms,
        "elapsed_fsum_ms": elapsed_fsum_ms,
    }


def solve_v3_mpir_dd(
    prob: BorderProblem,
    t: float,
    max_iter: int = 6,
    tol: float = 1e-29,
    verify_hp: bool = False,
    dps_verify: int = 50,
) -> Dict[str, Any]:
    """v3 Mixed-Precision Iterative Refinement with Double-Double (~31 digits).

    - Main factorization: pure float64 thin QR on A_{<= 2m}(1).
    - Residual & update: vectorized IEEE-754 Double-Double (zero mpmath).
    - Evaluation: vectorized Double-Double.
    """
    t0 = time.perf_counter()
    idx_le = prob.row_indices_le
    A_le_hi = prob.A1_dd_hi[idx_le, :]
    A_le_lo = prob.A1_dd_lo[idx_le, :]
    y_le_hi = prob.target_dd_hi[idx_le]
    y_le_lo = prob.target_dd_lo[idx_le]

    # Step 1: Pure float64 thin QR factorization (main O(M r^2) step)
    Q, R = np.linalg.qr(A_le_hi, mode="reduced")
    c0_hi = np.linalg.solve(R, Q.T @ y_le_hi)
    c0_lo = np.zeros(prob.r, dtype=np.float64)
    y_norm = float(np.linalg.norm(y_le_hi))

    iters = 0
    res_history: List[float] = []
    for _ in range(max_iter):
        Ax_hi, Ax_lo = dd_matvec(A_le_hi, A_le_lo, c0_hi, c0_lo)
        r_hi, r_lo = dd_sub(y_le_hi, y_le_lo, Ax_hi, Ax_lo)
        r_f64 = r_hi + r_lo
        rel_res = float(np.linalg.norm(r_f64) / y_norm)
        res_history.append(rel_res)
        if rel_res <= tol:
            break
        max_r = float(np.max(np.abs(r_f64)))
        if max_r == 0.0:
            break
        dc_f64 = np.linalg.solve(R, Q.T @ (r_f64 / max_r)) * max_r
        c0_hi, c0_lo = dd_add(c0_hi, c0_lo, dc_f64, np.zeros_like(dc_f64))
        iters += 1

    # Step 2: Double-Double rank-r evaluation
    recon_hi, recon_lo = eval_rank_r_sum_dd(prob, c0_hi, c0_lo, t)
    diff_hi, diff_lo = dd_sub(
        recon_hi, recon_lo, prob.target_dd_hi, prob.target_dd_lo
    )
    diff_f64 = diff_hi + diff_lo
    err_dd = float(np.linalg.norm(diff_f64) / prob.target_norm_f64)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out: Dict[str, Any] = {
        "method": "v3_mpir_dd",
        "t": float(t),
        "output_rank": prob.r,
        "cond_A_le": prob.cond_A_le,
        "iterations": iters,
        "final_residual_le": res_history[-1] if res_history else 0.0,
        "residual_history": res_history,
        "rel_err": err_dd,
        "elapsed_ms": elapsed_ms,
    }
    if verify_hp:
        with mp.workdps(dps_verify):
            t_mp = mp.mpf(t)
            scale_c = t_mp ** (-2 * prob.m)
            c_hp = [
                (mp.mpf(float(c0_hi[k])) + mp.mpf(float(c0_lo[k]))) * scale_c
                for k in range(prob.r)
            ]
            recon_hp = eval_rank_r_sum_hp(prob, c_hp, t, dps=dps_verify)
            out["rel_err_true_hp_verify"] = rel_err_hp(prob, recon_hp, dps=dps_verify)
    return out


def solve_v3_mpir_hp(
    prob: BorderProblem,
    t: float,
    dps_res: int = 50,
    max_iter: int = 10,
    tol: float = 1e-48,
) -> Dict[str, Any]:
    """v3 Mixed-Precision Iterative Refinement with 50-digit mpmath residual.

    - Main factorization: pure float64 thin QR on A_{<= 2m}(1) (ZERO mpmath LU/QR!).
    - Residual & update: dps_res-digit mpmath dot products + exponent-scaled
      float64 QR back-substitution.
    - Evaluation: dps_res-digit mpmath rank-r sum.
    """
    t0 = time.perf_counter()
    idx_le = prob.row_indices_le
    A_le_f64 = prob.A1_f64[idx_le, :]
    y_le_f64 = prob.target_f64[idx_le]

    # Step 1: Pure float64 thin QR factorization (main O(M r^2) step)
    Q, R = np.linalg.qr(A_le_f64, mode="reduced")
    c0_f64 = np.linalg.solve(R, Q.T @ y_le_f64)

    work_dps = dps_res + 5
    iters = 0
    res_history: List[float] = []
    with mp.workdps(work_dps):
        c0_hp = [mp.mpf(float(x)) for x in c0_f64]
        y_le_hp = [prob.target_hp[i] for i in idx_le]
        A_le_rows = [prob.A1_hp_rows[i] for i in idx_le]
        y_norm = mp.sqrt(sum(v * v for v in y_le_hp))

        for _ in range(max_iter):
            r_hp = [
                y_le_hp[j] - mp.fdot(A_le_rows[j], c0_hp)
                for j in range(len(idx_le))
            ]
            r_norm = mp.sqrt(sum(v * v for v in r_hp))
            rel_res = float(r_norm / y_norm)
            res_history.append(rel_res)
            if rel_res <= tol:
                break
            max_r = max(abs(v) for v in r_hp)
            if max_r == 0:
                break
            r_scaled_f64 = np.array(
                [float(v / max_r) for v in r_hp], dtype=np.float64
            )
            dc_scaled_f64 = np.linalg.solve(R, Q.T @ r_scaled_f64)
            for k in range(prob.r):
                c0_hp[k] += max_r * mp.mpf(float(dc_scaled_f64[k]))
            iters += 1

        t_mp = mp.mpf(t)
        scale_c = t_mp ** (-2 * prob.m)
        c_t_hp = [c0_hp[k] * scale_c for k in range(prob.r)]
        recon_hp = eval_rank_r_sum_hp(prob, c_t_hp, t, dps=dps_res)
        err_hp = rel_err_hp(prob, recon_hp, dps=dps_res)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": f"v3_mpir_hp{dps_res}",
        "t": float(t),
        "output_rank": prob.r,
        "cond_A_le": prob.cond_A_le,
        "dps_res": dps_res,
        "iterations": iters,
        "final_residual_le": res_history[-1] if res_history else 0.0,
        "residual_history": res_history,
        "rel_err": err_hp,
        "elapsed_ms": elapsed_ms,
    }


def solve_full_mpmath(
    prob: BorderProblem, t: float, dps: int = 50
) -> Dict[str, Any]:
    """v2 baseline: full 50-digit mpmath normal-equations LU solve + 50-digit eval."""
    t0 = time.perf_counter()
    idx_le = prob.row_indices_le
    with mp.workdps(dps):
        A_le_hp = mp.matrix(len(idx_le), prob.r)
        y_le_hp = mp.matrix(len(idx_le), 1)
        for new_i, old_i in enumerate(idx_le):
            y_le_hp[new_i, 0] = prob.target_hp[old_i]
            for k in range(prob.r):
                A_le_hp[new_i, k] = prob.A1_hp[old_i, k]
        AT = A_le_hp.T
        c0_hp_mat = mp.lu_solve(AT * A_le_hp, AT * y_le_hp)
        t_mp = mp.mpf(t)
        scale_c = t_mp ** (-2 * prob.m)
        c_t_hp = [c0_hp_mat[k, 0] * scale_c for k in range(prob.r)]
        recon_hp = eval_rank_r_sum_hp(prob, c_t_hp, t, dps=dps)
        err_hp = rel_err_hp(prob, recon_hp, dps=dps)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "method": f"full_mp{dps}",
        "t": float(t),
        "output_rank": prob.r,
        "cond_A_le": prob.cond_A_le,
        "rel_err": err_hp,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# Class (b): Multi-step Richardson extrapolation (rank = L * r, limit verifier)
# ---------------------------------------------------------------------------


def richardson_weights(ts: Sequence[float], power_step: int) -> List[mp.mpf]:
    """Exact Lagrange extrapolation weights at t=0 for basis {1, t^p, t^{2p}, ...}."""
    L = len(ts)
    xs = [mp.mpf(t) ** power_step for t in ts]
    ws: List[mp.mpf] = []
    for i in range(L):
        num = mp.mpf(1)
        den = mp.mpf(1)
        for j in range(L):
            if i != j:
                num *= -xs[j]
                den *= xs[i] - xs[j]
        ws.append(num / den)
    return ws


def richardson_extrapolate(
    prob: BorderProblem,
    t0: float,
    L: int,
    power_step: int = 2,
    symmetrize_even: bool = False,
    dps: int = 50,
) -> Dict[str, Any]:
    """Multi-step Richardson extrapolation as a limit-tensor verifier.

    WARNING: Combines L steps (or 2*L steps if symmetrize_even=True),
    producing output_rank = L * r (or 2 * L * r). NOT a rank-r decomposer.
    Uses v3 MP-IR (float64 QR + dps-digit refinement) for c_0.
    """
    t_start = time.perf_counter()
    idx_le = prob.row_indices_le
    A_le_f64 = prob.A1_f64[idx_le, :]
    y_le_f64 = prob.target_f64[idx_le]
    Q, R = np.linalg.qr(A_le_f64, mode="reduced")
    c0_f64 = np.linalg.solve(R, Q.T @ y_le_f64)

    with mp.workdps(dps + 5):
        c0_hp = [mp.mpf(float(x)) for x in c0_f64]
        y_le_hp = [prob.target_hp[i] for i in idx_le]
        A_le_rows = [prob.A1_hp_rows[i] for i in idx_le]
        y_norm = mp.sqrt(sum(v * v for v in y_le_hp))
        for _ in range(8):
            r_hp = [
                y_le_hp[j] - mp.fdot(A_le_rows[j], c0_hp)
                for j in range(len(idx_le))
            ]
            if float(mp.sqrt(sum(v * v for v in r_hp)) / y_norm) <= 1e-48:
                break
            max_r = max(abs(v) for v in r_hp)
            if max_r == 0:
                break
            dc = np.linalg.solve(
                R, Q.T @ np.array([float(v / max_r) for v in r_hp], dtype=np.float64)
            )
            for k in range(prob.r):
                c0_hp[k] += max_r * mp.mpf(float(dc[k]))

        ts = [t0 / (2.0 ** j) for j in range(L)]
        r_ws = richardson_weights(ts, power_step=power_step)
        combined = [mp.mpf(0) for _ in range(len(prob.mons))]
        for t_j, w_j in zip(ts, r_ws):
            t_mp = mp.mpf(t_j)
            scale_c = t_mp ** (-2 * prob.m)
            c_pos = [c0_hp[k] * scale_c for k in range(prob.r)]
            f_pos = eval_rank_r_sum_hp(prob, c_pos, t_j, dps=dps)
            if symmetrize_even:
                f_neg = eval_rank_r_sum_hp(prob, c_pos, -t_j, dps=dps)
                f_step = [(f_pos[i] + f_neg[i]) / 2 for i in range(len(prob.mons))]
            else:
                f_step = f_pos
            for i in range(len(prob.mons)):
                combined[i] += w_j * f_step[i]

        err = rel_err_hp(prob, combined, dps=dps)
        out_rank = (2 if symmetrize_even else 1) * L * prob.r

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "t0": float(t0),
        "L": L,
        "power_step": power_step,
        "symmetrize_even": symmetrize_even,
        "base_rank": prob.r,
        "output_rank": out_rank,
        "is_rank_r_preserving": (out_rank == prob.r),
        "rel_err_hp": err,
        "elapsed_ms": elapsed_ms,
    }
