"""Exact two-sided rational certificates and stabilized border-rank algorithms
for powers of ordinary nondegenerate quadrics Q^m.

Mathematical setup
------------------
Over C, any nondegenerate quadratic form in d >= 3 variables is linearly
equivalent to the isotropic form
    Q_iso(x) = 2 * x_1 * x_2 + x_3^2 + ... + x_d^2,
which maps to the standard sum-of-squares form Q_std(z) = sum_{j=1}^d z_j^2
via the Q(i)-isomorphism x_1 = (z_1 + i*z_2)/2, x_2 = z_1 - i*z_2, x_k = z_k
(k >= 3), with Jacobian determinant det(J) = -i != 0.

This module implements:
1. Pure-Python ``fractions.Fraction`` two-sided exact rational certificates for
   border rank brk(Q^m) = binom(d + m - 1, m) covering (d, m) in
   {(3, 2), (3, 3), (4, 2)}:
   - Lower bound: exact rational rank of the middle Catalecticant matrix
     Cat_{m, m}(Q^m) for both Q_iso^m and Q_std^m.
   - Upper bound: explicit commuting multiplication operator families
     C_2(t), ..., C_d(t) in Q[t]^{r x r} with exact checks of:
       (i)   [C_i(t), C_j(t)] = 0 identically in Q[t]^{r x r},
       (ii)  cyclicity of e_0 (confirming dim A_t = r for all t),
       (iii) apolarity I_0^hom subset Ann(Q_iso^m) at t = 0,
       (iv)  radicality for all t != 0 via gcd(P, P') = 1 on the exact
             characteristic polynomial P of a rational combination L = sum lam_i C_i(1).
2. Strict rank-r border decomposition solvers (output rank strictly r):
   - Naive float64 least squares on A(t) (cond ~ O(t^{-2m})).
   - Graded equilibrated solver exploiting A(t) = diag(t^{w(alpha)}) A(1) to
     solve the t-independent subsystem A_{<= 2m}(1) c_0 = y_{<= 2m} with
     constant O(1) condition number, paired with float64 evaluation,
     Shewchuk compensated summation (math.fsum), and 50-digit mpmath refinement.
3. Multi-step Richardson extrapolation (explicitly tagged with output rank
   L * r; used strictly as a limit-tensor verification and convergence-
   acceleration tool, not as a rank-r decomposer).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb, factorial, fsum
from typing import Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np

# ---------------------------------------------------------------------------
# Monomial and weighted-degree utilities
# ---------------------------------------------------------------------------

Exponent = Tuple[int, ...]
UPoly = Dict[int, Fraction]  # univariate polynomial in t: {deg: Fraction}
MPoly = Dict[Exponent, Fraction]  # multivariate polynomial: {exp: Fraction}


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
# Pure-Python Fraction polynomial arithmetic (univariate Q[t] & multivariate)
# ---------------------------------------------------------------------------


def upoly_clean(p: UPoly) -> UPoly:
    return {k: v for k, v in p.items() if v != 0}


def upoly_const(c: Fraction | int) -> UPoly:
    f = Fraction(c)
    return {0: f} if f != 0 else {}


def upoly_add(a: UPoly, b: UPoly) -> UPoly:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, Fraction(0)) + v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def upoly_sub(a: UPoly, b: UPoly) -> UPoly:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, Fraction(0)) - v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def upoly_mul(a: UPoly, b: UPoly) -> UPoly:
    if not a or not b:
        return {}
    out: UPoly = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            k = k1 + k2
            out[k] = out.get(k, Fraction(0)) + v1 * v2
    return upoly_clean(out)


def upoly_eval(p: UPoly, val: Fraction) -> Fraction:
    res = Fraction(0)
    for deg, coeff in p.items():
        res += coeff * (val ** deg)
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
    return {k - 1: v * k for k, v in p.items() if k >= 1 and v != 0}


def upoly_rem(a: UPoly, b: UPoly) -> UPoly:
    """Exact polynomial remainder a mod b in Q[mu]."""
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
            nv = r.get(nk, Fraction(0)) - factor * v
            if nv == 0:
                r.pop(nk, None)
            else:
                r[nk] = nv
    return upoly_clean(r)


def upoly_gcd(a: UPoly, b: UPoly) -> UPoly:
    """Exact monic GCD in Q[mu] via Euclidean algorithm."""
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
# Pure-Python Fraction linear algebra (rank, Faddeev-LeVerrier charpoly)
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


def exact_mat_mul_fraction(
    A: List[List[Fraction]], B: List[List[Fraction]]
) -> List[List[Fraction]]:
    n = len(A)
    m = len(B[0])
    k_len = len(B)
    out = [[Fraction(0)] * m for _ in range(n)]
    for i in range(n):
        for k in range(k_len):
            aik = A[i][k]
            if aik == 0:
                continue
            for j in range(m):
                if B[k][j] != 0:
                    out[i][j] += aik * B[k][j]
    return out


def exact_charpoly_fraction(A: List[List[Fraction]]) -> UPoly:
    """Exact characteristic polynomial det(mu*I - A) via Faddeev-LeVerrier."""
    n = len(A)
    coeffs: Dict[int, Fraction] = {n: Fraction(1)}
    B = [[Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    for k in range(1, n + 1):
        AB = exact_mat_mul_fraction(A, B)
        tr = sum((AB[i][i] for i in range(n)), Fraction(0))
        ck = -tr / Fraction(k)
        coeffs[n - k] = ck
        if k < n:
            B = [
                [AB[i][j] + (ck if i == j else Fraction(0)) for j in range(n)]
                for i in range(n)
            ]
    return upoly_clean(coeffs)


def poly_mat_mul(
    A: List[List[UPoly]], B: List[List[UPoly]]
) -> List[List[UPoly]]:
    """Multiply two r x r matrices over Q[t]."""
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


def poly_mat_is_zero(A: List[List[UPoly]]) -> bool:
    return all(not entry for row in A for entry in row)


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


def poly_mat_eval(A: List[List[UPoly]], t_val: Fraction) -> List[List[Fraction]]:
    return [[upoly_eval(entry, t_val) for entry in row] for row in A]


# ---------------------------------------------------------------------------
# Lower bound: exact middle Catalecticant Cat_{m, m}(Q^m)
# ---------------------------------------------------------------------------


def build_middle_catalecticant(d: int, m: int, poly: MPoly) -> List[List[Fraction]]:
    """Exact middle Catalecticant matrix Cat_{m, m}(poly) over Q."""
    mons = monomials_of_degree(d, m)
    r = len(mons)
    # Apply partial derivative d^alpha to poly; coefficient of x^beta is
    # poly[alpha + beta] * prod_k (alpha_k + beta_k)! / beta_k!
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
# Upper bound: exact smoothable commuting operator families C_i(t) in Q[t]^{r x r}
# ---------------------------------------------------------------------------

# Multivariate polynomial over Q[t] in affine variables (y_2, ..., y_d):
# maps Exponent -> UPoly
TMPoly = Dict[Exponent, UPoly]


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
    """Exact determinant of small matrix over Q[t][y_2, ..., y_d] via Laplace."""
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
        sub = [
            [M[r][c] for c in range(n) if c != j] for r in range(1, n)
        ]
        term = tmpoly_mul(entry, tmpoly_det(sub))
        if j % 2 == 0:
            res = tmpoly_add(res, term)
        else:
            res = tmpoly_sub(res, term)
    return res


def _build_hb_generators_d3(m: int) -> Dict[Exponent, TMPoly]:
    """Build exact Hilbert-Burch smoothable ideal generators for d=3, m in {2, 3}.

    H(t) is an (m+2) x (m+1) matrix over Q[t^2][y_2, y_3]:
      - diagonal (k, k): y_2 + (k+1) * t^2
      - subdiagonal (k+1, k): -y_3
      - sub-subdiagonal (k+2, k): c_k (exact rational constant)
    where c_k for m=2 is [5/2, 1/2], and for m=3 is [9/2, 7/6, 1/3].
    """
    sub2_table = {
        2: [Fraction(5, 2), Fraction(1, 2)],
        3: [Fraction(9, 2), Fraction(7, 6), Fraction(1, 3)],
    }
    if m not in sub2_table:
        raise ValueError(f"Hilbert-Burch table supports d=3, m in {list(sub2_table)}")
    sub2 = sub2_table[m]

    nrows, ncols = m + 2, m + 1
    H: List[List[TMPoly]] = [[{} for _ in range(ncols)] for _ in range(nrows)]
    for k in range(ncols):
        # y_2 + (k+1) * t^2
        H[k][k] = {
            (1, 0): upoly_const(1),
            (0, 0): {2: Fraction(k + 1)},
        }
        # -y_3
        H[k + 1][k] = {(0, 1): upoly_const(-1)}
        if k < len(sub2):
            H[k + 2][k] = {(0, 0): upoly_const(sub2[k])}

    # Minor i (deleting row i) has leading degree-(m+1) term proportional to
    # y_2^i * y_3^{m+1-i}. Normalize so the leading term has coefficient +1.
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
    """Exact 10-generator smoothable ideal I_t for (d=4, m=2) over Q[t][y_2,y_3,y_4].

    Constructed from 3 parallel planes y_2 in {-6, 0, 6} (1 + 3 + 6 = 10 real
    distinct points at t=1) with weighted t-homogenization w(y_2)=2, w(y_3)=w(y_4)=1.
    """
    # Exact generators at t = 1 (each key is the leading deg-3 monomial)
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


def build_commuting_family(
    d: int, m: int
) -> Tuple[List[Exponent], Dict[Exponent, TMPoly], List[List[List[UPoly]]]]:
    """Return (affine_basis, generators_t, [C_2(t), ..., C_d(t)]) over Q[t]."""
    if d == 3 and m in (2, 3):
        gens_t = _build_hb_generators_d3(m)
    elif d == 4 and m == 2:
        gens_t = _build_slice_generators_d4_m2()
    else:
        raise ValueError(f"Unsupported (d, m)=({d}, {m}); supported: (3,2), (3,3), (4,2)")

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
                C[bidx[nexp]][col] = upoly_const(1)
            else:
                gen = gens_t[nexp]
                # nexp == - (gen - nexp)
                for mon_exp, coeff_poly in gen.items():
                    if mon_exp == nexp:
                        continue
                    neg_poly = {deg: -val for deg, val in coeff_poly.items()}
                    C[bidx[mon_exp]][col] = neg_poly
        Cs.append(C)
    return basis, gens_t, Cs


def verify_two_sided_certificate(d: int, m: int) -> Dict[str, object]:
    """Run pure-Python Fraction exact two-sided border-rank certificate for Q^m."""
    expected_r = comb(d + m - 1, m)

    # 1. Lower bound: middle Catalecticant rank for both Q_iso^m and Q_std^m
    q_iso_m = mpoly_pow(quadric_iso_poly(d), m, d)
    q_std_m = mpoly_pow(quadric_std_poly(d), m, d)
    cat_iso = build_middle_catalecticant(d, m, q_iso_m)
    cat_std = build_middle_catalecticant(d, m, q_std_m)
    rank_iso = exact_fraction_rank(cat_iso)
    rank_std = exact_fraction_rank(cat_std)
    assert rank_iso == expected_r, f"Cat_iso rank {rank_iso} != {expected_r}"
    assert rank_std == expected_r, f"Cat_std rank {rank_std} != {expected_r}"

    # 2. Upper bound: commuting operator family C_2(t), ..., C_d(t) in Q[t]^{r x r}
    basis, gens_t, Cs = build_commuting_family(d, m)
    r = len(basis)
    assert r == expected_r

    # 2a. Exact commutativity [C_i(t), C_j(t)] = 0 in Q[t]^{r x r}
    comm_pairs_checked = 0
    for i in range(len(Cs)):
        for j in range(i + 1, len(Cs)):
            ok = poly_mat_commutator_is_zero(Cs[i], Cs[j])
            assert ok, f"Non-commuting pair ({i+2}, {j+2}) for ({d}, {m})"
            comm_pairs_checked += 1

    # 2b. Exact cyclicity of e_0: {C^alpha e_0 : |alpha| <= m} = I_r (dim A_t = r)
    # Apply C_i(t) recursively from e_0 = basis[0] = (0,...,0)
    vec_map: Dict[Exponent, List[UPoly]] = {
        basis[0]: [upoly_const(1) if k == 0 else {} for k in range(r)]
    }
    for exp in basis[1:]:
        # Pick first nonzero coordinate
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
            expected_entry = upoly_const(1) if row == col else {}
            if v[row] != expected_entry:
                cyclic_is_identity = False
    assert cyclic_is_identity, "e_0 cyclicity / dim A_t = r check failed"

    # 2c. Exact apolarity at t = 0: every homogenized generator annihilates Q_iso^m
    apolar_checked = 0
    for lead, gen_t in gens_t.items():
        # Evaluate at t = 0 and homogenize to degree m + 1 with y_1
        gen_0_hom: MPoly = {}
        for aff_exp, p_t in gen_t.items():
            c0 = upoly_eval(p_t, Fraction(0))
            if c0 != 0:
                deg_aff = sum(aff_exp)
                y1_pow = (m + 1) - deg_aff
                assert y1_pow >= 0
                full_exp = (y1_pow,) + aff_exp
                gen_0_hom[full_exp] = c0
        rem = apply_diff_operator(gen_0_hom, q_iso_m)
        assert len(rem) == 0, f"Generator {lead} failed apolarity: {rem}"
        apolar_checked += 1

    # 2d. Exact radicality (r distinct joint eigenvalues for all t != 0):
    # Evaluate L = sum_i lam_i * C_i(1) in Q^{r x r} and check gcd(P, P') = 1.
    lam_weights = [Fraction(1), Fraction(3), Fraction(7)][: d - 1]
    C_at_1 = [poly_mat_eval(C, Fraction(1)) for C in Cs]
    L_mat = [[Fraction(0)] * r for _ in range(r)]
    for lam, C1 in zip(lam_weights, C_at_1):
        for i in range(r):
            for j in range(r):
                L_mat[i][j] += lam * C1[i][j]

    charpoly = exact_charpoly_fraction(L_mat)
    dcharpoly = upoly_deriv(charpoly)
    g = upoly_gcd(charpoly, dcharpoly)
    is_squarefree = upoly_deg(g) == 0 and g.get(0) == Fraction(1)
    assert is_squarefree, f"Charpoly not square-free: gcd={g}"

    # 2e. Check whether the t-family is purely even in t (only even powers of t)
    is_even_in_t = all(
        deg % 2 == 0
        for C in Cs
        for row in C
        for entry in row
        for deg in entry.keys()
    )

    return {
        "d": d,
        "m": m,
        "degree": 2 * m,
        "expected_border_rank": expected_r,
        "lower_bound": {
            "cat_iso_rank": rank_iso,
            "cat_std_rank": rank_std,
            "certified_lower_bound": rank_iso,
        },
        "upper_bound": {
            "num_generators": len(gens_t),
            "commutator_pairs_verified": comm_pairs_checked,
            "all_commutators_zero_in_Qt": True,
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


# ---------------------------------------------------------------------------
# High-precision joint eigenpoint extraction from C_2(1), ..., C_d(1)
# ---------------------------------------------------------------------------


def extract_border_points_hp(
    d: int, m: int, dps: int = 50
) -> Tuple[List[Tuple[mp.mpf, ...]], float]:
    """Extract the r distinct real joint eigenvalues of C_2(1), ..., C_d(1)
    to ``dps`` decimal digits using numpy initialization + mpmath Newton polish.

    Returns (points_hp, max_generator_residual_at_t1).
    """
    _, gens_t, Cs = build_commuting_family(d, m)
    r = len(Cs[0])
    C1_np = [
        np.array(
            [[float(upoly_eval(entry, Fraction(1))) for entry in row] for row in C],
            dtype=np.float64,
        )
        for C in Cs
    ]

    # Generic real combination to separate all r joint eigenspaces cleanly
    weights = [1.0, 3.17, 7.31][: d - 1]
    L_np = sum(w * M for w, M in zip(weights, C1_np))
    _, V = np.linalg.eig(L_np)

    # Extract approximate joint eigenvalues via Rayleigh quotients on C_i(1)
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

    # Polish each point to dps digits via Gauss-Newton on the exact generators at t=1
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
                # Value
                mon = c_mp
                for v_idx, e in enumerate(exp):
                    if e:
                        mon *= pt[v_idx] ** e
                val += mon
                # Partials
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
            for _ in range(12):
                F, J = eval_F_and_J(pt)
                err = max(abs(F[i, 0]) for i in range(F.rows))
                if err < mp.mpf(10) ** (-(dps + 5)):
                    break
                # Solve normal equations J^T J delta = -J^T F
                JT = J.T
                A_gn = JT * J
                b_gn = -(JT * F)
                delta = mp.lu_solve(A_gn, b_gn)
                for j in range(d - 1):
                    pt[j] += delta[j, 0]
            F_fin, _ = eval_F_and_J(pt)
            err_fin = max(abs(F_fin[i, 0]) for i in range(F_fin.rows))
            if err_fin > max_res:
                max_res = err_fin
            pts_hp.append(tuple(pt))

    # Verify all r points are pairwise distinct
    min_dist = mp.mpf("inf")
    for i in range(r):
        for j in range(i + 1, r):
            dist = mp.sqrt(sum((pts_hp[i][k] - pts_hp[j][k]) ** 2 for k in range(d - 1)))
            if dist < min_dist:
                min_dist = dist
    assert min_dist > mp.mpf("1e-3"), f"Points collided: min_dist={min_dist}"
    assert max_res < mp.mpf("1e-40"), f"Newton polish residual too large: {max_res}"
    return pts_hp, float(max_res)


# ---------------------------------------------------------------------------
# Tensor / polynomial evaluation helpers
# ---------------------------------------------------------------------------


@dataclass
class BorderProblem:
    d: int
    m: int
    r: int
    mons: List[Exponent]
    weights: List[int]
    multinomials: List[int]
    target_f64: np.ndarray
    target_hp: List[mp.mpf]
    target_norm_f64: float
    target_norm_hp: mp.mpf
    pts_hp: List[Tuple[mp.mpf, ...]]
    pts_f64: List[Tuple[float, ...]]
    A1_f64: np.ndarray
    A1_hp: mp.matrix


def build_border_problem(d: int, m: int, dps: int = 50) -> BorderProblem:
    """Precompute basis, target Q_iso^m, and border family A(1) for (d, m)."""
    mons = monomials_of_degree(d, 2 * m)
    weights = [weight_of_full_exp(e) for e in mons]
    mults = [multinomial_coeff(2 * m, e) for e in mons]
    q_iso_m = mpoly_pow(quadric_iso_poly(d), m, d)

    with mp.workdps(dps):
        target_hp = [
            mp.mpf(q_iso_m.get(e, Fraction(0)).numerator)
            / mp.mpf(q_iso_m.get(e, Fraction(0)).denominator)
            for e in mons
        ]
        target_norm_hp = mp.sqrt(sum(v * v for v in target_hp))
        target_f64 = np.array([float(v) for v in target_hp], dtype=np.float64)
        target_norm_f64 = float(np.linalg.norm(target_f64))

        pts_hp, _ = extract_border_points_hp(d, m, dps=dps)
        pts_f64 = [tuple(float(x) for x in pt) for pt in pts_hp]
        r = len(pts_hp)

        A1_hp = mp.matrix(len(mons), r)
        A1_f64 = np.empty((len(mons), r), dtype=np.float64)
        for k, pt in enumerate(pts_hp):
            ell1_hp = [mp.mpf(1), pt[0]] + list(pt[1:])
            ell1_f64 = [1.0, float(pt[0])] + [float(x) for x in pt[1:]]
            for row_i, exp in enumerate(mons):
                val_hp = mp.mpf(mults[row_i])
                val_f64 = float(mults[row_i])
                for v_idx, e in enumerate(exp):
                    if e:
                        val_hp *= ell1_hp[v_idx] ** e
                        val_f64 *= ell1_f64[v_idx] ** e
                A1_hp[row_i, k] = val_hp
                A1_f64[row_i, k] = val_f64

    return BorderProblem(
        d=d,
        m=m,
        r=r,
        mons=mons,
        weights=weights,
        multinomials=mults,
        target_f64=target_f64,
        target_hp=target_hp,
        target_norm_f64=target_norm_f64,
        target_norm_hp=target_norm_hp,
        pts_hp=pts_hp,
        pts_f64=pts_f64,
        A1_f64=A1_f64,
        A1_hp=A1_hp,
    )


def eval_rank_r_sum_f64(
    prob: BorderProblem, c_f64: np.ndarray, t: float
) -> np.ndarray:
    """Evaluate sum_{k=1}^r c_k * ell_k(t)^{2m} directly in float64."""
    scales = np.array([t ** w for w in prob.weights], dtype=np.float64)
    A_t = scales[:, None] * prob.A1_f64
    return A_t @ c_f64


def eval_rank_r_sum_fsum(
    prob: BorderProblem, c_f64: np.ndarray, t: float
) -> np.ndarray:
    """Evaluate sum_{k=1}^r c_k * ell_k(t)^{2m} using Shewchuk exact fsum."""
    out = np.empty(len(prob.mons), dtype=np.float64)
    for row_i, w in enumerate(prob.weights):
        scale = t ** w
        terms = [
            float(c_f64[k]) * (scale * float(prob.A1_f64[row_i, k]))
            for k in range(prob.r)
        ]
        out[row_i] = fsum(terms)
    return out


def eval_rank_r_sum_hp(
    prob: BorderProblem, c_hp: Sequence[mp.mpf], t: float, dps: int = 50
) -> List[mp.mpf]:
    """Evaluate sum_{k=1}^r c_k * ell_k(t)^{2m} in dps-digit mpmath."""
    with mp.workdps(dps):
        t_mp = mp.mpf(t)
        out: List[mp.mpf] = []
        for row_i, w in enumerate(prob.weights):
            scale = t_mp ** w
            acc = mp.mpf(0)
            for k in range(prob.r):
                acc += c_hp[k] * (scale * prob.A1_hp[row_i, k])
            out.append(acc)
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


def solve_naive_float64(prob: BorderProblem, t: float, dps: int = 50) -> Dict[str, float]:
    """Naive single-step float64 least squares on A(t) (output rank strictly r)."""
    scales = np.array([t ** w for w in prob.weights], dtype=np.float64)
    A_t = scales[:, None] * prob.A1_f64
    c_f64, _, _, s = np.linalg.lstsq(A_t, prob.target_f64, rcond=None)
    cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")

    recon_f64 = A_t @ c_f64
    err_f64 = float(np.linalg.norm(recon_f64 - prob.target_f64) / prob.target_norm_f64)

    with mp.workdps(dps):
        c_as_hp = [mp.mpf(float(x)) for x in c_f64]
        recon_hp = eval_rank_r_sum_hp(prob, c_as_hp, t, dps=dps)
        err_true_hp = rel_err_hp(prob, recon_hp, dps=dps)

    return {
        "t": float(t),
        "output_rank": prob.r,
        "cond_A": cond,
        "rel_err_f64_eval": err_f64,
        "rel_err_true_hp_eval": err_true_hp,
        "max_abs_weight": float(np.max(np.abs(c_f64))),
    }


def solve_graded_equilibrated(
    prob: BorderProblem, t: float, dps: int = 50
) -> Dict[str, float]:
    """Strict rank-r graded equilibrated solver (output rank strictly r).

    Exploits the exact grading A(t) = diag(t^{w(alpha)}) A(1) to solve the
    t-independent subsystem A_{<= 2m}(1) c_0 = y_{<= 2m} with constant O(1)
    condition number, then sets c(t) = t^{-2m} c_0.

    Reports three honest evaluations at the same step t:
      1. float64 c_0 + naive float64 summation (reveals summation cancellation),
      2. float64 c_0 + Shewchuk exact fsum (isolates float64 c_0 solver error),
      3. 50-digit mpmath refined c_0 + mpmath evaluation (pure O(t^p) truncation).
    """
    mask_le = np.array([w <= 2 * prob.m for w in prob.weights], dtype=bool)
    A1_le_f64 = prob.A1_f64[mask_le, :]
    y_le_f64 = prob.target_f64[mask_le]

    c0_f64, _, _, s = np.linalg.lstsq(A1_le_f64, y_le_f64, rcond=None)
    cond_le = float(s[0] / s[-1])
    c_t_f64 = c0_f64 * (t ** (-2 * prob.m))

    recon_f64 = eval_rank_r_sum_f64(prob, c_t_f64, t)
    err_f64_eval = float(
        np.linalg.norm(recon_f64 - prob.target_f64) / prob.target_norm_f64
    )

    recon_fsum = eval_rank_r_sum_fsum(prob, c_t_f64, t)
    err_fsum_eval = float(
        np.linalg.norm(recon_fsum - prob.target_f64) / prob.target_norm_f64
    )

    # High-precision refinement of c_0 on A_{<= 2m}(1) (normal equations in mpmath)
    with mp.workdps(dps):
        row_indices = [i for i, w in enumerate(prob.weights) if w <= 2 * prob.m]
        A_le_hp = mp.matrix(len(row_indices), prob.r)
        y_le_hp = mp.matrix(len(row_indices), 1)
        for new_i, old_i in enumerate(row_indices):
            y_le_hp[new_i, 0] = prob.target_hp[old_i]
            for k in range(prob.r):
                A_le_hp[new_i, k] = prob.A1_hp[old_i, k]
        AT = A_le_hp.T
        c0_hp_mat = mp.lu_solve(AT * A_le_hp, AT * y_le_hp)
        t_mp = mp.mpf(t)
        scale_c = t_mp ** (-2 * prob.m)
        c_t_hp = [c0_hp_mat[k, 0] * scale_c for k in range(prob.r)]
        recon_hp = eval_rank_r_sum_hp(prob, c_t_hp, t, dps=dps)
        err_hp_refine = rel_err_hp(prob, recon_hp, dps=dps)

    return {
        "t": float(t),
        "output_rank": prob.r,
        "cond_A_le": cond_le,
        "rel_err_f64_eval": err_f64_eval,
        "rel_err_fsum_eval": err_fsum_eval,
        "rel_err_hp_refined": err_hp_refine,
        "max_abs_weight": float(np.max(np.abs(c_t_f64))),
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
) -> Dict[str, object]:
    """Multi-step Richardson extrapolation as a limit-tensor verifier.

    WARNING: This method combines L steps (or 2*L steps if symmetrize_even=True),
    producing a linear combination of output_rank = L * r (or 2 * L * r) powers
    of linear forms. It is NOT a rank-r decomposer.
    """
    with mp.workdps(dps):
        # Compute exact c_0 in mpmath once
        row_indices = [i for i, w in enumerate(prob.weights) if w <= 2 * prob.m]
        A_le_hp = mp.matrix(len(row_indices), prob.r)
        y_le_hp = mp.matrix(len(row_indices), 1)
        for new_i, old_i in enumerate(row_indices):
            y_le_hp[new_i, 0] = prob.target_hp[old_i]
            for k in range(prob.r):
                A_le_hp[new_i, k] = prob.A1_hp[old_i, k]
        AT = A_le_hp.T
        c0_hp_mat = mp.lu_solve(AT * A_le_hp, AT * y_le_hp)

        ts = [t0 / (2.0 ** j) for j in range(L)]
        r_ws = richardson_weights(ts, power_step=power_step)

        combined = [mp.mpf(0) for _ in range(len(prob.mons))]
        for t_j, w_j in zip(ts, r_ws):
            t_mp = mp.mpf(t_j)
            scale_c = t_mp ** (-2 * prob.m)
            c_pos = [c0_hp_mat[k, 0] * scale_c for k in range(prob.r)]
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

    return {
        "t0": float(t0),
        "L": L,
        "power_step": power_step,
        "symmetrize_even": symmetrize_even,
        "base_rank": prob.r,
        "output_rank": out_rank,
        "is_rank_r_preserving": (out_rank == prob.r),
        "rel_err_hp": err,
    }
