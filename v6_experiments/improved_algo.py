from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations_with_replacement
from math import factorial, gcd, isqrt
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import sympy as sp

RationalLike = Union[int, Fraction, sp.Rational]


def to_fraction(val: Any) -> Fraction:
    """Convert int, Fraction, or SymPy Rational/Integer to exact Fraction."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val), 1)
    if isinstance(val, sp.Rational):
        return Fraction(int(val.p), int(val.q))
    if isinstance(val, str):
        return Fraction(val)
    raise TypeError(f"Expected exact rational value, got {type(val).__name__}: {val!r}")


def lcm_int(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a // gcd(a, b) * b)


def generate_monomials(n_vars: int, degree: int) -> List[Tuple[int, ...]]:
    """Generate all exponent tuples of degree `degree` in `n_vars` variables (canonical rev-lex)."""
    if n_vars <= 0 or degree < 0:
        raise ValueError("n_vars must be positive and degree must be non-negative.")
    monomials: List[Tuple[int, ...]] = []
    for comb in combinations_with_replacement(range(n_vars), degree):
        exp = [0] * n_vars
        for idx in comb:
            exp[idx] += 1
        monomials.append(tuple(exp))
    monomials.sort(reverse=True)
    return monomials


def make_standard_hyperbolic_quadric(n_vars: int) -> List[List[Fraction]]:
    """
    Construct the symmetric matrix M_Q for the standard hyperbolic quadric:
      - Even n = 2m:     Q = sum_{i=1}^m u_i v_i
      - Odd  n = 2m + 1: Q = sum_{i=1}^m u_i v_i + z^2
    where Q(x) = x^T M_Q x.
    """
    if n_vars < 2:
        raise ValueError("Standard hyperbolic quadric requires at least 2 variables.")
    M = [[Fraction(0) for _ in range(n_vars)] for _ in range(n_vars)]
    m = n_vars // 2
    for i in range(m):
        M[2 * i][2 * i + 1] = Fraction(1, 2)
        M[2 * i + 1][2 * i] = Fraction(1, 2)
    if n_vars % 2 == 1:
        M[n_vars - 1][n_vars - 1] = Fraction(1, 1)
    return M


def make_sum_of_squares_quadric(n_vars: int) -> List[List[Fraction]]:
    """Construct the symmetric matrix M_Q = I_n for the non-split rational quadric Q = sum x_i^2."""
    M = [[Fraction(0) for _ in range(n_vars)] for _ in range(n_vars)]
    for i in range(n_vars):
        M[i][i] = Fraction(1, 1)
    return M


def is_standard_hyperbolic_quadric(
    quadric_matrix: Sequence[Sequence[RationalLike]],
) -> Tuple[bool, str]:
    """
    Explicitly detect whether the symmetric matrix M_Q represents a quadric in
    standard hyperbolic coordinates:
      - Even n = 2m:     Q = c * sum_{i=1}^m u_i v_i            (c != 0)
      - Odd  n = 2m + 1: Q = c * sum_{i=1}^m u_i v_i + gamma z^2 (c != 0, gamma != 0)
    Non-split rational quadrics (e.g. sum x_i^2) and general dense transformed
    quadrics strictly return False.
    """
    n = len(quadric_matrix)
    if n < 2:
        return False, "dimension_lt_2"
    M = [[to_fraction(quadric_matrix[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        if len(quadric_matrix[i]) != n:
            return False, "non_square_matrix"
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                return False, "non_symmetric_quadric"

    m = n // 2
    ref_pair_val = M[0][1]
    if ref_pair_val == 0:
        return False, "missing_hyperbolic_pair_term"

    for i in range(n):
        for j in range(n):
            if i < 2 * m and j < 2 * m:
                if (i % 2 == 0 and j == i + 1) or (i % 2 == 1 and j == i - 1):
                    if M[i][j] != ref_pair_val:
                        return False, "non_uniform_hyperbolic_pair_weight"
                else:
                    if M[i][j] != 0:
                        return False, "nonzero_non_hyperbolic_entry"
            elif n % 2 == 1 and i == n - 1 and j == n - 1:
                if M[i][j] == 0:
                    return False, "degenerate_z_squared_term"
            else:
                if M[i][j] != 0:
                    return False, "nonzero_cross_term_with_z"

    return True, "standard_hyperbolic"


def expand_quadric_power(
    quadric_matrix: Sequence[Sequence[RationalLike]],
    d: int,
    monomials: Optional[Sequence[Tuple[int, ...]]] = None,
) -> List[Fraction]:
    """
    Compute the exact coefficient vector of Q(x)^d in S^{2d}(Q^n).
    Uses exact multinomial expansion in hyperbolic coordinates when applicable,
    and exact SymPy polynomial expansion for general quadrics.
    """
    n = len(quadric_matrix)
    M = [[to_fraction(quadric_matrix[i][j]) for j in range(n)] for i in range(n)]
    if monomials is None:
        monomials = generate_monomials(n, 2 * d)
    mon_to_idx = {mon: idx for idx, mon in enumerate(monomials)}
    vec = [Fraction(0)] * len(monomials)

    is_hyp, _ = is_standard_hyperbolic_quadric(M)
    if is_hyp:
        m = n // 2
        c_pair = Fraction(2) * M[0][1]  # coeff of u_i * v_i
        gamma = M[n - 1][n - 1] if (n % 2 == 1) else Fraction(0)
        d_fact = factorial(d)
        n_parts = m + (n % 2)

        def _enum_comp(remaining: int, parts_left: int, prefix: List[int]) -> None:
            if parts_left == 1:
                comp = prefix + [remaining]
                exp = [0] * n
                denom = 1
                coeff = Fraction(1)
                for i in range(m):
                    ai = comp[i]
                    exp[2 * i] = ai
                    exp[2 * i + 1] = ai
                    denom *= factorial(ai)
                    if ai > 0:
                        coeff *= c_pair**ai
                if n % 2 == 1:
                    cz = comp[m]
                    exp[n - 1] = 2 * cz
                    denom *= factorial(cz)
                    if cz > 0:
                        coeff *= gamma**cz
                vec[mon_to_idx[tuple(exp)]] = coeff * Fraction(d_fact, denom)
                return
            for val in range(remaining + 1):
                _enum_comp(remaining - val, parts_left - 1, prefix + [val])

        _enum_comp(d, n_parts, [])
        return vec

    xs = sp.symbols(f"x0:{n}")
    Q_expr = sp.Integer(0)
    for i in range(n):
        if M[i][i] != 0:
            Q_expr += sp.Rational(M[i][i].numerator, M[i][i].denominator) * xs[i] ** 2
        for j in range(i + 1, n):
            if M[i][j] != 0:
                val = Fraction(2) * M[i][j]
                Q_expr += sp.Rational(val.numerator, val.denominator) * xs[i] * xs[j]
    poly = sp.Poly(sp.expand(Q_expr**d), *xs)
    for mon, coeff in poly.terms():
        vec[mon_to_idx[mon]] = to_fraction(coeff)
    return vec


def apply_reynolds_projection(
    vec: Sequence[RationalLike],
    monomials: Sequence[Tuple[int, ...]],
    n_vars: int,
    weyl_group: str = "hyperoctahedral",
) -> List[Fraction]:
    """
    Apply the exact Reynolds projection R_G = R_W o R_T onto the G-invariant subspace
    in standard hyperbolic coordinates:
      1. Torus T = (G_m)^m: exact weight-zero filtration (a_i == b_i for all i = 1..m).
      2. Finite Weyl group W:
         - "hyperoctahedral": B_m = S_m x| (Z/2)^m, |W| = 2^m * m!
         - "symmetric":       S_m,                 |W| = m!
         Exact orbit averaging over W.
    """
    if weyl_group not in ("hyperoctahedral", "symmetric"):
        raise ValueError(f"Unsupported weyl_group: {weyl_group!r}")
    m = n_vars // 2
    has_z = (n_vars % 2) == 1
    fvec = [to_fraction(v) for v in vec]

    orbit_indices: Dict[Tuple[Tuple[int, ...], int], List[int]] = {}
    for idx, exp in enumerate(monomials):
        is_weight_zero = True
        pair_exps: List[int] = []
        for i in range(m):
            if exp[2 * i] != exp[2 * i + 1]:
                is_weight_zero = False
                break
            pair_exps.append(exp[2 * i])
        if not is_weight_zero:
            continue
        cz = exp[n_vars - 1] if has_z else 0
        if has_z and (cz % 2 == 1) and weyl_group == "hyperoctahedral":
            continue
        key = (tuple(sorted(pair_exps, reverse=True)), cz)
        orbit_indices.setdefault(key, []).append(idx)

    projected = [Fraction(0)] * len(monomials)
    for idxs in orbit_indices.values():
        avg = sum((fvec[idx] for idx in idxs), Fraction(0)) / Fraction(len(idxs))
        for idx in idxs:
            projected[idx] = avg
    return projected


@dataclass
class EquivariantBasisResult:
    n_vars: int
    d: int
    degree: int
    full_dim: int
    reduced_dim: int
    compression_ratio: float
    used_hyperbolic_fast_path: bool
    is_standard_hyperbolic: bool
    non_invariant_exact_zero: bool
    basis_g_stable: bool
    fallback_reason: Optional[str]
    weyl_group_label: str
    weyl_group_order: int
    min_prime_bound: int
    existence_decoupled_from_complement_kernel: bool
    monomials: List[Tuple[int, ...]]
    orbits: List[List[int]]
    orbit_keys: List[Tuple[Tuple[int, ...], int]]
    non_invariant_max_abs: Optional[float]

    def assert_prime_valid(self, p: int) -> None:
        """Assert p > max(d + 1, |W|) as required for exact orbit averaging mod p."""
        if p <= self.min_prime_bound:
            raise AssertionError(
                f"Prime p={p} violates p > max(d+1, |W|) = {self.min_prime_bound} "
                f"(d={self.d}, |W|={self.weyl_group_order}, group={self.weyl_group_label})."
            )

    def project_vector(self, vec: Sequence[RationalLike]) -> List[Fraction]:
        """Project a full-space vector onto the equivariant basis (or identity on fallback)."""
        fvec = [to_fraction(v) for v in vec]
        if not self.used_hyperbolic_fast_path:
            return fvec
        return [
            sum((fvec[idx] for idx in orb), Fraction(0)) / Fraction(len(orb))
            for orb in self.orbits
        ]

    def project_matrix(
        self, mat: Sequence[Sequence[RationalLike]]
    ) -> List[List[Fraction]]:
        """Project rows of a full-space matrix onto the equivariant basis."""
        if not self.used_hyperbolic_fast_path:
            return [[to_fraction(v) for v in row] for row in mat]
        n_cols = len(mat[0]) if mat else 0
        out: List[List[Fraction]] = []
        for orb in self.orbits:
            k = Fraction(len(orb))
            row_proj = [
                sum((to_fraction(mat[idx][j]) for idx in orb), Fraction(0)) / k
                for j in range(n_cols)
            ]
            out.append(row_proj)
        return out


def build_equivariant_basis(
    n_vars: int,
    d: int,
    quadric_matrix: Sequence[Sequence[RationalLike]],
    target_vec: Optional[Sequence[RationalLike]] = None,
    basis_matrix: Optional[Sequence[Sequence[RationalLike]]] = None,
    weyl_group: str = "hyperoctahedral",
    check_prime: Optional[int] = None,
) -> EquivariantBasisResult:
    """
    Build the exact equivariant basis for S^{2d}(Q^n) under G = T x| W.
    """
    if weyl_group not in ("hyperoctahedral", "symmetric"):
        raise ValueError(f"Unsupported weyl_group: {weyl_group!r}")

    degree = 2 * d
    monomials = generate_monomials(n_vars, degree)
    full_dim = len(monomials)
    m = n_vars // 2

    if weyl_group == "hyperoctahedral":
        weyl_label = f"hyperoctahedral: S_{m} x| (Z/2)^{m}"
        weyl_order = (2**m) * factorial(m)
    else:
        weyl_label = f"symmetric: S_{m}"
        weyl_order = factorial(m)

    min_prime_bound = max(d + 1, weyl_order)
    if check_prime is not None:
        assert check_prime > min_prime_bound, (
            f"Prime {check_prime} must satisfy p > max(d+1, |W|) = {min_prime_bound}"
        )

    is_hyp, hyp_reason = is_standard_hyperbolic_quadric(quadric_matrix)

    if target_vec is None:
        target_f = expand_quadric_power(quadric_matrix, d, monomials)
    else:
        if len(target_vec) != full_dim:
            raise ValueError(
                f"target_vec length {len(target_vec)} != full_dim {full_dim}"
            )
        target_f = [to_fraction(v) for v in target_vec]

    if is_hyp:
        proj_target = apply_reynolds_projection(target_f, monomials, n_vars, weyl_group)
        diff = [target_f[i] - proj_target[i] for i in range(full_dim)]
        non_inv_zero = all(c == 0 for c in diff)
        non_inv_max: Optional[float] = float(max((abs(c) for c in diff), default=Fraction(0)))
    else:
        non_inv_zero = False
        non_inv_max = None

    basis_g_stable = True
    if is_hyp and basis_matrix is not None:
        if len(basis_matrix) != full_dim:
            raise ValueError(
                f"basis_matrix row count {len(basis_matrix)} != full_dim {full_dim}"
            )
        n_cols = len(basis_matrix[0]) if basis_matrix else 0
        for j in range(n_cols):
            col = [to_fraction(basis_matrix[i][j]) for i in range(full_dim)]
            col_proj = apply_reynolds_projection(col, monomials, n_vars, weyl_group)
            if any(col[i] != col_proj[i] for i in range(full_dim)):
                basis_g_stable = False
                break

    fallback_reason: Optional[str] = None
    if not is_hyp:
        fallback_reason = f"non_hyperbolic_quadric:{hyp_reason}"
    elif not non_inv_zero:
        fallback_reason = "target_not_G_invariant"
    elif not basis_g_stable:
        fallback_reason = "basis_not_G_stable"

    if fallback_reason is not None:
        return EquivariantBasisResult(
            n_vars=n_vars,
            d=d,
            degree=degree,
            full_dim=full_dim,
            reduced_dim=full_dim,
            compression_ratio=1.0,
            used_hyperbolic_fast_path=False,
            is_standard_hyperbolic=is_hyp,
            non_invariant_exact_zero=non_inv_zero,
            basis_g_stable=basis_g_stable,
            fallback_reason=fallback_reason,
            weyl_group_label=weyl_label,
            weyl_group_order=weyl_order,
            min_prime_bound=min_prime_bound,
            existence_decoupled_from_complement_kernel=True,
            monomials=monomials,
            orbits=[[i] for i in range(full_dim)],
            orbit_keys=[],
            non_invariant_max_abs=non_inv_max,
        )

    has_z = (n_vars % 2) == 1
    orbit_map: Dict[Tuple[Tuple[int, ...], int], List[int]] = {}
    for idx, exp in enumerate(monomials):
        is_wz = True
        pair_exps: List[int] = []
        for i in range(m):
            if exp[2 * i] != exp[2 * i + 1]:
                is_wz = False
                break
            pair_exps.append(exp[2 * i])
        if not is_wz:
            continue
        cz = exp[n_vars - 1] if has_z else 0
        key = (tuple(sorted(pair_exps, reverse=True)), cz)
        orbit_map.setdefault(key, []).append(idx)

    orbit_keys = sorted(orbit_map.keys(), reverse=True)
    orbits = [orbit_map[k] for k in orbit_keys]
    reduced_dim = len(orbits)

    return EquivariantBasisResult(
        n_vars=n_vars,
        d=d,
        degree=degree,
        full_dim=full_dim,
        reduced_dim=reduced_dim,
        compression_ratio=float(full_dim) / float(reduced_dim),
        used_hyperbolic_fast_path=True,
        is_standard_hyperbolic=True,
        non_invariant_exact_zero=True,
        basis_g_stable=True,
        fallback_reason=None,
        weyl_group_label=weyl_label,
        weyl_group_order=weyl_order,
        min_prime_bound=min_prime_bound,
        existence_decoupled_from_complement_kernel=True,
        monomials=monomials,
        orbits=orbits,
        orbit_keys=orbit_keys,
        non_invariant_max_abs=0.0,
    )


def build_g_averaged_power_column(
    n_vars: int,
    d: int,
    pair_products: Sequence[RationalLike],
    z_sq_coeff: RationalLike = 0,
    monomials: Optional[Sequence[Tuple[int, ...]]] = None,
    weyl_group: str = "hyperoctahedral",
) -> List[Fraction]:
    """
    Construct the exact full-space coefficient vector of R_G(L^{2d}) where
    L(u, v, z) = sum_{i=1}^m (alpha_i u_i + beta_i v_i) + gamma z with
    alpha_i * beta_i = pair_products[i] and gamma^2 = z_sq_coeff.
    """
    m = n_vars // 2
    has_z = (n_vars % 2) == 1
    if len(pair_products) != m:
        raise ValueError(f"Expected {m} pair_products, got {len(pair_products)}")
    if monomials is None:
        monomials = generate_monomials(n_vars, 2 * d)

    pprods = [to_fraction(v) for v in pair_products]
    zsq = to_fraction(z_sq_coeff)
    fact_2d = factorial(2 * d)

    raw = [Fraction(0)] * len(monomials)
    for idx, exp in enumerate(monomials):
        is_wz = True
        denom = 1
        val = Fraction(1)
        for i in range(m):
            if exp[2 * i] != exp[2 * i + 1]:
                is_wz = False
                break
            ai = exp[2 * i]
            denom *= factorial(ai) ** 2
            if ai > 0:
                val *= pprods[i] ** ai
        if not is_wz:
            continue
        if has_z:
            cz = exp[n_vars - 1]
            if cz % 2 != 0:
                continue
            denom *= factorial(cz)
            if cz > 0:
                val *= zsq ** (cz // 2)
        raw[idx] = val * Fraction(fact_2d, denom)

    return apply_reynolds_projection(raw, monomials, n_vars, weyl_group=weyl_group)


# =============================================================================
# Block Lower-Triangular Expansion over F_p[eps]/(eps^{K+1}) + CRT/Wang Engine
# =============================================================================


def expand_power_series_system(
    A_blocks: Sequence[Sequence[Sequence[RationalLike]]],
    b_blocks: Sequence[Sequence[RationalLike]],
) -> Tuple[List[List[Fraction]], List[Fraction]]:
    """
    Expand A(eps) x(eps) = b(eps) mod eps^{K+1} into the exact block lower-triangular
    linear system of size (K+1)*M x (K+1)*N over Q.
    """
    K_plus_1 = len(A_blocks)
    if K_plus_1 == 0 or len(b_blocks) != K_plus_1:
        raise ValueError("A_blocks and b_blocks must have the same positive length K+1.")
    M = len(A_blocks[0])
    N = len(A_blocks[0][0]) if M > 0 else 0

    A_exact = [
        [[to_fraction(A_blocks[k][i][j]) for j in range(N)] for i in range(M)]
        for k in range(K_plus_1)
    ]
    b_exact = [[to_fraction(b_blocks[k][i]) for i in range(M)] for k in range(K_plus_1)]

    total_rows = K_plus_1 * M
    total_cols = K_plus_1 * N
    A_exp = [[Fraction(0) for _ in range(total_cols)] for _ in range(total_rows)]
    b_exp = [Fraction(0) for _ in range(total_rows)]

    for r_blk in range(K_plus_1):
        row_off = r_blk * M
        for i in range(M):
            b_exp[row_off + i] = b_exact[r_blk][i]
        for c_blk in range(r_blk + 1):
            blk = A_exact[r_blk - c_blk]
            col_off = c_blk * N
            for i in range(M):
                for j in range(N):
                    val = blk[i][j]
                    if val != 0:
                        A_exp[row_off + i][col_off + j] = val

    return A_exp, b_exp


def verify_exact_linear_system(
    A_exact: Sequence[Sequence[RationalLike]],
    b_exact: Sequence[RationalLike],
    x_exact: Sequence[RationalLike],
) -> Tuple[bool, Fraction]:
    """
    Verify A_exact * x_exact == b_exact using exact arbitrary-precision Fraction arithmetic.
    """
    m = len(A_exact)
    n = len(x_exact)
    if len(b_exact) != m:
        raise ValueError(f"Row mismatch: len(A)={m} vs len(b)={len(b_exact)}")
    x_f = [to_fraction(v) for v in x_exact]
    max_res = Fraction(0)
    for i in range(m):
        row = A_exact[i]
        if len(row) != n:
            raise ValueError(f"Col mismatch at row {i}: len(row)={len(row)} vs len(x)={n}")
        lhs = Fraction(0)
        for j in range(n):
            a_ij = row[j]
            if a_ij != 0 and x_f[j] != 0:
                lhs += to_fraction(a_ij) * x_f[j]
        res = abs(lhs - to_fraction(b_exact[i]))
        if res > max_res:
            max_res = res
    return (max_res == 0), max_res


def _clear_denominators_system(
    A: Sequence[Sequence[Fraction]], b: Sequence[Fraction]
) -> Tuple[List[List[int]], List[int], int]:
    """
    Scale each row by the LCM of its denominators so the system has exact integer entries.
    """
    m = len(A)
    n = len(A[0]) if m > 0 else 0
    A_int: List[List[int]] = []
    b_int: List[int] = []
    global_lcm = 1
    for i in range(m):
        row_lcm = b[i].denominator
        for j in range(n):
            d = A[i][j].denominator
            if d != 1:
                row_lcm = lcm_int(row_lcm, d)
        global_lcm = lcm_int(global_lcm, row_lcm)
        A_int.append([A[i][j].numerator * (row_lcm // A[i][j].denominator) for j in range(n)])
        b_int.append(b[i].numerator * (row_lcm // b[i].denominator))
    return A_int, b_int, global_lcm


def _solve_rref_mod_p(
    A_int: Sequence[Sequence[int]],
    b_int: Sequence[int],
    p: int,
) -> Tuple[bool, int, Tuple[int, ...], Optional[List[int]]]:
    """
    Compute canonical Reduced Row Echelon Form of [A | b] over F_p.
    Free (non-pivot) variables are locked to 0.
    """
    m = len(A_int)
    n = len(A_int[0]) if m > 0 else 0

    use_numpy = p < (1 << 30) and m > 0 and n > 0
    if use_numpy:
        aug = np.empty((m, n + 1), dtype=np.int64)
        for i in range(m):
            aug[i, :n] = [v % p for v in A_int[i]]
            aug[i, n] = b_int[i] % p

        pivot_cols: List[int] = []
        pivot_row = 0
        for col in range(n):
            if pivot_row >= m:
                break
            sub = aug[pivot_row:, col]
            nz = np.flatnonzero(sub)
            if nz.size == 0:
                continue
            sel = pivot_row + int(nz[0])
            if sel != pivot_row:
                aug[[pivot_row, sel]] = aug[[sel, pivot_row]]
            piv_val = int(aug[pivot_row, col])
            inv_piv = pow(piv_val, -1, p)
            if inv_piv != 1:
                aug[pivot_row, col:] = (aug[pivot_row, col:] * inv_piv) % p
            factors = aug[:, col].copy()
            factors[pivot_row] = 0
            nz_rows = np.flatnonzero(factors)
            if nz_rows.size > 0:
                aug[nz_rows, col:] = (
                    aug[nz_rows, col:]
                    - factors[nz_rows, None] * aug[pivot_row, col:]
                ) % p
            pivot_cols.append(col)
            pivot_row += 1

        rank = len(pivot_cols)
        if rank < m and np.any(aug[rank:, n] != 0):
            return False, rank, tuple(pivot_cols), None

        sol = [0] * n
        for r_idx, c_idx in enumerate(pivot_cols):
            sol[c_idx] = int(aug[r_idx, n])
        return True, rank, tuple(pivot_cols), sol

    aug_py = [[v % p for v in A_int[i]] + [b_int[i] % p] for i in range(m)]
    pivot_cols = []
    pivot_row = 0
    for col in range(n):
        if pivot_row >= m:
            break
        sel = -1
        for r in range(pivot_row, m):
            if aug_py[r][col] != 0:
                sel = r
                break
        if sel == -1:
            continue
        if sel != pivot_row:
            aug_py[pivot_row], aug_py[sel] = aug_py[sel], aug_py[pivot_row]
        inv_piv = pow(aug_py[pivot_row][col], -1, p)
        if inv_piv != 1:
            row_p = aug_py[pivot_row]
            for j in range(col, n + 1):
                row_p[j] = (row_p[j] * inv_piv) % p
        row_p = aug_py[pivot_row]
        for r in range(m):
            if r == pivot_row:
                continue
            fac = aug_py[r][col]
            if fac != 0:
                row_r = aug_py[r]
                for j in range(col, n + 1):
                    row_r[j] = (row_r[j] - fac * row_p[j]) % p
        pivot_cols.append(col)
        pivot_row += 1

    rank = len(pivot_cols)
    for r in range(rank, m):
        if aug_py[r][n] != 0:
            return False, rank, tuple(pivot_cols), None

    sol = [0] * n
    for r_idx, c_idx in enumerate(pivot_cols):
        sol[c_idx] = aug_py[r_idx][n]
    return True, rank, tuple(pivot_cols), sol


def wang_rational_reconstruct(a: int, M: int) -> Optional[Fraction]:
    a %= M
    if a == 0:
        return Fraction(0, 1)
    if M <= 2:
        return None
    B = isqrt((M - 1) // 2)
    if B < 1:
        return None

    r0, r1 = M, a
    t0, t1 = 0, 1
    while r1 > B:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1

    if t1 < 0:
        r1 = -r1
        t1 = -t1
    if t1 == 0 or t1 > B or abs(r1) > B:
        return None
    if gcd(abs(r1), t1) != 1:
        return None
    if (a * t1 - r1) % M != 0:
        return None
    return Fraction(r1, t1)


def _crt_combine_vector(
    crt_vals: Optional[List[int]],
    crt_mod: int,
    new_vals: Sequence[int],
    p: int,
) -> Tuple[List[int], int]:
    if crt_vals is None or crt_mod == 1:
        return [v % p for v in new_vals], p
    inv_m = pow(crt_mod % p, -1, p)
    new_mod = crt_mod * p
    combined = [
        x + crt_mod * (((y - x) * inv_m) % p)
        for x, y in zip(crt_vals, new_vals)
    ]
    return combined, new_mod


def _is_better_profile(
    rank_new: int,
    pivots_new: Tuple[int, ...],
    r_max: int,
    best_pivots: Optional[Tuple[int, ...]],
) -> int:
    if best_pivots is None:
        return 1
    if rank_new > r_max:
        return 1
    if rank_new < r_max:
        return -1
    if pivots_new < best_pivots:
        return 1
    if pivots_new > best_pivots:
        return -1
    return 0


def _compute_numerical_diagnostics(
    A_exact: Sequence[Sequence[Fraction]],
    b_exact: Sequence[Fraction],
) -> Tuple[float, float, float]:
    m = len(A_exact)
    n = len(A_exact[0]) if m > 0 else 0
    if m == 0 or n == 0:
        return 1.0, 0.0, 0.0
    A_f = np.array([[float(v) for v in row] for row in A_exact], dtype=np.float64)
    b_f = np.array([float(v) for v in b_exact], dtype=np.float64)
    svals = np.linalg.svd(A_f, compute_uv=False)
    pos = svals[svals > 0]
    if pos.size == 0 or pos.size < min(m, n):
        cond = float("inf")
    else:
        cond = float(pos[0] / pos[-1])
    x_ls, _, _, _ = np.linalg.lstsq(A_f, b_f, rcond=None)
    res_norm = float(np.linalg.norm(A_f @ x_ls - b_f))
    b_norm = float(np.linalg.norm(b_f))
    rel_res = res_norm / max(1.0, b_norm)
    return cond, res_norm, rel_res


def _generate_default_primes(count: int, min_prime: int = 1_000_000_007) -> List[int]:
    primes: List[int] = []
    cur = max(min_prime, 1_000_000_006)
    while len(primes) < count:
        cur = int(sp.nextprime(cur))
        primes.append(cur)
    return primes


@dataclass
class CertificateResult:
    status: str
    certified: bool
    solution: Optional[List[Fraction]]
    solution_blocks: Optional[List[List[Fraction]]]
    rank: int
    pivot_cols: Tuple[int, ...]
    primes_used: List[int]
    confirmation_prime: Optional[int]
    bad_primes_skipped: int
    crt_resets: int
    exact_residual_max: Optional[Fraction]
    exact_verified_on_original: bool
    numerical_condition_number: float
    numerical_residual_norm: float
    numerical_rel_residual: float
    notes: List[str] = field(default_factory=list)


class HybridCertificateEngine:
    def __init__(
        self,
        false_positive_tol: float = 1e-10,
        inconsistency_confirm_primes: int = 3,
    ) -> None:
        self.false_positive_tol = false_positive_tol
        self.inconsistency_confirm_primes = inconsistency_confirm_primes

    def solve(
        self,
        A_blocks: Sequence[Sequence[Sequence[RationalLike]]],
        b_blocks: Sequence[Sequence[RationalLike]],
        *,
        original_A_blocks: Optional[Sequence[Sequence[Sequence[RationalLike]]]] = None,
        original_b_blocks: Optional[Sequence[Sequence[RationalLike]]] = None,
        primes: Optional[Sequence[int]] = None,
        max_primes: int = 32,
        min_prime_bound: int = 0,
        enforce_prime_bound: bool = False,
    ) -> CertificateResult:
        K_plus_1 = len(A_blocks)
        M = len(A_blocks[0])
        N = len(A_blocks[0][0]) if M > 0 else 0

        A_exp, b_exp = expand_power_series_system(A_blocks, b_blocks)
        if original_A_blocks is not None and original_b_blocks is not None:
            orig_A_exp, orig_b_exp = expand_power_series_system(
                original_A_blocks, original_b_blocks
            )
        else:
            orig_A_exp, orig_b_exp = A_exp, b_exp

        cond_num, num_res, num_rel_res = _compute_numerical_diagnostics(A_exp, b_exp)
        A_int, b_int, global_lcm = _clear_denominators_system(A_exp, b_exp)

        if primes is None:
            prime_list = _generate_default_primes(
                max(max_primes, 16), min_prime=max(1_000_000_007, min_prime_bound + 1)
            )
        else:
            prime_list = list(primes)

        r_max = -1
        best_pivots: Optional[Tuple[int, ...]] = None
        crt_vals: Optional[List[int]] = None
        crt_mod = 1
        crt_primes: List[int] = []
        bad_primes_skipped = 0
        crt_resets = 0
        inconsistent_at_rmax = 0
        candidate_x: Optional[List[Fraction]] = None
        notes: List[str] = []

        inspected = 0
        for p in prime_list:
            if inspected >= max_primes:
                break
            inspected += 1

            if enforce_prime_bound:
                assert p > min_prime_bound, (
                    f"Prime p={p} violates p > max(d+1, |W|) = {min_prime_bound}"
                )

            if global_lcm % p == 0:
                bad_primes_skipped += 1
                notes.append(f"Skipped prime {p}: divides denominator LCM.")
                continue

            is_cons, rank_p, pivots_p, sol_p = _solve_rref_mod_p(A_int, b_int, p)

            if not is_cons:
                cmp_inc = _is_better_profile(rank_p, pivots_p, r_max, best_pivots)
                if cmp_inc < 0:
                    bad_primes_skipped += 1
                    notes.append(
                        f"Skipped bad prime {p}: worse profile ({rank_p}, {pivots_p}) and inconsistent."
                    )
                    continue
                if cmp_inc > 0:
                    if crt_primes or inconsistent_at_rmax > 0:
                        bad_primes_skipped += len(crt_primes) + inconsistent_at_rmax
                        if crt_primes:
                            crt_resets += 1
                        crt_vals = None
                        crt_mod = 1
                        crt_primes = []
                        candidate_x = None
                    r_max = rank_p
                    best_pivots = pivots_p
                    inconsistent_at_rmax = 1
                else:
                    inconsistent_at_rmax += 1

                if inconsistent_at_rmax >= self.inconsistency_confirm_primes:
                    is_fp = (
                        num_res < self.false_positive_tol
                        or num_rel_res < self.false_positive_tol
                    )
                    status = "NUMERICAL_FALSE_POSITIVE" if is_fp else "INCONSISTENT"
                    return CertificateResult(
                        status=status,
                        certified=False,
                        solution=None,
                        solution_blocks=None,
                        rank=r_max,
                        pivot_cols=best_pivots or (),
                        primes_used=[],
                        confirmation_prime=None,
                        bad_primes_skipped=bad_primes_skipped,
                        crt_resets=crt_resets,
                        exact_residual_max=None,
                        exact_verified_on_original=False,
                        numerical_condition_number=cond_num,
                        numerical_residual_norm=num_res,
                        numerical_rel_residual=num_rel_res,
                        notes=notes
                        + [f"Inconsistent across {inconsistent_at_rmax} primes at rank {r_max}."],
                    )
                continue

            assert sol_p is not None
            cmp_res = _is_better_profile(rank_p, pivots_p, r_max, best_pivots)

            if cmp_res < 0:
                bad_primes_skipped += 1
                notes.append(
                    f"Skipped bad prime {p}: profile ({rank_p}, {pivots_p}) worse than ({r_max}, {best_pivots})."
                )
                continue

            if cmp_res > 0:
                if crt_primes or inconsistent_at_rmax > 0:
                    bad_primes_skipped += len(crt_primes) + inconsistent_at_rmax
                    if crt_primes:
                        crt_resets += 1
                    notes.append(
                        f"CRT reset at prime {p}: profile improved from "
                        f"({r_max}, {best_pivots}) to ({rank_p}, {pivots_p})."
                    )
                r_max = rank_p
                best_pivots = pivots_p
                crt_vals = None
                crt_mod = 1
                crt_primes = []
                candidate_x = None
                inconsistent_at_rmax = 0

            if candidate_x is not None and p not in crt_primes:
                confirm_ok = True
                for x_j, s_j in zip(candidate_x, sol_p):
                    if x_j.denominator % p == 0:
                        confirm_ok = False
                        break
                    if (x_j.numerator * pow(x_j.denominator, -1, p)) % p != s_j:
                        confirm_ok = False
                        break

                if confirm_ok:
                    exact_ok, max_res = verify_exact_linear_system(
                        orig_A_exp, orig_b_exp, candidate_x
                    )
                    if exact_ok:
                        sol_blocks = [
                            candidate_x[k * N : (k + 1) * N] for k in range(K_plus_1)
                        ]
                        return CertificateResult(
                            status="CERTIFIED",
                            certified=True,
                            solution=candidate_x,
                            solution_blocks=sol_blocks,
                            rank=r_max,
                            pivot_cols=best_pivots or (),
                            primes_used=list(crt_primes),
                            confirmation_prime=p,
                            bad_primes_skipped=bad_primes_skipped,
                            crt_resets=crt_resets,
                            exact_residual_max=max_res,
                            exact_verified_on_original=True,
                            numerical_condition_number=cond_num,
                            numerical_residual_norm=num_res,
                            numerical_rel_residual=num_rel_res,
                            notes=notes
                            + [f"Confirmed at prime {p} and verified exact zero residual."],
                        )
                    else:
                        notes.append(
                            f"Candidate confirmed at prime {p} but failed exact original verification "
                            f"(max_res={max_res}); continuing CRT."
                        )
                        candidate_x = None

            crt_vals, crt_mod = _crt_combine_vector(crt_vals, crt_mod, sol_p, p)
            crt_primes.append(p)

            reconstructed: List[Fraction] = []
            all_reconstructed = True
            for val in crt_vals:
                frac = wang_rational_reconstruct(val, crt_mod)
                if frac is None:
                    all_reconstructed = False
                    break
                reconstructed.append(frac)

            if all_reconstructed:
                candidate_x = reconstructed

        if inconsistent_at_rmax > 0 and not crt_primes:
            is_fp = (
                num_res < self.false_positive_tol
                or num_rel_res < self.false_positive_tol
            )
            status = "NUMERICAL_FALSE_POSITIVE" if is_fp else "INCONSISTENT"
        elif max_primes <= 1 or len(crt_primes) <= 1:
            status = "UNCONFIRMED_TRUNCATED"
        else:
            status = "FAILED_TO_CONVERGE"

        return CertificateResult(
            status=status,
            certified=False,
            solution=None,
            solution_blocks=None,
            rank=max(r_max, 0),
            pivot_cols=best_pivots or (),
            primes_used=list(crt_primes),
            confirmation_prime=None,
            bad_primes_skipped=bad_primes_skipped,
            crt_resets=crt_resets,
            exact_residual_max=None,
            exact_verified_on_original=False,
            numerical_condition_number=cond_num,
            numerical_residual_norm=num_res,
            numerical_rel_residual=num_rel_res,
            notes=notes + [f"Stopped without certification (status={status})."],
        )

    def solve_simple(
        self,
        A: Sequence[Sequence[RationalLike]],
        b: Sequence[RationalLike],
        *,
        original_A: Optional[Sequence[Sequence[RationalLike]]] = None,
        original_b: Optional[Sequence[RationalLike]] = None,
        primes: Optional[Sequence[int]] = None,
        max_primes: int = 32,
        min_prime_bound: int = 0,
        enforce_prime_bound: bool = False,
    ) -> CertificateResult:
        return self.solve(
            [A],
            [b],
            original_A_blocks=[original_A] if original_A is not None else None,
            original_b_blocks=[original_b] if original_b is not None else None,
            primes=primes,
            max_primes=max_primes,
            min_prime_bound=min_prime_bound,
            enforce_prime_bound=enforce_prime_bound,
        )
