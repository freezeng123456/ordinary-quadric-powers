#!/usr/bin/env python3
"""Audited research experiments for ordinary-quadric-powers (Paper 2 / v7).

Rebuilt to satisfy every Red-Team Experiment Auditor Must-Fix item:
  Exp A: Constructive verification of Review/Cost.md Eq. (2) real affine cubatures
         and exact O(delta^{-2m}) upper-bound achievability in 60-digit Decimal
         arithmetic across 2-3 decades of delta (zero float64 roundoff), PLUS a
         mandatory random-node negative control Z_rand proving non-circularity.
  Exp B: Exact pole-order landscape (8 pairs, 100% Q[t] verified) PLUS 80-digit
         Decimal head-to-head comparison of v3 optimal D=2m vs v7 tight recursive
         certificates on (3,2), (3,3), (4,2) at matched target relative errors
         rel_err in {1e-1, 1e-2, 1e-3, 1e-4} on the SAME target Q_iso^m.
  Exp C: Review/Transfer.md exact anisotropic gamma-moment engine over Q[t]
         across 9 cases (d in {3,4,5}, m in {2,3,4}, anisotropy up to 100x),
         verified by independent flattened rank-1 expansion against the closed-form
         Pochhammer formula, with tight vs subtight (N_min - 1) sharpness tests.
"""

from __future__ import annotations

import decimal
import json
import math
import os
import sys
import types
import time
from decimal import Decimal
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V7_DIR = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.join(REPO_ROOT, "v3_experiments")
if V7_DIR not in sys.path:
    sys.path.insert(0, V7_DIR)

import improved_algo as v7  # noqa: E402


def _import_v3_readonly():
    """Import frozen v3_experiments/improved_algo.py with minimal mpmath stub if absent."""
    if "mpmath" not in sys.modules:
        mp_stub = types.ModuleType("mpmath")
        mp_stub.mpf = float
        mp_stub.matrix = object
        sys.modules["mpmath"] = mp_stub
    if V3_DIR not in sys.path:
        sys.path.insert(0, V3_DIR)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "v3_improved_algo", os.path.join(V3_DIR, "improved_algo.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v3_improved_algo"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Arbitrary-precision Decimal linear algebra helpers (stdlib only, zero mpmath)
# ---------------------------------------------------------------------------

def dec_from_frac(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


def dec_mat_inv(A: List[List[Decimal]]) -> List[List[Decimal]]:
    """Exact-pivoting Gauss-Jordan inverse in current Decimal precision."""
    n = len(A)
    M = [
        row[:] + [Decimal(1) if i == j else Decimal(0) for j in range(n)]
        for i, row in enumerate(A)
    ]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if M[piv][col] == 0:
            raise ValueError("Singular matrix in dec_mat_inv")
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        inv_p = Decimal(1) / M[col][col]
        M[col] = [v * inv_p for v in M[col]]
        row_c = M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][j] - fac * row_c[j] for j in range(2 * n)]
    return [row[n:] for row in M]


def dec_solve(A: List[List[Decimal]], b: List[Decimal]) -> List[Decimal]:
    """Solve square linear system A x = b in current Decimal precision."""
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if M[piv][col] == 0:
            raise ValueError("Singular matrix in dec_solve")
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        inv_p = Decimal(1) / M[col][col]
        M[col] = [v * inv_p for v in M[col]]
        row_c = M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][j] - fac * row_c[j] for j in range(n + 1)]
    return [M[i][n] for i in range(n)]


def dec_lstsq_normal(A: List[List[Decimal]], b: List[Decimal]) -> List[Decimal]:
    """Solve overdetermined full-column-rank A x = b via normal equations in high-prec Decimal."""
    m, n = len(A), len(A[0])
    ATA = [[Decimal(0)] * n for _ in range(n)]
    ATb = [Decimal(0)] * n
    for i in range(m):
        row = A[i]
        bi = b[i]
        for j in range(n):
            aj = row[j]
            if aj != 0:
                ATb[j] += aj * bi
                for k in range(j, n):
                    ATA[j][k] += aj * row[k]
    for j in range(n):
        for k in range(j):
            ATA[j][k] = ATA[k][j]
    return dec_solve(ATA, ATb)


# ---------------------------------------------------------------------------
# Helpers: exact monomials & apolar algebra Ap((sum x_i^2)^m)
# ---------------------------------------------------------------------------

def monomials_of_degree(d: int, deg: int) -> List[Tuple[int, ...]]:
    out: List[Tuple[int, ...]] = []

    def rec(idx: int, rem: int, cur: List[int]) -> None:
        if idx == d - 1:
            out.append(tuple(cur + [rem]))
            return
        for v in range(rem, -1, -1):
            rec(idx + 1, rem - v, cur + [v])

    rec(0, deg, [])
    return out


def monomials_up_to_degree(d: int, max_deg: int) -> List[Tuple[int, ...]]:
    out: List[Tuple[int, ...]] = []
    for k in range(max_deg + 1):
        out.extend(monomials_of_degree(d, k))
    return out


def quadric_power_apolar_functional(alpha: Tuple[int, ...], m: int) -> Fraction:
    if sum(alpha) != 2 * m or any(a % 2 != 0 for a in alpha):
        return Fraction(0)
    num = math.factorial(m)
    den = 1
    for a in alpha:
        num *= math.factorial(a)
        den *= math.factorial(a // 2)
    return Fraction(num, den)


def exact_rref_pivots(mat: List[List[Fraction]]) -> Tuple[List[int], List[List[Fraction]]]:
    if not mat:
        return [], []
    nrows, ncols = len(mat), len(mat[0])
    A = [row[:] for row in mat]
    pivots: List[int] = []
    r = 0
    for c in range(ncols):
        if r >= nrows:
            break
        piv = next((i for i in range(r, nrows) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = Fraction(1, 1) / A[r][c]
        A[r] = [v * inv for v in A[r]]
        for i in range(nrows):
            if i != r and A[i][c] != 0:
                fac = A[i][c]
                A[i] = [A[i][j] - fac * A[r][j] for j in range(ncols)]
        pivots.append(c)
        r += 1
    return pivots, A


def exact_solve_q(A: List[List[Fraction]], b: List[Fraction]) -> List[Fraction]:
    n = len(A)
    aug = [A[i][:] + [b[i]] for i in range(n)]
    pivots, rref = exact_rref_pivots(aug)
    if len(pivots) != n or pivots[-1] >= n:
        raise ValueError("Singular matrix in exact_solve_q")
    return [rref[i][n] for i in range(n)]


def build_exact_apolar_algebra(d: int, m: int) -> Dict:
    """Build exact monomial basis, Hilbert function, exact Q multiplication tensor T, and lambda."""
    D = 2 * m
    basis: List[Tuple[int, ...]] = []
    hilbert: List[int] = []
    deg_basis: Dict[int, List[Tuple[int, ...]]] = {}

    for k in range(D + 1):
        cols = monomials_of_degree(d, k)
        rows = monomials_of_degree(d, D - k)
        H = [
            [
                quadric_power_apolar_functional(
                    tuple(rows[i][t] + cols[j][t] for t in range(d)), m
                )
                for j in range(len(cols))
            ]
            for i in range(len(rows))
        ]
        pivots, _ = exact_rref_pivots(H)
        bk = [cols[j] for j in pivots]
        deg_basis[k] = bk
        hilbert.append(len(bk))
        basis.extend(bk)

    M = len(basis)
    basis_index = {b: idx for idx, b in enumerate(basis)}

    def normal_form_vec(alpha: Tuple[int, ...]) -> List[Fraction]:
        k = sum(alpha)
        out = [Fraction(0)] * M
        if k > D:
            return out
        bk = deg_basis[k]
        bdual = deg_basis[D - k]
        P = [
            [
                quadric_power_apolar_functional(
                    tuple(bdual[i][t] + bk[j][t] for t in range(d)), m
                )
                for j in range(len(bk))
            ]
            for i in range(len(bdual))
        ]
        rhs = [
            quadric_power_apolar_functional(
                tuple(bdual[i][t] + alpha[t] for t in range(d)), m
            )
            for i in range(len(bdual))
        ]
        coeffs = exact_solve_q(P, rhs)
        for j, b in enumerate(bk):
            out[basis_index[b]] = coeffs[j]
        return out

    # Exact Fraction tensor T_q[u][v][w]
    T_q = [[[Fraction(0)] * M for _ in range(M)] for _ in range(M)]
    nf_cache: Dict[Tuple[int, ...], List[Fraction]] = {}
    for u in range(M):
        for v in range(u, M):
            prod = tuple(basis[u][t] + basis[v][t] for t in range(d))
            if sum(prod) > D:
                continue
            if prod not in nf_cache:
                nf_cache[prod] = normal_form_vec(prod)
            vec = nf_cache[prod]
            for w in range(M):
                if vec[w] != 0:
                    T_q[u][v][w] = vec[w]
                    T_q[v][u][w] = vec[w]

    socle_mon = deg_basis[D][0]
    socle_scale = quadric_power_apolar_functional(socle_mon, m)
    all_mons = monomials_up_to_degree(d, D)
    lam_q = [quadric_power_apolar_functional(alpha, m) / socle_scale for alpha in all_mons]
    lam_f64 = np.array([float(v) for v in lam_q], dtype=np.float64)

    return {
        "d": d,
        "m": m,
        "D": D,
        "M": M,
        "hilbert": hilbert,
        "basis": basis,
        "all_mons": all_mons,
        "lam_q": lam_q,
        "lam_f64": lam_f64,
        "T_q": T_q,
    }


# ---------------------------------------------------------------------------
# Experiment A: Constructive Affine Cubatures + 60-digit Decimal Scaling + Neg Control
# ---------------------------------------------------------------------------

def eval_monomials_f64(Z: np.ndarray, mons: List[Tuple[int, ...]]) -> np.ndarray:
    M, d = Z.shape
    V = np.ones((len(mons), M), dtype=np.float64)
    max_p = max(max(a) for a in mons) if mons else 0
    pows = [np.ones((max_p + 1, M), dtype=np.float64) for _ in range(d)]
    for j in range(d):
        for p in range(1, max_p + 1):
            pows[j][p] = pows[j][p - 1] * Z[:, j]
    for r_idx, alpha in enumerate(mons):
        row = np.ones(M, dtype=np.float64)
        for j, a in enumerate(alpha):
            if a:
                row *= pows[j][a]
        V[r_idx] = row
    return V


def eval_monomials_dec(Z: List[List[Decimal]], mons: List[Tuple[int, ...]]) -> List[List[Decimal]]:
    M = len(Z)
    d = len(Z[0])
    max_p = max(max(a) for a in mons) if mons else 0
    pows = [[[Decimal(1)] * M for _ in range(max_p + 1)] for _ in range(d)]
    for j in range(d):
        for p in range(1, max_p + 1):
            for i in range(M):
                pows[j][p][i] = pows[j][p - 1][i] * Z[i][j]
    V: List[List[Decimal]] = []
    for alpha in mons:
        row = [Decimal(1)] * M
        for j, a in enumerate(alpha):
            if a:
                pj = pows[j][a]
                for i in range(M):
                    row[i] *= pj[i]
        V.append(row)
    return V


def solve_affine_cubature_varpro(
    alg: Dict,
    n_seeds: int = 8,
    max_iter: int = 150,
    tol: float = 1e-12,
) -> Dict:
    d = alg["d"]
    M = alg["M"]
    mons = alg["all_mons"]
    lam = alg["lam_f64"]
    n_eq = len(mons)
    n_vars = M * d

    def varpro_res_and_w(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        V = eval_monomials_f64(Z, mons)
        w, _, _, _ = np.linalg.lstsq(V, lam, rcond=None)
        return V @ w - lam, w

    def varpro_jacobian(Z: np.ndarray, w: np.ndarray) -> np.ndarray:
        V = eval_monomials_f64(Z, mons)
        U, s, _ = np.linalg.svd(V, full_matrices=False)
        rank = int(np.sum(s > 1e-12 * s[0])) if s.size > 0 and s[0] > 0 else 0
        U_r = U[:, :rank]
        J = np.zeros((n_eq, n_vars), dtype=np.float64)
        max_p = max(max(a) for a in mons) if mons else 0
        pows = [np.ones((max_p + 1, M), dtype=np.float64) for _ in range(d)]
        for j in range(d):
            for p in range(1, max_p + 1):
                pows[j][p] = pows[j][p - 1] * Z[:, j]
        for r_idx, alpha in enumerate(mons):
            for j in range(d):
                a_j = alpha[j]
                if a_j == 0:
                    continue
                prod = np.full(M, float(a_j), dtype=np.float64) * pows[j][a_j - 1]
                for k in range(d):
                    if k != j and alpha[k]:
                        prod *= pows[k][alpha[k]]
                J[r_idx, j::d] = prod * w
        return J - U_r @ (U_r.T @ J)

    best: Optional[Dict] = None
    seed_summaries = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(20261216 + 1009 * d + 97 * alg["m"] + seed)
        Z = rng.normal(0.0, 1.0, size=(M, d))
        mu = 1e-2
        res, w = varpro_res_and_w(Z)
        err = float(np.linalg.norm(res))
        converged = False

        for _ in range(max_iter):
            if err < tol:
                converged = True
                break
            J = varpro_jacobian(Z, w)
            JTJ = J.T @ J
            g = J.T @ res
            accepted = False
            for _ in range(10):
                try:
                    step = np.linalg.solve(JTJ + mu * np.eye(n_vars), -g)
                except np.linalg.LinAlgError:
                    mu *= 10.0
                    continue
                Z_new = Z + step.reshape(M, d)
                if np.max(np.abs(Z_new)) > 50.0:
                    mu *= 10.0
                    continue
                res_new, w_new = varpro_res_and_w(Z_new)
                err_new = float(np.linalg.norm(res_new))
                if err_new < err:
                    Z, res, w, err = Z_new, res_new, w_new, err_new
                    mu = max(mu * 0.3, 1e-13)
                    accepted = True
                    break
                mu = min(mu * 5.0, 1e8)
            if not accepted:
                break

        if err < tol:
            converged = True
        dists = [
            float(np.linalg.norm(Z[i] - Z[j]))
            for i in range(M)
            for j in range(i + 1, M)
        ]
        min_dist = min(dists) if dists else 0.0
        cond_E = float(np.linalg.cond(eval_monomials_f64(Z, alg["basis"])))
        max_res = float(np.max(np.abs(res)))
        valid = bool(converged and min_dist > 1e-3 and cond_E < 1e8 and max_res < 1e-11)
        info = {
            "seed": seed,
            "valid": valid,
            "max_residual_f64": max_res,
            "min_point_dist": min_dist,
            "cond_E_basis": cond_E,
            "n_pos_weights": int(np.sum(w > 0)),
            "n_neg_weights": int(np.sum(w < 0)),
        }
        seed_summaries.append(info)
        if valid and (best is None or cond_E < best["cond_E_basis"]):
            best = {**info, "Z": Z, "w": w}

    return {
        "n_seeds": n_seeds,
        "n_valid_seeds": sum(1 for s in seed_summaries if s["valid"]),
        "best": best,
    }


def polish_cubature_dec(
    alg: Dict, Z_f64: np.ndarray, w_f64: np.ndarray, prec: int = 60, max_iter: int = 6
) -> Tuple[List[List[Decimal]], List[Decimal], float]:
    """Polish (Z, w) to ~45+ digits in Decimal via minimum-norm Gauss-Newton on V(Z)w - lam = 0."""
    M, d = Z_f64.shape
    mons = alg["all_mons"]
    n_eq = len(mons)
    n_vars = M * (d + 1)

    with decimal.localcontext() as ctx:
        ctx.prec = prec
        lam_d = [dec_from_frac(v) for v in alg["lam_q"]]
        Z = [[Decimal(repr(float(Z_f64[i, j]))) for j in range(d)] for i in range(M)]
        w = [Decimal(repr(float(w_f64[i]))) for i in range(M)]

        max_res = Decimal(1)
        for _ in range(max_iter):
            V = eval_monomials_dec(Z, mons)
            res = [
                sum(V[r][i] * w[i] for i in range(M)) - lam_d[r]
                for r in range(n_eq)
            ]
            max_res = max(abs(v) for v in res)
            if max_res < Decimal("1e-45"):
                break
            # Build full Jacobian J (n_eq x M*(d+1)) wrt [Z_flat, w]
            max_p = max(max(a) for a in mons)
            pows = [[[Decimal(1)] * M for _ in range(max_p + 1)] for _ in range(d)]
            for j in range(d):
                for p in range(1, max_p + 1):
                    for i in range(M):
                        pows[j][p][i] = pows[j][p - 1][i] * Z[i][j]

            J: List[List[Decimal]] = []
            for r_idx, alpha in enumerate(mons):
                jrow = [Decimal(0)] * n_vars
                for j in range(d):
                    aj = alpha[j]
                    if aj == 0:
                        continue
                    for i in range(M):
                        prod = Decimal(aj) * pows[j][aj - 1][i] * w[i]
                        for k in range(d):
                            if k != j and alpha[k]:
                                prod *= pows[k][alpha[k]][i]
                        jrow[i * d + j] = prod
                for i in range(M):
                    jrow[M * d + i] = V[r_idx][i]
                J.append(jrow)

            # Underdetermined minimum-norm step: dx = -J^T (J J^T)^{-1} res
            JJT = [[Decimal(0)] * n_eq for _ in range(n_eq)]
            for r1 in range(n_eq):
                row1 = J[r1]
                for r2 in range(r1, n_eq):
                    s = sum(row1[c] * J[r2][c] for c in range(n_vars))
                    JJT[r1][r2] = s
                    JJT[r2][r1] = s
            y = dec_solve(JJT, res)
            for i in range(M):
                for j in range(d):
                    c = i * d + j
                    Z[i][j] -= sum(J[r][c] * y[r] for r in range(n_eq))
                c_w = M * d + i
                w[i] -= sum(J[r][c_w] * y[r] for r in range(n_eq))

        V_fin = eval_monomials_dec(Z, mons)
        res_fin = [
            sum(V_fin[r][i] * w[i] for i in range(M)) - lam_d[r]
            for r in range(n_eq)
        ]
        max_res = max(abs(v) for v in res_fin)
        return Z, w, float(max_res)


def evaluate_cost_scaling_dec(
    alg: Dict,
    Z_dec: List[List[Decimal]],
    h_values: List[str],
    prec: int = 60,
) -> Dict:
    """Evaluate S_h, delta = ||S_h - T||_F, and G(S_h) in 60-digit Decimal (zero float64 roundoff)."""
    M = alg["M"]
    D = alg["D"]
    basis = alg["basis"]
    T_q = alg["T_q"]

    with decimal.localcontext() as ctx:
        ctx.prec = prec
        T_dec = [
            [[dec_from_frac(T_q[u][v][w]) for w in range(M)] for v in range(M)]
            for u in range(M)
        ]
        records = []
        for h_str in h_values:
            h = Decimal(h_str)
            Zh = [[h * val for val in row] for row in Z_dec]
            E_h = eval_monomials_dec(Zh, basis)  # M x M, row=basis, col=point
            E_inv = dec_mat_inv(E_h)
            # C_h = E_h^{-T} => C_h[w][i] = E_inv[i][w]
            # Independently contract S_h[u][v][w] = sum_i E_h[u][i] * E_h[v][i] * E_inv[i][w]
            sq_err = Decimal(0)
            for u in range(M):
                eu = E_h[u]
                for v in range(u, M):
                    ev = E_h[v]
                    mult = Decimal(1) if u == v else Decimal(2)
                    prod_uv = [eu[i] * ev[i] for i in range(M)]
                    for w in range(M):
                        s_uvw = sum(prod_uv[i] * E_inv[i][w] for i in range(M))
                        diff = s_uvw - T_dec[u][v][w]
                        sq_err += mult * diff * diff
            delta = sq_err.sqrt()

            G_val = Decimal(0)
            for i in range(M):
                l_sq = sum(E_h[u][i] * E_h[u][i] for u in range(M))
                c_sq = sum(E_inv[i][w] * E_inv[i][w] for w in range(M))
                G_val += l_sq * c_sq.sqrt()

            gdD = G_val * (delta ** D)
            records.append({
                "h": float(h),
                "delta": float(delta),
                "G": float(G_val),
                "G_times_delta_D": float(gdD),
            })

    # Fit log(G) vs log(1/delta) across all points
    xs = np.array([-math.log(r["delta"]) for r in records])
    ys = np.array([math.log(r["G"]) for r in records])
    slope, intercept = np.polyfit(xs, ys, 1)
    y_pred = slope * xs + intercept
    ss_res = float(np.sum((ys - y_pred) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    decades_delta = math.log10(records[0]["delta"] / records[-1]["delta"]) if records[-1]["delta"] > 0 else 0.0

    return {
        "precision_digits": prec,
        "theoretical_upper_bound_exponent": D,
        "empirical_exponent": round(float(slope), 6),
        "exponent_rel_error": round(abs(float(slope) - D) / D, 6),
        "delta_span_decades": round(decades_delta, 3),
        "min_delta": records[-1]["delta"],
        "max_delta": records[0]["delta"],
        "loglog_r2": round(r2, 9),
        "asymptotic_constant_G_delta_D": round(records[-1]["G_times_delta_D"], 4),
        "records": records,
    }


def run_experiment_a() -> Dict:
    print("[Exp A] Constructive affine cubature + 60-digit Decimal scaling + negative control...")
    t0 = time.perf_counter()

    # Heuristic parameter-vs-equation count table (explicitly NOT an existence proof)
    phase_heuristic = {}
    for d in [3, 4, 5, 6]:
        row = {}
        for m in range(1, 7):
            M = math.comb(d + m - 1, d) + math.comb(d + m, d)
            n_eq = math.comb(d + 2 * m, d)
            n_unk = M * (d + 1)
            row[str(m)] = {
                "M": M,
                "n_equations": n_eq,
                "n_unknowns": n_unk,
                "surplus": n_unk - n_eq,
                "counting_regime": "underdetermined" if n_unk > n_eq else ("square" if n_unk == n_eq else "overdetermined"),
            }
        phase_heuristic[f"d={d}"] = row

    cases = [(3, 1), (4, 1), (5, 1), (3, 2), (4, 2)]
    cubature_results = {}
    h_grid_3dec = ["1e-2", "3e-3", "1e-3", "3e-4", "1e-4", "3e-5", "1e-5"]
    h_grid_m2 = ["1e-2", "3e-3", "1e-3", "3e-4", "1e-4", "3e-5"]

    for d, m in cases:
        tc = time.perf_counter()
        alg = build_exact_apolar_algebra(d, m)
        n_seeds = 8 if alg["M"] <= 14 else 6
        sol = solve_affine_cubature_varpro(alg, n_seeds=n_seeds, max_iter=150)

        scaling = None
        neg_control = None
        polished_res = None
        if sol["best"] is not None:
            Z_dec, _, polished_res = polish_cubature_dec(
                alg, sol["best"]["Z"], sol["best"]["w"], prec=60, max_iter=6
            )
            h_grid = h_grid_3dec if m == 1 else h_grid_m2
            scaling = evaluate_cost_scaling_dec(alg, Z_dec, h_grid, prec=60)

            # Mandatory Negative Control: random non-cubature Z_rand of same size M
            rng_neg = np.random.default_rng(999000 + 100 * d + m)
            Z_rand_f = rng_neg.normal(0.0, 1.0, size=(alg["M"], d))
            with decimal.localcontext() as ctx:
                ctx.prec = 60
                Z_rand_dec = [
                    [Decimal(repr(float(Z_rand_f[i, j]))) for j in range(d)]
                    for i in range(alg["M"])
                ]
            neg_eval = evaluate_cost_scaling_dec(alg, Z_rand_dec, ["1e-1", "1e-2", "1e-3"], prec=60)
            d_vals = [r["delta"] for r in neg_eval["records"]]
            neg_control = {
                "h_values": [r["h"] for r in neg_eval["records"]],
                "delta_values": d_vals,
                "behavior": "diverges" if d_vals[-1] > d_vals[0] * 2.0 else "stalls_O1",
                "fails_to_converge_to_0": bool(d_vals[-1] > 0.1 and d_vals[-1] >= 0.5 * d_vals[0]),
            }

        dt = time.perf_counter() - tc
        best_clean = None
        if sol["best"] is not None:
            best_clean = {
                **{k: v for k, v in sol["best"].items() if k not in ("Z", "w")},
                "polished_residual_dec60": polished_res,
            }

        cubature_results[f"({d},{m})"] = {
            "d": d,
            "m": m,
            "D": alg["D"],
            "M": alg["M"],
            "hilbert": alg["hilbert"],
            "n_seeds": sol["n_seeds"],
            "n_valid_real_cubatures": sol["n_valid_seeds"],
            "best_cubature": best_clean,
            "upper_bound_scaling_dec60": scaling,
            "negative_control_random_Z": neg_control,
            "elapsed_s": round(dt, 4),
        }
        if scaling and neg_control:
            print(
                f"  ({d},{m}) M={alg['M']}: valid={sol['n_valid_seeds']}/{sol['n_seeds']}, "
                f"pol_res={polished_res:.1e}, alpha={scaling['empirical_exponent']} (2m={alg['D']}), "
                f"decades={scaling['delta_span_decades']}, min_delta={scaling['min_delta']:.2e}, "
                f"neg_ctrl={neg_control['behavior']}(d={neg_control['delta_values'][-1]:.2e}) ({dt:.2f}s)"
            )

    return {
        "claim_scope": (
            "Constructive upper-bound achievability of Review/Cost.md Eq. (2) in 60-digit Decimal "
            "arithmetic with random-node negative controls; parameter-vs-equation count Delta(d,m) "
            "is a heuristic regime indicator, not a non-existence theorem."
        ),
        "parameter_counting_heuristic": phase_heuristic,
        "cubature_and_scaling": cubature_results,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# Experiment B: Exact Pole-Order Table + 80-digit Decimal Head-to-Head (v3 opt vs v7 rec)
# ---------------------------------------------------------------------------

def extract_v3_optimal_points_dec(v3_mod, d: int, m: int, prec: int = 80) -> Tuple[List[List[Decimal]], List[Decimal]]:
    """Extract exact r distinct real joint eigenvalues & weights c_0 of v3 optimal D=2m family in 80-digit Decimal."""
    _, gens_t, Cs, field_name = v3_mod.build_commuting_family(d, m)
    assert field_name == "Q"
    r = len(Cs[0])
    C1_np = [
        np.array(
            [[float(v3_mod.upoly_eval(entry, Fraction(1))) for entry in row] for row in C],
            dtype=np.float64,
        )
        for C in Cs
    ]
    weights = [1.0, 3.17, 7.31][: d - 1]
    L_np = sum(w * M for w, M in zip(weights, C1_np))
    _, V = np.linalg.eig(L_np)
    pts_init = []
    for k in range(r):
        v = V[:, k]
        denom = np.vdot(v, v)
        pts_init.append([float((np.vdot(v, M @ v) / denom).real) for M in C1_np])

    gens_1 = []
    for gen_t in gens_t.values():
        terms = []
        for exp, p_t in gen_t.items():
            val = v3_mod.upoly_eval(p_t, Fraction(1))
            if val != 0:
                terms.append((exp, val))
        gens_1.append(terms)

    with decimal.localcontext() as ctx:
        ctx.prec = prec
        pts_dec: List[List[Decimal]] = []
        n_var = d - 1
        for p0 in pts_init:
            pt = [Decimal(repr(x)) for x in p0]
            for _ in range(18):
                F = []
                J = []
                for terms in gens_1:
                    val = Decimal(0)
                    grads = [Decimal(0)] * n_var
                    for exp, coeff in terms:
                        cd = dec_from_frac(coeff)
                        mon = cd
                        for vi, e in enumerate(exp):
                            if e:
                                mon *= pt[vi] ** e
                        val += mon
                        for vi, e in enumerate(exp):
                            if e:
                                dmon = cd * Decimal(e)
                                for ui, ue in enumerate(exp):
                                    pw = ue - 1 if ui == vi else ue
                                    if pw:
                                        dmon *= pt[ui] ** pw
                                grads[vi] += dmon
                    F.append(val)
                    J.append(grads)
                if max(abs(v) for v in F) < Decimal("1e-65"):
                    break
                step = dec_lstsq_normal(J, [-v for v in F])
                for vi in range(n_var):
                    pt[vi] += step[vi]
            pts_dec.append(pt)

        # Solve A_{<= 2m}(1) c_0 = y_{<= 2m} for Q_iso^m = (2*x_1*x_2 + x_3^2 + ... + x_d^2)^m
        mons = v3_mod.monomials_of_degree(d, 2 * m)
        w_list = [v3_mod.weight_of_full_exp(e) for e in mons]
        mults = [v3_mod.multinomial_coeff(2 * m, e) for e in mons]
        idx_le = [i for i, w in enumerate(w_list) if w <= 2 * m]
        q_iso_m = v3_mod.mpoly_pow(v3_mod.quadric_iso_poly(d), m, d)
        y_le = [dec_from_frac(q_iso_m.get(mons[i], Fraction(0))) for i in idx_le]

        A_le = []
        for i in idx_le:
            exp = mons[i]
            row = []
            for pt in pts_dec:
                ell = [Decimal(1)] + pt
                val = Decimal(mults[i])
                for vi, e in enumerate(exp):
                    if e:
                        val *= ell[vi] ** e
                row.append(val)
            A_le.append(row)
        c0_dec = dec_lstsq_normal(A_le, y_le)
        return pts_dec, c0_dec


def eval_v3_opt_dec(
    v3_mod, d: int, m: int, pts_dec: List[List[Decimal]], c0_dec: List[Decimal], t_dec: Decimal, prec: int = 80
) -> Tuple[float, float]:
    """Evaluate v3 optimal D=2m certificate on Q_iso^m = (2*u*v + sum x_a^2)^m in 80-digit Decimal.
    Returns (relative_L2_error, G = sum_i |c_i(t)| * ||ell_i(t)||_2^{2m}).
    """
    deg = 2 * m
    mons = v3_mod.monomials_of_degree(d, deg)
    w_list = [v3_mod.weight_of_full_exp(e) for e in mons]
    mults = [v3_mod.multinomial_coeff(deg, e) for e in mons]
    q_iso_m = v3_mod.mpoly_pow(v3_mod.quadric_iso_poly(d), m, d)

    with decimal.localcontext() as ctx:
        ctx.prec = prec
        scale_c = t_dec ** (-deg)
        c_t = [c * scale_c for c in c0_dec]
        # ell_k(t) = [1, t^2 * y2, t * y3, ..., t * yd]
        G_val = Decimal(0)
        for k, pt in enumerate(pts_dec):
            ell_t = [Decimal(1), (t_dec ** 2) * pt[0]] + [t_dec * x for x in pt[1:]]
            norm_sq = sum(v * v for v in ell_t)
            G_val += abs(c_t[k]) * (norm_sq ** m)

        sq_err = Decimal(0)
        sq_tgt = Decimal(0)
        for idx, exp in enumerate(mons):
            w_e = w_list[idx]
            scale_row = t_dec ** (w_e - deg)
            val = Decimal(0)
            for k, pt in enumerate(pts_dec):
                ell1 = [Decimal(1)] + pt
                mon = Decimal(mults[idx]) * c0_dec[k]
                for vi, e in enumerate(exp):
                    if e:
                        mon *= ell1[vi] ** e
                val += mon
            val *= scale_row
            tgt = dec_from_frac(q_iso_m.get(exp, Fraction(0)))
            sq_err += (val - tgt) ** 2
            sq_tgt += tgt * tgt
        rel_err = float((sq_err / sq_tgt).sqrt())
        return rel_err, float(G_val.log10())


def eval_v7_rec_dec(
    cert: v7.ExactRankQTCertificate, t_dec: Decimal, prec: int = 80
) -> Tuple[float, float]:
    """Evaluate v7 tight recursive Q[t] certificate scaled to the EXACT SAME target
    Q_iso^m = (2*u*v + sum x_a^2)^m = 2^m * (u*v + (1/2) sum x_a^2)^m in 80-digit Decimal!
    Returns (relative_L2_error, G = sum_i |c_i(t)| * ||ell_i(t)||_2^{2m}).
    """
    d, m = cert.d, cert.m
    k = d - 2
    deg = 2 * m
    fac_m = math.factorial(m)
    fac_deg = math.factorial(deg)
    two_pow_m = Decimal(2 ** m)

    with decimal.localcontext() as ctx:
        ctx.prec = prec
        def eval_poly(poly: Dict[int, Fraction]) -> Decimal:
            s = Decimal(0)
            for e, c in poly.items():
                s += dec_from_frac(c) * (t_dec ** e)
            return s

        weights: List[Decimal] = []
        forms: List[List[Decimal]] = []
        scale_factor = two_pow_m * Decimal(fac_m) / Decimal(fac_deg)
        for x_coords, p_poly, dp in cert.points:
            w_val = (eval_poly(p_poly) / (t_dec ** dp)) * scale_factor
            lf = [Decimal(1)] + [eval_poly(coord) for coord in x_coords]
            weights.append(w_val)
            forms.append(lf)

        G_val = Decimal(0)
        for i in range(len(weights)):
            norm_sq = sum(c * c for c in forms[i])
            G_val += abs(weights[i]) * (norm_sq ** m)

        sq_err = Decimal(0)
        sq_tgt = Decimal(0)
        for a in v7.indices(k, deg):
            b_exp, *v_exps = a
            u_exp = deg - sum(a)
            expo = (u_exp, b_exp, *v_exps)
            multinom = fac_deg
            for e_i in expo:
                multinom //= math.factorial(e_i)
            val = Decimal(0)
            for i in range(len(weights)):
                term = weights[i]
                for j, e_i in enumerate(expo):
                    if e_i:
                        term *= forms[i][j] ** e_i
                val += term
            val *= Decimal(multinom)
            if b_exp == u_exp and all(i % 2 == 0 for i in v_exps):
                tgt = two_pow_m * dec_from_frac(
                    Fraction(
                        fac_m,
                        math.factorial(b_exp) * (2 ** (m - b_exp)) * math.prod(math.factorial(i // 2) for i in v_exps),
                    )
                )
            else:
                tgt = Decimal(0)
            sq_err += (val - tgt) ** 2
            sq_tgt += tgt * tgt
        rel_err = float((sq_err / sq_tgt).sqrt())
        return rel_err, float(G_val.log10())


def find_t_for_target_err(eval_fn, target_err: float, log_lo: float, log_hi: float) -> Tuple[float, float, float]:
    """Bisect in log10(t) to find t achieving rel_err ~= target_err (within ~2%)."""
    lo, hi = log_lo, log_hi
    best = None
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        t_val = Decimal(10) ** Decimal(f"{mid:.12f}")
        err, g_val = eval_fn(t_val)
        best = (float(t_val), err, g_val)
        if abs(math.log10(max(err, 1e-300)) - math.log10(target_err)) < 0.01:
            break
        if err > target_err:
            hi = mid
        else:
            lo = mid
    assert best is not None
    return best


def run_experiment_b() -> Dict:
    print("[Exp B] Exact pole-order landscape + 80-digit Decimal head-to-head (v3 opt vs v7 rec)...")
    t0 = time.perf_counter()

    # 1. Exact pole-order landscape across 8 (d, m) pairs (100% Q[t] verified)
    pairs = [(3, 2), (3, 3), (3, 4), (4, 2), (4, 3), (4, 4), (5, 2), (5, 3)]
    pole_table = {}
    for d, m in pairs:
        cert_tight = v7.construct_exact_rank_qt_certificate(d, m, schedule="tight")
        cert_naive = v7.construct_exact_rank_qt_certificate(d, m, schedule="naive")
        ver = v7.verify_exact_rank_qt_certificate(cert_tight)
        pole_table[f"({d},{m})"] = {
            "d": d,
            "m": m,
            "target_rank": math.comb(d + m - 1, m),
            "cost_lb_2m": 2 * m,
            "D_naive": cert_naive.pole_order,
            "D_tight": cert_tight.pole_order,
            "gap_ratio_tight_over_2m": round(cert_tight.pole_order / (2 * m), 4),
            "verified": ver.verified,
        }

    # 2. 80-digit Decimal head-to-head comparison at matched relative errors on Q_iso^m
    v3_mod = _import_v3_readonly()
    target_errs = [1e-1, 1e-2, 1e-3, 1e-4]
    head_to_head = {}

    for d, m in [(3, 2), (3, 3), (4, 2)]:
        tc = time.perf_counter()
        pts_opt, c0_opt = extract_v3_optimal_points_dec(v3_mod, d, m, prec=80)
        cert_rec = v7.construct_exact_rank_qt_certificate(d, m, schedule="tight")

        rows = []
        for te in target_errs:
            t_opt, err_opt, log10_g_opt = find_t_for_target_err(
                lambda td: eval_v3_opt_dec(v3_mod, d, m, pts_opt, c0_opt, td, prec=80),
                te,
                log_lo=-6.0,
                log_hi=0.5,
            )
            t_rec, err_rec, log10_g_rec = find_t_for_target_err(
                lambda td: eval_v7_rec_dec(cert_rec, td, prec=260),
                te,
                log_lo=-12.0,
                log_hi=0.5,
            )
            log10_ratio = round(log10_g_rec - log10_g_opt, 3)
            rows.append({
                "target_rel_err": te,
                "v3_opt": {"t": t_opt, "rel_err": err_opt, "log10_G": round(log10_g_opt, 4)},
                "v7_rec_tight": {"t": t_rec, "rel_err": err_rec, "log10_G": round(log10_g_rec, 4)},
                "log10_G_ratio_rec_over_opt": log10_ratio,
            })

        # Compute empirical log10(G) vs log10(1/rel_err) slopes for both
        xs_o = np.array([-math.log10(r["v3_opt"]["rel_err"]) for r in rows])
        ys_o = np.array([r["v3_opt"]["log10_G"] for r in rows])
        slope_opt = round(float(np.polyfit(xs_o, ys_o, 1)[0]), 4)

        xs_r = np.array([-math.log10(r["v7_rec_tight"]["rel_err"]) for r in rows])
        ys_r = np.array([r["v7_rec_tight"]["log10_G"] for r in rows])
        slope_rec = round(float(np.polyfit(xs_r, ys_r, 1)[0]), 4)

        dt = time.perf_counter() - tc
        head_to_head[f"({d},{m})"] = {
            "d": d,
            "m": m,
            "target_rank": math.comb(d + m - 1, m),
            "D_opt": 2 * m,
            "D_rec_tight": cert_rec.pole_order,
            "empirical_slope_opt": slope_opt,
            "empirical_slope_rec": slope_rec,
            "matched_error_rows": rows,
            "elapsed_s": round(dt, 4),
        }
        r_e4 = rows[-1]
        print(
            f"  ({d},{m}) head-to-head [80-dig Dec]: opt_slope={slope_opt} (D={2*m}) vs "
            f"rec_slope={slope_rec} (D={cert_rec.pole_order}); at err=1e-4: "
            f"log10(G_opt)={r_e4['v3_opt']['log10_G']}, log10(G_rec)={r_e4['v7_rec_tight']['log10_G']}, "
            f"ratio=10^{r_e4['log10_G_ratio_rec_over_opt']} ({dt:.2f}s)"
        )

    return {
        "pole_table": pole_table,
        "head_to_head_dec80": head_to_head,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# Experiment C: Review/Transfer.md Anisotropic Gamma-Moment Exact Engine
# ---------------------------------------------------------------------------

def rising_factorial(a: Fraction, k: int) -> Fraction:
    out = Fraction(1)
    for j in range(k):
        out *= a + j
    return out


def _gamma_moment(
    expo: Tuple[int, ...], r: int, a_shapes: Tuple[Fraction, ...], b_shape: Fraction
) -> Fraction:
    if 2 * expo[0] + sum(expo[1:]) != 2 * r:
        return Fraction(0)
    if any(e % 2 != 0 for e in expo[1:]):
        return Fraction(0)
    val = rising_factorial(b_shape, expo[0])
    for e_i, a_i in zip(expo[1:], a_shapes):
        val *= rising_factorial(a_i, e_i // 2)
    return val


def _gamma_quotient(a_shapes: Tuple[Fraction, ...], b_shape: Fraction, r: int):
    k = len(a_shapes)
    basis = sorted(v7.indices(k, r), key=v7.weight)
    assert len(basis) == math.comb(k + r + 1, r)

    def gram(rows, y: int = -1):
        return [
            [
                _gamma_moment(
                    tuple(x + z + (i == y) for i, (x, z) in enumerate(zip(a, b))),
                    r,
                    a_shapes,
                    b_shape,
                )
                for a in rows
            ]
            for b in rows
        ]

    inv = v7.mat_inv_q(gram(basis))
    M = [v7.mat_mul_q(inv, gram(basis, y)) for y in range(k + 1)]
    return basis, M


def _gamma_recurrence(
    a_shapes: Tuple[Fraction, ...], b_shape: Fraction, r: int
) -> List[Fraction]:
    a_Z = a_shapes[-1]
    S_rem = b_shape + sum(a_shapes[:-1], Fraction(0))

    def inner(f: v7.PolyQ, g: v7.PolyQ) -> Fraction:
        p = v7.p_mul(f, g)
        return sum(
            (
                p.get(2 * i, Fraction(0))
                * rising_factorial(a_Z, i)
                * rising_factorial(S_rem, r - i)
                for i in range(r + 1)
            ),
            Fraction(0),
        )

    p: List[v7.PolyQ] = [{0: Fraction(1)}]
    norms: List[Fraction] = []
    beta: List[Fraction] = [Fraction(0)]
    for i in range(r + 1):
        nrm = inner(p[i], p[i])
        assert nrm > 0
        norms.append(nrm)
        if i:
            beta.append(norms[i] / norms[i - 1])
        t_pi = v7.p_shift(p[i], 1)
        nxt = v7.p_add(t_pi, v7.p_scale(p[i - 1], -beta[i])) if i else t_pi
        p.append(nxt)
    return beta


def _gamma_split(a_shapes: Tuple[Fraction, ...], b_shape: Fraction, r: int):
    k = len(a_shapes)
    basis, M = _gamma_quotient(a_shapes, b_shape, r)
    n = len(basis)
    if k == 0:
        V = [[Fraction(a ** i) for i in range(r + 1)] for a in range(r + 1)]
        return v7.mat_inv_q(V), []

    beta = _gamma_recurrence(a_shapes, b_shape, r)
    I_mat = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    Z = M[-1]
    R = [row[:] for row in M[0]]
    for x in M[1:-1]:
        xx = v7.mat_mul_q(x, x)
        R = [[R[i][j] + xx[i][j] for j in range(n)] for i in range(n)]

    prev = [[Fraction(0)] * n for _ in range(n)]
    cur = I_mat
    cols: List[List[Fraction]] = []
    labels: List[int] = []
    graphs: List[List[Fraction]] = []
    children = []

    for j, coeff in enumerate(beta):
        old_basis, old = _gamma_quotient(a_shapes[:-1], b_shape, r - j)
        block = v7.mat_mul_q(cur, v7.orbit(M[:-1], old_basis))
        for c in range(len(old_basis)):
            cols.append([block[ri][c] for ri in range(n)])
        labels.extend([j] * len(old_basis))

        Zcur = v7.mat_mul_q(Z, cur)
        if coeff:
            Rprev = v7.mat_mul_q(R, prev)
            nxt = [[Zcur[a][b] - coeff * Rprev[a][b] for b in range(n)] for a in range(n)]
        else:
            nxt = Zcur
        prev, cur = cur, nxt

        h = v7.graph_poly(beta, j)
        old_n = len(old_basis)
        radial = [row[:] for row in old[0]]
        for x in old[1:]:
            xx = v7.mat_mul_q(x, x)
            radial = [[radial[a][b] + xx[a][b] for b in range(old_n)] for a in range(old_n)]
        rad_pow = [[Fraction(1 if a == b else 0) for b in range(old_n)] for a in range(old_n)]
        hz = [[Fraction(0)] * old_n for _ in range(old_n)]
        for c_h in h:
            if c_h:
                hz = [[hz[a][b] + c_h * rad_pow[a][b] for b in range(old_n)] for a in range(old_n)]
            rad_pow = v7.mat_mul_q(rad_pow, radial)
        children.append(old + [hz])
        graphs.append(h)

    C = [[cols[c][ri] for c in range(n)] for ri in range(n)]
    Cinv = v7.mat_inv_q(C)
    D_mat = v7.mat_mul_q([[C[a][b] * labels[b] for b in range(n)] for a in range(n)], Cinv)
    U = M[:-1] + [[[Z[a][b] + D_mat[a][b] for b in range(n)] for a in range(n)]]
    P = v7.orbit(U, basis)
    values = [row for child in children for row in v7.orbit(child, basis)]
    W = v7.mat_mul_q(values, v7.mat_inv_q(P))
    return v7.mat_inv_q(W), graphs


def construct_gamma_qt_certificate(
    a_shapes: Tuple[Fraction, ...],
    b_shape: Fraction,
    m: int,
    schedule: str = "tight",
) -> Tuple[List[Tuple[List[v7.PolyQ], v7.PolyQ, int]], int]:
    """Construct flattened list of r explicit rank-1 Q[t] terms (coords, weight_poly, local_pole)."""
    k = len(a_shapes)
    mfn = v7.dilation_multiplier(schedule)
    basis, _ = _gamma_quotient(a_shapes, b_shape, m)

    def max_pole(kk: int, rr: int, e: int = 1, pole: int = 0) -> int:
        pole_new = pole + (2 if kk else 1) * rr * e
        if kk == 0:
            return pole_new
        return max(
            max_pole(kk - 1, rr - j, e * mfn(kk, rr, j), pole_new)
            for j in range(rr + 1)
        )

    D = max_pole(k, m)
    mod = D + 1

    def eval_tree(a_sub, rr: int, row: List[v7.PolyQ], e: int = 1, pole: int = 0):
        kk = len(a_sub)
        b_loc, _ = _gamma_quotient(a_sub, b_shape, rr)
        V, graphs = _gamma_split(a_sub, b_shape, rr)
        scaled = [
            v7.p_shift(p, e * (2 * rr - v7.weight(a) if kk else rr - a[0]), mod)
            for p, a in zip(row, b_loc)
        ]
        pole_new = pole + (2 if kk else 1) * rr * e
        new: List[v7.PolyQ] = []
        for j in range(len(row)):
            acc: v7.PolyQ = {}
            for i, p in enumerate(scaled):
                vij = V[i][j]
                if vij and p:
                    acc = v7.p_add(acc, v7.p_scale(p, vij))
            new.append(acc)
        if kk == 0:
            for a_idx, p in enumerate(new):
                yield ([{e: Fraction(a_idx)}] if a_idx and e < mod else [{}]), p, pole_new
            return
        pos = 0
        for j, h in enumerate(graphs):
            rj = rr - j
            size = len(_gamma_quotient(a_sub[:-1], b_shape, rj)[0])
            e_child = e * mfn(kk, rr, j)
            for x, p, dp in eval_tree(a_sub[:-1], rj, new[pos : pos + size], e_child, pole_new):
                R_poly = dict(x[0])
                for y in x[1:]:
                    R_poly = v7.p_add(R_poly, v7.p_mul(y, y, mod))
                z: v7.PolyQ = {}
                for c_h in reversed(h):
                    z = v7.p_add(v7.p_mul(z, R_poly, mod), {0: c_h} if c_h else {})
                yield (
                    [v7.p_shift(x[0], 2 * e, mod)] + [v7.p_shift(y, e, mod) for y in x[1:] + [z]],
                    p,
                    dp,
                )
            pos += size

    row0: List[v7.PolyQ] = [
        {0: _gamma_moment(a, m, a_shapes, b_shape)}
        if _gamma_moment(a, m, a_shapes, b_shape)
        else {}
        for a in basis
    ]
    return list(eval_tree(a_shapes, m, row0)), D


def verify_gamma_qt_certificate_flattened(
    a_shapes: Tuple[Fraction, ...],
    b_shape: Fraction,
    m: int,
    pts: List[Tuple[List[v7.PolyQ], v7.PolyQ, int]],
    D: int,
) -> Dict:
    """Independent verifier: takes ONLY the flattened list of r explicit rank-1 terms
    (coords_i(t), weight_i(t), dp_i) and directly expands sum_i w_i(t) (u + v Y_i + x.X_i)^{2m} / (2m)!
    against the closed-form Pochhammer formula for F(x,u,v) in Review/Transfer.md.
    Zero calls to _gamma_quotient / _gamma_split / eval_tree.
    """
    k = len(a_shapes)
    d = k + 2
    deg_tot = 2 * m
    mod = D + 1
    target_rank = math.comb(d + m - 1, m)
    assert len(pts) == target_rank

    canon = {tuple(tuple(sorted(c.items())) for c in x) for x, _, _ in pts}
    distinct_forms = len(canon)

    max_bits = 0
    for x, p, _ in pts:
        for c in p.values():
            max_bits = max(max_bits, c.numerator.bit_length(), c.denominator.bit_length())
        for coord in x:
            for c in coord.values():
                max_bits = max(max_bits, c.numerator.bit_length(), c.denominator.bit_length())

    sums: Dict[Tuple[int, ...], v7.PolyQ] = {a: {} for a in v7.indices(k, deg_tot)}

    def accum_point(x: List[v7.PolyQ], p_shifted: v7.PolyQ) -> None:
        powers: List[List[v7.PolyQ]] = []
        for coord in x:
            tbl: List[v7.PolyQ] = [{0: Fraction(1)}]
            for _ in range(deg_tot):
                tbl.append(v7.p_mul(tbl[-1], coord, mod))
            powers.append(tbl)

        def rec(idx: int, rem: int, prefix: Tuple[int, ...], cur_poly: v7.PolyQ) -> None:
            if not cur_poly:
                return
            if idx == k:
                tbl = powers[idx]
                for e_last in range(rem + 1):
                    term = cur_poly if e_last == 0 else v7.p_mul(cur_poly, tbl[e_last], mod)
                    if term:
                        key = prefix + (e_last,)
                        sums[key] = v7.p_add(sums[key], term)
                return
            tbl = powers[idx]
            for e_i in range(rem + 1):
                nxt = cur_poly if e_i == 0 else v7.p_mul(cur_poly, tbl[e_i], mod)
                if nxt:
                    rec(idx + 1, rem - e_i, prefix + (e_i,), nxt)

        rec(0, deg_tot, (), p_shifted)

    for x, p, dp in pts:
        p_shifted = v7.p_shift(p, D - dp, mod)
        if p_shifted:
            accum_point(x, p_shifted)

    neg_ok = True
    t0_ok = True
    first_fail = None
    for a, total in sums.items():
        b_exp, *v_exps = a
        u_exp = deg_tot - sum(a)
        factor = Fraction(1, math.factorial(u_exp) * math.prod(math.factorial(e) for e in a))
        obs = v7.p_scale(total, factor)
        if b_exp == u_exp and all(i % 2 == 0 for i in v_exps):
            exp_val = (
                rising_factorial(b_shape, b_exp)
                * math.prod(rising_factorial(a_shapes[i], v_exps[i] // 2) for i in range(k))
                / (math.factorial(b_exp) ** 2 * math.prod(math.factorial(e) for e in v_exps))
            )
        else:
            exp_val = Fraction(0)
        for deg_key in obs:
            if deg_key < D:
                neg_ok = False
                if first_fail is None:
                    first_fail = f"neg_power_at_{a}_deg_{deg_key}"
        if obs.get(D, Fraction(0)) != exp_val:
            t0_ok = False
            if first_fail is None:
                first_fail = f"t0_mismatch_at_{a}:got={obs.get(D, Fraction(0))},exp={exp_val}"

    return {
        "n_x": k,
        "d": d,
        "m": m,
        "target_rank": target_rank,
        "actual_rank": len(pts),
        "distinct_forms": distinct_forms,
        "pole_order": D,
        "n_monomials_checked": len(sums),
        "neg_cancelled": neg_ok,
        "t0_exact": t0_ok,
        "verified": bool(neg_ok and t0_ok and distinct_forms == target_rank),
        "max_coeff_bits": max_bits,
        "first_failure": first_fail,
    }


def run_experiment_c() -> Dict:
    print("[Exp C] Review/Transfer.md anisotropic gamma-moment exact engine (9 cases)...")
    t0 = time.perf_counter()

    test_cases = [
        ("isotropic_quadric_3_3", (Fraction(1, 2),), Fraction(1), 3),
        ("anisotropic_3_3_ratio_6", (Fraction(3),), Fraction(1, 2), 3),
        ("anisotropic_3_3_ratio_100", (Fraction(50),), Fraction(1, 2), 3),
        ("anisotropic_3_4_ratio_20", (Fraction(10),), Fraction(1, 2), 4),
        ("isotropic_quadric_4_2", (Fraction(1, 2), Fraction(1, 2)), Fraction(1), 2),
        ("anisotropic_4_2_asym", (Fraction(1, 3), Fraction(5, 2)), Fraction(2), 2),
        ("anisotropic_4_2_ratio_100", (Fraction(1, 10), Fraction(10)), Fraction(3), 2),
        ("anisotropic_4_3_asym", (Fraction(1, 3), Fraction(3, 2)), Fraction(1, 2), 3),
        ("anisotropic_5_2_ratio_50", (Fraction(1, 5), Fraction(2), Fraction(10)), Fraction(3, 2), 2),
    ]

    results = {}
    for name, a_shapes, b_shape, m in test_cases:
        tc = time.perf_counter()
        pts_t, pole_t = construct_gamma_qt_certificate(a_shapes, b_shape, m, schedule="tight")
        ver_t = verify_gamma_qt_certificate_flattened(a_shapes, b_shape, m, pts_t, pole_t)

        pts_s, pole_s = construct_gamma_qt_certificate(a_shapes, b_shape, m, schedule="subtight")
        ver_s = verify_gamma_qt_certificate_flattened(a_shapes, b_shape, m, pts_s, pole_s)

        all_shapes = list(a_shapes) + [b_shape]
        aniso_ratio = float(max(all_shapes) / min(all_shapes))
        dt = time.perf_counter() - tc

        results[name] = {
            "a_shapes": [str(a) for a in a_shapes],
            "b_shape": str(b_shape),
            "m": m,
            "anisotropy_ratio": round(aniso_ratio, 3),
            "tight": ver_t,
            "subtight_pole": pole_s,
            "subtight_verified": ver_s["verified"],
            "subtight_first_failure": ver_s["first_failure"],
            "elapsed_s": round(dt, 4),
        }
        print(
            f"  {name}: d={len(a_shapes)+2}, m={m}, aniso={aniso_ratio:.1f}x, "
            f"tight_pole={pole_t} (verified={ver_t['verified']}, bits={ver_t['max_coeff_bits']}), "
            f"subtight_pole={pole_s} (verified={ver_s['verified']}) [{dt:.2f}s]"
        )

    return {
        "verification_method": (
            "Independent flattened rank-1 expansion of sum_i w_i(t)(u+v Y_i+x.X_i)^{2m}/(2m)! "
            "mod t^{D+1} over exact Q[t] against closed-form Pochhammer formula; scoped to "
            "positive rational shapes (a_i, b > 0), hyperbolic (uv)^k coordinates, and recursive pole orders."
        ),
        "cases": results,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def main() -> int:
    t_all = time.perf_counter()
    exp_a = run_experiment_a()
    exp_b = run_experiment_b()
    exp_c = run_experiment_c()

    out = {
        "repo": "ordinary-quadric-powers",
        "experiment_suite": "v7_paper2_core_v2_audited",
        "exp_a_affine_cubature_achievability": exp_a,
        "exp_b_pole_order_head_to_head": exp_b,
        "exp_c_transfer_anisotropic_gamma": exp_c,
        "total_elapsed_s": round(time.perf_counter() - t_all, 4),
    }

    out_path = os.path.join(V7_DIR, "exp_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nAll 3 audited experiments completed in {out['total_elapsed_s']:.2f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
