from __future__ import annotations

import os

# Enforce single-threaded BLAS before importing numpy/scipy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from improved_algo import (
    HybridCertificateEngine,
    build_equivariant_basis,
    build_g_averaged_power_column,
    expand_quadric_power,
    make_standard_hyperbolic_quadric,
    make_sum_of_squares_quadric,
    verify_exact_linear_system,
)


def _frac_list_to_str(vals: Sequence[Fraction]) -> List[str]:
    return [str(v) for v in vals]


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _build_quadric_power_regression_system(
    n_vars: int, d: int
) -> Tuple[List[List[Fraction]], List[List[Fraction]], List[Fraction]]:
    """
    Build an exact G-invariant linear system A x = b for Q^d in standard hyperbolic
    coordinates, where columns of A are exact G-orbit averages R_G(L_j^{2d}) of 2d-th
    powers of linear forms L_j.
    """
    Q = make_standard_hyperbolic_quadric(n_vars)
    eq_preview = build_equivariant_basis(n_vars, d, Q)
    monomials = eq_preview.monomials
    b_full = expand_quadric_power(Q, d, monomials)

    params: List[Tuple[Tuple[Fraction, ...], Fraction]] = []
    if n_vars == 3:
        for j in range(eq_preview.reduced_dim):
            params.append(((Fraction(1),), Fraction(j)))
    elif n_vars == 4:
        for j in range(eq_preview.reduced_dim):
            params.append(((Fraction(1), Fraction(j)), Fraction(0)))
    elif n_vars == 5:
        for z_idx in range(d + 1):
            for a2_idx in range((d - z_idx) // 2 + 1):
                params.append(((Fraction(1), Fraction(a2_idx)), Fraction(z_idx + 1)))
        _frozen_assert((len(params) == eq_preview.reduced_dim), 'len(params) == eq_preview.reduced_dim', 72)
    else:
        raise ValueError(f"Unsupported regression dimension n_vars={n_vars}")

    cols = [
        build_g_averaged_power_column(
            n_vars, d, pair_products=pp, z_sq_coeff=zsq, monomials=monomials
        )
        for pp, zsq in params
    ]
    full_dim = len(monomials)
    n_cols = len(cols)
    A_full = [[cols[j][i] for j in range(n_cols)] for i in range(full_dim)]
    return Q, A_full, b_full


def test_redteam_1_bad_first_prime_and_single_prime_truncation() -> Dict[str, Any]:
    """
    Red-Team Test 1:
      - Inject a rank-dropping bad first prime p_1 (where A mod p_1 drops rank yet
        remains consistent mod p_1), plus a later bad prime p_bad2.
      - Assert crt_resets >= 1, bad_primes_skipped >= 1, status == "CERTIFIED",
        and exact solution matches ground truth.
      - Single-prime truncation attack (max_primes=1): assert res_short.certified is False.
    """
    t0 = time.perf_counter()
    engine = HybridCertificateEngine()

    p_bad_1 = 1_000_003
    p_bad_2 = 1_000_033
    good_primes = [1_000_000_007, 1_000_000_009, 1_000_000_021, 1_000_000_033]

    # Row 2 = Row 0 + Row 1 + p_bad_1 * p_bad_2 * [0, 0, 1]
    # Mod p_bad_1 (and mod p_bad_2), rank drops from 3 to 2 while remaining consistent.
    scale = p_bad_1 * p_bad_2
    A = [
        [Fraction(1), Fraction(2), Fraction(3)],
        [Fraction(4), Fraction(5), Fraction(6)],
        [Fraction(5), Fraction(7), Fraction(9 + scale)],
    ]
    x_true = [Fraction(7, 3), Fraction(-11, 5), Fraction(13, 17)]
    b = [sum(A[i][j] * x_true[j] for j in range(3)) for i in range(3)]

    primes_injected = [
        p_bad_1,
        good_primes[0],
        p_bad_2,
        good_primes[1],
        good_primes[2],
        good_primes[3],
    ]
    res = engine.solve_simple(
        A, b, primes=primes_injected, max_primes=len(primes_injected)
    )

    _frozen_assert((res.status == "CERTIFIED"), 'res.status == "CERTIFIED"', 127, (f"Expected CERTIFIED, got {res.status}"))
    _frozen_assert((res.certified is True), 'res.certified is True', 128)
    _frozen_assert((res.crt_resets >= 1), 'res.crt_resets >= 1', 129, (f"Expected crt_resets >= 1, got {res.crt_resets}"))
    _frozen_assert((res.bad_primes_skipped >= 1), 'res.bad_primes_skipped >= 1', 130, (f"Expected bad_primes_skipped >= 1, got {res.bad_primes_skipped}"))
    _frozen_assert((res.solution == x_true), 'res.solution == x_true', 133, (f"Solution mismatch: {res.solution} != {x_true}"))
    _frozen_assert((res.exact_verified_on_original is True), 'res.exact_verified_on_original is True', 134)
    _frozen_assert((res.exact_residual_max == Fraction(0)), 'res.exact_residual_max == Fraction(0)', 135)

    # Single-prime truncation attack (even with a good prime!)
    res_short = engine.solve_simple(A, b, primes=[good_primes[0]], max_primes=1)
    _frozen_assert((res_short.certified is False), 'res_short.certified is False', 139, ("Single-prime truncation MUST NOT certify!"))

    elapsed = time.perf_counter() - t0
    return {
        "passed": True,
        "elapsed_s": round(elapsed, 6),
        "bad_first_prime": p_bad_1,
        "crt_resets": res.crt_resets,
        "bad_primes_skipped": res.bad_primes_skipped,
        "primes_used": res.primes_used,
        "confirmation_prime": res.confirmation_prime,
        "solution": _frac_list_to_str(res.solution or []),
        "single_prime_truncation_certified": res_short.certified,
        "single_prime_truncation_status": res_short.status,
    }


def test_redteam_2_tiny_true_coefficient_trap() -> Dict[str, Any]:
    """
    Red-Team Test 2:
      - Solvable exact system with true coefficient Fraction(1, 10**13), designed
        to break RRQR / floating-point support pruning.
      - Assert status == "CERTIFIED" and exact recovery of Fraction(1, 10**13).
    """
    t0 = time.perf_counter()
    engine = HybridCertificateEngine()

    tiny_coeff = Fraction(1, 10**13)
    x_true = [Fraction(3, 2), tiny_coeff, Fraction(-5, 7), Fraction(11, 13)]
    A = [
        [Fraction(1), Fraction(1), Fraction(2), Fraction(3)],
        [Fraction(2), Fraction(3), Fraction(1), Fraction(4)],
        [Fraction(1), Fraction(2), Fraction(5), Fraction(1)],
        [Fraction(3), Fraction(1), Fraction(2), Fraction(7)],
    ]
    b = [sum(A[i][j] * x_true[j] for j in range(4)) for i in range(4)]

    res = engine.solve_simple(A, b)
    _frozen_assert((res.status == "CERTIFIED"), 'res.status == "CERTIFIED"', 177, (f"Expected CERTIFIED, got {res.status}"))
    _frozen_assert((res.certified is True), 'res.certified is True', 178)
    _frozen_assert((res.solution is not None), 'res.solution is not None', 179)
    _frozen_assert((res.solution[1] == Fraction(1, 10**13)), 'res.solution[1] == Fraction(1, 10**13)', 180, (f"Failed to recover exact 1/10^13: got {res.solution[1]}"))
    _frozen_assert((res.solution == x_true), 'res.solution == x_true', 183)
    _frozen_assert((res.exact_verified_on_original is True), 'res.exact_verified_on_original is True', 184)
    _frozen_assert((res.exact_residual_max == Fraction(0)), 'res.exact_residual_max == Fraction(0)', 185)

    elapsed = time.perf_counter() - t0
    return {
        "passed": True,
        "elapsed_s": round(elapsed, 6),
        "status": res.status,
        "recovered_tiny_coeff": str(res.solution[1]),
        "primes_used_count": len(res.primes_used),
        "confirmation_prime": res.confirmation_prime,
        "numerical_condition_number": res.numerical_condition_number,
    }


def test_redteam_3_false_positive_and_zero_divisor_pivot() -> Dict[str, Any]:
    """
    Red-Team Test 3:
      - Part A: 1e-14 perturbed inconsistent system whose float64 least-squares
        residual is < 1e-12. Assert status == "NUMERICAL_FALSE_POSITIVE".
      - Part B: Valid power-series system over Q[eps]/(eps^3) with eps^0 == 0
        (zero-divisor pivot A_0 = 0, A_1 != 0). Assert exact certification without
        division-by-zero crashes.
    """
    t0 = time.perf_counter()
    engine = HybridCertificateEngine()

    # Part A: 1e-14 perturbation false-positive trap
    eps_perturb = Fraction(1, 10**14)
    A_fp = [
        [Fraction(1), Fraction(2), Fraction(3)],
        [Fraction(2), Fraction(4), Fraction(6)],
        [Fraction(1), Fraction(1), Fraction(1)],
    ]
    b_fp = [
        Fraction(1),
        Fraction(2) + eps_perturb,
        Fraction(5),
    ]
    res_fp = engine.solve_simple(A_fp, b_fp)
    _frozen_assert((res_fp.numerical_residual_norm < 1e-12), 'res_fp.numerical_residual_norm < 1e-12', 224, (f"Expected float residual < 1e-12, got {res_fp.numerical_residual_norm}"))
    _frozen_assert((res_fp.status == "NUMERICAL_FALSE_POSITIVE"), 'res_fp.status == "NUMERICAL_FALSE_POSITIVE"', 227, (f"Expected NUMERICAL_FALSE_POSITIVE, got {res_fp.status}"))
    _frozen_assert((res_fp.certified is False), 'res_fp.certified is False', 230)

    # Part B: eps^0 == 0, eps^1 != 0 zero-divisor pivot in F_p[eps]/(eps^3)
    A0 = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
    A1 = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(3)]]
    A2 = [[Fraction(1), Fraction(-1)], [Fraction(4), Fraction(2)]]

    x0_true = [Fraction(3, 5), Fraction(-2, 5)]
    x1_true = [Fraction(7, 10), Fraction(1, 2)]
    x2_true = [Fraction(0), Fraction(0)]  # Free block locked to 0

    b0 = [Fraction(0), Fraction(0)]
    b1 = [sum(A1[i][j] * x0_true[j] for j in range(2)) for i in range(2)]
    b2 = [
        sum(A2[i][j] * x0_true[j] + A1[i][j] * x1_true[j] for j in range(2))
        for i in range(2)
    ]

    res_zd = engine.solve([A0, A1, A2], [b0, b1, b2])
    _frozen_assert((res_zd.status == "CERTIFIED"), 'res_zd.status == "CERTIFIED"', 249, (f"Expected CERTIFIED, got {res_zd.status}"))
    _frozen_assert((res_zd.certified is True), 'res_zd.certified is True', 250)
    _frozen_assert((res_zd.solution_blocks is not None), 'res_zd.solution_blocks is not None', 251)
    _frozen_assert((res_zd.solution_blocks[0] == x0_true), 'res_zd.solution_blocks[0] == x0_true', 252)
    _frozen_assert((res_zd.solution_blocks[1] == x1_true), 'res_zd.solution_blocks[1] == x1_true', 253)
    _frozen_assert((res_zd.solution_blocks[2] == x2_true), 'res_zd.solution_blocks[2] == x2_true', 254)
    _frozen_assert((res_zd.exact_verified_on_original is True), 'res_zd.exact_verified_on_original is True', 255)
    _frozen_assert((res_zd.exact_residual_max == Fraction(0)), 'res_zd.exact_residual_max == Fraction(0)', 256)

    elapsed = time.perf_counter() - t0
    return {
        "passed": True,
        "elapsed_s": round(elapsed, 6),
        "false_positive": {
            "status": res_fp.status,
            "certified": res_fp.certified,
            "numerical_residual_norm": res_fp.numerical_residual_norm,
            "numerical_condition_number": res_fp.numerical_condition_number,
        },
        "zero_divisor_pivot": {
            "status": res_zd.status,
            "certified": res_zd.certified,
            "rank": res_zd.rank,
            "pivot_cols": list(res_zd.pivot_cols),
            "x0": _frac_list_to_str(res_zd.solution_blocks[0]),
            "x1": _frac_list_to_str(res_zd.solution_blocks[1]),
            "x2": _frac_list_to_str(res_zd.solution_blocks[2]),
        },
    }


def test_redteam_4_fallback_and_orbit_regression() -> Dict[str, Any]:
    """
    Red-Team Test 4:
      - Non-split rational quadric Q = sum_{i=1}^4 x_i^2 rejects hyperbolic fast path
        and safely falls back.
      - General dense transformed quadric also rejects hyperbolic fast path and safely falls back.
      - Symmetry-breaking target b yields non_invariant_exact_zero is False and safely falls back.
      - Prime bound p > max(d+1, |W|) explicitly rejects too-small primes.
      - Existence on V^G is decoupled from nonzero complement kernel.
      - Orbit compression regression: (4,4)->3, (4,5)->3, (5,5)->12.
      - Exact regression on (3,3) and (3,4) verified on original unreduced exact systems.
    """
    t0 = time.perf_counter()
    engine = HybridCertificateEngine()

    # 1. Non-split rational quadric Q = sum_{i=1}^4 x_i^2
    Q_nonsplit = make_sum_of_squares_quadric(4)
    eq_nonsplit = build_equivariant_basis(4, 2, Q_nonsplit)
    _frozen_assert((eq_nonsplit.is_standard_hyperbolic is False), 'eq_nonsplit.is_standard_hyperbolic is False', 298)
    _frozen_assert((eq_nonsplit.used_hyperbolic_fast_path is False), 'eq_nonsplit.used_hyperbolic_fast_path is False', 299)
    _frozen_assert((eq_nonsplit.reduced_dim == eq_nonsplit.full_dim), 'eq_nonsplit.reduced_dim == eq_nonsplit.full_dim', 300)
    _frozen_assert((eq_nonsplit.fallback_reason is not None), 'eq_nonsplit.fallback_reason is not None', 301)

    # 2. General dense transformed quadric P^T M_hyp P
    Q_hyp4 = make_standard_hyperbolic_quadric(4)
    P = [
        [Fraction(1), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(1)],
        [Fraction(1), Fraction(0), Fraction(0), Fraction(1)],
    ]
    Q_dense = [
        [
            sum(P[k][i] * Q_hyp4[k][l] * P[l][j] for k in range(4) for l in range(4))
            for j in range(4)
        ]
        for i in range(4)
    ]
    eq_dense = build_equivariant_basis(4, 2, Q_dense)
    _frozen_assert((eq_dense.is_standard_hyperbolic is False), 'eq_dense.is_standard_hyperbolic is False', 319)
    _frozen_assert((eq_dense.used_hyperbolic_fast_path is False), 'eq_dense.used_hyperbolic_fast_path is False', 320)
    _frozen_assert((eq_dense.reduced_dim == eq_dense.full_dim), 'eq_dense.reduced_dim == eq_dense.full_dim', 321)

    # 3. Symmetry-breaking target configuration -> non_invariant_exact_zero is False
    b_hyp4 = expand_quadric_power(Q_hyp4, 2)
    b_broken = list(b_hyp4)
    b_broken[0] += Fraction(1, 7)  # Perturb non-weight-zero monomial u1^4
    eq_broken = build_equivariant_basis(4, 2, Q_hyp4, target_vec=b_broken)
    _frozen_assert((eq_broken.is_standard_hyperbolic is True), 'eq_broken.is_standard_hyperbolic is True', 328)
    _frozen_assert((eq_broken.non_invariant_exact_zero is False), 'eq_broken.non_invariant_exact_zero is False', 329)
    _frozen_assert((eq_broken.used_hyperbolic_fast_path is False), 'eq_broken.used_hyperbolic_fast_path is False', 330)
    _frozen_assert((eq_broken.fallback_reason == "target_not_G_invariant"), 'eq_broken.fallback_reason == "target_not_G_invariant"', 331)

    # 4. Assert p > max(d+1, |W|) rejects small primes (for n=4, d=4, |B_2|=8 -> p=7 must fail)
    prime_bound_rejected = False
    try:
        build_equivariant_basis(4, 4, Q_hyp4, weyl_group="hyperoctahedral", check_prime=7)
    except AssertionError:
        prime_bound_rejected = True
    _frozen_assert((prime_bound_rejected is True), 'prime_bound_rejected is True', 339, ("Expected AssertionError for p=7 <= max(d+1, |W|)=8"))

    # 5. Existence decoupled from complement kernel: add an extra zero column (nontrivial kernel)
    Q_33, A_33, b_33 = _build_quadric_power_regression_system(3, 3)
    A_33_with_kernel = [row + [Fraction(0)] for row in A_33]
    eq_33_ker = build_equivariant_basis(
        3, 3, Q_33, target_vec=b_33, basis_matrix=A_33_with_kernel
    )
    _frozen_assert((eq_33_ker.used_hyperbolic_fast_path is True), 'eq_33_ker.used_hyperbolic_fast_path is True', 347)
    _frozen_assert((eq_33_ker.existence_decoupled_from_complement_kernel is True), 'eq_33_ker.existence_decoupled_from_complement_kernel is True', 348)
    res_ker = engine.solve_simple(
        eq_33_ker.project_matrix(A_33_with_kernel),
        eq_33_ker.project_vector(b_33),
        original_A=A_33_with_kernel,
        original_b=b_33,
        min_prime_bound=eq_33_ker.min_prime_bound,
        enforce_prime_bound=True,
    )
    _frozen_assert((res_ker.status == "CERTIFIED" and res_ker.certified is True), 'res_ker.status == "CERTIFIED" and res_ker.certified is True', 357)
    _frozen_assert((res_ker.exact_verified_on_original is True), 'res_ker.exact_verified_on_original is True', 358)

    # 6. Orbit compression regression: (4,4)->3, (4,5)->3, (5,5)->12
    expected_orbits = {
        (4, 4): 3,
        (4, 5): 3,
        (5, 5): 12,
    }
    orbit_summary: Dict[str, Any] = {}
    for (n_v, d_v), expected_dim in expected_orbits.items():
        Q_reg, A_full, b_full = _build_quadric_power_regression_system(n_v, d_v)
        eq_hyp = build_equivariant_basis(
            n_v,
            d_v,
            Q_reg,
            target_vec=b_full,
            basis_matrix=A_full,
            weyl_group="hyperoctahedral",
        )
        eq_sym = build_equivariant_basis(
            n_v,
            d_v,
            Q_reg,
            target_vec=b_full,
            basis_matrix=A_full,
            weyl_group="symmetric",
        )
        _frozen_assert((eq_hyp.used_hyperbolic_fast_path is True), 'eq_hyp.used_hyperbolic_fast_path is True', 385)
        _frozen_assert((eq_hyp.non_invariant_exact_zero is True), 'eq_hyp.non_invariant_exact_zero is True', 386)
        _frozen_assert((eq_hyp.basis_g_stable is True), 'eq_hyp.basis_g_stable is True', 387)
        _frozen_assert((eq_hyp.reduced_dim == expected_dim), 'eq_hyp.reduced_dim == expected_dim', 388, (f"Orbit compression ({n_v},{d_v}): expected {expected_dim}, got {eq_hyp.reduced_dim}"))
        _frozen_assert((eq_sym.reduced_dim == expected_dim), 'eq_sym.reduced_dim == expected_dim', 391)
        _frozen_assert(("S_" in eq_hyp.weyl_group_label and "(Z/2)" in eq_hyp.weyl_group_label), '"S_" in eq_hyp.weyl_group_label and "(Z/2)" in eq_hyp.weyl_group_label', 392)
        _frozen_assert(("S_" in eq_sym.weyl_group_label), '"S_" in eq_sym.weyl_group_label', 393)

        A_red = eq_hyp.project_matrix(A_full)
        b_red = eq_hyp.project_vector(b_full)
        res = engine.solve_simple(
            A_red,
            b_red,
            original_A=A_full,
            original_b=b_full,
            min_prime_bound=eq_hyp.min_prime_bound,
            enforce_prime_bound=True,
        )
        _frozen_assert((res.status == "CERTIFIED"), 'res.status == "CERTIFIED"', 405, (f"({n_v},{d_v}) failed certification: {res.status}"))
        _frozen_assert((res.certified is True), 'res.certified is True', 406)
        _frozen_assert((res.exact_verified_on_original is True), 'res.exact_verified_on_original is True', 407)
        _frozen_assert((res.exact_residual_max == Fraction(0)), 'res.exact_residual_max == Fraction(0)', 408)

        orbit_summary[f"({n_v},{d_v})"] = {
            "full_dim": eq_hyp.full_dim,
            "reduced_dim": eq_hyp.reduced_dim,
            "compression_ratio": round(eq_hyp.compression_ratio, 3),
            "weyl_group_hyperoctahedral": eq_hyp.weyl_group_label,
            "weyl_order_hyperoctahedral": eq_hyp.weyl_group_order,
            "weyl_group_symmetric": eq_sym.weyl_group_label,
            "weyl_order_symmetric": eq_sym.weyl_group_order,
            "min_prime_bound": eq_hyp.min_prime_bound,
            "status": res.status,
            "exact_verified_on_original": res.exact_verified_on_original,
        }

    # 7. Exact regression on (3,3) and (3,4): compare equivariant fast path vs full unreduced solve
    exact_regression_summary: Dict[str, Any] = {}
    for n_v, d_v in [(3, 3), (3, 4)]:
        Q_reg, A_full, b_full = _build_quadric_power_regression_system(n_v, d_v)
        eq_res = build_equivariant_basis(
            n_v,
            d_v,
            Q_reg,
            target_vec=b_full,
            basis_matrix=A_full,
            weyl_group="hyperoctahedral",
        )
        _frozen_assert((eq_res.used_hyperbolic_fast_path is True), 'eq_res.used_hyperbolic_fast_path is True', 435)
        _frozen_assert((eq_res.non_invariant_exact_zero is True), 'eq_res.non_invariant_exact_zero is True', 436)

        A_red = eq_res.project_matrix(A_full)
        b_red = eq_res.project_vector(b_full)

        res_reduced = engine.solve_simple(
            A_red,
            b_red,
            original_A=A_full,
            original_b=b_full,
            min_prime_bound=eq_res.min_prime_bound,
            enforce_prime_bound=True,
        )
        res_full = engine.solve_simple(A_full, b_full)

        _frozen_assert((res_reduced.status == "CERTIFIED" and res_reduced.certified is True), 'res_reduced.status == "CERTIFIED" and res_reduced.certified is True', 451)
        _frozen_assert((res_full.status == "CERTIFIED" and res_full.certified is True), 'res_full.status == "CERTIFIED" and res_full.certified is True', 452)
        _frozen_assert((res_reduced.solution == res_full.solution), 'res_reduced.solution == res_full.solution', 453, (f"({n_v},{d_v}) reduced vs full solution mismatch!"))
        ok_full, max_res_full = verify_exact_linear_system(
            A_full, b_full, res_reduced.solution or []
        )
        _frozen_assert((ok_full is True and max_res_full == Fraction(0)), 'ok_full is True and max_res_full == Fraction(0)', 459)

        exact_regression_summary[f"({n_v},{d_v})"] = {
            "full_dim": eq_res.full_dim,
            "reduced_dim": eq_res.reduced_dim,
            "status_reduced": res_reduced.status,
            "status_full": res_full.status,
            "exact_match_reduced_vs_full": True,
            "solution": _frac_list_to_str(res_reduced.solution or []),
        }

    elapsed = time.perf_counter() - t0
    return {
        "passed": True,
        "elapsed_s": round(elapsed, 6),
        "nonsplit_quadric_fallback": {
            "is_standard_hyperbolic": eq_nonsplit.is_standard_hyperbolic,
            "used_hyperbolic_fast_path": eq_nonsplit.used_hyperbolic_fast_path,
            "fallback_reason": eq_nonsplit.fallback_reason,
        },
        "dense_quadric_fallback": {
            "is_standard_hyperbolic": eq_dense.is_standard_hyperbolic,
            "used_hyperbolic_fast_path": eq_dense.used_hyperbolic_fast_path,
            "fallback_reason": eq_dense.fallback_reason,
        },
        "symmetry_breaking_fallback": {
            "non_invariant_exact_zero": eq_broken.non_invariant_exact_zero,
            "used_hyperbolic_fast_path": eq_broken.used_hyperbolic_fast_path,
            "fallback_reason": eq_broken.fallback_reason,
        },
        "prime_bound_guard_rejected_p7": prime_bound_rejected,
        "nonzero_kernel_existence_certified": res_ker.certified,
        "orbit_compression": orbit_summary,
        "exact_regression_3_3_and_3_4": exact_regression_summary,
    }


def main() -> None:
    t_start = time.perf_counter()

    results: Dict[str, Any] = {
        "version": "v6.1",
        "single_threaded_blas": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "tests": {
            "redteam_1_bad_first_prime_and_truncation": test_redteam_1_bad_first_prime_and_single_prime_truncation(),
            "redteam_2_tiny_true_coefficient_trap": test_redteam_2_tiny_true_coefficient_trap(),
            "redteam_3_false_positive_and_zero_divisor_pivot": test_redteam_3_false_positive_and_zero_divisor_pivot(),
            "redteam_4_fallback_and_orbit_regression": test_redteam_4_fallback_and_orbit_regression(),
        },
    }

    total_elapsed = time.perf_counter() - t_start
    results["total_elapsed_s"] = round(total_elapsed, 6)
    results["all_passed"] = all(t["passed"] for t in results["tests"].values())

    _frozen_assert((total_elapsed < 20.0), 'total_elapsed < 20.0', 518, (f"Benchmark exceeded 20s budget: {total_elapsed:.3f}s"))

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(
        json.dumps(_json_safe(results), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"[v6.1 benchmark] ALL TESTS PASSED in {total_elapsed:.4f}s -> {out_path}")



# === FROZEN THRESHOLD NON-ABORTING RECORDER (ADDED BY VERIFICATION AUDIT) ===
_FROZEN_V6_CHECKS = []

def _frozen_assert(cond, expr_src, line_no, msg=""):
    passed = bool(cond)
    _FROZEN_V6_CHECKS.append({
        "name": f"frozen_v6_assert_L{line_no}",
        "category": "frozen_v6_threshold",
        "threshold": expr_src,
        "actual": passed,
        "passed": passed,
        "detail": str(msg) if msg else expr_src,
    })

def _run_with_audit():
    import json as _json
    from pathlib import Path as _Path
    main()
    _res_path = _Path(__file__).resolve().parent / "results.json"
    _data = {}
    if _res_path.exists():
        try:
            _data = _json.loads(_res_path.read_text(encoding="utf-8"))
        except Exception:
            _data = {}
    import original_baseline_audit as _oba
    _audit = _oba.run_audit()
    _f_pass = sum(1 for c in _FROZEN_V6_CHECKS if c["passed"])
    _f_tot = len(_FROZEN_V6_CHECKS)
    _a_chks = _audit.get("checks", [])
    _a_pass = sum(1 for c in _a_chks if c.get("passed"))
    _a_tot = len(_a_chks)
    _align_chk = next((c for c in _a_chks if c.get("name") == "original_problem_alignment"), None)
    _aligned = bool(_align_chk["passed"]) if _align_chk is not None else None
    _data["frozen_v6_checks"] = _FROZEN_V6_CHECKS
    _data["original_baseline_audit"] = _audit
    _data["verification_summary"] = {
        "frozen_v6_passed": _f_pass,
        "frozen_v6_failed": _f_tot - _f_pass,
        "frozen_v6_total": _f_tot,
        "audit_passed": _a_pass,
        "audit_failed": _a_tot - _a_pass,
        "audit_total": _a_tot,
        "original_problem_aligned": _aligned,
        "frozen_v6_failed_names": [c["name"] for c in _FROZEN_V6_CHECKS if not c["passed"]],
        "audit_failed_names": [c["name"] for c in _a_chks if not c.get("passed")],
    }
    _res_path.write_text(_json.dumps(_data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[AUDIT] frozen_v6={_f_pass}/{_f_tot}, audit={_a_pass}/{_a_tot}, aligned={_aligned} -> {_res_path}")
# === END VERIFICATION AUDIT HELPER ===

if __name__ == "__main__":
    _run_with_audit()
