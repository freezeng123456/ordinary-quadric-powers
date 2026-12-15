"""Reproducible single-threaded benchmark and verification suite for Problem 08 (v3):
Symmetric Border Rank of Powers of Ordinary Quadrics.

Runs:
1. Exact two-sided algebraic certificates for (3,2), (3,3), (4,2), (3,4) over Q[t]
   (pure Python Fraction) and (5,2) over Q(sqrt(-7))[t] (pure Fraction pairs).
2. Hard-asserted O(t^p) convergence verification of strict rank-r border families
   for (3,2), (3,3), (4,2), and (3,4).
3. Single-threaded fair comparison at the same t* (target rel_err = 1e-6) across:
   naive_f64, graded_f64, graded_fsum, v3_mpir_dd (~31-digit Double-Double),
   v3_mpir_hp50 (float64 QR + 50-digit mpmath residual), full_mp50 (v2 baseline),
   and Richardson extrapolation (explicitly tagged with output rank L*r or 2*L*r).
4. Quantitative t_min lower-bound sweep comparing empirical breakdown against
   the theoretical cancellation barrier (u_r / C)^{1/(2m+p)}.
5. Multi-step Richardson extrapolation limit-tensor verification for all 4 real
   families including (3,4) (exact cancellation at L=5).
"""

from __future__ import annotations

import os

# Enforce strict single-threaded BLAS/LAPACK before importing numpy
for _env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env] = "1"

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

from improved_algo import (
    build_border_problem,
    richardson_extrapolate,
    solve_full_mpmath,
    solve_graded_float64,
    solve_naive_float64,
    solve_v3_mpir_dd,
    solve_v3_mpir_hp,
    verify_two_sided_certificate,
)

CERT_CASES = [
    {"name": "(3,2)", "d": 3, "m": 2, "known_waring_rank": 6, "strict_gap": False},
    {"name": "(3,3)", "d": 3, "m": 3, "known_waring_rank": 11, "strict_gap": True},
    {"name": "(4,2)", "d": 4, "m": 2, "known_waring_rank": 11, "strict_gap": True},
    {"name": "(3,4)", "d": 3, "m": 4, "known_waring_rank": ">15", "strict_gap": True},
    {"name": "(5,2)", "d": 5, "m": 2, "known_waring_rank": 16, "strict_gap": True},
]

NUM_CASES = [
    {"name": "(3,2)", "d": 3, "m": 2, "expected_p": 2},
    {"name": "(3,3)", "d": 3, "m": 3, "expected_p": 2},
    {"name": "(4,2)", "d": 4, "m": 2, "expected_p": 1},
    {"name": "(3,4)", "d": 3, "m": 4, "expected_p": 2},
]


def observed_order(err_coarse: float, err_fine: float) -> float:
    if err_fine <= 0 or err_coarse <= 0:
        return float("nan")
    return math.log2(err_coarse / err_fine)


def median_timed(fn: Callable[[], Dict[str, Any]], key: str = "elapsed_ms", repeats: int = 7) -> Dict[str, Any]:
    """Warm up once, then run ``repeats`` times and return result with median timing."""
    _ = fn()
    times: List[float] = []
    last: Dict[str, Any] = {}
    for _ in range(repeats):
        last = fn()
        times.append(float(last[key]))
    last[key] = round(statistics.median(times), 4)
    return last


def run_benchmark() -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "problem": "08_ordinary-quadric-powers",
        "version": "v3",
        "single_threaded_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "certificates": {},
        "strict_rank_r_convergence": {},
        "same_target_1e6_comparison": {},
        "t_min_limit_analysis": {},
        "richardson_limit_verification": {},
    }

    # ------------------------------------------------------------------
    # PART 1: Exact two-sided algebraic certificates
    # ------------------------------------------------------------------
    print("=" * 76)
    print("PART 1: Exact Two-Sided Algebraic Certificates (Fraction / QSqrtM7)")
    print("=" * 76)
    for case in CERT_CASES:
        t0 = time.perf_counter()
        cert = verify_two_sided_certificate(case["d"], case["m"])
        cert["elapsed_sec"] = round(time.perf_counter() - t0, 4)
        cert["known_waring_rank"] = case["known_waring_rank"]
        cert["strict_border_rank_gap"] = case["strict_gap"]
        assert cert["exact_border_rank_certified"] is True
        results["certificates"][case["name"]] = cert
        print(
            f"  {case['name']}: brk={cert['expected_border_rank']} "
            f"(rk={case['known_waring_rank']}, gap={case['strict_gap']}), "
            f"field={cert['certificate_field']}, "
            f"Cat={cert['lower_bound']['certified_lower_bound']}, "
            f"comm={cert['upper_bound']['commutator_pairs_verified']}, "
            f"apolar={cert['upper_bound']['apolar_generators_verified_at_t0']}, "
            f"gcd_deg={cert['upper_bound']['radical_t_nonzero_gcd_deg']} "
            f"[{cert['elapsed_sec']}s]"
        )

    # Prebuild BorderProblem instances for the 4 real families
    problems = {}
    for case in NUM_CASES:
        problems[case["name"]] = build_border_problem(case["d"], case["m"], dps=50)

    # ------------------------------------------------------------------
    # PART 2 & 3: Convergence verification & same-t* single-threaded comparison
    # ------------------------------------------------------------------
    print("\n" + "=" * 76)
    print("PART 2 & 3: Strict Rank-r Convergence & Single-Threaded Same-t* Comparison")
    print("=" * 76)
    C_leads: Dict[str, float] = {}
    for case in NUM_CASES:
        name, d, m, p_exp = case["name"], case["d"], case["m"], case["expected_p"]
        prob = problems[name]

        ts = [0.2 / (2 ** k) for k in range(10 if p_exp == 2 else 13)]
        rows: List[Dict[str, Any]] = []
        for t in ts:
            naive = solve_naive_float64(prob, t, dps=50)
            graded = solve_graded_float64(prob, t)
            mpir_dd = solve_v3_mpir_dd(prob, t)
            mpir_hp = solve_v3_mpir_hp(prob, t, dps_res=50)
            rows.append(
                {
                    "t": t,
                    "output_rank": prob.r,
                    "naive_cond_A": naive["cond_A"],
                    "naive_err_true_hp": naive["rel_err_true_hp_eval"],
                    "graded_cond_A_le": graded["cond_A_le"],
                    "graded_err_f64": graded["rel_err_f64_eval"],
                    "v3_mpir_dd_err": mpir_dd["rel_err"],
                    "v3_mpir_hp50_err": mpir_hp["rel_err"],
                    "v3_mpir_hp50_iters": mpir_hp["iterations"],
                }
            )

        orders: List[float] = []
        for idx in range(1, len(rows)):
            ord_val = observed_order(
                rows[idx - 1]["v3_mpir_hp50_err"], rows[idx]["v3_mpir_hp50_err"]
            )
            rows[idx]["observed_order_mpir_hp50"] = ord_val
            if idx >= 3:
                orders.append(ord_val)

        tail_order = orders[-1]
        min_hp_err = rows[-1]["v3_mpir_hp50_err"]
        assert abs(tail_order - p_exp) < 0.05, f"{name}: order {tail_order:.3f} != {p_exp}"
        assert min_hp_err < 1e-4, f"{name}: min_err {min_hp_err:.3e} >= 1e-4"

        t_ref = rows[-1]["t"]
        C_lead = min_hp_err / (t_ref ** p_exp)
        C_leads[name] = C_lead
        t_star = (0.8e-6 / C_lead) ** (1.0 / p_exp)

        # Single-threaded timed comparison at SAME t_star (median of 7 runs)
        naive_star = median_timed(lambda: solve_naive_float64(prob, t_star, dps=50))
        graded_star = median_timed(
            lambda: solve_graded_float64(prob, t_star), key="elapsed_f64_ms"
        )
        mpir_dd_star = median_timed(
            lambda: solve_v3_mpir_dd(prob, t_star, verify_hp=False)
        )
        mpir_dd_verify = solve_v3_mpir_dd(prob, t_star, verify_hp=True, dps_verify=50)
        mpir_dd_star["rel_err_true_hp_verify"] = mpir_dd_verify["rel_err_true_hp_verify"]

        mpir_hp_star = median_timed(
            lambda: solve_v3_mpir_hp(prob, t_star, dps_res=50)
        )
        full_mp_star = median_timed(
            lambda: solve_full_mpmath(prob, t_star, dps=50)
        )

        # Richardson reference (L=2 at t0=0.05 for even-t, or sym-t2 L=2 at t0=0.05 for (4,2))
        if p_exp == 2:
            rich_star = median_timed(
                lambda: richardson_extrapolate(
                    prob, t0=0.05, L=2, power_step=2, symmetrize_even=False, dps=50
                )
            )
        else:
            rich_star = median_timed(
                lambda: richardson_extrapolate(
                    prob, t0=0.05, L=2, power_step=2, symmetrize_even=True, dps=50
                )
            )

        assert mpir_hp_star["rel_err"] <= 1e-6, f"{name}: v3_mpir_hp50 missed 1e-6"
        assert full_mp_star["rel_err"] <= 1e-6, f"{name}: full_mp50 missed 1e-6"
        assert abs(mpir_hp_star["rel_err"] - full_mp_star["rel_err"]) < 1e-12

        best_naive = min(rows, key=lambda r_: r_["naive_err_true_hp"])
        results["strict_rank_r_convergence"][name] = {
            "d": d,
            "m": m,
            "strict_rank": prob.r,
            "expected_order_p": p_exp,
            "leading_error_coeff_C": C_lead,
            "asymptotic_order_observed": round(tail_order, 4),
            "best_naive_f64": {
                "t": best_naive["t"],
                "true_rel_err": best_naive["naive_err_true_hp"],
                "cond_A": best_naive["naive_cond_A"],
            },
            "schedule": rows,
        }

        speedup_hp = round(full_mp_star["elapsed_ms"] / mpir_hp_star["elapsed_ms"], 2)
        speedup_dd = round(full_mp_star["elapsed_ms"] / mpir_dd_star["elapsed_ms"], 2)

        results["same_target_1e6_comparison"][name] = {
            "target_rel_err": 1e-6,
            "t_star": t_star,
            "strict_rank": prob.r,
            "naive_f64": {
                "output_rank": prob.r,
                "cond": naive_star["cond_A"],
                "rel_err": naive_star["rel_err_true_hp_eval"],
                "elapsed_ms": naive_star["elapsed_ms"],
                "reached_1e6": naive_star["rel_err_true_hp_eval"] <= 1e-6,
            },
            "graded_f64": {
                "output_rank": prob.r,
                "cond": graded_star["cond_A_le"],
                "rel_err": graded_star["rel_err_f64_eval"],
                "rel_err_fsum": graded_star["rel_err_fsum_eval"],
                "elapsed_ms": graded_star["elapsed_f64_ms"],
                "reached_1e6": graded_star["rel_err_f64_eval"] <= 1e-6,
            },
            "v3_mpir_dd": {
                "output_rank": prob.r,
                "cond": mpir_dd_star["cond_A_le"],
                "iterations": mpir_dd_star["iterations"],
                "final_residual_le": mpir_dd_star["final_residual_le"],
                "rel_err": mpir_dd_star["rel_err"],
                "rel_err_true_hp_verify": mpir_dd_star["rel_err_true_hp_verify"],
                "elapsed_ms": mpir_dd_star["elapsed_ms"],
                "speedup_vs_full_mp50": speedup_dd,
                "reached_1e6": mpir_dd_star["rel_err_true_hp_verify"] <= 1e-6,
            },
            "v3_mpir_hp50": {
                "output_rank": prob.r,
                "cond": mpir_hp_star["cond_A_le"],
                "iterations": mpir_hp_star["iterations"],
                "final_residual_le": mpir_hp_star["final_residual_le"],
                "residual_history": mpir_hp_star["residual_history"],
                "rel_err": mpir_hp_star["rel_err"],
                "elapsed_ms": mpir_hp_star["elapsed_ms"],
                "speedup_vs_full_mp50": speedup_hp,
                "reached_1e6": mpir_hp_star["rel_err"] <= 1e-6,
            },
            "full_mp50": {
                "output_rank": prob.r,
                "cond": full_mp_star["cond_A_le"],
                "rel_err": full_mp_star["rel_err"],
                "elapsed_ms": full_mp_star["elapsed_ms"],
                "reached_1e6": full_mp_star["rel_err"] <= 1e-6,
            },
            "richardson_ref": {
                "t0": rich_star["t0"],
                "L": rich_star["L"],
                "symmetrize_even": rich_star["symmetrize_even"],
                "output_rank": rich_star["output_rank"],
                "is_rank_r_preserving": False,
                "rel_err": rich_star["rel_err_hp"],
                "elapsed_ms": rich_star["elapsed_ms"],
            },
        }

        print(f"\n  Case {name} (strict rank r={prob.r}, O(t^{p_exp}), t*={t_star:.3e}):")
        print(
            f"    naive_f64    : rank={prob.r:2d}, cond={naive_star['cond_A']:.2e}, "
            f"err={naive_star['rel_err_true_hp_eval']:.2e}, time={naive_star['elapsed_ms']:.3f}ms"
        )
        print(
            f"    graded_f64   : rank={prob.r:2d}, cond={graded_star['cond_A_le']:.2e}, "
            f"err={graded_star['rel_err_f64_eval']:.2e}, time={graded_star['elapsed_f64_ms']:.3f}ms"
        )
        print(
            f"    v3_mpir_dd   : rank={prob.r:2d}, cond={mpir_dd_star['cond_A_le']:.2e}, "
            f"err={mpir_dd_star['rel_err_true_hp_verify']:.2e}, it={mpir_dd_star['iterations']}, "
            f"time={mpir_dd_star['elapsed_ms']:.3f}ms ({speedup_dd:.1f}x vs mp50)"
        )
        print(
            f"    v3_mpir_hp50 : rank={prob.r:2d}, cond={mpir_hp_star['cond_A_le']:.2e}, "
            f"err={mpir_hp_star['rel_err']:.2e}, it={mpir_hp_star['iterations']}, "
            f"time={mpir_hp_star['elapsed_ms']:.3f}ms ({speedup_hp:.2f}x vs mp50)"
        )
        print(
            f"    full_mp50    : rank={prob.r:2d}, cond={full_mp_star['cond_A_le']:.2e}, "
            f"err={full_mp_star['rel_err']:.2e}, time={full_mp_star['elapsed_ms']:.3f}ms"
        )
        print(
            f"    richardson   : rank={rich_star['output_rank']:2d} (NOT rank-r), "
            f"err(t0=0.05)={rich_star['rel_err_hp']:.2e}, time={rich_star['elapsed_ms']:.3f}ms"
        )

    # ------------------------------------------------------------------
    # PART 4: Quantitative t_min numerical limit sweep
    # ------------------------------------------------------------------
    print("\n" + "=" * 76)
    print("PART 4: Quantitative t_min Lower-Bound Analysis (Theory vs Empirical)")
    print("=" * 76)
    t_sweep = [10.0 ** (-k / 2.0) for k in range(2, 23)]  # 1e-1 down to 1e-11
    u_tiers = {
        "graded_f64": 2.0 ** (-53),
        "v3_mpir_dd": 2.0 ** (-106),
        "v3_mpir_hp50": 1e-50,
    }

    for case in NUM_CASES:
        name, d, m, p_exp = case["name"], case["d"], case["m"], case["expected_p"]
        prob = problems[name]
        C_lead = C_leads[name]
        sweep_rows: List[Dict[str, Any]] = []
        for t in t_sweep:
            g_res = solve_graded_float64(prob, t)
            dd_res = solve_v3_mpir_dd(prob, t, verify_hp=False)
            hp_res = solve_v3_mpir_hp(prob, t, dps_res=50)
            sweep_rows.append(
                {
                    "t": t,
                    "asymptotic_ref": C_lead * (t ** p_exp),
                    "graded_f64": g_res["rel_err_f64_eval"],
                    "v3_mpir_dd": dd_res["rel_err"],
                    "v3_mpir_hp50": hp_res["rel_err"],
                }
            )

        tier_summary: Dict[str, Any] = {}
        for tier, u_r in u_tiers.items():
            # Theoretical crossover where u_r * t^{-2m} ~ C * t^p
            t_min_theory = (u_r / C_lead) ** (1.0 / (2 * m + p_exp))
            # Empirical t_min: smallest t where err stays within 2x of C*t^p
            # and strictly below previous step's error (before cancellation floor)
            best_row = min(sweep_rows, key=lambda r_: r_[tier])
            t_valid = None
            for row in sweep_rows:
                ref = row["asymptotic_ref"]
                if row[tier] <= 2.0 * ref:
                    t_valid = row["t"]
                else:
                    break
            tier_summary[tier] = {
                "u_r": u_r,
                "t_min_theoretical": t_min_theory,
                "t_min_empirical_within_2x_asymp": t_valid,
                "t_at_min_err": best_row["t"],
                "min_achievable_rel_err": best_row[tier],
            }

        results["t_min_limit_analysis"][name] = {
            "d": d,
            "m": m,
            "p": p_exp,
            "exponent_2m_plus_p": 2 * m + p_exp,
            "C_lead": C_lead,
            "tiers": tier_summary,
            "sweep": sweep_rows,
        }
        print(f"\n  Case {name} (2m+p = {2*m+p_exp}):")
        for tier in ("graded_f64", "v3_mpir_dd", "v3_mpir_hp50"):
            s = tier_summary[tier]
            print(
                f"    {tier:13s}: t_min(theory)={s['t_min_theoretical']:.2e}, "
                f"t_min(emp)={s['t_min_empirical_within_2x_asymp']:.2e}, "
                f"best_err={s['min_achievable_rel_err']:.2e} (at t={s['t_at_min_err']:.2e})"
            )

    # ------------------------------------------------------------------
    # PART 5: Multi-step Richardson extrapolation (all 4 real families)
    # ------------------------------------------------------------------
    print("\n" + "=" * 76)
    print("PART 5: Multi-Step Richardson Extrapolation (Output Rank = L * r)")
    print("=" * 76)
    t0_grid = [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125]

    for case in NUM_CASES:
        name, d, m, p_exp = case["name"], case["d"], case["m"], case["expected_p"]
        prob = problems[name]
        case_rich: Dict[str, Any] = {}

        if p_exp == 2:
            L_list = list(range(1, m + 2))  # m=2: 1..3, m=3: 1..4, m=4: 1..5
            for L in L_list:
                entries = [
                    richardson_extrapolate(
                        prob, t0=t0, L=L, power_step=2, symmetrize_even=False, dps=50
                    )
                    for t0 in t0_grid
                ]
                slopes = []
                for idx in range(1, len(entries)):
                    e0, e1 = entries[idx - 1]["rel_err_hp"], entries[idx]["rel_err_hp"]
                    if e0 > 1e-26 and e1 > 1e-26:
                        sl = observed_order(e0, e1)
                        entries[idx]["observed_slope"] = sl
                        slopes.append(sl)
                expected_slope = 2 * L
                is_exact = entries[-1]["rel_err_hp"] < 1e-28
                if not is_exact:
                    assert abs(slopes[-1] - expected_slope) < 0.05, (
                        f"{name} L={L}: slope {slopes[-1]} != {expected_slope}"
                    )
                case_rich[f"L={L}_even_t2"] = {
                    "L": L,
                    "output_rank": L * prob.r,
                    "is_rank_r_preserving": (L == 1),
                    "expected_order": "exact_cancellation" if is_exact else f"O(t^{expected_slope})",
                    "observed_tail_slope": None if is_exact else round(slopes[-1], 4),
                    "err_at_0p1": entries[2]["rel_err_hp"],
                    "entries": entries,
                }
                sl_str = "EXACT (<1e-28)" if is_exact else f"slope={slopes[-1]:.4f} (exp {expected_slope})"
                print(
                    f"  {name} L={L} (rank={L*prob.r:2d}): "
                    f"err(0.1)={entries[2]['rel_err_hp']:.2e}, {sl_str}"
                )
        else:
            for L in [1, 2, 3]:
                entries = [
                    richardson_extrapolate(
                        prob, t0=t0, L=L, power_step=1, symmetrize_even=False, dps=50
                    )
                    for t0 in t0_grid
                ]
                slopes = []
                for idx in range(1, len(entries)):
                    e0, e1 = entries[idx - 1]["rel_err_hp"], entries[idx]["rel_err_hp"]
                    if e0 > 1e-26 and e1 > 1e-26:
                        sl = observed_order(e0, e1)
                        entries[idx]["observed_slope"] = sl
                        slopes.append(sl)
                exp_ord = {1: 1, 2: 2, 3: 4}[L]
                assert abs(slopes[-1] - exp_ord) < 0.05
                case_rich[f"L={L}_std_t"] = {
                    "L": L,
                    "output_rank": L * prob.r,
                    "is_rank_r_preserving": (L == 1),
                    "expected_order": f"O(t^{exp_ord})",
                    "observed_tail_slope": round(slopes[-1], 4),
                    "err_at_0p1": entries[2]["rel_err_hp"],
                    "entries": entries,
                }
                print(
                    f"  {name} std-t L={L} (rank={L*prob.r:2d}): "
                    f"err(0.1)={entries[2]['rel_err_hp']:.2e}, slope={slopes[-1]:.4f} (exp {exp_ord})"
                )

            for L in [1, 2, 3]:
                entries = [
                    richardson_extrapolate(
                        prob, t0=t0, L=L, power_step=2, symmetrize_even=True, dps=50
                    )
                    for t0 in t0_grid
                ]
                slopes = []
                for idx in range(1, len(entries)):
                    e0, e1 = entries[idx - 1]["rel_err_hp"], entries[idx]["rel_err_hp"]
                    if e0 > 1e-26 and e1 > 1e-26:
                        sl = observed_order(e0, e1)
                        entries[idx]["observed_slope"] = sl
                        slopes.append(sl)
                is_exact = entries[-1]["rel_err_hp"] < 1e-28
                if not is_exact:
                    assert abs(slopes[-1] - 2 * L) < 0.05
                case_rich[f"L={L}_sym_t2"] = {
                    "L": L,
                    "output_rank": 2 * L * prob.r,
                    "is_rank_r_preserving": False,
                    "expected_order": "exact_cancellation" if is_exact else f"O(t^{2*L})",
                    "observed_tail_slope": None if is_exact else round(slopes[-1], 4),
                    "err_at_0p1": entries[2]["rel_err_hp"],
                    "entries": entries,
                }
                sl_str = "EXACT (<1e-28)" if is_exact else f"slope={slopes[-1]:.4f} (exp {2*L})"
                print(
                    f"  {name} sym-t2 L={L} (rank={2*L*prob.r:2d}): "
                    f"err(0.1)={entries[2]['rel_err_hp']:.2e}, {sl_str}"
                )

        results["richardson_limit_verification"][name] = case_rich

    out_path = Path(__file__).resolve().parent / "results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved verified v3 results to {out_path}")
    return results


if __name__ == "__main__":
    run_benchmark()
