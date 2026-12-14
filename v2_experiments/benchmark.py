"""Reproducible benchmark and verification suite for Problem 08 (v2):
Symmetric Border Rank of Powers of Ordinary Quadrics.

Runs:
1. Pure-Python Fraction exact two-sided rational certificates for (3,2), (3,3), (4,2).
2. Hard-asserted O(t^p) convergence verification of strict rank-r border families.
3. Honest same-t and same-target-error (1e-6) comparison of strict rank-r solvers
   (naive float64 vs graded equilibrated float64/fsum/mpmath-refined).
4. Multi-step Richardson extrapolation explicitly labeled as output_rank = L*r
   limit-tensor verification with O(t^{2L}) superconvergence slope verification.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

from improved_algo import (
    build_border_problem,
    richardson_extrapolate,
    solve_graded_equilibrated,
    solve_naive_float64,
    verify_two_sided_certificate,
)

CASES = [
    {"name": "(3,2)", "d": 3, "m": 2, "known_waring_rank": 6, "expected_p": 2},
    {"name": "(3,3)", "d": 3, "m": 3, "known_waring_rank": 11, "expected_p": 2},
    {"name": "(4,2)", "d": 4, "m": 2, "known_waring_rank": 11, "expected_p": 1},
]


def observed_order(err_coarse: float, err_fine: float) -> float:
    if err_fine <= 0 or err_coarse <= 0:
        return float("nan")
    return math.log2(err_coarse / err_fine)


def run_benchmark() -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "problem": "08_ordinary-quadric-powers",
        "version": "v2",
        "certificates": {},
        "strict_rank_r_convergence": {},
        "strict_rank_r_same_target_1e6": {},
        "richardson_limit_verification": {},
    }

    # ------------------------------------------------------------------
    # 1. Exact two-sided pure-Python Fraction rational certificates
    # ------------------------------------------------------------------
    print("=" * 72)
    print("PART 1: Exact Pure-Python Fraction Two-Sided Rational Certificates")
    print("=" * 72)
    for case in CASES:
        t_start = time.perf_counter()
        cert = verify_two_sided_certificate(case["d"], case["m"])
        cert["elapsed_sec"] = round(time.perf_counter() - t_start, 4)
        cert["known_waring_rank"] = case["known_waring_rank"]
        cert["strict_border_rank_gap"] = (
            cert["expected_border_rank"] < case["known_waring_rank"]
        )
        assert cert["exact_border_rank_certified"] is True
        results["certificates"][case["name"]] = cert
        print(
            f"  {case['name']}: brk={cert['expected_border_rank']} "
            f"(rk={case['known_waring_rank']}, strict_gap={cert['strict_border_rank_gap']}), "
            f"Cat_rank={cert['lower_bound']['certified_lower_bound']}, "
            f"comm_pairs={cert['upper_bound']['commutator_pairs_verified']}, "
            f"apolar_gens={cert['upper_bound']['apolar_generators_verified_at_t0']}, "
            f"radical_gcd_deg={cert['upper_bound']['radical_t_nonzero_gcd_deg']} "
            f"[{cert['elapsed_sec']}s]"
        )

    # ------------------------------------------------------------------
    # 2 & 3. Strict rank-r convergence & honest same-t / same-target comparison
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("PART 2 & 3: Strict Rank-r Convergence & Honest Stabilization Comparison")
    print("=" * 72)
    for case in CASES:
        d, m, p_exp = case["d"], case["m"], case["expected_p"]
        prob = build_border_problem(d, m, dps=50)

        # Halving step-size schedule
        if p_exp == 2:
            ts = [0.2 / (2 ** k) for k in range(10)]  # 0.2 down to ~3.9e-4
        else:
            ts = [0.2 / (2 ** k) for k in range(13)]  # 0.2 down to ~4.88e-5

        rows: List[Dict[str, Any]] = []
        for t in ts:
            naive = solve_naive_float64(prob, t, dps=50)
            graded = solve_graded_equilibrated(prob, t, dps=50)
            rows.append(
                {
                    "t": t,
                    "output_rank": prob.r,
                    "naive_cond_A": naive["cond_A"],
                    "naive_err_f64_eval": naive["rel_err_f64_eval"],
                    "naive_err_true_hp": naive["rel_err_true_hp_eval"],
                    "graded_cond_A_le": graded["cond_A_le"],
                    "graded_err_f64_eval": graded["rel_err_f64_eval"],
                    "graded_err_fsum_eval": graded["rel_err_fsum_eval"],
                    "graded_err_hp_refined": graded["rel_err_hp_refined"],
                }
            )

        # Compute observed O(t^p) convergence orders on the exact rank-r family
        orders: List[float] = []
        for idx in range(1, len(rows)):
            ord_val = observed_order(
                rows[idx - 1]["graded_err_hp_refined"],
                rows[idx]["graded_err_hp_refined"],
            )
            rows[idx]["observed_order_hp"] = ord_val
            if idx >= 3:
                orders.append(ord_val)

        # Hard assertions: asymptotic slope matches p_exp and min error < 1e-4
        tail_order = orders[-1]
        min_hp_err = rows[-1]["graded_err_hp_refined"]
        assert abs(tail_order - p_exp) < 0.05, (
            f"{case['name']}: observed order {tail_order:.3f} != {p_exp}"
        )
        assert min_hp_err < 1e-4, (
            f"{case['name']}: min single-point error {min_hp_err:.3e} >= 1e-4"
        )

        # Best achievable error for naive float64 across the schedule
        best_naive = min(rows, key=lambda r_: r_["naive_err_true_hp"])

        # Same-target-error (1e-6) exact t* calculation from leading error coeff:
        # err(t) ~ C * t^p_exp  =>  t* = (0.8e-6 / C)^{1/p_exp}
        t_ref = rows[-1]["t"]
        err_ref = rows[-1]["graded_err_hp_refined"]
        C_lead = err_ref / (t_ref ** p_exp)
        t_star = (0.8e-6 / C_lead) ** (1.0 / p_exp)
        naive_star = solve_naive_float64(prob, t_star, dps=50)
        graded_star = solve_graded_equilibrated(prob, t_star, dps=50)
        assert graded_star["rel_err_hp_refined"] <= 1e-6, (
            f"{case['name']}: graded hp refined at t* did not reach 1e-6"
        )

        results["strict_rank_r_convergence"][case["name"]] = {
            "d": d,
            "m": m,
            "strict_rank": prob.r,
            "expected_order_p": p_exp,
            "asymptotic_order_observed": round(tail_order, 4),
            "best_naive_f64": {
                "t": best_naive["t"],
                "true_rel_err": best_naive["naive_err_true_hp"],
                "cond_A": best_naive["naive_cond_A"],
            },
            "schedule": rows,
        }

        results["strict_rank_r_same_target_1e6"][case["name"]] = {
            "target_rel_err": 1e-6,
            "t_star": t_star,
            "strict_rank": prob.r,
            "naive_float64": {
                "cond_A": naive_star["cond_A"],
                "rel_err_f64_eval": naive_star["rel_err_f64_eval"],
                "rel_err_true_hp": naive_star["rel_err_true_hp_eval"],
                "reached_target": naive_star["rel_err_true_hp_eval"] <= 1e-6,
            },
            "graded_equilibrated_f64_eval": {
                "cond_A_le": graded_star["cond_A_le"],
                "rel_err": graded_star["rel_err_f64_eval"],
                "reached_target": graded_star["rel_err_f64_eval"] <= 1e-6,
            },
            "graded_equilibrated_fsum_eval": {
                "cond_A_le": graded_star["cond_A_le"],
                "rel_err": graded_star["rel_err_fsum_eval"],
                "reached_target": graded_star["rel_err_fsum_eval"] <= 1e-6,
            },
            "graded_equilibrated_hp_refined": {
                "cond_A_le": graded_star["cond_A_le"],
                "rel_err": graded_star["rel_err_hp_refined"],
                "reached_target": graded_star["rel_err_hp_refined"] <= 1e-6,
            },
            "cond_reduction_at_same_t_star": (
                naive_star["cond_A"] / graded_star["cond_A_le"]
            ),
        }

        print(f"\n  Case {case['name']} (strict rank r={prob.r}, O(t^{p_exp})):")
        print(
            f"    Asymptotic order = {tail_order:.4f}, "
            f"min_hp_err = {min_hp_err:.3e}, "
            f"best_naive_f64_err = {best_naive['naive_err_true_hp']:.3e} at t={best_naive['t']:.2e}"
        )
        print(
            f"    At SAME t* = {t_star:.3e} (target 1e-6):"
            f"\n      naive_f64       : cond={naive_star['cond_A']:.2e}, true_err={naive_star['rel_err_true_hp_eval']:.2e} (ok={naive_star['rel_err_true_hp_eval'] <= 1e-6})"
            f"\n      graded_f64_eval : cond={graded_star['cond_A_le']:.2e}, err={graded_star['rel_err_f64_eval']:.2e} (ok={graded_star['rel_err_f64_eval'] <= 1e-6})"
            f"\n      graded_fsum_eval: cond={graded_star['cond_A_le']:.2e}, err={graded_star['rel_err_fsum_eval']:.2e} (ok={graded_star['rel_err_fsum_eval'] <= 1e-6})"
            f"\n      graded_hp_refine: cond={graded_star['cond_A_le']:.2e}, err={graded_star['rel_err_hp_refined']:.2e} (ok={graded_star['rel_err_hp_refined'] <= 1e-6})"
        )

    # ------------------------------------------------------------------
    # 4. Multi-step Richardson extrapolation (rank = L*r, limit verifier)
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("PART 4: Multi-Step Richardson Extrapolation (Output Rank = L * r)")
    print("=" * 72)
    t0_grid = [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125]

    for case in CASES:
        d, m, p_exp = case["d"], case["m"], case["expected_p"]
        prob = build_border_problem(d, m, dps=50)
        case_rich: Dict[str, Any] = {}

        if p_exp == 2:
            # Even-parity t^2 families: L=1 (O(t^2)), L=2 (O(t^4)), L=3 (O(t^6) or exact)
            L_list = [1, 2, 3] if m == 2 else [1, 2, 3, 4]
            for L in L_list:
                entries = []
                for t0 in t0_grid:
                    r_res = richardson_extrapolate(
                        prob, t0=t0, L=L, power_step=2, symmetrize_even=False, dps=50
                    )
                    entries.append(r_res)
                # Compute observed slopes where error > 1e-35
                slopes = []
                for idx in range(1, len(entries)):
                    e0 = entries[idx - 1]["rel_err_hp"]
                    e1 = entries[idx]["rel_err_hp"]
                    if e0 > 1e-28 and e1 > 1e-28:
                        sl = observed_order(e0, e1)
                        entries[idx]["observed_slope"] = sl
                        slopes.append(sl)
                expected_slope = 2 * L
                is_exact_cancellation = entries[-1]["rel_err_hp"] < 1e-30
                if not is_exact_cancellation:
                    assert abs(slopes[-1] - expected_slope) < 0.05, (
                        f"{case['name']} L={L}: slope {slopes[-1]} != {expected_slope}"
                    )
                case_rich[f"L={L}_even_t2"] = {
                    "L": L,
                    "output_rank": L * prob.r,
                    "is_rank_r_preserving": (L == 1),
                    "expected_order": "exact_cancellation" if is_exact_cancellation else f"O(t^{expected_slope})",
                    "observed_tail_slope": None if is_exact_cancellation else round(slopes[-1], 4),
                    "entries": entries,
                }
                sl_str = "EXACT (<1e-30)" if is_exact_cancellation else f"slope={slopes[-1]:.4f} (expected {expected_slope})"
                print(
                    f"  {case['name']} L={L} (rank={L*prob.r}): "
                    f"err(0.1)={entries[2]['rel_err_hp']:.2e}, {sl_str}"
                )
        else:
            # (4, 2): show both standard t-Richardson (L=1,2,3 -> O(t), O(t^2), O(t^4))
            # and even-symmetrized t^2-Richardson (rank 2*L*r -> O(t^2), O(t^4), exact)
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
                    if e0 > 1e-28 and e1 > 1e-28:
                        sl = observed_order(e0, e1)
                        entries[idx]["observed_slope"] = sl
                        slopes.append(sl)
                # Note: (4,2) has residual terms t^1, t^2, t^4 (no t^3 term!),
                # so L=1 -> O(t^1), L=2 -> O(t^2), L=3 -> O(t^4)!
                exp_ord = {1: 1, 2: 2, 3: 4}[L]
                assert abs(slopes[-1] - exp_ord) < 0.05, (
                    f"(4,2) std L={L}: slope {slopes[-1]} != {exp_ord}"
                )
                case_rich[f"L={L}_std_t"] = {
                    "L": L,
                    "output_rank": L * prob.r,
                    "is_rank_r_preserving": (L == 1),
                    "expected_order": f"O(t^{exp_ord})",
                    "observed_tail_slope": round(slopes[-1], 4),
                    "entries": entries,
                }
                print(
                    f"  (4,2) std-t L={L} (rank={L*prob.r}): "
                    f"err(0.1)={entries[2]['rel_err_hp']:.2e}, "
                    f"slope={slopes[-1]:.4f} (expected {exp_ord})"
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
                    if e0 > 1e-28 and e1 > 1e-28:
                        sl = observed_order(e0, e1)
                        entries[idx]["observed_slope"] = sl
                        slopes.append(sl)
                is_exact = entries[-1]["rel_err_hp"] < 1e-30
                if not is_exact:
                    assert abs(slopes[-1] - 2 * L) < 0.05
                case_rich[f"L={L}_sym_t2"] = {
                    "L": L,
                    "output_rank": 2 * L * prob.r,
                    "is_rank_r_preserving": False,
                    "expected_order": "exact_cancellation" if is_exact else f"O(t^{2*L})",
                    "observed_tail_slope": None if is_exact else round(slopes[-1], 4),
                    "entries": entries,
                }
                sl_str = "EXACT (<1e-30)" if is_exact else f"slope={slopes[-1]:.4f} (expected {2*L})"
                print(
                    f"  (4,2) sym-t2 L={L} (rank={2*L*prob.r}): "
                    f"err(0.1)={entries[2]['rel_err_hp']:.2e}, {sl_str}"
                )

        results["richardson_limit_verification"][case["name"]] = case_rich

    out_path = Path(__file__).resolve().parent / "results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved verified results to {out_path}")
    return results


if __name__ == "__main__":
    run_benchmark()
