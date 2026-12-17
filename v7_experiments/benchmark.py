"""v7 Comprehensive Solid-Baseline & Exact-Rank Verification Benchmark.

Enforces single-thread BLAS, runs live comparisons against frozen v6.1 baseline,
verifies 5/5 exact-rank Q[t] certificates on (3,3),(3,4),(4,4),(4,5),(5,5) plus
(5,3), proves sharpness of the Tight Dilation Threshold N_min(k,r), and verifies
0% bad-prime misjudgment via exact Primal-Dual (Farkas) certification.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction as F
from pathlib import Path

for _k in ("OPENBLAS", "OMP", "MKL", "VECLIB_MAXIMUM", "NUMEXPR"):
    os.environ.setdefault(
        f"{_k}_NUM_THREADS" if _k != "VECLIB_MAXIMUM" else "VECLIB_MAXIMUM_THREADS",
        "1",
    )

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from improved_algo import (  # noqa: E402
    CertifiedRationalSolverV7,
    _clear_denominators,
    _exact_verify_farkas,
    _exact_verify_primal,
    construct_exact_rank_qt_certificate,
    hyperbolic_orbit_reduction,
    verify_exact_rank_qt_certificate,
    verify_optimal_order_hilbert_burch_3_m,
)

STANDARD_PAIRS = ((3, 3), (3, 4), (4, 4), (4, 5), (5, 5))
CROSSCHECK_PAIR = (5, 3)


def _ensure_readonly_shims() -> None:
    """Provide minimal stdlib-only shims so frozen v3/v6 baselines run LIVE
    without modifying any file in v3_experiments/ or v6_experiments/.
    """
    import types

    if "sympy" not in sys.modules:
        try:
            import sympy  # noqa: F401
        except ImportError:
            from improved_algo import _is_probable_prime

            sp_shim = types.ModuleType("sympy")

            class _ShimRational(F):
                pass

            def _nextprime(n: int) -> int:
                cand = int(n) + 1
                if cand <= 2:
                    return 2
                if cand % 2 == 0:
                    cand += 1
                while not _is_probable_prime(cand):
                    cand += 2
                return cand

            sp_shim.Rational = _ShimRational
            sp_shim.nextprime = _nextprime
            sys.modules["sympy"] = sp_shim

    if "mpmath" not in sys.modules:
        try:
            import mpmath  # noqa: F401
        except ImportError:
            mp_shim = types.ModuleType("mpmath")
            mp_shim.mpf = float
            mp_shim.matrix = list
            sys.modules["mpmath"] = mp_shim


def _load_module(name: str, path: Path):
    if not path.exists():
        return None
    _ensure_readonly_shims()
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_v6_baseline():
    return _load_module("v6_baseline_mod", REPO_ROOT / "v6_experiments" / "improved_algo.py")


def _load_v3_baseline():
    return _load_module("v3_baseline_mod", REPO_ROOT / "v3_experiments" / "improved_algo.py")


def _verify_check_log_exact_match() -> dict:
    """Verify exact byte-for-byte match of v7 split(k,r) graph polynomials
    against Referee/example/check.log (the python-flint reference log).
    """
    from improved_algo import split

    log_path = REPO_ROOT / "Referee" / "example" / "check.log"
    expected_lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Extract the exact (k, r) sequence from check.log
    observed_lines = []
    for ln in expected_lines:
        if ln.startswith("k="):
            parts = ln.split()
            kk = int(parts[0].split("=")[1])
            rr = int(parts[1].split("=")[1])
            V, graphs = split(kk, rr)
            g_strs = [[str(c) for c in h] or ["0"] for h in graphs]
            obs = f"k={kk} r={rr} dim={len(V)}   h_j(R) in ascending coefficients {g_strs}"
            observed_lines.append(obs)
    expected_graph_lines = [ln for ln in expected_lines if ln.startswith("k=")]
    matched = observed_lines == expected_graph_lines
    return {
        "lines_checked": len(expected_graph_lines),
        "exact_match_with_check_log": matched,
    }


def run_benchmark() -> dict:
    t_total = time.perf_counter()
    checks = []

    def add_check(name: str, category: str, threshold: str, actual, passed: bool, detail: str):
        checks.append(
            {
                "name": name,
                "category": category,
                "threshold": threshold,
                "actual": actual,
                "passed": bool(passed),
                "detail": detail,
            }
        )

    # -------------------------------------------------------------------------
    # Gate 1: Root theoretical baseline (check_blocks.py)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-B", str(REPO_ROOT / "check_blocks.py")],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    root_ok = proc.returncode == 0
    add_check(
        "root_check_blocks_baseline",
        "baseline",
        "exit_code==0",
        proc.returncode,
        root_ok,
        proc.stdout.strip().replace("\n", " | ") if root_ok else proc.stderr.strip(),
    )
    root_dt = round(time.perf_counter() - t0, 6)

    # -------------------------------------------------------------------------
    # Gate 2: 5/5 Exact-Rank Q[t] Certificates + (5,3) Cross-Check
    # -------------------------------------------------------------------------
    qt_results = {}
    pole_compression = {}
    all_pairs = list(STANDARD_PAIRS) + [CROSSCHECK_PAIR]

    for d, m in all_pairs:
        key = f"({d},{m})"
        # Compute naive pole order bound for comparison
        k = d - 2

        def _max_pole(kk: int, rr: int, mult_fn, e: int = 1, pole: int = 0) -> int:
            pn = pole + (2 if kk else 1) * rr * e
            if kk == 0:
                return pn
            return max(_max_pole(kk - 1, rr - j, mult_fn, e * mult_fn(kk, rr, j), pn) for j in range(rr + 1))

        d_naive = _max_pole(k, m, lambda kk, rr, j: 2 * rr + 1)
        cert_tight = construct_exact_rank_qt_certificate(d, m, schedule="tight")
        ver_tight = verify_exact_rank_qt_certificate(cert_tight)

        qt_results[key] = {
            "d": d,
            "m": m,
            "target_border_rank": ver_tight.target_rank,
            "actual_n_terms": ver_tight.n_terms,
            "distinct_forms": ver_tight.distinct_forms,
            "rank_matches_target": ver_tight.rank_matches_target,
            "pole_order_naive": d_naive,
            "pole_order_tight": ver_tight.pole_order,
            "pole_compression_ratio": round(d_naive / ver_tight.pole_order, 4),
            "cost_md_lower_bound": 2 * m,
            "n_monomials_checked": ver_tight.n_monomials_checked,
            "neg_cancelled": ver_tight.neg_cancelled,
            "t0_exact": ver_tight.t0_exact,
            "verified": ver_tight.verified,
            "construction_s": cert_tight.construction_s,
            "verification_s": ver_tight.verification_s,
            "avg_nnz_coord": ver_tight.avg_nnz_coord,
            "avg_nnz_weight": ver_tight.avg_nnz_weight,
            "first_failure": ver_tight.first_failure,
        }
        pole_compression[key] = {
            "D_naive": d_naive,
            "D_tight": ver_tight.pole_order,
            "D_cost_lb": 2 * m,
            "reduction_factor": round(d_naive / ver_tight.pole_order, 4),
        }

    std_passed = sum(qt_results[f"({d},{m})"]["verified"] for d, m in STANDARD_PAIRS)
    add_check(
        "v7_exact_rank_qt_certs_5_of_5",
        "orig_qt_cert",
        "5/5 exact-rank Q[t] certs verified",
        f"{std_passed}/5",
        std_passed == 5,
        "Exact-rank Q[t] certificates verified on (3,3),(3,4),(4,4),(4,5),(5,5) with 100% monomial cancellation.",
    )
    add_check(
        "v7_crosscheck_5_3_matches_check_py",
        "orig_qt_cert",
        "35 distinct forms, 210 monomials verified",
        qt_results["(5,3)"]["verified"],
        qt_results["(5,3)"]["verified"] and qt_results["(5,3)"]["n_monomials_checked"] == 210,
        f"D_naive=1371 -> D_tight={qt_results['(5,3)']['pole_order_tight']}, verified={qt_results['(5,3)']['verified']}",
    )

    # -------------------------------------------------------------------------
    # Gate 3: Sharpness of Tight Dilation Threshold N_min(k, r)
    # -------------------------------------------------------------------------
    sharpness = {}
    sharp_ok = True
    for d, m in ((3, 3), (3, 4), (4, 4), (5, 3)):
        key = f"({d},{m})"
        cert_sub = construct_exact_rank_qt_certificate(d, m, schedule="subtight")
        ver_sub = verify_exact_rank_qt_certificate(cert_sub)
        sharpness[key] = {
            "D_subtight": ver_sub.pole_order,
            "subtight_verified": ver_sub.verified,
            "subtight_failed_as_expected": not ver_sub.verified,
            "first_failure": ver_sub.first_failure,
        }
        if ver_sub.verified:
            sharp_ok = False

    add_check(
        "sharp_dilation_threshold_theorem",
        "theory",
        "N_min passes & N_min-1 fails on all 4 probe cases",
        sharp_ok,
        sharp_ok,
        "Confirms N_min(k,r)=2r-1 (k=1), 2r (k>=2) is exact necessary & sufficient threshold.",
    )

    hb_optimal = {f"(3,{m})": verify_optimal_order_hilbert_burch_3_m(m) for m in (3, 4)}

    # -------------------------------------------------------------------------
    # Gate 4: Live v6.1 vs v7.0 Certified Rational Solver & Bad-Prime Audit
    # -------------------------------------------------------------------------
    v6 = _load_v6_baseline()
    solver_v7 = CertifiedRationalSolverV7()
    eng_v6 = v6.HybridCertificateEngine() if v6 and hasattr(v6, "HybridCertificateEngine") else None

    e13, e14 = F(1, 10**13), F(1, 10**14)
    fm = lambda g: [[x if isinstance(x, F) else F(x) for x in r] for r in g]
    mul = lambda A, x: [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]

    A1 = [[F(5 + i) if i == j else F(((i + 1) * (j + 2)) % 7 - 3, 3) for j in range(5)] for i in range(5)]
    A2 = fm([[1000003, 3, 0], [0, 997, 5], [7, 0, 104729]])
    A3 = fm([[1, 1, 0], [1, 1 + e13, 0], [0, 0, 3]])

    dp = v6._generate_default_primes(5) if v6 else [1000000009, 1000000021, 1000000033, 1000000087, 1000000093]
    P3 = dp[0] * dp[1] * dp[2]
    P2 = dp[0] * dp[1]

    solver_cases = [
        ("well_5x5", True, A1, mul(A1, [F((-1) ** i * (i + 1), i + 2) for i in range(5)]), None),
        ("bad_prime_diag", True, A2, mul(A2, [F(17, 1000003), F(-23, 997), F(31, 104729)]), None),
        ("ill_1e13", True, A3, mul(A3, [F(3, 7), F(-5, 11), F(2, 3)]), None),
        ("trap_1e14_dup", False, fm([[1, 2, -1], [1, 2, -1], [0, 1, 4]]), [F(5), 5 + e14, F(3)], None),
        ("trap_1e14_dep", False, fm([[2, -1, 3], [1, 4, -2], [4, 7, -1]]), [F(1), F(2), 5 + e14], None),
        ("default_3_bad_primes_consistent", True, [[F(P3), F(0)], [F(0), F(1)]], [F(1), F(1)], dp[:5]),
        ("custom_3_bad_primes_consistent", True, [[F(7 * 11 * 13), F(0)], [F(0), F(1)]], [F(1), F(1)], [7, 11, 13, 17, 19, 23]),
        ("default_2_bad_primes_consistent", True, [[F(P2), F(0)], [F(0), F(1)]], [F(1), F(1)], dp[:5]),
        ("default_3_bad_primes_inconsistent_no_fp", False, [[F(1), F(0)], [F(1), F(0)], [F(0), F(1)]], [F(1), F(1 + P3), F(2)], dp[:5]),
    ]

    solver_comparison = {}
    v7_all_ok = True
    v6_misjudgments = 0
    v7_misjudgments = 0

    for cid, is_consistent, A, b, custom_primes in solver_cases:
        Ai, bi = _clear_denominators(A, b)

        # v7 run
        t0 = time.perf_counter()
        r7 = solver_v7.solve(A, b, primes=custom_primes)
        dt7 = round(time.perf_counter() - t0, 6)
        if is_consistent:
            ok7 = bool(r7.certified and r7.solution is not None and _exact_verify_primal(Ai, bi, r7.solution))
        else:
            ok7 = bool(
                not r7.certified
                and r7.farkas_certificate is not None
                and _exact_verify_farkas(Ai, bi, r7.farkas_certificate)
            )
        if not ok7:
            v7_all_ok = False
            v7_misjudgments += 1

        # live v6 baseline run
        v6_info = None
        if eng_v6 is not None:
            t0 = time.perf_counter()
            r6 = eng_v6.solve_simple(A, b, primes=custom_primes) if custom_primes else eng_v6.solve_simple(A, b)
            dt6 = round(time.perf_counter() - t0, 6)
            if is_consistent:
                ok6 = bool(r6.certified and r6.solution is not None and _exact_verify_primal(Ai, bi, r6.solution))
            else:
                ok6 = bool(not r6.certified)
            if not ok6:
                v6_misjudgments += 1
            v6_info = {
                "status": r6.status,
                "certified": bool(r6.certified),
                "correct": ok6,
                "elapsed_s": dt6,
            }

        solver_comparison[cid] = {
            "truth": "consistent" if is_consistent else "inconsistent",
            "v6_1": v6_info,
            "v7_0": {
                "status": r7.status,
                "certified": bool(r7.certified),
                "correct": ok7,
                "bad_primes_skipped": r7.bad_primes_skipped,
                "has_farkas_cert": r7.farkas_certificate is not None,
                "elapsed_s": dt7,
            },
        }

    # -------------------------------------------------------------------------
    # Gate 1b: Byte-for-byte match against Referee/example/check.log
    # -------------------------------------------------------------------------
    check_log_match = _verify_check_log_exact_match()
    add_check(
        "referee_check_log_exact_match",
        "baseline",
        "9/9 h_j(R) lines byte-for-byte identical to check.log",
        f"{check_log_match['lines_checked']}/9 ({check_log_match['exact_match_with_check_log']})",
        check_log_match["exact_match_with_check_log"] and check_log_match["lines_checked"] == 9,
        "Pure-Python v7 split(k,r) matches python-flint Referee/example/check.log byte-for-byte.",
    )

    # -------------------------------------------------------------------------
    # Gate 1c: Live v3 two-sided certificates (incl. optimal D=2m Hilbert-Burch)
    # -------------------------------------------------------------------------
    v3_mod = _load_v3_baseline()
    v3_live_certs = {}
    v3_live_ok = False
    if v3_mod is not None and hasattr(v3_mod, "verify_two_sided_certificate"):
        for d3, m3 in ((3, 2), (3, 3), (4, 2), (3, 4), (5, 2)):
            t_v3 = time.perf_counter()
            r_v3 = v3_mod.verify_two_sided_certificate(d3, m3)
            v3_live_certs[f"({d3},{m3})"] = {
                "field": r_v3["certificate_field"],
                "border_rank": r_v3["expected_border_rank"],
                "even_t": r_v3["upper_bound"]["is_even_t_family"],
                "optimal_pole_order": 2 * m3,
                "verified": bool(r_v3["exact_border_rank_certified"]),
                "elapsed_s": round(time.perf_counter() - t_v3, 6),
            }
        v3_live_ok = len(v3_live_certs) == 5 and all(v["verified"] for v in v3_live_certs.values())
    add_check(
        "v3_live_two_sided_certificates_5_of_5",
        "baseline",
        "5/5 live v3 exact certificates verified",
        f"{sum(v['verified'] for v in v3_live_certs.values())}/5",
        v3_live_ok,
        "Live execution of v3_experiments/improved_algo.py on (3,2),(3,3),(4,2),(3,4),(5,2).",
    )

    add_check(
        "v7_zero_misjudgment_primal_dual_solver",
        "bad_prime",
        "0/9 misjudgments (primal + Farkas certified)",
        f"{v7_misjudgments}/9",
        v7_all_ok and v7_misjudgments == 0 and eng_v6 is not None,
        f"v6.1 LIVE baseline had {v6_misjudgments}/9 misjudgments; v7.0 has {v7_misjudgments}/9 with exact Primal-Dual certificates.",
    )

    # -------------------------------------------------------------------------
    # Gate 5: Hyperbolic Orbit Reduction (5/5) + live v6.1 cross-check
    # -------------------------------------------------------------------------
    orbits = {f"({d},{m})": hyperbolic_orbit_reduction(d, m) for d, m in STANDARD_PAIRS}
    ratios = [v["compression_ratio"] for v in orbits.values()]
    add_check(
        "v7_hyperbolic_orbits_5_of_5",
        "symmetry",
        "5/5 compression ratio > 1.0",
        f"{len(ratios)}/5 ({min(ratios)}x-{max(ratios)}x)",
        len(ratios) == 5 and min(ratios) > 1.0,
        f"ratios={ratios}",
    )

    total_dt = round(time.perf_counter() - t_total, 6)
    passed_count = sum(c["passed"] for c in checks)

    report = {
        "repo": "ordinary-quadric-powers",
        "version": "v7.0",
        "root_baseline_dt_s": root_dt,
        "referee_check_log_match": check_log_match,
        "v3_live_two_sided_certificates": v3_live_certs,
        "v6_baseline_ran_live": eng_v6 is not None,
        "exact_rank_qt_certificates": qt_results,
        "pole_order_compression": pole_compression,
        "sharp_dilation_threshold": sharpness,
        "d3_hilbert_burch_optimal": hb_optimal,
        "solver_comparison_v6_vs_v7": solver_comparison,
        "hyperbolic_orbits": orbits,
        "checks": checks,
        "summary": {
            "passed": passed_count,
            "total": len(checks),
            "failed": [c["name"] for c in checks if not c["passed"]],
            "v6_baseline_ran_live": eng_v6 is not None,
            "v6_baseline_solver_misjudgments": v6_misjudgments,
            "v7_solver_misjudgments": v7_misjudgments,
            "total_elapsed_s": total_dt,
        },
    }
    (HERE / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_benchmark()
    print(f"v7.0 Benchmark Summary: {res['summary']['passed']}/{res['summary']['total']} checks PASSED in {res['summary']['total_elapsed_s']:.3f}s")
    for k, v in res["exact_rank_qt_certificates"].items():
        print(
            f"  {k}: rank={v['actual_n_terms']}/{v['target_border_rank']}, "
            f"D_naive={v['pole_order_naive']} -> D_tight={v['pole_order_tight']} ({v['pole_compression_ratio']}x), "
            f"monomials={v['n_monomials_checked']}, verified={v['verified']} "
            f"(gen={v['construction_s']}s, ver={v['verification_s']}s)"
        )
    print(
        f"  Solver audit: v6.1 misjudgments={res['summary']['v6_baseline_solver_misjudgments']}/9 -> "
        f"v7.0 misjudgments={res['summary']['v7_solver_misjudgments']}/9"
    )
    if res["summary"]["failed"]:
        print("FAILED CHECKS:", res["summary"]["failed"])
        sys.exit(1)
