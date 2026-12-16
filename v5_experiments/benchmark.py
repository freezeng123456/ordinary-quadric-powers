"""
08_ordinary-quadric-powers (v5.1) reproducible benchmark & red-team suite.
"""

from __future__ import annotations

import json
import time

import numpy as np
import sympy as sp

from improved_algo import (
    blocked_rrqr_solve_v51,
    borel_weight_filter,
    check_primary_obstruction_ob2,
    construct_q_t_certificate_3_m,
    generate_monomials,
    verify_q_t_certificate,
)


def main() -> None:
    t0 = time.perf_counter()
    t_sym = sp.Symbol("t")
    results = {"red_team_v5": {}, "benchmarks": {}}

    # Red-Team 1: Borel B-fixed weight filtering for (3,3)
    mons33 = generate_monomials(3, 6)
    bf = borel_weight_filter(mons33, weights=(0, 2, 1), target_weight=6)
    results["red_team_v5"]["borel_weight_filter_3_3"] = {
        "total_monomials": len(mons33),
        "weight_6_count": len(bf),
    }

    # Red-Team 2: Primary obstruction ob_2 detector unit check
    J_test = sp.Matrix([[1, 0], [0, 1], [1, 1]])
    e2_obs = sp.Matrix([0, 0, 1])
    ob2 = check_primary_obstruction_ob2(J_test, e2_obs)
    assert ob2["obstructed"] is True
    results["red_team_v5"]["ob2_check"] = ob2

    # Benchmark 1: Explicit Q[t] certificates for (3,3) and (3,4)
    for m_val in (3, 4):
        xs, target, w_t, l_t, pole = construct_q_t_certificate_3_m(m_val, t_sym)
        cert = verify_q_t_certificate(f"(3,{m_val})", xs, target, w_t, l_t, pole, t_sym, 2 * m_val)
        assert cert.verified, f"Certificate (3,{m_val}) failed verification!"
        results["benchmarks"][f"cert_3_{m_val}"] = {
            "n_terms": cert.n_terms,
            "pole_order": cert.pole_order,
            "neg_cancelled": cert.neg_cancelled,
            "t0_exact": cert.t0_exact,
            "min_residual_order": cert.min_residual_order,
            "verified": cert.verified,
        }

    # Benchmark 2: Divided-difference preconditioning on confluent Vandermonde
    t_nodes = np.linspace(0.0, 0.05, 8)
    A_vand = np.vander(t_nodes, N=8, increasing=True).T
    b_rhs = A_vand @ np.ones(8)
    rrqr = blocked_rrqr_solve_v51(A_vand, b_rhs, t_nodes)
    assert rrqr["cond_reduction_factor"] > 10.0
    results["benchmarks"]["divided_diff_rrqr"] = rrqr

    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
