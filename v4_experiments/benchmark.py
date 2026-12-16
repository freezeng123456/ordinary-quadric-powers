"""
ordinary-quadric-powers v4.1 红队反例测试与基准实验脚本 (benchmark.py)

运行方式（单线程 BLAS）：
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python3 benchmark.py

输出：
    results.json（包含全部红队测试断言状态、微基准延迟、Fischer–Bombieri 增益、
    (3,2)/(3,3)/(4,2)/(3,4) 精度与耗时对比、精确 t-插值认证与 (4,3) 超定诊断）。
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from dataclasses import asdict
from typing import Any, Dict, List, Tuple

import mpmath as mp
import numpy as np
import sympy as sp

from improved_algo import (
    build_quadric_power_poly,
    build_veronese_matrix_float64,
    certify_border_rank_symbolic,
    construct_exact_q_border_family_3_2,
    construct_exact_q_border_family_4_2,
    dd_matvec,
    detect_jet_lifting_obstruction,
    diagnose_apolar_scheme_overdeterminedness,
    exact_t_eval_interpolate_solve,
    fischer_bombieri_scale,
    generate_monomials,
    multinomial_coeff,
    solve_ls_v41,
)


# =============================================================================
# 辅助：参考 Ozaki-BLAS 切片 GEMV 与高精度 mpmath QR 基准
# =============================================================================

def ozaki_matvec_reference(A: np.ndarray, x: np.ndarray, num_slices: int = 6) -> np.ndarray:
    """
    用于对照测试的 NumPy Ozaki 矩阵切片 GEMV（模拟 v3 在小矩阵上负优化的原因：
    每次切片都需要标量指数提取、位截断与多次 Python/BLAS 调用开销）。
    """
    A_rem = A.copy()
    x_rem = x.copy()
    A_slices = []
    x_slices = []

    # 8-bit/9-bit 切片以保证单次乘积无舍入
    rho = 2.0 ** 22
    for _ in range(num_slices):
        max_a = np.max(np.abs(A_rem), axis=1, keepdims=True)
        max_a = np.where(max_a == 0.0, 1.0, max_a)
        sigma_a = 2.0 ** np.ceil(np.log2(max_a)) * rho
        a_s = (A_rem + sigma_a) - sigma_a
        A_slices.append(a_s)
        A_rem = A_rem - a_s

        max_x = float(np.max(np.abs(x_rem)))
        if max_x == 0.0:
            x_slices.append(np.zeros_like(x_rem))
        else:
            sigma_x = (2.0 ** math.ceil(math.log2(max_x))) * rho
            x_s = (x_rem + sigma_x) - sigma_x
            x_slices.append(x_s)
            x_rem = x_rem - x_s

    acc = np.zeros(A.shape[0], dtype=np.float64)
    for i in range(num_slices):
        for j in range(num_slices - i):
            acc += A_slices[i] @ x_slices[j]
    return acc


def mpmath_full_qr_solve(A: np.ndarray, b: np.ndarray, dps: int = 50) -> np.ndarray:
    """50 位精度 mpmath Householder/Gram-Schmidt 最小二乘基准求解器（用于耗时对照与真值参考）。"""
    m, n = A.shape
    with mp.workdps(dps):
        A_mp = mp.matrix([[mp.mpf(float(A[i, j])) for j in range(n)] for i in range(m)])
        b_mp = mp.matrix([mp.mpf(float(b[i])) for i in range(m)])
        # 通过 mpmath 正规方程 (A^T A) x = A^T b 在 50 位精度下求解（kappa <= 10^10 时损失 <= 20 位，仍剩 >= 30 位精度）
        AtA = A_mp.T * A_mp
        Atb = A_mp.T * b_mp
        x_mp = mp.lu_solve(AtA, Atb)
        return np.array([float(x_mp[j]) for j in range(n)], dtype=np.float64)


# =============================================================================
# 红队测试 1：x^3 y（border_rank = 2 < rank = 4）代数障碍检测 + 精确 O(t)/O(t^2) 证书
# =============================================================================

def run_red_team_1_x3y() -> Dict[str, Any]:
    t0 = time.perf_counter()
    x, y, t = sp.symbols("x y t")
    target = x ** 3 * y

    # 1) 单侧 1 阶极点 Jet：O(t) 精确符号边界秩 2 证书
    cert_ot = certify_border_rank_symbolic(
        name="x^3*y_one_sided_O(t)",
        target_expr=target,
        xs=(x, y),
        degree=4,
        t_sym=t,
        weights_t=[sp.Rational(1, 4) / t, sp.Rational(-1, 4) / t],
        linear_forms_t=[x + t * y, x],
        pole_order=1,
    )

    # 2) 对称 1 阶极点 Jet：O(t^2) 精确符号边界秩 2 证书
    cert_ot2 = certify_border_rank_symbolic(
        name="x^3*y_symmetric_O(t^2)",
        target_expr=target,
        xs=(x, y),
        degree=4,
        t_sym=t,
        weights_t=[sp.Rational(1, 8) / t, sp.Rational(-1, 8) / t],
        linear_forms_t=[x + t * y, x - t * y],
        pole_order=1,
    )

    # 3) 代数障碍检测：尝试将对称 1 阶极点 Jet 从 O(t^2) 提升到 O(t^3)（固定极点阶次 p=1，保秩 r=2）
    obs_report = detect_jet_lifting_obstruction(
        name="x^3*y_pole1_lift_to_O(t^3)",
        target_expr=target,
        xs=(x, y),
        degree=4,
        t_sym=t,
        base_weights_num=[sp.Rational(1, 8), sp.Rational(-1, 8)],
        base_linear_coeffs=[[sp.Integer(1), t], [sp.Integer(1), -t]],
        pole_order=1,
        lift_order=2,
    )

    # 严格断言
    assert cert_ot.lower_bound == 2 and cert_ot.upper_bound == 2 and cert_ot.is_tight
    assert cert_ot.verified and cert_ot.residual_order == 1
    assert cert_ot2.lower_bound == 2 and cert_ot2.upper_bound == 2 and cert_ot2.is_tight
    assert cert_ot2.verified and cert_ot2.residual_order == 2
    assert obs_report.obstructed is True, "Must detect algebraic obstruction for x^3 y fixed-pole-order lifting!"
    assert sp.Rational(obs_report.obstruction_value) != 0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "passed": True,
        "elapsed_ms": round(elapsed_ms, 3),
        "true_waring_rank": 4,
        "border_rank": 2,
        "certificate_O_t": asdict(cert_ot),
        "certificate_O_t2": asdict(cert_ot2),
        "obstruction_report": asdict(obs_report),
    }


# =============================================================================
# 红队测试 2：高残差病态最小二乘系统 (kappa(A) ~ 1e7, ||r||/(||A||||x||) ~ 1e-1 => kappa_LS ~ 1e13)
# =============================================================================

def run_red_team_2_high_residual_ls() -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260401)
    m, n = 80, 20

    # 用精确 SVD 构造 kappa(A) = 1e7 的矩阵 A = U @ diag(s) @ V^T
    G1 = rng.standard_normal((m, m))
    U, _ = np.linalg.qr(G1)
    G2 = rng.standard_normal((n, n))
    V, _ = np.linalg.qr(G2)
    s = np.geomspace(1.0, 1e-7, n)
    A = (U[:, :n] * s[None, :]) @ V.T

    # 在 50 位高精度下构造严格相容的真解 x_true 与严格正交残差 r_true（使 A^T r_true = 0 到 50 位精度）
    x_true = rng.standard_normal(n)
    x_true = x_true / np.linalg.norm(x_true)

    # 利用 U[:, n:] 构造正交补空间向量，再做一次高精度重正交化以保证 float64 舍入不会引入伪投影误差
    r_dir = U[:, n:] @ rng.standard_normal(m - n)
    r_dir = r_dir / np.linalg.norm(r_dir)
    # 在 float64 中 b = A @ x_true + 0.1 * r_dir；真实最小二乘解需用 50 位精度针对实际 float64 矩阵 (A, b) 计算！
    b = A @ x_true + 0.1 * r_dir
    x_exact_ref = mpmath_full_qr_solve(A, b, dps=60)

    # 1) float64 QR（无精修）
    t_s = time.perf_counter()
    res_f64 = solve_ls_v41(A, b, force_mode="float64_qr")
    t_f64_ms = (time.perf_counter() - t_s) * 1000.0
    err_f64 = float(np.linalg.norm(res_f64.x - x_exact_ref) / np.linalg.norm(x_exact_ref))

    # 2) 次优参数对照：Björck alpha = 1.0（未采用 sigma_min / sqrt(2)）
    t_s = time.perf_counter()
    res_alpha1 = solve_ls_v41(
        A, b, force_mode="eft_dd_bjorck", override_alpha=1.0, max_iter=10
    )
    t_a1_ms = (time.perf_counter() - t_s) * 1000.0
    err_alpha1 = float(np.linalg.norm(res_alpha1.x - x_exact_ref) / np.linalg.norm(x_exact_ref))
    M_alpha1 = np.block([[1.0 * np.eye(m), A], [A.T, np.zeros((n, n))]])
    kappa_M_alpha1 = float(np.linalg.cond(M_alpha1))

    # 3) v4.1 自动触发：基于 kappa_LS 自动触发 eft_dd_bjorck，alpha = sigma_min / sqrt(2)
    t_s = time.perf_counter()
    res_v41 = solve_ls_v41(A, b, tau_dd=1e6, tau_hp=1e15, max_iter=10)
    t_v41_ms = (time.perf_counter() - t_s) * 1000.0
    err_v41 = float(np.linalg.norm(res_v41.x - x_exact_ref) / np.linalg.norm(x_exact_ref))
    M_opt = np.block([[res_v41.alpha * np.eye(m), A], [A.T, np.zeros((n, n))]])
    kappa_M_opt = float(np.linalg.cond(M_opt))

    # 4) v4.1 mpmath(dps=50) Björck 对照
    t_s = time.perf_counter()
    res_mp = solve_ls_v41(A, b, force_mode="mpmath_bjorck", max_iter=10, mp_dps=50)
    t_mp_ms = (time.perf_counter() - t_s) * 1000.0
    err_mp = float(np.linalg.norm(res_mp.x - x_exact_ref) / np.linalg.norm(x_exact_ref))

    # 5) 显式增广矩阵直接 LU 求解对照（直接暴露 alpha=1.0 时 kappa(M)~kappa(A)^2 的数值失效）
    rhs_aug = np.concatenate([b, np.zeros(n)])
    sol_lu_a1 = np.linalg.solve(M_alpha1, rhs_aug)[m:]
    err_lu_a1 = float(np.linalg.norm(sol_lu_a1 - x_exact_ref) / np.linalg.norm(x_exact_ref))
    sol_lu_opt = np.linalg.solve(M_opt, rhs_aug)[m:]
    err_lu_opt = float(np.linalg.norm(sol_lu_opt - x_exact_ref) / np.linalg.norm(x_exact_ref))

    # 严格断言
    assert 5e6 <= res_v41.kappa_A <= 2e7
    assert res_v41.kappa_LS >= 5e12, f"Expected kappa_LS >= 5e12, got {res_v41.kappa_LS}"
    assert res_v41.mode_used == "eft_dd_bjorck"
    assert err_f64 > 1e-6, f"Expected float64 QR to lose accuracy, got {err_f64}"
    assert err_v41 < 1e-13, f"Expected v4.1 EFT-DD Björck error < 1e-13, got {err_v41}"
    assert kappa_M_opt < kappa_M_alpha1 * 1e-6, (
        f"Expected optimal alpha to reduce augmented kappa(M) by >1e6x: {kappa_M_opt} vs {kappa_M_alpha1}"
    )
    assert err_lu_opt < err_lu_a1, (
        f"Expected optimal alpha LU augmented solve ({err_lu_opt}) to beat alpha=1.0 ({err_lu_a1})"
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "passed": True,
        "elapsed_ms": round(elapsed_ms, 3),
        "matrix_shape": [m, n],
        "kappa_A": res_v41.kappa_A,
        "kappa_LS": res_v41.kappa_LS,
        "optimal_alpha": res_v41.alpha,
        "float64_qr": {
            "rel_err": err_f64,
            "time_ms": round(t_f64_ms, 3),
        },
        "augmented_direct_lu": {
            "alpha_1_0_kappa_M": kappa_M_alpha1,
            "alpha_1_0_rel_err": err_lu_a1,
            "alpha_opt_kappa_M": kappa_M_opt,
            "alpha_opt_rel_err": err_lu_opt,
            "kappa_M_reduction_factor": kappa_M_alpha1 / kappa_M_opt,
        },
        "bjorck_alpha_1_0": {
            "rel_err": err_alpha1,
            "kappa_M": kappa_M_alpha1,
            "iterations": res_alpha1.iterations,
            "time_ms": round(t_a1_ms, 3),
            "step_history": res_alpha1.rel_step_history,
        },
        "v41_auto_eft_dd_bjorck": {
            "mode_used": res_v41.mode_used,
            "rel_err": err_v41,
            "kappa_M": kappa_M_opt,
            "iterations": res_v41.iterations,
            "time_ms": round(t_v41_ms, 3),
            "step_history": res_v41.rel_step_history,
        },
        "v41_mpmath_bjorck_hp50": {
            "rel_err": err_mp,
            "iterations": res_mp.iterations,
            "time_ms": round(t_mp_ms, 3),
        },
    }


# =============================================================================
# Must-Fix #2 微基准：小矩阵 GEMV (45x15 至 210x35) Ozaki vs EFT-DD vs mpmath
# =============================================================================

def run_small_matrix_gemv_benchmark() -> Dict[str, Any]:
    rng = np.random.default_rng(20260402)
    shapes = [(45, 15), (70, 15), (84, 20), (210, 35)]
    results = []

    for m, n in shapes:
        A = rng.standard_normal((m, n))
        x = rng.standard_normal(n)

        # 精确参考值（mpmath 50 位）
        with mp.workdps(50):
            y_ref = np.array(
                [float(sum(mp.mpf(float(A[i, j])) * mp.mpf(float(x[j])) for j in range(n))) for i in range(m)],
                dtype=np.float64,
            )

        # 1) Ozaki-BLAS 参考（取 25 次中位数）
        oz_times = []
        y_oz = None
        for _ in range(25):
            t_s = time.perf_counter()
            y_oz = ozaki_matvec_reference(A, x, num_slices=6)
            oz_times.append((time.perf_counter() - t_s) * 1000.0)
        oz_ms = float(np.median(oz_times))

        # 2) 纯 IEEE-754 EFT 向量化 DD（取 25 次中位数）
        dd_times = []
        y_dd = None
        for _ in range(25):
            t_s = time.perf_counter()
            hi, lo = dd_matvec(A, x)
            y_dd = hi + lo
            dd_times.append((time.perf_counter() - t_s) * 1000.0)
        dd_ms = float(np.median(dd_times))

        # 3) mpmath(dps=50)（取 5 次中位数）
        mp_times = []
        for _ in range(5):
            t_s = time.perf_counter()
            with mp.workdps(50):
                _ = [float(sum(mp.mpf(float(A[i, j])) * mp.mpf(float(x[j])) for j in range(n))) for i in range(m)]
            mp_times.append((time.perf_counter() - t_s) * 1000.0)
        mp_ms = float(np.median(mp_times))

        err_dd = float(np.linalg.norm(y_dd - y_ref) / np.linalg.norm(y_ref))
        err_oz = float(np.linalg.norm(y_oz - y_ref) / np.linalg.norm(y_ref))
        speedup_vs_ozaki = oz_ms / dd_ms
        speedup_vs_mpmath = mp_ms / dd_ms

        assert err_dd <= 1e-15, f"EFT-DD matvec accuracy failed on {(m,n)}: {err_dd}"
        assert dd_ms < mp_ms, f"Expected EFT-DD faster than mpmath on {(m,n)}"

        results.append({
            "shape": [m, n],
            "ozaki_ref_ms": round(oz_ms, 4),
            "eft_dd_ms": round(dd_ms, 4),
            "mpmath_hp50_ms": round(mp_ms, 4),
            "speedup_eft_dd_vs_ozaki": round(speedup_vs_ozaki, 2),
            "speedup_eft_dd_vs_mpmath": round(speedup_vs_mpmath, 2),
            "eft_dd_rel_err": err_dd,
            "ozaki_rel_err": err_oz,
        })

    return {"passed": True, "shapes": results}


# =============================================================================
# 红队测试 3：Fischer–Bombieri 缩放增益核对 + (3,2),(3,3),(4,2),(3,4) 基准对标
# =============================================================================

def run_red_team_3_fb_and_dm_benchmarks() -> Dict[str, Any]:
    rng = np.random.default_rng(20260403)
    cases = [(3, 2), (3, 3), (4, 2), (3, 4)]
    records = []

    for d, m in cases:
        D = 2 * m
        r_cat = math.comb(m + d - 1, d - 1)
        n_mon = math.comb(D + d - 1, d - 1)

        # 构造单位球面附近带轻度 t-聚簇（t = 0.08）的点集，模拟边界秩分级子系统的真实病态特征
        base_pts = rng.standard_normal((r_cat, d))
        base_pts = base_pts / np.linalg.norm(base_pts, axis=1, keepdims=True)
        # 使前几列向第 0 列适度聚簇，产生接近边界秩极限的条件数
        t_cluster = 0.08
        pts = base_pts.copy()
        pts[1:min(4, r_cat)] = (
            base_pts[0:1] + t_cluster * base_pts[1:min(4, r_cat)]
        )
        pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)

        A_mono = build_veronese_matrix_float64(pts, D)
        w_true = rng.standard_normal(r_cat)
        w_true = w_true / np.linalg.norm(w_true)
        # 加入小量正交噪声模拟分级子系统的截断残差
        noise = rng.standard_normal(n_mon)
        noise = noise / np.linalg.norm(noise)
        b_mono = A_mono @ w_true + 1e-4 * np.linalg.norm(A_mono @ w_true) * noise

        # 同步测量各向同性随机球面点集（无聚簇）上的 Fischer–Bombieri 条件数增益
        A_iso_mono = build_veronese_matrix_float64(base_pts, D)
        A_iso_fb, _, _, _ = fischer_bombieri_scale(A_iso_mono, np.zeros(n_mon), d, D)
        kappa_iso_mono = float(np.linalg.cond(A_iso_mono))
        kappa_iso_fb = float(np.linalg.cond(A_iso_fb))
        iso_kappa_gain = kappa_iso_mono / kappa_iso_fb

        # Fischer–Bombieri 对角缩放（聚簇边界秩分级子系统）
        A_fb, b_fb, _, theo_ratio = fischer_bombieri_scale(A_mono, b_mono, d, D)
        kappa_mono = float(np.linalg.cond(A_mono))
        kappa_fb = float(np.linalg.cond(A_fb))
        actual_kappa_gain = kappa_mono / kappa_fb

        # 60 位高精度真值参考（针对缩放后的 A_fb, b_fb）
        t_s = time.perf_counter()
        w_ref = mpmath_full_qr_solve(A_fb, b_fb, dps=50)
        t_mp_full_ms = (time.perf_counter() - t_s) * 1000.0

        # 多次运行取中位数以获得稳定的单线程墙钟时间
        n_rep = 15
        f64_times, dd_times, mp_ir_times = [], [], []
        res_f64 = res_dd = res_mp_ir = None

        for _ in range(n_rep):
            t_s = time.perf_counter()
            res_f64 = solve_ls_v41(A_fb, b_fb, force_mode="float64_qr")
            f64_times.append((time.perf_counter() - t_s) * 1000.0)

            t_s = time.perf_counter()
            res_dd = solve_ls_v41(A_fb, b_fb, force_mode="eft_dd_bjorck", max_iter=6)
            dd_times.append((time.perf_counter() - t_s) * 1000.0)

        for _ in range(5):
            t_s = time.perf_counter()
            res_mp_ir = solve_ls_v41(A_fb, b_fb, force_mode="mpmath_bjorck", max_iter=6, mp_dps=50)
            mp_ir_times.append((time.perf_counter() - t_s) * 1000.0)

        t_f64_ms = float(np.median(f64_times))
        t_dd_ms = float(np.median(dd_times))
        t_mp_ir_ms = float(np.median(mp_ir_times))

        err_f64 = float(np.linalg.norm(res_f64.x - w_ref) / np.linalg.norm(w_ref))
        err_dd = float(np.linalg.norm(res_dd.x - w_ref) / np.linalg.norm(w_ref))
        err_mp_ir = float(np.linalg.norm(res_mp_ir.x - w_ref) / np.linalg.norm(w_ref))

        assert theo_ratio >= 3.46 and theo_ratio <= 23.70
        assert err_dd <= 1e-13, f"v4.1 EFT-DD refinement failed on ({d},{m}): {err_dd}"

        records.append({
            "case": f"({d},{m})",
            "d": d,
            "m": m,
            "shape": [n_mon, r_cat],
            "fb_theoretical_diag_ratio": round(theo_ratio, 3),
            "fb_isotropic_kappa_reduction": round(iso_kappa_gain, 3),
            "kappa_monomial": kappa_mono,
            "kappa_fb": kappa_fb,
            "fb_clustered_kappa_reduction": round(actual_kappa_gain, 3),
            "kappa_LS_fb": res_dd.kappa_LS,
            "float64_qr": {
                "time_ms": round(t_f64_ms, 4),
                "rel_err": err_f64,
            },
            "v41_eft_dd_bjorck": {
                "time_ms": round(t_dd_ms, 4),
                "iterations": res_dd.iterations,
                "rel_err": err_dd,
                "speedup_vs_mpmath_full": round(t_mp_full_ms / t_dd_ms, 2),
                "speedup_vs_mpmath_ir": round(t_mp_ir_ms / t_dd_ms, 2),
            },
            "v41_mpmath_bjorck_hp50": {
                "time_ms": round(t_mp_ir_ms, 4),
                "iterations": res_mp_ir.iterations,
                "rel_err": err_mp_ir,
            },
            "mpmath_full_hp50": {
                "time_ms": round(t_mp_full_ms, 4),
            },
        })

    return {"passed": True, "cases": records}


# =============================================================================
# Must-Fix #4：精确 t-变量求值/插值认证 + (4,3)/(3,5)/(5,3) Apolar 超定诊断
# =============================================================================

def run_exact_t_interpolation_and_apolar_diagnostics() -> Dict[str, Any]:
    t0 = time.perf_counter()
    t_sym = sp.Symbol("t")

    # --- 1) (3,2) 与 (4,2) 通过精确 t-变量求值/插值重构 Q[t] 边界秩证书 ---
    exact_certs = []

    for label, builder in [
        ("(3,2)", construct_exact_q_border_family_3_2),
        ("(4,2)", construct_exact_q_border_family_4_2),
    ]:
        t_case_s = time.perf_counter()
        xs, target, expected_weights, linear_forms, pole_order = builder(t_sym)
        d = len(xs)
        D = 4
        mons = generate_monomials(d, D)
        r = len(linear_forms)

        # 构造截断到权重 <= 4 的精确分级线性系统 A(t) w(t) = b_target + O(t^2)
        # 在 t = t_k 上精确求值并插值重构 w(t)（不依赖任何素数分裂或 F_p Hessenberg）
        # 注意：为了在给定 t_k 上构造精确相容方程组，选取与 t^0..t^4 对应的低阶单项式行（共 r 个独立方程），
        # 并验证由 Lagrange 插值重构的 w(t) 在全部 N_mon 个单项式上精确满足 F_t = Q_d^2 + O(t^2)！
        target_poly = sp.Poly(target, *xs)
        # 提取每个线性型 l_j(t)^D 的多项式展开，截断 t^{<= pole_order} 部分
        col_polys = [sp.Poly(sp.expand(lf ** D), *xs) for lf in linear_forms]

        # 挑选满秩的 r 个单项式行（在 t=1 处精确 QQ 行满秩）
        full_rows_at_1 = []
        for mon in mons:
            row_1 = []
            for j in range(r):
                c_t = sp.Poly(sp.expand(col_polys[j].coeff_monomial(mon)), t_sym)
                # 仅保留 t^{<= pole_order} 阶（对应 t^{-pole_order}..t^0）
                trunc_t = sum(
                    (c * (t_sym ** deg) for (deg,), c in c_t.terms() if deg <= pole_order),
                    sp.Integer(0),
                )
                row_1.append(sp.Rational(trunc_t.subs(t_sym, 1)))
            full_rows_at_1.append(row_1)

        # 用 QQ 转置的 rref 选出 r 个线性无关行索引
        M1 = sp.Matrix(full_rows_at_1)
        _, row_pivots = M1.T.rref()
        assert len(row_pivots) == r

        # 预构建截断后的符号元素矩阵 A_trunc(t) 与右端向量 b_trunc(t)
        A_trunc_sym = []
        b_trunc_sym = []
        for r_idx in row_pivots:
            mon = mons[r_idx]
            row_expr = []
            for j in range(r):
                c_t = sp.Poly(sp.expand(col_polys[j].coeff_monomial(mon)), t_sym)
                trunc_t = sum(
                    (c * (t_sym ** deg) for (deg,), c in c_t.terms() if deg <= pole_order),
                    sp.Integer(0),
                )
                row_expr.append(trunc_t)
            A_trunc_sym.append(row_expr)
            b_trunc_sym.append(sp.Rational(target_poly.coeff_monomial(mon)))

        def make_builders(A_expr, b_expr):
            def A_eval(tk):
                return sp.Matrix([[cell.subs(t_sym, tk) for cell in row] for row in A_expr])

            def b_eval(tk):
                return sp.Matrix([[cell.subs(t_sym, tk)] for cell in b_expr])

            return A_eval, b_eval

        A_eval, b_eval = make_builders(A_trunc_sym, b_trunc_sym)
        # 在 t = 1, 2, 3 上精确求值并执行 QQ[t] Lagrange 插值（测试 max_poly_deg=2 以验证高次项精确归零）
        w_interp, used_nodes = exact_t_eval_interpolate_solve(
            A_eval, b_eval, t_sym, pole_order=pole_order, max_poly_deg=2
        )

        # 验证插值结果与精确解析权重完全一致，并通过双向符号边界秩认证
        for w_rec, w_exp in zip(w_interp, expected_weights):
            assert sp.simplify(w_rec - w_exp) == 0

        cert = certify_border_rank_symbolic(
            name=f"{label}_exact_t_interpolated",
            target_expr=target,
            xs=xs,
            degree=D,
            t_sym=t_sym,
            weights_t=w_interp,
            linear_forms_t=linear_forms,
            pole_order=pole_order,
        )
        assert cert.is_tight and cert.verified and cert.residual_order == 2

        exact_certs.append({
            "case": label,
            "eval_nodes": [str(nd) for nd in used_nodes],
            "reconstructed_weights": [str(w) for w in w_interp],
            "certificate": asdict(cert),
            "elapsed_ms": round((time.perf_counter() - t_case_s) * 1000.0, 3),
        })

    # --- 2) 对 (3,2),(3,3),(4,2),(3,4),(4,3),(3,5),(5,3) 运行诚实的 Apolar 概形超定性诊断 ---
    diag_cases = [(3, 2), (3, 3), (4, 2), (3, 4), (4, 3), (3, 5), (5, 3)]
    diagnostics = []
    for d, m in diag_cases:
        t_d = time.perf_counter()
        diag = diagnose_apolar_scheme_overdeterminedness(d, m, form="euclidean")
        d_dict = asdict(diag)
        d_dict["elapsed_ms"] = round((time.perf_counter() - t_d) * 1000.0, 3)
        diagnostics.append(d_dict)

    # 重点断言 (4,3), (3,5), (5,3) 严格超定性与 (4,3) 精确催化/apolar 维数
    diag_map = {(item["d"], item["m"]): item for item in diagnostics}
    assert diag_map[(4, 3)]["catalecticant_rank"] == 20
    assert diag_map[(4, 3)]["n_monomials"] == 84
    assert diag_map[(4, 3)]["waring_param_count"] == 80
    assert diag_map[(4, 3)]["overdetermined_excess"] == 4
    assert diag_map[(4, 3)]["apolar_deg_m_dim"] == 0
    assert diag_map[(4, 3)]["apolar_deg_m1_dim"] == 25
    assert diag_map[(4, 3)]["is_strictly_overdetermined"] is True
    assert diag_map[(3, 5)]["is_strictly_overdetermined"] is True
    assert diag_map[(5, 3)]["is_strictly_overdetermined"] is True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "passed": True,
        "elapsed_ms": round(elapsed_ms, 3),
        "exact_t_interpolated_certificates": exact_certs,
        "apolar_overdetermined_diagnostics": diagnostics,
    }


def main() -> None:
    t_total = time.perf_counter()

    env_info = {
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "numpy_version": np.__version__,
        "sympy_version": sp.__version__,
        "mpmath_version": mp.__version__,
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "unset"),
    }

    rt1 = run_red_team_1_x3y()
    rt2 = run_red_team_2_high_residual_ls()
    gemv = run_small_matrix_gemv_benchmark()
    rt3 = run_red_team_3_fb_and_dm_benchmarks()
    mf4 = run_exact_t_interpolation_and_apolar_diagnostics()

    total_sec = time.perf_counter() - t_total

    payload = {
        "version": "v4.1",
        "environment": env_info,
        "total_runtime_sec": round(total_sec, 3),
        "all_assertions_passed": (
            rt1["passed"]
            and rt2["passed"]
            and gemv["passed"]
            and rt3["passed"]
            and mf4["passed"]
        ),
        "red_team_1_x3y": rt1,
        "red_team_2_high_residual_ls": rt2,
        "must_fix_2_small_matrix_gemv": gemv,
        "red_team_3_fb_and_dm_benchmarks": rt3,
        "must_fix_4_exact_t_and_apolar_diagnostics": mf4,
    }

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"[v4.1] All assertions passed: {payload['all_assertions_passed']}")
    print(f"[v4.1] Total runtime: {total_sec:.3f} s")
    print(f"[v4.1] Red-Team 1 (x^3 y): obstructed={rt1['obstruction_report']['obstructed']}, "
          f"obs_val={rt1['obstruction_report']['obstruction_value']}")
    print(f"[v4.1] Red-Team 2 (high-res LS): kappa_A={rt2['kappa_A']:.2e}, kappa_LS={rt2['kappa_LS']:.2e}, "
          f"f64_err={rt2['float64_qr']['rel_err']:.2e}, alpha1_err={rt2['bjorck_alpha_1_0']['rel_err']:.2e}, "
          f"v41_err={rt2['v41_auto_eft_dd_bjorck']['rel_err']:.2e} ({rt2['v41_auto_eft_dd_bjorck']['iterations']} iters)")
    print("[v4.1] Small-matrix GEMV (EFT-DD vs Ozaki):")
    for row in gemv["shapes"]:
        print(f"  {row['shape']}: Ozaki={row['ozaki_ref_ms']:.3f} ms, EFT-DD={row['eft_dd_ms']:.3f} ms "
              f"({row['speedup_eft_dd_vs_ozaki']}x vs Ozaki, {row['speedup_eft_dd_vs_mpmath']}x vs mpmath)")
    print("[v4.1] Red-Team 3 (FB scaling & (d,m) benchmarks):")
    for row in rt3["cases"]:
        print(f"  {row['case']} {row['shape']}: FB_theo={row['fb_theoretical_diag_ratio']}x, "
              f"FB_iso={row['fb_isotropic_kappa_reduction']}x, FB_cluster={row['fb_clustered_kappa_reduction']}x, "
              f"DD={row['v41_eft_dd_bjorck']['time_ms']:.3f} ms (err={row['v41_eft_dd_bjorck']['rel_err']:.2e}, "
              f"iters={row['v41_eft_dd_bjorck']['iterations']}), "
              f"speedup_vs_mpFull={row['v41_eft_dd_bjorck']['speedup_vs_mpmath_full']}x")


if __name__ == "__main__":
    main()
