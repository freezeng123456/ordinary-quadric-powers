"""
ordinary-quadric-powers v4.1 核心算法模块 (improved_algo.py)

落实同行评审 4 项 Must-Fix 修复：
1. 删除数学上不可能成立的「固定极点阶次保秩 Jet 提升」，改为诚实的低阶
   O(t)/O(t^2) 精确符号边界秩认证 + 精确有理代数障碍检测器。
2. 放弃在小矩阵 GEMV 上负优化的 Ozaki-BLAS，改用纯 IEEE-754 EFT 向量化
   双双精度（Double-Double）与 mpmath 高精度残差计算。
3. 升级 QR 触发器为不相容最小二乘有效条件数
       kappa_LS = kappa(A) + (||r|| / (||A|| ||x||)) * kappa(A)^2
   并将 Björck 增广系统参数修正为最优值 alpha = sigma_min(A) / sqrt(2)；
   提供 Fischer–Bombieri 对角缩放及其条件数增益实测接口。
4. 在精确算术模块中补齐 t-变量精确有理求值与 Lagrange 插值（基于 SymPy QQ，
   彻底消除对低密度完全分裂素数与脆弱 F_p Hessenberg 约化的依赖），并提供
   (4,3)/(3,5)/(5,3) 的诚实 apolar 概形超定性诊断。
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.linalg import qr as scipy_qr
from scipy.linalg import solve_triangular
from sympy.polys.matrices import DomainMatrix


# =============================================================================
# 0. 基础单项式与二次型幂次工具
# =============================================================================

def generate_monomials(d: int, degree: int) -> List[Tuple[int, ...]]:
    """按字典序生成 d 元 degree 次齐次单项式指数元组列表。"""
    if d == 1:
        return [(degree,)]
    result: List[Tuple[int, ...]] = []
    for k in range(degree, -1, -1):
        for tail in generate_monomials(d - 1, degree - k):
            result.append((k,) + tail)
    return result


def multinomial_coeff(alpha: Tuple[int, ...]) -> int:
    """计算多项式系数 D! / (alpha_1! ... alpha_d!)。"""
    total = sum(alpha)
    val = math.factorial(total)
    for a in alpha:
        val //= math.factorial(a)
    return val


def build_quadric_power_poly(
    d: int, m: int, form: str = "euclidean"
) -> Tuple[Tuple[sp.Symbol, ...], sp.Expr]:
    """
    构造 d 元非退化二次型的 m 次幂 Q_d^m：
    - form == "euclidean": Q_d = x_1^2 + ... + x_d^2
    - form == "split":     Q_d = 2*x_1*x_2 + x_3^2 + ... + x_d^2 (d=3)
                           或 2*x_1*x_2 + 2*x_3*x_4 (d=4)
    两种形式在 C 上 GL_d-等价，具有完全相同的催化矩阵秩与边界秩。
    """
    xs = sp.symbols(f"x1:{d + 1}")
    if form == "euclidean":
        q = sum(x ** 2 for x in xs)
    elif form == "split":
        if d == 3:
            q = 2 * xs[0] * xs[1] + xs[2] ** 2
        elif d == 4:
            q = 2 * xs[0] * xs[1] + 2 * xs[2] * xs[3]
        else:
            q = 2 * xs[0] * xs[1] + sum(x ** 2 for x in xs[2:])
    else:
        raise ValueError(f"Unknown quadric form: {form}")
    return xs, sp.expand(q ** m)


def poly_to_coeff_vector(
    expr: sp.Expr, xs: Sequence[sp.Symbol], degree: int
) -> List[sp.Rational]:
    """将齐次多项式展开为按标准单项式序排列的精确有理系数向量。"""
    poly = sp.Poly(sp.expand(expr), *xs)
    mons = generate_monomials(len(xs), degree)
    return [sp.Rational(poly.coeff_monomial(mon)) for mon in mons]


def exact_catalecticant_rank(
    expr: sp.Expr, xs: Sequence[sp.Symbol], degree: int, k: Optional[int] = None
) -> Tuple[int, Tuple[int, int]]:
    """
    在精确有理域 QQ 上计算 k 阶催化矩阵 Cat_k(F): S^k V* -> S^{degree-k} V 的秩。
    默认取中间阶 k = degree // 2。
    """
    d = len(xs)
    if k is None:
        k = degree // 2
    poly = sp.Poly(sp.expand(expr), *xs)
    mons_k = generate_monomials(d, k)
    mons_rem = generate_monomials(d, degree - k)

    # 严格微分算子定义: partial^alpha (c_gamma x^gamma) = c_gamma * (gamma! / (gamma-alpha)!) x^{gamma-alpha}
    rows = []
    for beta in mons_rem:
        row = []
        for alpha in mons_k:
            gamma = tuple(a + b for a, b in zip(alpha, beta))
            c = sp.Rational(poly.coeff_monomial(gamma))
            if c == 0:
                row.append(sp.QQ(0))
            else:
                scale = 1
                for g_i, b_i in zip(gamma, beta):
                    scale *= math.factorial(g_i) // math.factorial(b_i)
                val = c * scale
                row.append(sp.QQ(val.p, val.q))
        rows.append(row)

    dm = DomainMatrix(rows, (len(mons_rem), len(mons_k)), sp.QQ)
    rref_dm, pivots = dm.rref()
    return len(pivots), (len(mons_rem), len(mons_k))


# =============================================================================
# 1. Must-Fix #1: 低阶 O(t)/O(t^2) 精确符号边界秩认证 + 代数障碍检测器
# =============================================================================

@dataclass
class BorderRankCertificate:
    name: str
    d: int
    degree: int
    lower_bound: int
    upper_bound: int
    is_tight: bool
    pole_order: int
    residual_order: int
    neg_powers_cancelled: bool
    t0_exact_match: bool
    leading_residual: str
    verified: bool


@dataclass
class ObstructionReport:
    name: str
    pole_order: int
    target_lift_order: int
    jacobian_shape: Tuple[int, int]
    jacobian_rank: int
    cokernel_dim: int
    obstructed: bool
    obstruction_value: str
    obstructed_monomials: List[str]
    cokernel_witness: List[str]
    message: str


def certify_border_rank_symbolic(
    name: str,
    target_expr: sp.Expr,
    xs: Sequence[sp.Symbol],
    degree: int,
    t_sym: sp.Symbol,
    weights_t: Sequence[sp.Expr],
    linear_forms_t: Sequence[sp.Expr],
    pole_order: int,
) -> BorderRankCertificate:
    """
    诚实的低阶 O(t)/O(t^2) 精确符号边界秩双向认证：
    - 下界：精确 QQ 中间催化矩阵秩。
    - 上界：在 Q[t^{-1}, t][x] 中符号展开 sum_j c_j(t) * l_j(t)^D，
      验证所有负幂次 t^{-p}..t^{-1} 严格为零、t^0 项与目标多项式严格相等，
      并输出精确的主残差阶次 k >= 1 与显式主残差项。
    """
    r_lower, _ = exact_catalecticant_rank(target_expr, xs, degree)
    r_upper = len(weights_t)
    assert len(linear_forms_t) == r_upper

    scaled_sum = sp.Integer(0)
    for w_j, ell_j in zip(weights_t, linear_forms_t):
        w_scaled = sp.simplify(w_j * (t_sym ** pole_order))
        scaled_sum += w_scaled * (ell_j ** degree)

    diff_scaled = sp.expand(scaled_sum - (t_sym ** pole_order) * target_expr)
    poly_t = sp.Poly(diff_scaled, t_sym)

    neg_cancelled = True
    t0_match = True
    min_pos_deg: Optional[int] = None
    leading_res_expr = sp.Integer(0)

    for (deg_t,), coeff_x in sorted(poly_t.terms(), key=lambda item: item[0][0]):
        net_deg = deg_t - pole_order
        if net_deg < 0:
            if sp.expand(coeff_x) != 0:
                neg_cancelled = False
        elif net_deg == 0:
            if sp.expand(coeff_x) != 0:
                t0_match = False
        else:
            if sp.expand(coeff_x) != 0 and min_pos_deg is None:
                min_pos_deg = net_deg
                leading_res_expr = sp.expand(coeff_x)

    if min_pos_deg is None:
        min_pos_deg = 10 ** 9
        leading_res_expr = sp.Integer(0)

    verified = neg_cancelled and t0_match and (min_pos_deg >= 1)
    return BorderRankCertificate(
        name=name,
        d=len(xs),
        degree=degree,
        lower_bound=r_lower,
        upper_bound=r_upper,
        is_tight=(r_lower == r_upper and verified),
        pole_order=pole_order,
        residual_order=min_pos_deg,
        neg_powers_cancelled=neg_cancelled,
        t0_exact_match=t0_match,
        leading_residual=str(leading_res_expr),
        verified=verified,
    )


def detect_jet_lifting_obstruction(
    name: str,
    target_expr: sp.Expr,
    xs: Sequence[sp.Symbol],
    degree: int,
    t_sym: sp.Symbol,
    base_weights_num: Sequence[sp.Expr],
    base_linear_coeffs: Sequence[Sequence[sp.Expr]],
    pole_order: int,
    lift_order: int,
) -> ObstructionReport:
    """
    固定极点阶次保秩 Jet 提升的精确符号代数障碍检测器。

    给定极点阶次 pole_order 的 r 项分解
        F_t = t^{-pole_order} * sum_{j=1}^r w_j(t) * (sum_i a_{j,i}(t) x_i)^D
            = F + t^{lift_order} E_{lift_order}(x) + O(t^{lift_order+1}),
    在保持已匹配的低阶 Jet 系数（s < lift_order）固定的前提下，构造新增高阶
    提升未知量（s in [lift_order, pole_order + lift_order]）的精确线性化
    雅可比矩阵 J（精确 QQ 矩阵），计算其精确左零空间（余核）ker(J^T)，
    检验是否存在余核向量 v 使得 v^T E_{lift_order} != 0。
    若存在，则严格证明固定极点阶次保秩 Jet 提升存在不可消除的代数障碍。
    """
    r = len(base_weights_num)
    d = len(xs)
    mons = generate_monomials(d, degree)

    base_sum = sp.Integer(0)
    for j in range(r):
        ell_j = sum(base_linear_coeffs[j][i] * xs[i] for i in range(d))
        base_sum += base_weights_num[j] * (ell_j ** degree)
    diff_scaled = sp.expand(base_sum - (t_sym ** pole_order) * target_expr)
    poly_t = sp.Poly(diff_scaled, t_sym)
    e_k_expr = sp.expand(poly_t.coeff_monomial((pole_order + lift_order,)))
    e_k_vec = poly_to_coeff_vector(e_k_expr, xs, degree)

    pert_vars: List[sp.Symbol] = []
    pert_sum = sp.Integer(0)

    # Jet 提升步：保持已匹配的低阶 Jet 系数（s < lift_order）固定，
    # 仅求解新增的高阶提升未知量（s in [lift_order, pole_order + lift_order]），
    # 避免 t -> (1+eps)t 重参数化在切空间中制造虚假的“线性化抵消”。
    max_s = pole_order + lift_order
    for j in range(r):
        dw_poly = sp.Integer(0)
        for s in range(lift_order, max_s + 1):
            sym_w = sp.Symbol(f"dw_{j}_{s}")
            pert_vars.append(sym_w)
            dw_poly += sym_w * (t_sym ** s)

        ell_base = sum(base_linear_coeffs[j][i] * xs[i] for i in range(d))
        dell_poly = sp.Integer(0)
        for i in range(d):
            for s in range(lift_order, max_s + 1):
                sym_a = sp.Symbol(f"da_{j}_{i}_{s}")
                pert_vars.append(sym_a)
                dell_poly += sym_a * (t_sym ** s) * xs[i]

        var_j = dw_poly * (ell_base ** degree) + base_weights_num[j] * degree * (
            ell_base ** (degree - 1)
        ) * dell_poly
        pert_sum += var_j

    pert_poly_t = sp.Poly(sp.expand(pert_sum), t_sym)
    row_labels: List[str] = []
    J_rows: List[List[sp.Rational]] = []
    rhs_vec: List[sp.Rational] = []

    for deg_t in range(0, pole_order + lift_order + 1):
        coeff_x_pert = pert_poly_t.coeff_monomial((deg_t,))
        poly_x_pert = sp.Poly(sp.expand(coeff_x_pert), *xs)
        is_target_order = (deg_t == pole_order + lift_order)
        for m_idx, mon in enumerate(mons):
            mon_coeff = sp.expand(poly_x_pert.coeff_monomial(mon))
            mon_name = "*".join(
                f"{xs[i]}^{mon[i]}" if mon[i] > 1 else str(xs[i])
                for i in range(d)
                if mon[i] > 0
            )
            row_labels.append(f"t^{deg_t - pole_order}:{mon_name}")
            if mon_coeff == 0:
                row = [sp.Rational(0)] * len(pert_vars)
            else:
                p_lin = sp.Poly(mon_coeff, *pert_vars)
                row = [
                    sp.Rational(
                        p_lin.coeff_monomial(
                            tuple(1 if k == v_idx else 0 for k in range(len(pert_vars)))
                        )
                    )
                    for v_idx in range(len(pert_vars))
                ]
            J_rows.append(row)
            rhs_vec.append(-e_k_vec[m_idx] if is_target_order else sp.Rational(0))

    J_mat = sp.Matrix(J_rows)
    J_rank = J_mat.rank()
    coker_basis = J_mat.T.nullspace()

    obstructed = False
    witness_vec: List[str] = []
    obstruction_val = sp.Rational(0)
    obstructed_mons: List[str] = []

    rhs_mat = sp.Matrix(rhs_vec)
    for v in coker_basis:
        pairing = (v.T * rhs_mat)[0, 0]
        if pairing != 0:
            obstructed = True
            obstruction_val = -pairing
            for entry in v:
                if entry != 0:
                    v = v / entry
                    obstruction_val = obstruction_val / entry
                    break
            witness_vec = [str(entry) for entry in v]
            obstructed_mons = [
                f"{row_labels[idx]} (coeff={v[idx]})"
                for idx in range(len(row_labels))
                if v[idx] != 0
            ]
            break

    if obstructed:
        msg = (
            f"检测到固定极点阶次 p={pole_order} 在 O(t^{lift_order}) 阶存在不可消除代数障碍："
            f"余核向量满足 v^T J = 0 且 v^T E_{lift_order} = {obstruction_val} != 0。"
        )
    else:
        msg = (
            f"在 O(t^{lift_order}) 阶线性化方程组相容（v^T E_{lift_order} = 0），"
            f"但仍需检查高阶非线性相容性与全局超定性。"
        )

    return ObstructionReport(
        name=name,
        pole_order=pole_order,
        target_lift_order=lift_order,
        jacobian_shape=(J_mat.rows, J_mat.cols),
        jacobian_rank=J_rank,
        cokernel_dim=len(coker_basis),
        obstructed=obstructed,
        obstruction_value=str(obstruction_val),
        obstructed_monomials=obstructed_mons,
        cokernel_witness=witness_vec,
        message=msg,
    )


# =============================================================================
# 2. Must-Fix #2: 纯 IEEE-754 EFT 向量化双双精度 (Double-Double) 与 mpmath
# =============================================================================

_VELTKAMP_SPLIT = 134217729.0  # 2^27 + 1，IEEE-754 float64 精确分裂常数


def eft_two_sum(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Knuth TwoSum 无误差变换（6 flops，纯 IEEE-754 float64 向量化）。"""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def eft_two_prod(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Dekker-Veltkamp TwoProd 无误差变换（纯 IEEE-754 float64 向量化，无需 FMA/Numba）。"""
    p = a * b
    ca = _VELTKAMP_SPLIT * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi

    cb = _VELTKAMP_SPLIT * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi

    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def dd_add(
    a_hi: np.ndarray, a_lo: np.ndarray, b_hi: np.ndarray, b_lo: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """向量化双双精度加法 (a_hi + a_lo) + (b_hi + b_lo)。"""
    s, e = eft_two_sum(a_hi, b_hi)
    e = e + (a_lo + b_lo)
    hi, lo = eft_two_sum(s, e)
    return hi, lo


def _dd_pairwise_sum_axis(
    hi: np.ndarray, lo: np.ndarray, axis: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    沿指定轴执行二叉树成对 EFT 双双精度归约：
    将 Python 循环次数从 O(k) 降至 O(log2 k)（如 n=35 仅 6 步，m=210 仅 8 步），
    同时保持完整的 106-bit 双双精度有效位。
    """
    if axis == 0:
        hi = hi.T
        lo = lo.T
    while hi.shape[-1] > 1:
        k = hi.shape[-1]
        half = k // 2
        a_hi, b_hi = hi[:, : 2 * half : 2], hi[:, 1 : 2 * half : 2]
        a_lo, b_lo = lo[:, : 2 * half : 2], lo[:, 1 : 2 * half : 2]
        s_hi, s_lo = dd_add(a_hi, a_lo, b_hi, b_lo)
        if k % 2 == 1:
            hi = np.concatenate([s_hi, hi[:, -1:]], axis=1)
            lo = np.concatenate([s_lo, lo[:, -1:]], axis=1)
        else:
            hi, lo = s_hi, s_lo
    return hi[:, 0], lo[:, 0]


def dd_matvec(
    A: np.ndarray, x_hi: np.ndarray, x_lo: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    纯 IEEE-754 EFT 向量化双双精度矩阵向量乘法 A @ (x_hi + x_lo)：
    单次 2D 广播完成全部 TwoProd，再以 O(log2 n) 二叉树成对 EFT 归约求和。
    """
    p_hi, p_lo = eft_two_prod(A, x_hi[None, :])
    if x_lo is not None:
        p_lo = p_lo + A * x_lo[None, :]
    return _dd_pairwise_sum_axis(p_hi, p_lo, axis=1)


def dd_residual_augmented(
    A: np.ndarray,
    b: np.ndarray,
    alpha: float,
    x_hi: np.ndarray,
    x_lo: np.ndarray,
    s_hi: np.ndarray,
    s_lo: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    用纯 IEEE-754 EFT 向量化双双精度计算 Björck 增广系统的双残差：
        f = b - alpha * s - A * x
        g = - A^T * s
    返回舍入到 float64 的高精度残差向量 (f, g)。
    """
    ax_hi, ax_lo = dd_matvec(A, x_hi, x_lo)
    as_hi, as_lo = eft_two_prod(np.full_like(s_hi, alpha), s_hi)
    as_lo = as_lo + alpha * s_lo
    sum_hi, sum_lo = dd_add(as_hi, as_lo, ax_hi, ax_lo)
    f_hi, f_lo = dd_add(b, np.zeros_like(b), -sum_hi, -sum_lo)
    f = f_hi + f_lo

    p_hi, p_lo = eft_two_prod(A, s_hi[:, None])
    p_lo = p_lo + A * s_lo[:, None]
    g_hi, g_lo = _dd_pairwise_sum_axis(p_hi, p_lo, axis=0)
    g = -(g_hi + g_lo)
    return f, g


def mpmath_residual_augmented(
    A: np.ndarray,
    b: np.ndarray,
    alpha: float,
    x_mp: List[mp.mpf],
    s_mp: List[mp.mpf],
    dps: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """用 mpmath 高精度计算 Björck 增广系统双残差 (f, g)。"""
    m, n = A.shape
    with mp.workdps(dps):
        a_mp = mp.mpf(float(alpha))
        f_out = np.empty(m, dtype=np.float64)
        for i in range(m):
            acc = mp.mpf(float(b[i])) - a_mp * s_mp[i]
            row = A[i]
            for j in range(n):
                acc -= mp.mpf(float(row[j])) * x_mp[j]
            f_out[i] = float(acc)

        g_out = np.empty(n, dtype=np.float64)
        for j in range(n):
            acc = mp.mpf(0)
            col = A[:, j]
            for i in range(m):
                acc -= mp.mpf(float(col[i])) * s_mp[i]
            g_out[j] = float(acc)
    return f_out, g_out


# =============================================================================
# 3. Must-Fix #3: 升级 QR 触发器 (kappa_LS) + Björck 参数 alpha = sigma_min/sqrt(2)
#                 + Fischer–Bombieri 对角缩放
# =============================================================================

@dataclass
class LSSolveResult:
    x: np.ndarray
    residual_norm: float
    kappa_A: float
    kappa_LS: float
    alpha: float
    mode_used: str
    iterations: int
    rel_step_history: List[float] = field(default_factory=list)


def fischer_bombieri_scale(
    A_mono: np.ndarray, b_mono: np.ndarray, d: int, degree: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    对单项式基 Veronese 线性系统 A_mono * w = b_mono 施加 Fischer–Bombieri 对角行缩放：
        D_FB = diag( multinomial(alpha)^{-1/2} )
        A_FB = D_FB @ A_mono,   b_FB = D_FB @ b_mono
    返回 (A_FB, b_FB, diag_weights, theoretical_dynamic_range_ratio)。
    """
    mons = generate_monomials(d, degree)
    assert A_mono.shape[0] == len(mons)
    mults = np.array([multinomial_coeff(a) for a in mons], dtype=np.float64)
    inv_sqrt_mults = 1.0 / np.sqrt(mults)
    A_fb = A_mono * inv_sqrt_mults[:, None]
    b_fb = b_mono * inv_sqrt_mults
    theo_ratio = float(np.sqrt(np.max(mults)) / np.sqrt(np.min(mults)))
    return A_fb, b_fb, inv_sqrt_mults, theo_ratio


def solve_ls_v41(
    A: np.ndarray,
    b: np.ndarray,
    tau_dd: float = 1e6,
    tau_hp: float = 1e15,
    max_iter: int = 10,
    tol: float = 1e-15,
    force_mode: Optional[str] = None,
    override_alpha: Optional[float] = None,
    mp_dps: int = 50,
) -> LSSolveResult:
    """
    v4.1 自适应最小二乘求解器：
    1. 计算 float64 瘦 QR 分解 A = Q_1 R 与初解 x_0 = R^{-1} Q_1^T b；
    2. 对小矩阵 R (n x n) 做 SVD，获取精确 sigma_max(A), sigma_min(A)，
       计算不相容最小二乘有效条件数：
           kappa_LS = kappa(A) + (||r_0|| / (||A|| ||x_0||)) * kappa(A)^2
       以及最优 Björck 参数 alpha = sigma_min(A) / sqrt(2)；
    3. 根据 kappa_LS 自动触发：
       - kappa_LS <= tau_dd: 直接返回 float64 QR 解；
       - tau_dd < kappa_LS <= tau_hp: 触发纯 EFT 双双精度 Björck 增广迭代精修；
       - kappa_LS > tau_hp: 触发 mpmath(dps=50) Björck 增广迭代精修。
    """
    A = np.ascontiguousarray(A, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    m, n = A.shape

    Q1, R = scipy_qr(A, mode="economic", check_finite=False)
    qtb = Q1.T @ b
    x0 = solve_triangular(R, qtb, lower=False, check_finite=False)
    r0 = b - A @ x0

    sv = np.linalg.svd(R, compute_uv=False)
    sigma_max = float(sv[0])
    sigma_min = float(sv[-1]) if sv[-1] > 0 else 1e-300
    kappa_A = sigma_max / sigma_min

    norm_x0 = float(np.linalg.norm(x0))
    norm_r0 = float(np.linalg.norm(r0))
    rel_res = norm_r0 / (sigma_max * max(norm_x0, 1e-300))
    kappa_LS = kappa_A + rel_res * (kappa_A ** 2)

    alpha = (
        float(override_alpha)
        if override_alpha is not None
        else (sigma_min / math.sqrt(2.0))
    )

    if force_mode is not None:
        mode = force_mode
    elif kappa_LS <= tau_dd:
        mode = "float64_qr"
    elif kappa_LS <= tau_hp:
        mode = "eft_dd_bjorck"
    else:
        mode = "mpmath_bjorck"

    if mode == "float64_qr":
        return LSSolveResult(
            x=x0,
            residual_norm=norm_r0,
            kappa_A=kappa_A,
            kappa_LS=kappa_LS,
            alpha=alpha,
            mode_used="float64_qr",
            iterations=0,
        )

    step_hist: List[float] = []

    if mode == "eft_dd_bjorck":
        x_hi = x0.copy()
        x_lo = np.zeros_like(x0)
        s_hi = r0 / alpha
        s_lo = np.zeros_like(r0)

        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            f, g = dd_residual_augmented(A, b, alpha, x_hi, x_lo, s_hi, s_lo)
            f_hat1 = Q1.T @ f
            ds_hat1 = solve_triangular(R, g, trans="T", lower=False, check_finite=False)
            dx = solve_triangular(R, f_hat1 - alpha * ds_hat1, lower=False, check_finite=False)
            ds = Q1 @ ds_hat1 + (f - Q1 @ f_hat1) / alpha

            x_hi, x_lo = dd_add(x_hi, x_lo, dx, np.zeros_like(dx))
            s_hi, s_lo = dd_add(s_hi, s_lo, ds, np.zeros_like(ds))

            rel_step = float(np.linalg.norm(dx) / max(np.linalg.norm(x_hi), 1e-300))
            step_hist.append(rel_step)
            if rel_step <= tol:
                break

        x_final = x_hi + x_lo
        r_final = b - A @ x_final
        return LSSolveResult(
            x=x_final,
            residual_norm=float(np.linalg.norm(r_final)),
            kappa_A=kappa_A,
            kappa_LS=kappa_LS,
            alpha=alpha,
            mode_used="eft_dd_bjorck",
            iterations=iters,
            rel_step_history=step_hist,
        )

    if mode == "mpmath_bjorck":
        with mp.workdps(mp_dps):
            x_mp = [mp.mpf(float(v)) for v in x0]
            s_mp = [mp.mpf(float(v)) / mp.mpf(alpha) for v in r0]

        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            f, g = mpmath_residual_augmented(A, b, alpha, x_mp, s_mp, dps=mp_dps)
            f_hat1 = Q1.T @ f
            ds_hat1 = solve_triangular(R, g, trans="T", lower=False, check_finite=False)
            dx = solve_triangular(R, f_hat1 - alpha * ds_hat1, lower=False, check_finite=False)
            ds = Q1 @ ds_hat1 + (f - Q1 @ f_hat1) / alpha

            with mp.workdps(mp_dps):
                for j in range(n):
                    x_mp[j] += mp.mpf(float(dx[j]))
                for i in range(m):
                    s_mp[i] += mp.mpf(float(ds[i]))
                x_cur = np.array([float(v) for v in x_mp], dtype=np.float64)

            rel_step = float(np.linalg.norm(dx) / max(np.linalg.norm(x_cur), 1e-300))
            step_hist.append(rel_step)
            if rel_step <= tol:
                break

        x_final = np.array([float(v) for v in x_mp], dtype=np.float64)
        r_final = b - A @ x_final
        return LSSolveResult(
            x=x_final,
            residual_norm=float(np.linalg.norm(r_final)),
            kappa_A=kappa_A,
            kappa_LS=kappa_LS,
            alpha=alpha,
            mode_used="mpmath_bjorck",
            iterations=iters,
            rel_step_history=step_hist,
        )

    raise ValueError(f"Unknown mode: {mode}")


# =============================================================================
# 4. Must-Fix #4: 精确算术 t-变量求值/插值 + (4,3) Apolar 概形超定性诊断
# =============================================================================

def exact_lagrange_interpolate_qq(
    nodes: Sequence[sp.Rational], values: Sequence[sp.Rational], t_sym: sp.Symbol
) -> sp.Expr:
    """在精确有理域 QQ[t] 上执行 Lagrange 多项式插值（零浮点误差、零素数分裂依赖）。"""
    k = len(nodes)
    assert len(values) == k
    poly = sp.Integer(0)
    for i in range(k):
        basis = sp.Rational(1)
        for j in range(k):
            if i != j:
                basis *= (t_sym - nodes[j]) / (nodes[i] - nodes[j])
        poly += values[i] * basis
    return sp.expand(poly)


def exact_t_eval_interpolate_solve(
    A_t_builder,
    b_t_builder,
    t_sym: sp.Symbol,
    pole_order: int,
    max_poly_deg: int,
    eval_nodes: Optional[Sequence[sp.Rational]] = None,
) -> Tuple[List[sp.Expr], List[sp.Rational]]:
    """
    针对 t-参数化线性系统 A(t) w(t) = b(t)（其中 t^{pole_order} w(t) 为
    次数 <= max_poly_deg 的 Q[t] 多项式向量）：
    1. 在 max_poly_deg + 1 个互异非零有理节点 t_k 上精确求值；
    2. 对每个节点在精确有理域 QQ 上通过 DomainMatrix 求解（彻底抛弃 F_p Hessenberg 约化）；
    3. 乘以 t_k^{pole_order} 后执行精确 QQ[t] Lagrange 插值，重构解析解 w(t)。
    """
    n_nodes = max_poly_deg + 1
    if eval_nodes is None:
        eval_nodes = [sp.Rational(k + 1) for k in range(n_nodes)]
    else:
        eval_nodes = list(eval_nodes[:n_nodes])

    scaled_samples: List[List[sp.Rational]] = []
    n_cols: Optional[int] = None

    for tk in eval_nodes:
        A_k = A_t_builder(tk)  # sp.Matrix over QQ
        b_k = b_t_builder(tk)  # sp.Matrix column over QQ
        if n_cols is None:
            n_cols = A_k.cols
        # 用精确正规方程或直接精确行约简求解相容超定系统 A_k w = b_k
        # 将 [A_k | b_k] 转为 QQ DomainMatrix 做 rref
        aug_rows = []
        for r_idx in range(A_k.rows):
            row = [sp.QQ(sp.Rational(A_k[r_idx, c_idx]).p, sp.Rational(A_k[r_idx, c_idx]).q)
                   for c_idx in range(A_k.cols)]
            b_val = sp.Rational(b_k[r_idx, 0])
            row.append(sp.QQ(b_val.p, b_val.q))
            aug_rows.append(row)
        dm_aug = DomainMatrix(aug_rows, (A_k.rows, A_k.cols + 1), sp.QQ)
        rref_dm, pivots = dm_aug.rref()
        if A_k.cols in pivots:
            raise ValueError(f"Evaluated system at t={tk} is inconsistent over QQ.")
        if len(pivots) < A_k.cols:
            raise ValueError(f"Evaluated system at t={tk} is rank-deficient (rank={len(pivots)} < {A_k.cols}).")
        rref_mat = rref_dm.to_Matrix()
        w_k = [sp.Rational(rref_mat[c_idx, A_k.cols]) for c_idx in range(A_k.cols)]
        scale_tk = tk ** pole_order
        scaled_samples.append([w_j * scale_tk for w_j in w_k])

    assert n_cols is not None
    w_t: List[sp.Expr] = []
    for j in range(n_cols):
        vals_j = [scaled_samples[k][j] for k in range(n_nodes)]
        poly_j = exact_lagrange_interpolate_qq(eval_nodes, vals_j, t_sym)
        w_t.append(sp.simplify(poly_j / (t_sym ** pole_order)))
    return w_t, list(eval_nodes)


@dataclass
class ApolarOverdeterminedDiagnostic:
    d: int
    m: int
    degree: int
    n_monomials: int
    catalecticant_rank: int
    waring_param_count: int
    overdetermined_excess: int
    is_strictly_overdetermined: bool
    apolar_deg_m_dim: int
    apolar_deg_m1_dim: int
    secant_tangent_rank_bound: int
    secant_codim_lower_bound: int
    verdict: str


def diagnose_apolar_scheme_overdeterminedness(
    d: int, m: int, form: str = "euclidean"
) -> ApolarOverdeterminedDiagnostic:
    """
    诚实诊断 (d, m) 算例的 apolar 概形与固定阶次 Jet 提升超定性：
    - 精确计算中间催化矩阵秩 r_cat = rank_QQ(Cat_m(Q_d^m))；
    - 精确计算 apolar 理想在 m 次与 m+1 次的维数 dim (Q_d^m)^perp_m 与 dim (Q_d^m)^perp_{m+1}；
    - 核算参数维度 d * r_cat 与单项式维数 C(2m+d-1, d-1) 的严格超定余量；
    - 给出诚实的数学结论，不伪装存在固定极点阶次提升。
    """
    xs, expr = build_quadric_power_poly(d, m, form=form)
    D = 2 * m
    n_mon = math.comb(D + d - 1, d - 1)
    r_cat, _ = exact_catalecticant_rank(expr, xs, D, k=m)

    # 计算 Cat_{m+1}: S^{m+1} V* -> S^{m-1} V 的精确秩
    dim_sm = math.comb(m + d - 1, d - 1)
    dim_sm1 = math.comb(m + 1 + d - 1, d - 1)
    r_cat_m1, _ = exact_catalecticant_rank(expr, xs, D, k=m + 1)

    apolar_m_dim = dim_sm - r_cat
    apolar_m1_dim = dim_sm1 - r_cat_m1

    n_param = d * r_cat
    excess = n_mon - n_param
    strictly_over = excess > 0

    # r_cat 项 Veronese 割线簇的切空间维数至多为 min(n_mon, d * r_cat)
    tangent_bound = min(n_mon, n_param)
    codim_lb = max(0, n_mon - tangent_bound)

    if strictly_over:
        verdict = (
            f"({d},{m}) 严格超定（方程数 {n_mon} > 参数数 {n_param}，超定余量 +{excess}，"
            f"切空间余维 >= {codim_lb}）。(Q_{d}^{m})^perp 在 {m} 次维数为 {apolar_m_dim}、"
            f"{m+1} 次维数为 {apolar_m1_dim}，不能使用固定极点阶次 Jet 提升，"
            f"必须先做 apolar 概形存在性与可平滑性检验。"
        )
    else:
        verdict = (
            f"({d},{m}) 非超定（方程数 {n_mon} <= 参数数 {n_param}，余量 {excess:+d}），"
            f"可通过低阶 O(t)/O(t^2) 符号边界秩认证与精确 t-插值构造证书。"
        )

    return ApolarOverdeterminedDiagnostic(
        d=d,
        m=m,
        degree=D,
        n_monomials=n_mon,
        catalecticant_rank=r_cat,
        waring_param_count=n_param,
        overdetermined_excess=excess,
        is_strictly_overdetermined=strictly_over,
        apolar_deg_m_dim=apolar_m_dim,
        apolar_deg_m1_dim=apolar_m1_dim,
        secant_tangent_rank_bound=tangent_bound,
        secant_codim_lower_bound=codim_lb,
        verdict=verdict,
    )


# =============================================================================
# 5. 预构造的精确有理 Q[t] O(t^2) 边界秩证书族与分级 Veronese 系统构造器
# =============================================================================

def construct_exact_q_border_family_3_2(
    t_sym: sp.Symbol,
) -> Tuple[Tuple[sp.Symbol, ...], sp.Expr, List[sp.Expr], List[sp.Expr], int]:
    """
    (3,2): Q_3^2 = (2*x1*x2 + x3^2)^2 的精确 Q[t] 6 项 O(t^2) 边界秩证书。
    线性型与权重均在 Q[t] 上，pole_order = 4，精确匹配 t^0 且主残差为 O(t^2)。
    """
    xs, target = build_quadric_power_poly(3, 2, form="split")
    x1, x2, x3 = xs
    linear_forms = [
        x1,
        x1 + 4 * t_sym ** 2 * x2,
        x1 + t_sym * x3 + t_sym ** 2 * x2,
        x1 - t_sym * x3 + t_sym ** 2 * x2,
        x1 + 2 * t_sym * x3 + 2 * t_sym ** 2 * x2,
        x1 - 2 * t_sym * x3 + 2 * t_sym ** 2 * x2,
    ]
    weights = [
        sp.Rational(5, 24) / t_sym ** 4,
        sp.Rational(1, 24) / t_sym ** 4,
        sp.Rational(-1, 6) / t_sym ** 4,
        sp.Rational(-1, 6) / t_sym ** 4,
        sp.Rational(1, 24) / t_sym ** 4,
        sp.Rational(1, 24) / t_sym ** 4,
    ]
    return xs, target, weights, linear_forms, 4


def construct_exact_q_border_family_4_2(
    t_sym: sp.Symbol,
) -> Tuple[Tuple[sp.Symbol, ...], sp.Expr, List[sp.Expr], List[sp.Expr], int]:
    """
    (4,2): Q_4^2 = (2*x1*x2 + 2*x3*x4)^2 的精确 Q[t] 10 项 O(t^2) 边界秩证书。
    """
    xs, target = build_quadric_power_poly(4, 2, form="split")
    x1, x2, x3, x4 = xs
    linear_forms = [
        x1,
        x1 + 2 * t_sym ** 2 * x2,
        x1 + t_sym * (x3 + x4) + t_sym ** 2 * x2,
        x1 - t_sym * (x3 + x4) + t_sym ** 2 * x2,
        x1 + t_sym * (x3 - x4),
        x1 - t_sym * (x3 - x4),
        x1 + t_sym * x3 + sp.Rational(1, 2) * t_sym ** 2 * x2,
        x1 - t_sym * x3 + sp.Rational(1, 2) * t_sym ** 2 * x2,
        x1 + t_sym * x4 + sp.Rational(1, 2) * t_sym ** 2 * x2,
        x1 - t_sym * x4 + sp.Rational(1, 2) * t_sym ** 2 * x2,
    ]
    weights = [
        sp.Rational(1, 2) / t_sym ** 4,
        sp.Rational(1, 6) / t_sym ** 4,
        sp.Rational(1, 6) / t_sym ** 4,
        sp.Rational(1, 6) / t_sym ** 4,
        sp.Rational(1, 6) / t_sym ** 4,
        sp.Rational(1, 6) / t_sym ** 4,
        sp.Rational(-1, 3) / t_sym ** 4,
        sp.Rational(-1, 3) / t_sym ** 4,
        sp.Rational(-1, 3) / t_sym ** 4,
        sp.Rational(-1, 3) / t_sym ** 4,
    ]
    return xs, target, weights, linear_forms, 4


def build_veronese_matrix_float64(
    points: np.ndarray, degree: int
) -> np.ndarray:
    """
    在单项式基下构造 Veronese / Waring 线性系统矩阵 A_mono，
    元素为 A_{alpha, j} = multinomial(alpha) * prod_i points[j, i]^{alpha_i}。
    形状为 (C(degree+d-1, d-1), r)。
    """
    r, d = points.shape
    mons = generate_monomials(d, degree)
    n_mon = len(mons)
    A = np.empty((n_mon, r), dtype=np.float64)
    for row_idx, alpha in enumerate(mons):
        c = float(multinomial_coeff(alpha))
        col_prod = np.full(r, c, dtype=np.float64)
        for i in range(d):
            if alpha[i] > 0:
                col_prod *= points[:, i] ** alpha[i]
        A[row_idx, :] = col_prod
    return A
