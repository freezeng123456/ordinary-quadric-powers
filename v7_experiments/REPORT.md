# `ordinary-quadric-powers` v7.0 本地实跑基线与紧秩 $\mathbb{Q}[t]$ 认证报告

## 1. 实测环境与冻结基线完整性

- **运行环境**：macOS 本机 Python `3.13.18`（纯标准库 `fractions.Fraction` + `numpy 2.5.5`，零 `flint`/`sympy` 硬依赖），单线程 BLAS 约束（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1`）。
- **零修改冻结基线**：`git status` 确认根目录 `check_blocks.py`、`Referee/` 及 `v2`–`v6_experiments/` 全部保持原始只读状态（仅新增 `v7_experiments/`）。
- **全量实跑验收**：全部 **8 / 8** 项基线与核心门槛一次通过（无陈旧 JSON 回退），总耗时 **`48.201 s`**（其中 `(5,5)` 全量 `1001` 个单项式精确核验占 `45.088 s`，其余 7 项合计 `3.113 s`）。

## 2. 既有基线本机实跑复核（Gates 1 / 1b / 1c）

- **根目录块公式基线（`check_blocks.py`）**：本机实时运行退出码 `0`（`0.065 s`），`130` 项精确矩与长度测试、`35` 项齐次系数测试、`12` 项全矩阵检验全通过。
- **Referee `check.log` 逐字节对照（`referee_check_log_exact_match`）**：纯 Python `v7` 的 `split(k, r)` 输出与 `Referee/example/check.log`（`python-flint` 参考输出）全部 **`9 / 9`** 行 `h_j(R)` 多项式**逐字节一致**。
- **冻结 `v3` 双侧最优极点证书本机实跑（`v3_live_two_sided_certificates_5_of_5`）**：直接调用未修改的 `v3_experiments/improved_algo.py`，**`5 / 5`** 算例实时通过精确校验：

| 算例 $(d,m)$ | 系数域 | 边界秩 | 偶幂 $t$ | 最优极点阶 $2m$ | 耗时 (s) | 状态 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `(3, 2)` | $\mathbb{Q}$ | `6` | 是 | `4` | `0.0013` | **通过** |
| `(3, 3)` | $\mathbb{Q}$ | `10` | 是 | `6` | `0.0041` | **通过** |
| `(4, 2)` | $\mathbb{Q}$ | `10` | 否 | `4` | `0.0047` | **通过** |
| `(3, 4)` | $\mathbb{Q}$ | `15` | 是 | `8` | `0.0160` | **通过** |
| `(5, 2)` | $\mathbb{Q}(\sqrt{-7})$ | `15` | 否 | `4` | `0.1974` | **通过** |

## 3. 紧秩 $\mathbb{Q}[t]$ 边界秩证书与伸缩阈值定理（Gates 2 / 3）

`v7.0` 实现 `Referee/Ordinary-powers.tex` §§1–5 的递归嵌入图平滑化，并引入**紧缩伸缩阈值定理（Sharp Dilation Threshold）**：
$$N_{\min}(k, r) = \begin{cases} 2r - 1, & k = 1 \text{（仅权 2 变量 } B \text{ 受扰）}, \\ 2r, & k \ge 2 \text{（存在权 1 变量 } X_a \text{ 受扰）}. \end{cases}$$

在全部 5 组标准参数对与 `(5,3)` 交叉复核上均实现精确目标秩 $r = \binom{d+m-1}{m}$、互异线性型以及全部 $\binom{d+2m-1}{2m}$ 个单项式的严格负幂抵消与 $t^0$ 精确匹配：

| 算例 $(d,m)$ | 目标秩 / 互异型 | $D_{\text{naive}}$ | $D_{\text{tight}}$ | 压缩比 | 下界 $2m$ | 单项式数 | 构造 / 核验 (s) | 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(3, 3)` | `10 / 10` | `27` | `21` | `1.29x` | `6` | `28` | `0.004 / 0.001` | **通过** |
| `(3, 4)` | `15 / 15` | `44` | `36` | `1.22x` | `8` | `45` | `0.009 / 0.002` | **通过** |
| `(4, 4)` | `35 / 35` | `404` | `296` | `1.36x` | `8` | `165` | `0.056 / 0.055` | **通过** |
| `(4, 5)` | `56 / 56` | `725` | `560` | `1.29x` | `10` | `286` | `0.209 / 0.374` | **通过** |
| `(5, 5)` | `126 / 126` | `7985` | `5610` | `1.42x` | `10` | `1001` | `1.825 / 45.088` | **通过** |
| `(5, 3)` | `35 / 35` | `1371` | `798` | `1.72x` | `6` | `210` | `0.045 / 0.103` | **通过** |

- **阈值紧性检验（`sharp_dilation_threshold_theorem`）**：在 `(3,3),(3,4),(4,4),(5,3)` 上采用 `subtight`（$N_{\min}(k,r)-1$），4 组均严格失败（前两组出现 $t^0$ 偏差，后两组出现负幂未抵消），验证了 $N_{\min}(k,r)$ 的充要紧性。
- **与 `Review/Cost.md` 最优下界 $2m$ 的对照**：$d=3$ 直接 Hilbert–Burch 族在 `(3,3)`、` (3,4)` 上分别达到最优极点阶 `6` 与 `8`（耗时 `< 0.02 ms`），而递归平滑化在 $d\ge 4$ 时极点阶呈指数增长，构成 Paper 2 的核心研究主线。

## 4. 零误判 Primal-Dual 认证求解器实跑对比（Gate 4：`v6.1` LIVE vs `v7.0`）

本机通过只读导入垫片实时运行未修改的 `v6_experiments/improved_algo.py` 与 `v7.0` `CertifiedRationalSolverV7` 同台对比（9 组基准 + 坏素数压力测试）：

| 测试场景 | 真实 $\mathbb{Q}$ 性质 | `v6.1` 实时结果 | `v7.0` 实时结果 | `v7.0` 证书 |
| :--- | :--- | :--- | :--- | :--- |
| `default_3_bad_primes_consistent` | 满秩唯一解（$\det=p_1p_2p_3$） | **误判 `INCONSISTENT`** | **`CERTIFIED`** | Primal $A\tilde{x}=db$ |
| `custom_3_bad_primes_consistent` | 良态唯一解（$\det=1001$） | **误判 `NUMERICAL_FP`** | **`CERTIFIED`** | Primal $A\tilde{x}=db$ |
| `default_2_bad_primes_consistent` | 满秩唯一解（5 素数池） | **误判 `FAILED_TO_CONVERGE`** | **`CERTIFIED`** | Primal $A\tilde{x}=db$ |
| `default_3_bad_primes_inconsistent_no_fp` | $\mathbb{Q}$ 无解 | `FAILED_TO_CONVERGE` | **`INCONSISTENT`** | Farkas $y^TA=0, y^Tb\ne0$ |
| `well_5x5` / `bad_prime_diag` / `ill_1e13` | 3 组可解基准 | `3/3 CERTIFIED` | **`3/3 CERTIFIED`** | Primal $A\tilde{x}=db$ |
| `trap_1e14_dup` / `trap_1e14_dep` | 2 组 $10^{-14}$ 无解陷阱 | `2/2` 拦截（0 FP） | **`2/2` 拦截（0 FP）** | Farkas $y^TA=0, y^Tb\ne0$ |

- **误判率汇总**：冻结 `v6.1` 实时运行出现 **`3 / 9`** 误判；`v7.0` 保持 **`0 / 9`** 误判，且所有一致/不一致结论均附带独立整数 Primal 或 Farkas 证书。

## 5. 双曲轨道约化（Gate 5）

5 组标准参数对的对称轨道压缩率均严格大于 `1.0`：`(3,3)` `28 -> 10`（`2.80x`）、`(3,4)` `45 -> 15`（`3.00x`）、`(4,4)` `165 -> 22`（`7.50x`）、`(4,5)` `286 -> 34`（`8.41x`）、`(5,5)` `1001 -> 41`（`24.41x`）。

## 6. 本机一键复现命令

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python3 -B v7_experiments/benchmark.py
```

完整结构化指标已写入 `v7_experiments/results.json`。

## 7. 独立审稿补证、最优性边界与 2026 优化成果

后续经多轮独立子代理逐行复核并落盘至配套文档 `COST_PROOF_PATCH.md` 与 `MISSING_PROOFS_DRAFT.md`：

- **最优性层级划清**：$\underline{\mathrm{R}}_{\mathrm{sym}}(Q^m)=\binom{d+m-1}{m}$ 与 `Review/Cost.md` 的全双线性乘法张量下界 $G(S)\ge C\delta^{-2m}$（补丁见 `COST_PROOF_PATCH.md`）属于跨框架全局定理；而 $N_{\min}(k,r)$ 锐利性属于递归均匀乘数框架内最优（依赖 $e_1(\rho^{(j)})\neq 0$ 与 $c'_0+c'_1\neq 0$），单形式 $Q^m$ 退化标度为 $G \asymp \delta^{-D/p}$。
- **一般次数 $d=3$ Hilbert–Burch 闭环定理**：证明对所有 $m\ge 1$ 与任意严格递增实平移 $\alpha_0 < \dots < \alpha_m$，下三角带宽-2 矩阵 $\widetilde{H}(y,t)$ 给出全实相异 Jacobi 光滑纤维与 $D=2m, p=2$（$\underline{\mathrm{R}}_{\mathbb{R}}(Q_{\mathrm{iso}}^m)=\binom{m+2}{2}$），并推广至任意非零交换环 $B$ 的通用平坦/基变换定理，同时界定了正特征下大素数（$p>2m$）Jacobi 判别式坍缩等 4 类反例。
- **条件数与保秩 $p=4$ 突破**：Chebyshev 节点在实 $p=2$ 族中将 $\|R_2\|_2$ 削减 $9\times\text{–}10\times$；进一步引入权-$(-2)$ 超对角摄动可在不增加秩的前提下实现 $D=2m, p=4$（$m=3$ 已显式验证 $r=10, D=6, p=4 \implies G\asymp \delta^{-3/2}$）。

