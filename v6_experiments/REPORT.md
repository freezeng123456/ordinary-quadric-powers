# ordinary-quadric-powers — 原 $\mathbb{Q}[t]$ 证书逐例核对与坏素数误判复核报告

## 1. 复核范围与冻结约束

- **算法与门槛冻结**：未修改 `v6_experiments/improved_algo.py`、`v5_experiments/` 及仓库根目录原有代码；完整保留 `benchmark.py` 原有 89 项冻结断言与 9 项既有审计门槛，并新增 4 项**原 $\mathbb{Q}[t]$ 证书逐例恒等式/缺项核查与坏素数误判测试**，全部写入 `v6_experiments/results.json`。
- **运行环境**：单线程 BLAS（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1`），冻结基准耗时 `0.1206s`，全部 13 项审计耗时 `0.8990s`。
- **总体通过情况**：冻结 `v6.1` 门槛 **89 / 89** 通过；原问题与基线审计 **9 / 13** 通过（4 项失败）。

## 2. 原 $\mathbb{Q}[t]$ 边界秩证书逐例恒等式与缺项核对

针对目标公式 $\underline{R}_{\mathrm{sym}}(Q^m) = \binom{d+m-1}{m}$，逐例核对 5 组标准参数对 $(3,3), (3,4), (4,4), (4,5), (5,5)$ 的 $\mathbb{Q}[t]$ 显式证书恒等式 $t^{-P}\sum_{j=1}^{r} w_j L_j(t)^{2m} = Q^m + O(t)$、实际项数与缺项情况：

| 算例 $(d, m)$ | 目标边界秩 $\binom{d+m-1}{m}$ | `v5.1` 恒等式核对 | `v5.1` 实际项数 / 互异线性型 | `v5.1` 是否匹配目标秩 | `v6.1` 证书状态 | 缺项与差距说明 |
| --- | ---: | --- | --- | --- | --- | --- |
| `(3, 3)` | `10` | 通过（极点阶 6，负幂全消，$t^0$ 精确匹配，余项 $O(t^2)$） | `16` / `16` | **否（`16 > 10`）** | **缺失** | `v5.1` 恒等式成立但使用 16 项而非目标秩 10；`v6.1` 无证书构造 |
| `(3, 4)` | `15` | 通过（极点阶 8，负幂全消，$t^0$ 精确匹配，余项 $O(t^2)$） | `25` / `25` | **否（`25 > 15`）** | **缺失** | `v5.1` 恒等式成立但使用 25 项而非目标秩 15；`v6.1` 无证书构造 |
| `(4, 4)` | `35` | 缺失 | — | **否** | **缺失** | `v5.1` 与 `v6.1` 均无 $\mathbb{Q}[t]$ 证书 |
| `(4, 5)` | `56` | 缺失 | — | **否** | **缺失** | `v5.1` 与 `v6.1` 均无 $\mathbb{Q}[t]$ 证书 |
| `(5, 5)` | `126` | 缺失 | — | **否** | **缺失** | `v5.1` 与 `v6.1` 均无 $\mathbb{Q}[t]$ 证书 |

- **总结**：`v6.1` 仅实现了双曲二次型的轨道约化（5/5 组压缩比 `13.0–295.17×`）与有理线性求解器，**5/5 组均缺少显式 $\mathbb{Q}[t]$ 证书**；`v5.1` 虽在 `(3,3)` 与 `(3,4)` 上给出了恒等式严格成立的 $\mathbb{Q}[t]$ 展开，但因正负配对拆项导致实际项数分别为 `16`（目标 `10`）与 `25`（目标 `15`），均未给出达到目标边界秩 $\binom{d+m-1}{m}$ 的紧证书，因此 5 组严格匹配目标秩的证书通过率为 **0 / 5**（`qt_cert_per_case_rank_audit` 失败）。

## 3. 坏素数误判测试（`v6.1` `HybridCertificateEngine`）

`HybridCertificateEngine` 默认使用 `inconsistency_confirm_primes = 3` 与素数序列 `1000000009, 1000000021, 1000000033, 1000000087, ...`。逐项测试 4 类坏素数场景：

| 测试场景 | 真实 $\mathbb{Q}$ 性质（`sympy_lu` 核对） | 坏素数构造 | `v6.1` 返回状态 | 是否误判 | 原因说明 |
| --- | --- | --- | --- | --- | --- |
| `default_3_bad_primes_consistent` | **严格满秩有唯一解**（`sympy_lu` 精确求解） | $A=\mathrm{diag}(p_1 p_2 p_3, 1), b=[1,1]$，命中默认前 3 个素数 `1000000009, 1000000021, 1000000033` | `INCONSISTENT`（`certified=False`, `rank=1`） | **是（假不可解误判）** | 连续 3 个坏素数降秩且模 $p$ 无解，触发 `inconsistent_at_rmax >= 3` 提前中止，未进入第 4 个好素数 |
| `custom_3_bad_primes_consistent` | **严格满秩良态有唯一解**（$\kappa=1001$，`sympy_lu` 精确求解） | $A=\mathrm{diag}(7\cdot 11\cdot 13, 1), b=[1,1]$，传入 `primes=[7,11,13,17,19,23]` | `NUMERICAL_FALSE_POSITIVE`（`certified=False`, `rank=1`） | **是（假数值误报）** | 同上，因前 3 个坏素数降秩无解且数值残差为 0，将完全可解的良态有理方程误判为 `NUMERICAL_FALSE_POSITIVE` |
| `default_2_bad_primes_consistent` | **严格满秩有唯一解** | $A=\mathrm{diag}(p_1 p_2, 1), b=[1,1]$，命中默认前 2 个素数 | `CERTIFIED`（`exact=True`, `bad_primes_skipped=2`） | 否（成功恢复） | 坏素数个数 `< 3`，第 3 个好素数触发 CRT 重置并精确求解 |
| `default_3_bad_primes_inconsistent_no_fp` | **$\mathbb{Q}$ 上严格无解**，但模 $p_1,p_2,p_3$ 均一致 | $A=[[1,0],[1,0],[0,1]], b=[1, 1+p_1 p_2 p_3, 2]$ | `INCONSISTENT`（`certified=False`） | 否（0 假一致） | 模 $p_1,p_2,p_3$ 得到的候选解被精确残差校验拦截（`max_res = p_1 p_2 p_3`），随后在后续素数确认为无解 |

## 4. 全部 13 项审计检查明细

| 检查项 | 类别 | 门槛 | 实测结果 | 状态 |
| --- | --- | --- | --- | --- |
| `load_v6` | env | loads | True | 通过 |
| `load_v5` | env | loads | True | 通过 |
| `orig_v5_qt_3_3` | orig | verified | True | 通过 |
| `orig_v5_qt_3_4` | orig | verified | True | 通过 |
| `orig_v6_qt_cert_all_5` | orig | Q[t] certs (3,3)..(5,5) | 0 | **失败** |
| `orig_v6_orbits_all_5` | orig | 5/5 hyp ratio>1 | 5/5 (`13.0–295.17×`) | 通过 |
| `cmp_v6_exact_rate` | solver | ==1.0 | 1.0 (`v6=3, sympy=3, v5=0, np=0`) | 通过 |
| `cmp_1e14_zero_fp` | trap | ==0 FP | 0 (`np=2`) | 通过 |
| `qt_cert_per_case_rank_audit` | orig_qt_cert | 5/5 exact-rank Q[t] certs | 0/5 | **失败** |
| `bad_prime_false_inconsistency_default` | bad_prime | certified & exact on consistent `det=p1*p2*p3` | `INCONSISTENT` | **失败** |
| `bad_prime_false_nfp_custom` | bad_prime | certified & exact on consistent `det=1001` | `NUMERICAL_FALSE_POSITIVE` | **失败** |
| `bad_prime_2bad_recovery_and_0fp` | bad_prime | recovers on 2 bad primes & 0 FP on mod-`p1p2p3` trap | True | 通过 |
| `runtime` | perf | <6.0s | `0.8990s` | 通过 |

## 5. 原始数据索引

- 完整结构化对比数据与全部 89 项冻结断言记录见同目录 `results.json`（字段：`original_baseline_audit.original_problem_alignment.qt_cert_per_case`、`original_baseline_audit.comparisons.bad_prime_misjudgment`、`verification_summary`）。
- 审计脚本见同目录 `original_baseline_audit.py`，主验收入口见 `benchmark.py`。
