# 08 `ordinary-quadric-powers` v5.1 实测报告

## 运行环境
- 独立虚拟环境：`$GEMINI_WORKSPACE_DIR/v5_venv`（Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, SymPy 1.14.0, mpmath 1.3.0）
- 单线程 BLAS 约束下运行，总耗时：`0.132 s`（实测数据见 `results.json`）

## 红队测试（`red_team_v5`）
- **Borel 权重过滤（`borel_weight_filter_3_3`）**：28 个单项式中精确筛出 `4` 个权 6 单项式。
- **二阶障碍检验（`ob2_check`）**：正确检出障碍（`obstructed = true`，`cokernel_dim = 1`，`ob2_pairing = "1"`）。

## 基准测试（`benchmarks`）
- **符号证书核验**：
  - `cert_3_3`：`16` 项，极点阶 `6`，负幂精确抵消（`neg_cancelled = true`），$t^0$ 精确（`t0_exact = true`），最小残差阶 `2`，`verified = true`。
  - `cert_3_4`：`25` 项，极点阶 `8`，负幂精确抵消（`neg_cancelled = true`），$t^0$ 精确（`t0_exact = true`），最小残差阶 `2`，`verified = true`。
- **差商预条件 RRQR（`divided_diff_rrqr`）**：
  - 原始条件数 `kappa_raw = 3.52e+13`，预条件后 `kappa_preconditioned = 1.2087`（条件数压缩倍数 `2.91e+13`），相对残差 `1.51e-14`。
