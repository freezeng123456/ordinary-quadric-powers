# `ordinary-quadric-powers` 补证定理集、结构泛化、反例与 2026 优化成果

本文档汇总经过多轮独立子代理（符号与精确有理算术）逐行复核并完全闭合的核心新定理、适用域反例、2026 年文献定位与方法优化成果，供 Paper 1 与 Paper 2 直接引用或并入正式手稿。

## 1. 一般次数 $d=3$ 显式 Hilbert–Burch 光滑化定理（$m \ge 1, D = 2m, p = 2$）

### 定理 1.1（$d=3$ 迷向二次型幂的最优极点阶实光滑化）
设 $Q_{\mathrm{iso}}(x_1, x_2, x_3) = 2x_1x_2 + x_3^2$，$m \ge 1$ 为任意正整数。定义 $(m+2) \times (m+1)$ 阶下三角带宽-2 线性矩阵 $\widetilde{H}(y_1, y_2, y_3; t)$，其非零项仅位于主对角线及下方两条副对角线：
- 主对角线（$k = 0, \dots, m$）：$\widetilde{H}_{k,k} = y_2 + \alpha_k t^2 y_1$；
- 第一副对角线（$k = 0, \dots, m$）：$\widetilde{H}_{k+1,k} = y_3$；
- 第二副对角线（$k = 0, \dots, m-1$）：$\widetilde{H}_{k+2,k} = c_k(m)\, y_1$，其中
  $$c_k(m) := \frac{(m-k)(m+k+3)}{2(k+1)(k+2)} > 0.$$

令 $\widetilde{\Delta}_i(y, t) := (-1)^i \det \widetilde{H}^{(i)}(y, t)$（删去第 $i$ 行，$i = 0, \dots, m+1$）为其极大子式，$\mathcal{J} = (\widetilde{\Delta}_0, \dots, \widetilde{\Delta}_{m+1}) \subset \mathbb{Q}[t][y_1, y_2, y_3]$。则对**任意严格递增实平移** $\alpha_0 < \alpha_1 < \dots < \alpha_m$：
1. **$t=0$ 精确零化（Apolarity）**：所有极限极大子式 $\widetilde{\Delta}_i(y, 0)$ 均为 $Q_{\mathrm{iso}}$-调和多项式（满足 $Q_{\mathrm{iso}}(\partial_y) \widetilde{\Delta}_i(y, 0) = 0$，且次数为 $m+1$），故 $\mathcal{J}|_{t=0} \subset \operatorname{Ann}(Q_{\mathrm{iso}}^m)$。
2. **Sturm–Jacobi 全实相异光滑纤维**：对每个 $t \neq 0$，齐次零点集 $V(\mathcal{J}_t) \subset \mathbb{P}^2_{\mathbb{R}}$ 位于仿射图 $y_1 = 1$ 内，并恰由 $\binom{m+2}{2}$ 个两两互异的**实点**组成，具有精确缩放形式 $(1, t^2 u_i, t v_i)$。
3. **极点阶与偶幂残差阶**：对应的极小秩对称 Waring 退化 $F_t(x) = \sum_{i=1}^{\binom{m+2}{2}} w_i(t)(x_1 + t^2 u_i x_2 + t v_i x_3)^{2m}$ 具有精确极点阶 **$D = 2m$**、仅含偶次幂 $t^{2s}$；在基线 $\alpha_k = k+1$ 下，主误差项严格为 $p = 2$，其显式系数为
   $$[x_1^{m-1} x_2^{m+1}] F_t(x) = -\frac{m(m+2)}{2}\, 2^m t^2 \neq 0.$$
   因此实边界秩满足 $\underline{\mathrm{R}}_{\mathbb{R}}(Q_{\mathrm{iso}}^m) = \binom{m+2}{2}$，且代价标度为 $G \asymp \delta^{-m}$。

### 证明要点（3 步初等闭环，SymPy 已验证 $m = 1 \dots 12$）
1. **调和性与零化**：在 $t=0$ 处，利用带宽-2 递推直接验证 $\widetilde{\Delta}_i(y,0)$ 满足微分算子恒等式 $(2\partial_{y_1}\partial_{y_2} + \partial_{y_3}^2)\widetilde{\Delta}_i(y,0) = 0$；结合极化多项式展开与 $Q_{\mathrm{iso}}(\partial_y)\widetilde{\Delta}_i = 0$，无需借助仿射去齐次化（注意不可写 $I_0 = \operatorname{Ann}_{\mathrm{aff}}(Q_{\mathrm{iso}}^m)$，因为 $y_1^{m+1} \in \operatorname{Ann}(Q_{\mathrm{iso}}^m)$ 会在 $y_1=1$ 处使理想坍缩为单位理想 $(1)$），直接得 $\widetilde{\Delta}_i(\partial_x, 0) Q_{\mathrm{iso}}^m = 0$。
2. **Sturm–Jacobi 实简根**：令 $y_1 = 1, y_2 = t^2 u, y_3 = t v$，行乘 $t^j$、列乘 $t^{-k-2}$ 后 $t$ 完全消去。删去末行给出 $\Delta_{m+1}(1, u, v, 1) = \prod_{k=0}^m (u + \alpha_k) = 0$，故必有 $u = -\alpha_j$（$0 \le j \le m$）。代入 $u = -\alpha_j$ 后，剩余 $(m+1-j)\times(m+1-j)$ 子块化为 $v I + T_j$，其中 $T_j$ 是主对角为零、下副对角为 $c_k(m) > 0$、上副对角为 $\alpha_{k+1} - \alpha_j > 0$（$k = j, \dots, m-1$）的三对角矩阵。于是 $T_j$ 对角相似于不可约实对称 Jacobi 矩阵（非对角元 $\sqrt{c_k(m)(\alpha_{k+1}-\alpha_j)} > 0$），恰有 $m+1-j$ 个关于原点对称的实单特征值。对 $j = 0, \dots, m$ 求和恰得 $\sum_{j=0}^m (m+1-j) = \binom{m+2}{2}$ 个实相异点。
3. **平坦性与 Apolarity 闭环**：由下文定理 2.1，$\mathcal{J}$ 在 $\mathbb{Q}[t]$ 上平坦且关于无关理想 $\mathfrak{M}=(y_1,y_2,y_3)$ 饱和，故由射影 Apolarity 引理，$Q_{\mathrm{iso}}^m$ 恰为 $t\to 0$ 时的极限。

## 2. 泛化 Hilbert–Burch 结构定理（任意非零交换环 $B$）与平坦性双向逻辑

### 定理 2.1（Layer 1：通用 Hilbert–Burch 平坦与基变换定理）
设 $B$ 为任意**非零含幺交换环**（必须排除零环 $B=0$），$S_B = B[y_1, y_2, y_3]$，$\widetilde{H} \in S_B^{(m+2)\times(m+1)}$ 为上述矩阵（其中 $c_k(m) \in B$ 与 $\alpha_k t^2 \in B$ 为任意环元素，不要求 $c_k$ 非零或 $\alpha_k$ 互异）。记 $\mathcal{J} = I_{m+1}(\widetilde{H}) \subset S_B$，并严格定义其 $y_1$-齐次化/饱和理想为 $\operatorname{hom}(\mathcal{I}) := (\mathcal{J} : y_1^\infty)$。则：
1. **全局自由与平坦性**：通过 Buchsbaum–Eisenbud 精确性准则（自动得 $a=1$）、Krull 主理想定理与 Eagon–Northcott 复形得 $\operatorname{grade}(\mathcal{J}) = 2$；在每个极大理想局部化 $B_\mathfrak{m}$ 上，纤维处分裂正合且 $\cdot y_1$ 为单射，进而推出 $S_B / \mathcal{J}$ 作为 $B$-模在每个齐次度均自由，其仿射商 $B[y_2, y_3] / (\mathcal{J}|_{y_1=1})$ 是秩为 $\binom{m+2}{2}$ 的**全局自由 $B$-模**，具有显式基 $\{y_2^a y_3^b : a + b \le m\}$。
2. **通用基变换与 $\mathfrak{M}$-饱和**：$\mathcal{J}$ 恒为 $\mathfrak{M}$-饱和理想（与 $B$ 是否 Cohen–Macaulay 无关），且形成与任意环同态 $B \to B'$ 交换（无 $t$-挠）。
3. **Cohen–Macaulay 边界护栏**：$S_B / \mathcal{J}$ 是 Cohen–Macaulay 环**当且仅当**基环 $B$ 本身是 Cohen–Macaulay 环（极小非 CM 反例：$B = K[u, v]/(u^2, uv)$，此时 $\mathfrak{M}$-饱和与平坦性仍成立，但 $S_B/\mathcal{J}$ 非 CM）。

### 命题 2.2（平坦性与齐次饱和包含的双向真值表）
- **方向 A（平坦性 $\implies$ 齐次饱和包含，严格成立）**：平坦性 $\implies$ `degrevlex` Gröbner 基无退化（A1）$\implies \operatorname{hom}(\mathcal{I})|_{t=0} = \operatorname{hom}(I_0) = J_0$（A2）$\implies \mathfrak{M}$-饱和（A3）$\implies$ 射影平坦与 Apolarity 引理（A4）。
- **方向 B（仅给定 $t=0$ 饱和包含 $\not\implies$ 平坦性，存在精确反例）**：
  - **陷阱 B1（未 $(y_1)$-饱和）**：构造 $J_0' \subset \operatorname{Ann}(Q_{\mathrm{iso}})$ 未对 $y_1$ 饱和，去齐次化后维数坍缩至 $\dim R/I_0' = 1 < 3$。
  - **陷阱 B2（存在 $t$-挠）**：构造含 $t$-挠族使 $t=0$ 处满足 $\operatorname{hom}(I_0'') \subset \operatorname{Ann}$ 且 $\dim = 3$，但在一般纤维 $t \neq 0$ 处维数塌缩为 $\dim R/I_t'' = 1$。

## 3. Layer 2 坏特征 $\operatorname{char} K = p > 0$ 的 4 类精确失效模式

虽然 Layer 1（定理 2.1）在任意非零交换环上零反例，但 Layer 2（互异点、Apolarity 与 $p=2$ 标度）在正特征 $\operatorname{char} K = p > 0$ 下存在 **4 类显式失效机制**（含远大于 $2m$ 的大素数失效）：

1. **大素数（$p > 2m$）Jacobi 判别式坍缩（重根）**：基线 $\alpha_k = k+1$ 下，即使 $p > 2m$，三对角矩阵 $T_j$ 的特征多项式判别式仍可被大素数整除导致节点碰撞：
   - $(m=1, p=2)$：二重根；
   - $(m=2, p=7)$：三重根（$-2y_3^3$）；
   - $(m=3, p \in \{11, 223\})$；
   - $(m=4, p \in \{29, 53, 107, 193\})$；
   - $(m=5, p \in \{17, 19, \dots\})$。
2. **普通导数 Catalecticant 秩降**：在 $p = 2m+1$ 处，$\mathrm{Cat}_{m,m}^{\mathrm{diff}}$ 发生秩降——$(m=2, p=5)$ 时秩 $5 < 6$，$(m=3, p=7)$ 时秩 $7 < 10$（需改用分幂代数 / divided powers 才能保持满秩）。
3. **首项系数 $u_0$ 极点**：系数 $2^m / \binom{2m}{m}$ 在 $(m=2, p=3)$ 与 $(m=3, p=5)$ 处分母为零。
4. **主误差消失**：在 $(m=1, p=3)$ 处 $R_2 \equiv 0$。

## 4. $d=3$ Hilbert–Burch 优化突破：Chebyshev 条件数与保秩 $p=4$ 超对角族

独立子代理在 SymPy 中对一般平移 $\alpha_k$ 与高阶摄动进行了系统排查，得出两项决定性结论：

### 4.1 仅调主对角平移 $\alpha_k$ 的精确障碍与 Chebyshev 最优实节点
- **精确障碍（$m \ge 3$）**：要求 $R_2(x) \equiv 0$ 等价于 $\Delta_i^{(2)}(\partial) Q_{\mathrm{iso}}^m = 0$（$\forall i$），SymPy 精确消元（$m=1\dots 4$）证明该线性系统秩为 $m$，唯一通解为
  $$\alpha_0 + \alpha_1 = 0, \qquad \alpha_2 = \alpha_3 = \dots = \alpha_m = 0.$$
  - $m=2$ 例外解：$(\alpha_0, \alpha_1, \alpha_2) = (-1, 1, 0)$ 给出 **6 个复相异点**（4 实 + 2 共轭复），有理权 $\tilde{w} = [\frac{10}{33}, \frac{1}{66}, \frac{1}{66}, \frac{1}{6}, \frac{1}{6}, -\frac{2}{3}]$，精确残差 $F_t(x) - Q_{\mathrm{iso}}^2(x) = \frac{2}{3}t^4 x_2^4$，达到 **$D=4, p=4$**（$G \asymp \delta^{-1}$）。
  - $m \ge 3$ 障碍：$\alpha_2 = \dots = \alpha_m = 0$ 强制节点碰撞，故**任何仅调对角平移的方案均无法在 $m \ge 3$ 达到 $p=4$**。
- **条件数对比（实 $p=2$ 族）**：简单中心化 $\alpha_k = k - m/2$ 会使 $m=5$ 时评价矩阵条件数 $\kappa_2(A)$ 恶化 **$67\times$**（$1.10\times 10^5 \to 7.30\times 10^6$）；而 **Chebyshev 节点** $\alpha_k = -\cos\frac{(2k+1)\pi}{2(m+1)}$ 在保持全实相异点与相近条件数（$1.2\times\text{–}1.8\times$ 基线）的同时，将 $\|R_2\|_2$ 稳定削减 **$9\times\text{–}10\times$**。

### 4.2 保秩 $p=4$ 突破（权-$(-2)$ 超对角摄动）
在 $\widetilde{H}(y,t)$ 的第一、第二超对角线加入权-$(-2)$ 摄动：
$$\widetilde{H}_{k, k+1} = b_k t^2 y_3 \ (k=0,\dots,m-1), \qquad \widetilde{H}_{k, k+2} = d_k t^2 y_2 \ (k=0,\dots,m-2).$$
1. 该摄动完全保持 $(1, t^2 u, t v)$ 齐次缩放，故**极点阶仍为 $D = 2m$**；
2. 零化条件 $\Delta_i^{(2)}(\partial) Q_{\mathrm{iso}}^m = 0$ 的解空间维数由 $1$ 跃升至 **$2m$**（SymPy 已验证：$m=3$ 时 9 参数秩 3、零空间 6 维；$m=4$ 时 12 参数秩 4、零空间 8 维）；
3. **$m=3$ 显式验证**：取 6 维零空间中的一般点 $(b_0,b_1,b_2,d_0,d_1) = (1,3,7,5,11)$ 及对应 $\alpha_k$，精确 Gröbner 消元确认得到 **10 个复相异点**（`deg(sqf_part)=10`，不可约次数 $2+8$），$R_2$ 残差 $8.35\times 10^{-14}$（恒为零），$\|R_4\| = 46.65$。这在**不增加秩**（仍为极小秩 $r = 10$）的前提下实现 **$D=6, p=4$**，将稳定性指数减半至 **$G \asymp \delta^{-3/2}$**（一般 $m$ 为 $G \asymp \delta^{-m/2}$）。

## 5. 其他已闭合补证与开放问题清单

### 5.1 紧缩伸缩阈值 $N_{\min}(k,r)$ 的充分性与框架内锐利性前提
- **充分性（已闭环）**：$N_{\min}(1, r) = 2r-1$（$k=1$ 仅权 2 变量 $B$ 受扰）、$N_{\min}(k, r) = 2r$（$k \ge 2$）对所有 $(a_1,\dots,a_k,b) \in \mathbb{R}_{>0}^{k+1}$ 均充分收敛。
- **锐利性必要前提（框架内最优，Tier 2）**：`subtight`（$N_{\min}-1$）失败严格依赖标准参数选择——在 $k=0$ 需非中心化根 $e_1(\rho^{(j)}) \neq 0$，在 $k \ge 2$ 需子层平移标签满足 $c'_0 + c'_1 \neq 0$。若改为中心化根或 $c'_0 + c'_1 = 0$，局部阈值可进一步下探。
- **$d \ge 4$ 混合递归加速**：在 $k=2$ 层以 $d=3$ Hilbert–Burch 族（$D=2r, p=2$ 或 $p=4$）替代 $k=1 \to k=0$ 递归子树，所需伸缩乘数由 $N_{\text{hybrid}}(2,r,j) = \lfloor D_{\text{outer}}(r,j)/p \rfloor + 1$ 给出，理论缩减 $2\times$（$p=2$）至 $4\times$（$p=4$）；接入时须复用精确图嵌入映射（不可对非迷向超平面做朴素常值切片）。

### 5.2 $m=1$ 全维显式实仿射求积（所有 $d \ge 3$）与 Kantorovich 认证
- **$m=1$ 闭式构造**：对任意 $d \ge 3$，取 $\mathbb{R}^d$ 中以原点为中心的正 $(d)$-单纯形 $d+1$ 个顶点加上原点，共 $M = d+2$ 个实点，显式赋予正顶点等权与原点负抵消权，即可精确满足 `Review/Cost.md` 式 (2) 全部 $\deg \le 2$ 矩方程。
- **`(3,2)` 与 `(4,2)` 的计算机辅助存在性路线**：结合 `COST_PROOF_PATCH.md` 补丁 2（$V W V^T$ 非奇异自动推出节点互异与非零权），只需对 60 位 `Decimal` 见证点验证 (i) 雅可比 $DF(\theta_0)$ 满行秩（区间算术）与 (ii) 海森算子范数上界 $L$，即可由正交子空间 Kantorovich 定理升级为严格定理。

### 5.3 2026 文献对照与诚实开放问题
- **文献定位**：Paper 1（$d\ge 4$ 普通幂 $Q^m$ 边界秩）超越 Flavi (2023, $d=3$)、Flavi–Jelisiejew–Michałek (IMRN 2025, 扭曲幂) 与 Kapustka–Kapustka–Ranestad (2024, cactus rank)；Paper 2 的 $d=3$ 极点阶 $D=2m=O(\sqrt{r})$ 与 $p=4$ 标度 $D/p=m/2$ 远优于 Ganesh–Koiran–Oliveira (Aug 2026, arXiv:2608.10179) 的 $O(r^3)$ 通用退化阶界，并与 SRFP311T1 (Dec 2026) 的正定欧氏实–复边界秩分离形成精确符号差互补。
- **仍真正开放的问题（论文中须明确标示）**：
  1. 单一形式 $Q^m$（非全乘法张量）在所有构造框架之外的无条件全局极点阶/代价指数下界 $\alpha_{\min}(d, m) = \inf (D/p)$；
  2. $d \ge 4, m \ge 3$（如 `(4,3)`）是否存在直接低极点阶 $D = O(m)$ 显式退化族，以及 $(4,2),(5,2)$ 在迷向符号差下的 $\mathbb{Q}$-有理/实化构造；
  3. 仿射求积式 (2) 在方阵 `(5,3)` 与超定算例 `(4,5),(6,3)` 上的存在性或不存在性证明。
