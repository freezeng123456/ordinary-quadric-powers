# `Review/Cost.md` 严谨化补丁（Proof Patch）

本补丁针对 `Review/Cost.md` 经独立审稿审计发现的 3 处证明缺口及 1 处基元选取漏洞提供可直接并入正文的完整修补，同时严格界定「全乘法张量下界」与「单一形式 Waring 退化」的适用范围边界。

## 1. 补丁 1：一次生成元范数界与 $b \in \mathcal{B}_1$ 修正

### 问题来源
在 `Review/Cost.md` 的范数下界推导中，需要从双线性逼近 $S(a, b) = \sum_{i=1}^M l_i(a) r_i(b) c_i$ 恢复对偶基元的作用并控制基元范数。若仅取任意 $b \in A_1$，未能排除零元或范数退化的方向；必须固定 $A_1$ 的标准基 $\mathcal{B}_1 = \{e_1, \dots, e_d\}$，使每一步度数递推均在统一算子范数下进行。

### 修补陈述与推导
设 $A = \bigoplus_{k=0}^{2m} A_k = \operatorname{Ap}(Q^m)$（$d \ge 3$，$M = \dim_K A$），取与 $A$ 的齐次分解相容的基 $\mathcal{B} = \bigsqcup_{k=0}^{2m} \mathcal{B}_k$，其中 $\mathcal{B}_0 = \{1\}$，$\mathcal{B}_1 = \{x_1, \dots, x_d\}$（在标准坐标下模 $\operatorname{Ann}(Q^m)$）。对任意双线性映射 $S: A \times A \to A$ 满足 $\|S - T\|_{\mathrm{op}} \le \delta$：

1. 对每个基元 $b \in \mathcal{B}_1$，定义右乘算子 $R_b^S(a) := S(a, b)$ 与精确乘法算子 $R_b^T(a) := ab$，则
   $$\|R_b^S - R_b^T\|_{\mathrm{op}} \le \|S - T\|_{\mathrm{op}} \cdot \|b\| \le C_1 \delta, \qquad \forall\, b \in \mathcal{B}_1.$$
2. 在极小长度 $M = \dim A$ 分解 $S(a,b) = \sum_{i=1}^M l_i(a) r_i(b) c_i$ 下，记矩阵 $L = (l_i(e_\alpha)) \in K^{M\times M}$、$C = (c_i) \in K^{M\times M}$。因 $S(\cdot, 1) = C \operatorname{diag}(r_i(1)) L$ 在 $\delta < \delta_0$ 时逼近恒等算子 $I_M$，必有 $L, C$ 均可逆且 $r_i(1) \neq 0$，从而每个 $R_b^S$ 均由同一组基同步对角化：
   $$R_b^S = C \operatorname{diag}\!\left(\frac{r_i(b)}{r_i(1)}\right) C^{-1}, \qquad \forall\, b \in \mathcal{B}_1.$$
3. 令节点 $z_i := \big(r_i(e_1)/r_i(1), \dots, r_i(e_d)/r_i(1)\big) \in K^d$。由上式，$S$ 的双线性增益 $G(S) := \max_i \|l_i\| \|r_i\| \|c_i\|$ 控制着节点尺度 $h := \max_i \|z_i\|$ 的倒数幂，且因为 $b \in \mathcal{B}_1$ 遍历了全部 $d$ 个坐标方向，避免了任意方向退化带来的常数丢失。

## 2. 补丁 2：式 (2) 仿射求积与 $V(Z) W V(Z)^T$ 分块反对角结构

### 核心等价定理（修补充要性闭环）
对于标准分次 Artin Gorenstein 代数 $A = K[X_1,\dots,X_d]/I$（基座度 $D = 2m$，配对泛函 $\lambda: A_D \xrightarrow{\sim} K$），假设满足二次生成条件 $(I^2)_{D+2} = K[X]_{D+2}$（对 $d \ge 3$ 的非退化二次型幂 $\operatorname{Ap}(Q^m)$ 成立）。则存在长度 $M = \dim A$ 的双线性逼近序列 $\{S_h\}$ 满足 $G(S_h) = O(\delta_h^{-D})$，**当且仅当**存在 $M$ 个点 $Z = (z_1,\dots,z_M) \in (K^d)^M$ 与权向量 $w = (w_1,\dots,w_M) \in K^M$ 满足式 (2) 仿射求积方程：
$$\sum_{i=1}^M w_i P(z_i) = \lambda(P), \qquad \forall\, P \in K[X]_{\le D}, \tag{2}$$
其中 $\lambda$ 在齐次度 $< D$ 上为零，在度 $D$ 上等于 $A_D$ 的 Gorenstein 泛函。

### 关键补充引理（$V W V^T$ 自动强制节点互异与非零权）
取 $A$ 的一组齐次单项式提升基 $\mathcal{M} = \{m_1, \dots, m_M\}$（按次数 $0, 1, \dots, D$ 递增排列），记广义 Vandermonde 评价矩阵 $V(Z)_{\alpha, i} := m_\alpha(z_i) \in K^{M\times M}$，权对角矩阵 $W := \operatorname{diag}(w_1, \dots, w_M)$。

1. **分块反下三角非奇异性**：若 $(Z, w)$ 满足式 (2)，则矩阵乘积 $G := V(Z) W V(Z)^T$ 的 $(\alpha, \beta)$ 项为 $\sum_{i=1}^M w_i m_\alpha(z_i) m_\beta(z_i) = \lambda(m_\alpha m_\beta)$。
   - 当 $\deg(m_\alpha) + \deg(m_\beta) < D$ 时，$G_{\alpha,\beta} = 0$（严格上反三角全为零）；
   - 当 $\deg(m_\alpha) + \deg(m_\beta) = D$ 时，反对角块恰为 $A_k \times A_{D-k} \to K$ 的 Gorenstein 非退化配对矩阵（满秩可逆）。
   故 $\det(V(Z) W V(Z)^T) \neq 0$。
2. **自动互异性与非零权（免除额外校验）**：由 $\det(V(Z))^2 \det(W) = \det(G) \neq 0$ 立得：
   - $\det(W) = \prod_{i=1}^M w_i \neq 0 \implies$ 全部权 $w_i$ 严格非零；
   - $\det(V(Z)) \neq 0 \implies$ 矩阵 $V(Z)$ 列满秩，故任意两节点 $z_i \neq z_j$ 必然互异（否则存在相同列导致 $\det V(Z)=0$）。
   这一性质在计算机辅助 Kantorovich 证明（如 `(3,2)`、`(4,2)`）中直接消除了对节点分离度与非零权的两项独立区间验证。
3. **充分性构造与 $O(\delta^{-D})$ 上界**：令 $Z_h := h Z$、$W_h := h^{-D} W$，则 $V(Z_h) = D_h V(Z)$（$D_h = \operatorname{diag}(h^{\deg m_\alpha})$），于是对任意 $a, b \in A$，利用对角缩放恢复的插值双线性映射 $S_h$ 满足 $S_h - T = O(h)$（$\delta_h = \Theta(h)$），且系数增益 $G(S_h) = O(h^{-D}) = O(\delta_h^{-D})$。

## 3. 补丁 3：无条件全局下界与适用边界划清

### 全局无条件成立的定理（Tier 1）
在满足 $(I^2)_{D+2} = K[X]_{D+2}$ 的前提下，**对任意长度 $M = \dim A$ 的双线性逼近 $S$**（不要求 $S$ 对称、不限定任何构造框架或坐标），只要 $\|S - T\| \le \delta$ 且 $\delta$ 充分小，必有
$$G(S) \ge C\, \delta^{-D} = C\, \delta^{-2m}.$$

### 严格不可混用的边界（防止审稿误读）
上述下界针对的是**全极化代数 $A = \operatorname{Ap}(Q^m)$ 的完整双线性乘法张量 $T: A\times A\to A$**（长度 $M = \dim A$，对应 Exp A），**并不直接构成单一齐次多项式 $Q^m$ 对称边界秩退化（秩 $r = \binom{d+m-1}{m} < M$，对应 Exp B）的下界**：
- 对于单一多项式 $Q^m$ 的极点阶 $D$、残差阶 $p$（$\delta = O(t^p)$）退化族，系数增益标度为 $G \asymp \delta^{-D/p}$；
- 当 $d=3$ 采用偶幂 $t$ Hilbert–Burch 族（$D=2m, p=2$）时，实测并证明了 $G \asymp \delta^{-m}$；进一步引入权-$(-2)$ 超对角摄动达到 $p=4$ 时，可达 $G \asymp \delta^{-m/2}$（详见 `MISSING_PROOFS_DRAFT.md` 第 4 节）。
- 若放松极小长度限制（允许长度 $L > M$ 的超参数化双线性分解），则 $G(S) \ge C \delta^{-2m}$ 的无条件障碍同样不再自动适用。
