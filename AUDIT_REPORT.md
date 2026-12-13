# Code & Mathematical Proof Audit — `ordinary-quadric-powers`

**Audit Date:** 2026-12-13  
**Target Journals Assessed:** *Journal of Algebra* / *IMRN* / *Transactions of the AMS* (NOT SISC/JCP)  
**Overall Verdict:** **Genuinely Remarkable Pure Mathematics Proof — Highest Immediate Publishability of All 11 Repos (In Algebraic Geometry, NOT SISC/JCP)**

## 1. Automated Integrity & Verification Checks
- `shasum -a 256 -c RESEARCH.sha256`: **PASS**
- Python syntax (`py_compile`, 2 files): **PASS**
- `python3 -B check_blocks.py`: **PASS** — 130 exact moment/length tests ($D \in \{1,2,3,4,11\}, m=0..12$), 35 homogeneous coefficient tests ($D=1..5, m=0..6$), 12 full matrix checks ($D=1, m=0..5$).

## 2. Line-by-Line Mathematical Proof Audit (`Referee/Ordinary-powers.tex`)
- **Result:** For any nonsingular complex quadratic form $Q$ in $d$ variables and $m \ge 1$, $\underline{\mathrm{R}}_{\mathrm{sym}}(Q^m) = \binom{d+m-1}{m}$, proved via an explicit embedded smoothing of the Kapustka–Kapustka–Ranestad local apolar scheme.
- **Verification of Every Delicate Step:**
  1. **§1 Probabilistic Inverse System:** Representing $Q = uv + \frac{1}{2}\sum_{a=1}^n x_a^2$ ($n=d-2$) via $L_{n,r}(P) = \mathbb{E}[P_{[2r]}(X, B)]$ ($X_a \sim \mathcal{N}(0,1)$, $B \sim \mathrm{Exp}(1)$, weights $1, 2$) reproduces the factorial correction $\partial_v^b v^b = b! = \mathbb{E}[B^b]$ cleanly.
  2. **§2 Graded $S$-Module Splitting:** Writing $2B$ as the sum of two Gaussian squares makes $R = \sum X_a^2 + 2B > 0$ radial and independent of $(X/\sqrt{R}, B/R)$ and $Z$. Orthogonalizing $1, \dots, t^r$ under $\mathbb{E}[R^r f(Z/\sqrt{R})g(Z/\sqrt{R})]$ yields weight-$j$ monic $e_j$, and **spanning precedes kernel identification** via positivity of $L'_r(R^{k-r} f^2) = \mathbb{E}[R^{k-r} f^2] > 0$ for $r < k \le 2r$. This step is completely airtight.
  3. **§3 Embedded Flat Deformation:** Defining $D|_{V_j} = c_j \mathrm{id}$ works because each $V_j = S e_j$ is an $S$-submodule, so $D$ commutes with all $M_{\text{old}}$ even though it does not commute with $M_Z$. Transition determinant is $1 \in \mathbb{C}[t]$ (strictly lower-weight perturbations), proving freeness/flatness and decomposing the $t\ne 0$ fiber into disjoint graphs $(I_{n,r-j}, Z - h_j)$.
  4. **§4 Single-Parameter Simultaneous Smoothing:** Transporting inductive smoothings at $t=1$ and conjugating by weighted dilation $C_Y(t) = t^{w_Y} H(t)^{-1} T_Y(t^{2r+1}) H(t)$ gives exponent $\ge (2r+1) + w_Y - 2r = 1 + w_Y \ge 2$ on all $T_Y(s) - T_Y(0)$ terms, while leaving $M_{\text{old}}$ invariant and sending $M_Z + D \mapsto M_Z + tD$. This completely bypasses the high-dimensional ($d \ge 4$) non-smoothability pitfalls of abstract border apolarity!
  5. **§5 Homogeneous Power & Lower Bound:** Evaluating $L_{n,m}$ on $(uI + vC_B(t) + \sum x_i C_{X_i}(t))^{2m}\mathbf{1}$ over a reduced fiber yields an explicit coefficientwise limit of $\binom{d+m-1}{m}$ powers, matching the middle catalecticant lower bound.
- **Audit Conclusion:** No logical gap was found in `Ordinary-powers.tex`. This is a genuinely publishable 4-page pure mathematics paper—subject to human algebraic-geometer refereeing and a final literature priority check (especially against Flavi–Jelisiejew–Michałek 2025 IMRN and Kapustka–Kapustka–Ranestad 2024).

## 3. Code Audit
- `check_blocks.py` runs cleanly with pure Python standard library (`fractions.Fraction`). `Referee/example/check.py` requires `python-flint==0.9.0`; adding a `requirements.txt` and a pure-Python fallback would improve standalone reproducibility.

## 4. Actionable Recommendations
1. **Do NOT submit to SISC or JCP** (wrong venue). Have an algebraic geometer / tensor-rank specialist read the 4-page `Referee/Ordinary-powers.pdf` immediately and target *IMRN*, *Journal of Algebra*, or *Proc./Trans. AMS*.
