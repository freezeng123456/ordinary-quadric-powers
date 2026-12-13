# Internal algebra audit of OneStep.md

This checks lines 3–20 of the local text with SHA-256 prefix `6b9702ef9e1a4956`. I read the proof before conducting this audit. This is internal proof checking only. I found no unproved lemma after the details below. In particular, the intermediate nonzero fibers are generally nonreduced. The one-parameter construction below supplies genuinely reduced general fibers.

### Lines 3–7. The two algebras

Write \(I_r=\{a:L_r(ab)=0\ \forall b\}\). This is a homogeneous ideal for the chosen weights, containing all weights above \(2r\). On the quotient, complementary grades pair perfectly by definition of the radical. Work over the reals for positivity, then extend scalars. Complexification preserves these kernels by linear algebra. Include \(r=0\), giving one point.

For \(h=\sum x_i^2/2\), Gaussian moments give \((P(\partial)h^r)(0)=r!L_r(P)\) without \(B\). Testing every derivative of \(P(\partial)h^r\) at zero identifies \(I_r\) with the ordinary differential annihilator. With \(B\) the identical argument gives the corrected local inverse system
\[
g_r=\sum_{b=0}^r\frac{r!}{(r-b)!}h^{r-b}v^b,\qquad (P(\partial)g_r)(0)=r!L_r(P).
\]
Indeed \(\partial_v^b v^b=b!\) contributes the exponential moment. This explicitly identifies the Kapustka–Kapustka–Ranestad scheme. In one variable the ideals are \((X^{2r+1})\) or \((B^{r+1})\). Replace \(U^a\) by \(\prod_{i=1}^a(U-is)\) for an embedded smoothing.

### Lines 9–11. The module decomposition

Use \(S\) for the old ring, \(V\) for the new quotient, \(L'_m\) for its functional. Realize \(2B\) by two independent Gaussian squares. Then \(R>0\) almost surely and the angular data are independent of \((R,Z)\), including the start with \(B\) alone. Absolute tilted moments through order \(2m\) are \(\mathbb E[R^{m-b/2}]\mathbb E|Z|^b\) at order \(b\). These are finite. Full support gives a positive definite Gram matrix through degree \(m\). Symmetry and monicity give parity of \(p_j\), so \(e_j\) is polynomial, monic in \(Z\) and homogeneous of weight \(j\).

For \(a,b\in S\), the exact formula is
\[
 L'_m(ab e_i e_j)=\delta_{ij}
 \frac{\mathbb E[R^m p_j(Z/\sqrt R)^2]}{\mathbb E[R^{m-j}]}L_{m-j}(ab).
\]
Take the weight \(2m-i-j\) part of \(ab\), factor out the corresponding radial power, and use independence. The constants on the diagonal are positive. **Establish spanning before inferring kernels.** Monicity spans weights through \(m\). For \(m<k\le 2m\), the map \(R^{k-m}:V_{2m-k}\to V_k\) is injective because every nonzero real homogeneous representative \(f\) gives \(\mathbb E[R^{k-m}f^2]>0\) by full support on an open set. Perfect pairing makes this map onto. Its multiplier lies in \(S\), so the same blocks span all grades. Now \(\sum a_j e_j=0\) in \(V\) iff testing against all \(b e_i\) gives zero, equivalently every \(a_j\in I_{m-j}\). This proves the asserted direct sum as graded \(S\)-modules with shifts \(j\).

### Line 13. Flatness, components and embedding

Write \(D|_{Se_j}=c_j\) and \(T=M_Z+tD\). Since each block is an \(S\)-module, the new operators commute. For a homogeneous lifted basis of \(V\), evaluation at the new operators on the original unit changes each column only in lower weights. Its determinant relative to the original basis is one over \(\mathbb R[t]\). The orbit map is onto, and its kernel is an ideal by commutation. The quotient is therefore free and embedded. Its fiber ideals are the specialized kernels since the quotient is free.

Fix \(t\ne0\). Use the decreasing filtration by weights at least \(k\). The associated graded of \(T\) is \(tD\). For \(N=\dim V\), take a polynomial congruent to \(1\) modulo \((z-tc_j)^N\) and \(0\) modulo the other such powers. Its value \(P_j\) at \(T\) projects onto the generalized eigenspace by the Chinese remainder theorem and Cayley–Hamilton. The map \(P_j:Se_j\to P_jV\) is injective since it preserves the lowest nonzero weight component, and triangularity gives equal dimensions. It commutes with \(S\). Transporting \(T\) to \(S/I_{m-j}\) thus gives multiplication by some polynomial class \(g_j\), with residue \(tc_j\) because the old ring is local at zero. The orbit representation is faithful modulo its kernel, as killing the cyclic unit kills every vector. Its restriction to each component has image the regular algebra \(S/I_{m-j}\), and the projections belong to the image. Hence the fiber is the product of the graphs \((I_{m-j}, Z-g_j)\) in the original affine space.

### Line 13, last sentence. One explicit simultaneous smoothing

It suffices to lift the graphs at \(t=1\). Induct with polynomial commuting multiplication matrices, constant unit, and distinct real points for sufficiently small nonzero real parameters. The base construction above has these properties in a monomial basis. In each old smoothing substitute its matrices into a fixed polynomial representative of \(g_j\), then take direct sums. At zero identify this direct sum with \(V\) by the fiber algebra isomorphism, taking its unit to the original unit. The resulting polynomial matrices \(A_i(s)\) start at \(M_i\) on old variables and \(M_Z+D\) on the new one. Near zero the graphs stay pairwise disjoint since the last-coordinate eigenvalues tend to distinct \(c_j\).

Put \(H(t)|_{V_k}=t^k\) and let \(w_i\) be the weight of coordinate \(i\). For \(t\ne0\) form
\[
 C_i(t)=t^{w_i}H(t)^{-1}A_i(t^{2m+1})H(t).
\]
Every term from \(A_i(s)-A_i(0)\) acquires exponent at least \(2m+1+w_i-2m>0\). The constant parts become \(M_i\) or \(M_Z+tD\) by homogeneity. Thus these matrices extend polynomially to the desired special fiber and commute identically. The unit is fixed by \(H\), and an orbit basis determinant nonzero at zero stays invertible on a Zariski neighborhood. This gives a finite free embedded family there. Small nonzero real fibers are dilations of distinct points. In particular the complex general fiber is reduced, since nonvanishing of the trace discriminant is open. This construction removes any need for uniform bounds on polynomial lifts as the splitting parameter tends to zero.

### Lines 15–20. Return to homogeneous powers

With \(B\) present, \(n\) Gaussian variables give length \(\binom{n+m+1}{m}\) by summing the block lengths, starting at \(m+1\). For \(d=n+2\) this is \(r=\binom{d+m-1}{m}\). Let \(F=(uv+h)^m\). For \(H=U^a V^b X^\alpha\) of degree \(2m\), the weight condition for \(L_m(H(1,B,X))\) requires \(a=b\). Both sides vanish unless also \(\alpha=2\gamma\). In the surviving case
\[
 H(\partial)F(0)=m! b!\frac{(2\gamma)!}{2^{|\gamma|}\gamma!}=m!L_m(H(1,B,X)).
\]
This gives exactly the factor \(m!/(2m)!\) on expanding the power in line 17. For lower-degree homogeneous tests vanishing on the chart scheme, multiply by each complementary degree test and apply the same identity. This proves homogeneous apolarity.

On the fixed matrix space use the constant covector representing \(L_m\) on the special quotient. Each moment \(\lambda(P(C(t))1)\) is polynomial in \(t\), with the required special value. On a distinct-point fiber it is a weighted sum of evaluations. Substitution in line 17 therefore gives a limit of at most \(r\) powers over \(\mathbb C\), absorbing each scalar by a \(2m\)-th root. This avoids assuming continuity of arbitrary projective spans.

In positive definite coordinates the middle catalecticant is a nonzero scalar times the Gaussian Gram matrix in degree \(m\), hence has rank \(r\) over \(\mathbb C\) after any invertible coordinate change. Each pure power contributes rank at most one, and minors impose the same bound on limits. The scheme also attains the cactus lower bound, since the degree-\(m\) Hilbert function of any apolar scheme is at least that rank and at most its length. The \(B\)-only base covers \(d=2\), and \(d=1\) is a single power. No exact-rank or conditioning conclusion follows.
