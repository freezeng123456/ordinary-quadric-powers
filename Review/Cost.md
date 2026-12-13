# An unavoidable cost of minimum-length multiplication

**Claim under review.** Let \(A=\operatorname{Ap}((\sum_{i=1}^d x_i^2)^m)\), \(m\ge 1\), over the real or complex numbers. Fix a graded basis and Euclidean norms. Put \(D=2m\) and \(M=\dim A\). For \(d\ge3\), any length-\(M\) approximation to the full multiplication tensor \(T\) satisfies
\[
 S(a,b)=\sum_{i=1}^M l_i(a)r_i(b)c_i,\qquad
 \|S-T\|\le\delta\quad\Longrightarrow\quad
 G(S):=\sum_i\|l_i\|\,\|r_i\|\,\|c_i\|\ \ge C\delta^{-D}
\]
for sufficiently small positive \(\delta\). Here \(G\) refers to the chosen representation. All constants may depend on the fixed algebra and basis. No symmetry of the approximation or of its two input factors is assumed. The [point smoothing](OneStep.md) guarantees approximations exist.

This is a bound on the size of the separate terms in a bilinear algorithm. It does not assert a floating-point error for every implementation. It concerns full multiplication at the minimum border rank, a different problem from representing a single homogeneous polynomial by powers.

## 1. A criterion for arbitrary graded Gorenstein algebras

Let \(A=K[X_1,\ldots,X_d]/I\) be standard graded Artinian Gorenstein of socle degree \(D\). Suppose
\[
                (I^2)_{D+2}=K[X]_{D+2}.                      \tag{1}
\]
The equality persists in every higher degree. We prove the same cost bound for this entire class.

Let \(B=S(1,\cdot)\). It is within \(O(\delta)\) of the identity. Since it is invertible and there are only \(M\) terms, the output vectors form a basis and all \(l_i(1)\ne0\). Thus
\[
 R_j=S(X_j,\cdot)B^{-1}
   = C_0\operatorname{diag}\big(l_i(X_j)/l_i(1)\big)C_0^{-1}
   = L_j+O(\delta)
\]
where \(C_0\) has columns \(c_i\) and \(L_j\) is multiplication by \(X_j\). These operators commute exactly. We will show that every joint eigenvalue coordinate is \(O(\delta)\).

Use a homogeneous monomial basis \(b\) containing 1. Change coordinates by the columns \(b(R)1\), a matrix within \(O(\delta)\) of the identity. The new operators \(Q_j\) are still \(L_j+O(\delta)\) and satisfy \(b(Q)1=e_b\), with \(e_b\) the fixed basis vector. Split their deviations from \(L\) into blocks \(E_k\) according to the degree change \(a\mapsto a+1-k\). Each \(E_k\) is a tuple over all generators. Replacing \(E_k\) by \(t^k E_k\) for any nonzero scalar \(t\) preserves commutation and the orbit basis identities. Indeed this replaces \(Q_j\) by \(t D_t^{-1}Q_jD_t\) with \(D_t\) acting by \(t^a\) in degree \(a\).

**No first-order change can have a single drop \(k\ge2\).** Suppose \(L+\epsilon E_k\) satisfies those identities modulo \(\epsilon^2\). For any homogeneous relation \(P\in I_r\), write
\[
 P(L+\epsilon E_k)1=\epsilon y,\qquad y\in A_{r-k}.
\]
If the target grade exists, multiply by any homogeneous \(U\) of degree \(D-r+k\). Then \(UP\in I^2\) by (1). Its operator is zero modulo \(\epsilon^2\), because the operators of both factors of any product from \(I^2\) vanish modulo \(\epsilon\). Hence \(U(L)y=0\). Perfect pairing forces \(y=0\). The relations \(X_j b-\operatorname{NF}(X_j b)\), with normal forms in the original basis, now give \(E_{k,j}e_b=0\) for every column, by the orbit identities.

**Rescaling.** Set \(\rho=\max_{k\ge1}\|E_k\|^{1/k}\). If \(\rho/\delta\) were unbounded along a sequence tending to zero, rescale by \(t=1/\rho\). All deviations of drop at most one tend to zero. The rest are bounded, with at least one of norm one. Pass to a limiting tuple \(L+\sum_{k\ge2}F_k\). Its rescalings \(L+\sum_{k\ge2}s^k F_k\) satisfy the polynomial identities for all \(s\). The first nonzero coefficient would be a forbidden first-order change. Thus \(\rho=O(\delta)\). Rescaling by \(1/\delta\) now gives bounded operators, proving the eigenvalue assertion.

Take a degree-\(D\) monomial \(b\) nonzero in \(A\). Write \(p_i\) for the joint eigenvalues. Then
\[
 b(R)B=\sum_i b(p_i)l_i(1)c_i r_i\longrightarrow b(L)\ne0.
\]
The norm on the right of the equality is at most \(O(\delta^D)G(S)\), as required.

## 2. Why the quadratic power satisfies (1)

Work over the complex numbers and descend the linear spanning statement to the reals. For each isotropic vector \(u\), the operator \((u\cdot X)^{m+1}\) belongs to \(I\), since the quadratic along that direction is affine. Products of two such powers span degree \(2m+2\) when \(d\ge3\).

Here is a direct proof. If a form \(P\) of degree \(2a\) annihilates all products of two isotropic powers of degree \(a\), the coefficient of \(s^at^a\) in \(P(su+tv)\) vanishes for every isotropic pair. Taking \(v=u\) shows that \(P=qH\), where \(q=\sum x_i^2\), since this quadric is irreducible. For pairs with \(u\cdot v\ne0\), substitution gives \(q(su+tv)=2st(u\cdot v)\). Thus \(H\) satisfies the same condition with \(a-1\). Such pairs are dense in the product of the two irreducible null cones, so the condition holds on all pairs. Induction to constants gives \(P=0\). Take \(a=m+1\).

## 3. Equality reduces to an affine point problem

Under (1), a sequence with \(G(S)=O(\delta^{-D})\) exists if and only if there are exactly \(M\) distinct points \(z_i\in K^d\) and weights \(w_i\in K\) such that
\[
       \sum_i w_i P(z_i)=\lambda(P)\qquad (\deg P\le D),         \tag{2}
\]
where \(\lambda\) extracts a fixed nonzero socle coordinate, zero on all lower grades.

For necessity take a subsequence of bounded points \(p_i/\delta\) and weights \(\delta^D l_i(1)r_i(1)\lambda(c_i)\). Testing a homogeneous \(P\) of degree \(a\le D\) gives \(\delta^{D-a}\lambda(P(R)B1)\), with the required limit. In the original graded monomial basis, the matrix of the limiting weighted products \(b(z_i)b'(z_i)\) vanishes below total degree \(D\) and is perfect on its block antidiagonal. It is invertible. Thus no node or weight can be lost.

Conversely the same invertibility gives interpolation in this basis at the nodes. A homogeneous relation of degree \(a\le D\) interpolates in degrees strictly below \(a\). Indeed its weighted products against all basis elements of degrees through \(D-a\) vanish, and the block antidiagonal gives this assertion by descending degrees. For \(a>D\) the assertion is automatic. Scale all points by \(h\), evaluate two inputs, multiply pointwise and interpolate. The normal forms change by \(O(h)\), since every lower degree receives a positive power of \(h\). Evaluation is bounded and the inverse evaluation has norm \(O(h^{-D})\). This proves the converse.

The condition in (2) is exactness only through degree \(D\). It includes all lower moments. A homogeneous power decomposition alone need not meet it.
