# Blind reconstruction of smoothability for the factorial moment algebra

Internal mathematical review. The construction below was obtained from the moment-algebra problem before opening the proposed proof or consulting other research files or outside sources. It addresses smoothability alone.

Let \(A(n,m)\) be defined by the functional in the question, extended to \(m=0\). Write \(|Y|^2=\sum Y_i^2\) as a polynomial. Real measures below define bilinear pairings, extended by complex linearity.

## Coordinates and block decomposition

Take independent real standard Gaussians \(X_i\) and an exponential \(B\) of mean one. On weight \(2m\), \(\lambda\) is expectation. With \(D=B+|X|^2/2\), \(x=X/\sqrt{2D}\), the density in \((x,D)\) is proportional to
\[
 {\bf 1}_{|x|\le1}D^{n/2}e^{-D}\,dx\,dD.
\]
This follows by changing \(B\) to \(D\) at fixed \(X\) and then scaling \(X\). Thus \(x\) is uniform on the ball and independent of \(D\). At weight \(d\), division by \(D^{d/2}\) identifies the polynomial space with polynomials in \(x\) of parity \(d\) and degree at most \(d\). Pairing against weight \(2m-d\) is a nonzero constant times integration of the product on the ball. The smaller parity space embeds in the larger, so the rank equals the smaller dimension by positivity on real polynomials. Consequently the length is
\[
 2\sum_{d=0}^{m-1}\dim S_d+\dim S_m
 =[u^m]\frac{1+u}{1-u}\frac1{(1-u)^n(1-u^2)}
 =\binom{n+m+1}m,
\]
where \(S_d\) is the weight-\(d\) space.

For \(n\ge1\), set \(t=X_n,\ Y=(X_1,\ldots,X_{n-1}),\ R=B+|Y|^2/2,\ \alpha=(n+1)/2\). Then \(v=Y/\sqrt{2R}\) is uniform on the \((n-1)\)-ball and independent of \(R\) and \(t\). The radial variable \(R\) has the gamma law of shape \(\alpha\) and rate one. For \(n=1\), the zero-ball is a single point. Let \(V_j\) be the orthogonal complement of degree \(\le j-1\) in degree \(\le j\) on that ball. Take real spaces and complexify. Elements have parity \(j\) by reflection and their top terms span the degree-\(j\) homogeneous space bijectively. Write
\[
 E_j=R^{j/2}V_j(Y/\sqrt{2R}).
\]
These are polynomials. Triangularity in \(Y\)-degree gives \(S=\bigoplus_{j\ge0} E_j\mathbb C[t,R]\). Self-adjointness of multiplication by \(v_a\), degree and parity give \(Y_aE_j\subset E_{j+1}+RE_{j-1}\), with \(E_{-1}=0\).

In this decomposition the radical is blockwise, since distinct angular degrees are orthogonal. For \(k=m-j\ge0\), the remaining pairing is the \(V_j\) inner product times the functional on \(\mathbb C[t,R]\) supported on weight \(2k\) and given by
\[
 L_k(t^{2a}R^b)=(2a-1)!!\,\Gamma(\alpha+j+b)/\Gamma(\alpha),\qquad a+b=k.
\]
Odd \(t\)-moments vanish. For \(j>m\) the whole block vanishes.

## Uniform one-variable polynomials

For \(z=t/\sqrt R\), on weight \(2k\) the scalar functional on \(R^k p(z)\) equals a positive constant times
\[
 \int_{\mathbb R}p(z)(1+z^2/2)^{-(m+\alpha+1/2)}\,dz.
\]
Indeed the factor \(R^j\) contributed by angular products gives total radial power \(j+k=m\) before including the Jacobian \(\sqrt R\). The measure is independent of \(j\). Its absolute moments through \(2m+1\) exist since \(2m+1<2(m+\alpha)\). Monic orthogonal polynomials \(p_l\) through \(m+1\) exist by projection onto lower degrees, requiring only moments through \(2m+1\). No squared norm at degree \(m+1\) is needed. Symmetry and self-adjointness give \(p_0=1,\ p_1=z\) and \(p_{l+1}=zp_l-c_lp_{l-1}\), with \(c_l=\|p_l\|^2/\|p_{l-1}\|^2>0\) for \(1\le l\le m\).

Put \(F_l=R^{l/2}p_l(t/\sqrt R)\). For \(0\le l\le k+1\) the polynomial \(R^{k+1-l}F_l\) is in the radical of \(L_k\). Its complementary weight is \(l-2\), so the claim follows from orthogonality, including the vacuous negative-weight cases.

## Deformation and separation

Choose distinct complex numbers \(a_0,\ldots,a_m\) and an indeterminate \(s\). Replace the recurrence by
\[
 F_0=1,\quad F_1=t-sa_0,\qquad
 F_{l+1}=(t-sa_l)F_l-c_lRF_{l-1}\quad(1\le l\le m).
\]
Extend the sequence above \(m+1\) by \(F_{l+1}=tF_l\). Over \(\mathbb C[s,R]\) it is a basis in the variable \(t\) by monicity. Define
\[
 J_k=\bigoplus_{l\ge0}R^{\max(0,k+1-l)}\mathbb C[s,R] F_l .
\]
For \(k<0\) this is the full ring. Multiplication by \(t\) preserves the module by the recurrence, since dropping the index by one gives a factor \(R\). Thus \(J_k\) is an ideal, \(J_k\subset J_{k-1}\), and \(RJ_{k-1}\subset J_k\). These inclusions and the rule for \(Y_aE_j\) make \(I=\bigoplus_j E_jJ_{m-j}\) an ideal. The quotient is free over \(\mathbb C[s]\) with basis consisting of bases of \(E_j\) times \(R^q F_l,\ q+l\le m-j\). Its rank is
\[
 \sum_{j=0}^{m}\dim E_j \binom{m-j+2}{2}
 =[u^m](1-u)^{-(n-1)}(1-u)^{-3}=\binom{n+m+1}m.
\]
At \(s=0\) the radical containment proved above also covers \(l>k+1\) by the recurrence from \(F_{k+1},RF_k\). Equality follows from the length.

Fix \(s\ne0\). The full quotient satisfies \(R^{m+1}=F_{m+1}=0\). Over \(\mathbb C[R]/R^{m+1}\) the polynomial \(F_{m+1}\) has distinct roots modulo \(R\), namely \(sa_i\) for \(0\le i\le m\). Each root lifts uniquely to a polynomial \(h_i(R)\) modulo \(R^{m+1}\) by successive coefficient correction using the nonzero derivative. The factors are comaximal, so each block quotient splits by the common substitutions \(t=h_i(R)\). For branch \(i\), \(F_i(h_i(R),R)\) is a unit, since its constant term is \(\prod_{d<i}s(a_i-a_d)\). Thus \(J_k\) contains \(R^{\max(0,k+1-i)}\) on that branch. These upper bounds on lengths sum to exactly \(\binom{k+2}2\) for \(0\le k\le m\), the actual block length. Hence they are exact in every branch.

Consequently branch \(i\) is the ring in \(Y,R\) with ideal
\[
 \bigoplus_j E_j R^{\max(0,m-i+1-j)}\mathbb C[R].
\]
It is a ring presentation because the same substitution eliminates \(t\) on every block. This ideal is precisely the radical for \(A(n-1,m-i)\) in radial coordinates. Indeed orthogonality again separates angular degrees and within degree \(j\) the top pairing is extraction of the coefficient of \(R^{m-i-j}\) up to a nonzero constant. The induction starts from \(A(0,m)=\mathbb C[B]/(B^{m+1})\), smoothable by perturbing its roots. Each lower-dimensional smoothing lifts along the graph \(t=h_i(R)\) in affine space. The finitely many disjoint supports remain disjoint on an open neighborhood of their special tuple, so taking unions preserves smoothability. Closedness of the closure of the reduced locus in the Hilbert scheme and flatness of the displayed family finish the induction. Equivalently one can take a curve through the target in the closure of the reduced locus and pull back the universal family.
