# Internal mathematical review of the standalone quadrics draft

12 December 2026 · AI review commissioned within the project

**Verdict.** I find the proof complete for the displayed affine scheme and the symmetric border rank of ordinary powers over \(\mathbb C\). I found no missing lemma. I read only `quadrics.tex`. I did not verify priority, citations, or the identification with the scheme in [1] against external texts. This is an internal check, with no external referee involved.

## Attempts to break the proof

**The corrected functional.** On \(X^{2a}B^b\) of weight \(2r\), both sides of (1) equal
\[
  \frac{r!\,(2a)!\,b!}{2^{|a|}a!}.
\]
Both sides vanish for other weights or any odd Gaussian exponent. Testing against arbitrary monomials \(T\) recovers all derivatives of \(P(\partial)g_r\) at zero. Thus the functional annihilator is exactly the polynomial annihilator.

**The direct sum.** The angular factor of an old weighted form of weight \(q\) is independent of \((R,Z)\), including when \(n=0\). In (3) its radial exponent \(q/2\) combines with \((i+j)/2\) to give \(r\). No inverse moment beyond the stated integrability is needed. To rule out unobserved components orthogonal to the proposed summands, one must establish spanning first. Monicity eliminates powers of \(Z\) through weight \(r\). For \(r<k\le 2r\), positivity of the real form \(\mathbb E[R^{k-r}f^2]\) on weight \(2r-k\) gives the asserted injection after complexification. Perfect pairing gives surjectivity. As \(R\) is old, this proves spanning. Now (3) tests each kernel against the entire quotient and proves (2).

**Flatness and the embedded fibers.** The orbit map is a module map for the commuting tuple, so its kernel is an ideal. Its restriction to the free span of the chosen lifts has unit triangular matrix over \(\mathbb C[t]\). This gives a split surjection of modules over the base, so taking its kernel commutes with every specialization. The quotient recovers the given embedded scheme at zero.

The spectral projection \(P_j\) is the identity on the lowest nonzero weight of any vector in \(V_j\), modulo higher weights. Thus its restriction is injective. Algebraic multiplicity gives equality of dimensions, hence the projected module is the regular old quotient. The \(S\)-linear action of \(U_t\) is multiplication by a class represented by \(h_j\). Importantly the projected unit \(u_j\) generates, since \(P_j\) projects the entire cyclic orbit onto \(S[U_t]u_j=Su_j\). Consequently a polynomial \(f\) kills \(u_j\) exactly when \(f(Y_{\rm old},h_j)\) belongs to \(I_{n,r-j}\). This proves the graph ideal with its full scheme structure. The support has new coordinate \(tc_j\), even if the corresponding block has nontrivial Jordan form.

**The extra parameter in (6).** Using \(t=1\) to choose the graphs avoids any need to vary the projectors or representatives \(h_j\) regularly in \(t\). Transport by the projected units fixes their sum. The disjoint \(Z\)-spectra at \(s=0\) remain disjoint near zero by continuity of roots. For an \(s^\ell\) term from weight \(i\) to \(k\), the exponent after conjugation is
\[
  \ell(2r+1)+w_Y+i-k\ge 2\qquad(\ell\ge 1).
\]
The degree-zero terms \(M_Y\) acquire exponent zero and \(D\) acquires exponent one. This checks the direction of conjugation and polynomial extension. The orbit minor at zero yields a finite free embedded family over an open neighborhood of zero. That base suffices for smoothability. To spell out genericity, choose a linear combination separating the joint points at one good nonzero parameter. Its characteristic discriminant is then a nonzero polynomial, so simple spectrum holds on a nonempty Zariski open set.

**The return to homogeneous powers.** Equation (7) has two factors of \(b!\) in the multinomial denominator, one for each of \(u,v\). The exponential moment cancels precisely one. This gives the ordinary coefficient \(m!/(b!\,2^{|a|}a!)\). For each good \(t\), apply the fixed covector to
\[
 \frac{m!}{(2m)!}
 \left(uI+vC_B(t)+\sum_i x_i C_{X_i}(t)\right)^{2m}\mathbf1 .
\]
The expression is polynomial in \(t\). At distinct points it is a weighted sum of ordinary powers by the decomposition of the reduced fiber, and at zero it is \(Q^m\). No boundedness of individual evaluation coefficients is needed. The real Gaussian pairing gives a nonsingular middle catalecticant after complexification, matching the upper bound. This argument gives neither an exact rank upper bound of that size nor numerical stability.

**Optional edits.** The discriminant sentence and the last matrix expression could be inserted to make the two transitions explicit. Neither changes the proof.
