# One splitting proof for quadratic powers and gamma moments

This argument uses the scalar perturbation of [§6](../Proof.md). It avoids both explicit Jacobi recurrences and handles additional coefficients. It makes no priority claim.

Take independent $X_i=\pm\sqrt{\Gamma(a_i,1)}$ with independent fair signs, and independent $Y_j=\Gamma(b_j,1)$, all shapes positive. Assign weights $1,2$ respectively. For $m\ge0$ define $L(P)=\mathbb E[P_{2m}(X,Y)]$, retaining only weight $2m$. Write $A$ for the polynomial ring modulo the radical of $(P,Q)\mapsto L(PQ)$. Its dual polynomial is
\[
f=\sum_{|\alpha|+|\gamma|=m}\prod_i\frac{(a_i)_{\alpha_i}x_i^{2\alpha_i}}{(2\alpha_i)!}
\prod_j\frac{(b_j)_{\gamma_j}y_j^{\gamma_j}}{\gamma_j!},
\]
using rising factorials. **Every such $A$ is a limit of distinct real points.** In particular if there are only $X$ variables with $a_i=1/2$, this is the homogeneous apolar algebra of a power of a positive definite quadratic. If there are only $Y$ variables with $b_j=1$, this is the apolar algebra of a complete homogeneous symmetric polynomial. [Boij et al., Theorem 2.11](https://arxiv.org/pdf/2009.13002#page=6) gives compressedness and strong Lefschetz in the latter case.

## Orthogonal splitting

With one variable the algebra is a truncated polynomial ring. In more variables choose a weight-one variable $Z$ if available. Let $S$ be the polynomial ring of all remaining variables, and $T=\sum X_i^2+\sum Y_j$ there. By change of variables to sum and proportions, independent common-scale gamma variables have joint density proportional to $e^{-T}T^{\sum a_i+\sum b_j-1}\prod r_\ell^{c_\ell-1}$, where $c_\ell$ are the remaining shapes and $r_\ell$ the proportions. Thus the directions $(X/\sqrt T,Y/T)$ are independent of $(T,Z)$.

For $0\le j\le m$ let $p_j$ be monic orthogonal polynomials for $h\mapsto\mathbb E[T^m h(Z/\sqrt T)]$. This uses moments through $2m$ only, with positive definite Gram matrix by continuous support. Symmetry gives polynomials $e_j=T^{j/2}p_j(Z/\sqrt T)$, monic in $Z$ and weighted homogeneous of degree $j$. For $F\in S$ of weight $2m-i-j$,
\[
L(e_i e_j F)=\mathbb E[T^m p_i(Z/\sqrt T)p_j(Z/\sqrt T)]\,
               \mathbb E[F(X/\sqrt T,Y/T)] .
\]
Hence the $Se_j$ are pairwise orthogonal and the restricted forms are nonzero multiples of the corresponding lower-dimensional pairings with index $m-j$.

For clarity, this proves a decomposition of the **whole** quotient. Each weight $k\le m$ is spanned before quotienting by $Se_j$ by monic triangularity. In the quotient, multiplication by $T^{k-m}$ sends weight $2m-k$ injectively to weight $k$ for $m<k\le2m$, since $L(T^{k-m}P^2)>0$ for each nonzero real polynomial $P$ of weight $2m-k$. Weighted Gorenstein symmetry makes the map bijective. Thus these blocks span in all degrees. Pairwise orthogonality and nondegeneracy in the quotient make them a direct sum of regular modules of the smaller algebras.

If there is no $X$, divide all weights by two and split a $Y$ variable $Z$. Use $T=\sum Y_j$ over the remaining variables, $p_j$ for $\mathbb E[T^m h(Z/T)]$, and $e_j=T^jp_j(Z/T)$ through $j=\lfloor m/2\rfloor$. The same proof uses ordinary degree $m$, smaller index $m-2j$ and multiplication by $T^{2k-m}$ for $k>m/2$.

## Perturbation

Let $M$ be multiplication by $Z$ and $P_j$ the $S$-linear block projections. Replace $M$ by $M_t=M+t\sum_j c_jP_j$ for distinct real $c_j$. The operators still commute with $S$ and $1$ is cyclic since $M_t^j1=e_j$ modulo earlier blocks by monicity. This gives a finite free family with a triangular basis. Filter by degree in the remaining variables (weighted when appropriate). Multiplication by $Z$ preserves this filtration, strictly advancing the block index on the associated graded or vanishing there by total degree. For $t\ne0$ the generalized eigenspace of $tc_j$ therefore has dimension equal to the size of block $j$. Its polynomial spectral projector restricted to block $j$ then projected back to that block is the identity on associated graded. Consequently the eigenspace is isomorphic as an $S$-module to the smaller regular module. The commuting endomorphism $M_t$ on this module is multiplication by an element. The projectors separate the blocks, giving a product of the smaller algebras. Each factor embeds as a polynomial graph over its remaining coordinates, and smoothing the factors inductively gives distinct real points. The $t\to0$ limit proves the assertion.

## Untwisted rank with anisotropic coefficients

For one $Y$ and $n$ variables $X$, replace $y^k$ in $f$ by $(uv)^k/k!$ to get
\[
F=\sum_{|\alpha|+k=m}\left(\prod_i\frac{(a_i)_{\alpha_i}x_i^{2\alpha_i}}{(2\alpha_i)!}\right)\frac{(b)_k(uv)^k}{(k!)^2}.
\]
Its complex symmetric border rank is $\binom{n+1+m}m$. Indeed the dimension of $A$ is $2\sum_{j<m}h_j+h_m$ with $h_j=[t^j](1-t)^{-n}(1-t^2)^{-1}$ by the positivity argument, hence the displayed binomial. The one-variable case follows directly. Coefficient comparison gives
\[
F=\frac{L((u+vY+x\cdot X)^{2m})}{(2m)!}.
\]
In a point smoothing transport $L$ by fixing its entries on a persisting basis. The resulting sums of evaluations give the upper bound and real signed limits in these coordinates. For the lower bound use the invertible complex substitution $u=(w_1+iw_2)/2$, $v=(w_1-iw_2)/2$. Then $F=\mathbb E[(x\cdot X+w\cdot W)^{2m}]/(2m)!$ where $W$ has independent uniform planar direction and squared radius $\Gamma(b,1)$, independent of $X$. The angular moment $\mathbb E[\cos^{2k}\theta]=(2k)!/(4^k(k!)^2)$ verifies the identity. Full support implies the middle pairing is positive definite. Setting all $a_i=1/2,b=1$ recovers the ordinary quadratic power up to scalar and coordinate scaling.
