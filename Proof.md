# Splitting the derivative algebra of a quadratic power

**Updated review.** Start with the [one-coordinate proof](Review/OneStep.md) and [source comparison](Review/Prior.md). [Kapustka, Kapustka and Ranestad](https://arxiv.org/pdf/2409.13352#page=5) gave the corrected local scheme, its length and the cactus rank. The step examined here is the smoothing. See the [independent audit](Review/Skeptic.md) and the [cost lower bound for full multiplication](Review/Cost.md). The earlier PDF predates this attribution and the numerical analysis.

**Result under review.** The homogeneous apolar algebra of a quadratic power is a limit of algebras of distinct points at its full length. A related weighted algebra gives the minimum possible complex symmetric border rank of the power, in every order and dimension. The [block proof](#6-shorter-proof-by-commuting-block-matrices) together with [the weighted argument](#8-a-weighted-version-gives-the-middle-catalecticant-border-rank) is the direct route in this version, after the setup in Sections 1 and 4. Sections 2–5 give an alternative using a triangular system of interpolation equations. Choosing distinct rational locations makes all the monic recurrence data rational. The positivity argument uses a real Gaussian only to certify a finite moment matrix.

Let \(q_d(\xi)=\sum_{i=1}^d \xi_i^2\). Over \(\mathbb C\) every nonsingular quadratic form in \(d\) variables reduces to this form. Put
\[
    A_{d,m}=\operatorname{Ap}(q_d^m),\qquad
    M_d(m)=\binom{d+m}{m}+\binom{d+m-1}{m-1}.
\]
A lower argument of \(-1\) denotes zero in the second binomial. The assertion is that \(A_{d,m}\) is smoothable of length \(M_d(m)\). More precisely it lies in the closure of algebras of \(M_d(m)\) distinct points in a fixed multiplication-matrix chart. For the displayed real positive definite form the proof also works in Euclidean closure with distinct real points. No numerical conditioning estimate follows.

The main distinction from [Flavi, Jelisiejew and Michałek, Theorem 1.1](https://arxiv.org/pdf/2408.02754#page=2) is that the symmetric power of the algebra of one quadric has length \(\binom{d+m+1}{m}\), exceeding the length here by \(\binom{d+m-1}{m-2}\) for \(m\ge2\). Their dimension-equality criterion does not directly settle this algebra. Their Theorem 1.8 concerns a different algebra associated with a dehomogenized and twisted polynomial. The [discussion of smoothability in §2.4](https://arxiv.org/pdf/2408.02754#page=10) includes known results for Gorenstein algebras in three variables and for small lengths. The searches performed here did not establish whether this particular full-algebra construction has appeared elsewhere.

## 1. Moment functional and length

For a standard real Gaussian vector \(G\in\mathbb R^d\) set
\[
 \lambda_{d,m}(P)=\mathbb E[P_{2m}(G)]
                 =\frac{q_d(\partial)^m P(0)}{2^m m!},
\]
where the subscript means homogeneous part. The identity follows on monomials from the ordinary Gaussian even moments. Its annihilator, the radical of \(\lambda_{d,m}(P Q)\), is the usual homogeneous apolar ideal of \(q_d^m\). Indeed one can move the derivatives of a monomial onto the symbol under the factorial pairing, and testing against every \(Q\) detects each coefficient.

The middle pairing on homogeneous forms of degree \(m\) is nonsingular by strict positivity of \(\mathbb E[P(G)^2]\) for nonzero real \(P\). It remains nonsingular after complexification. No nonzero annihilator exists at lower degree, since multiplying such an element to degree \(m\) would contradict this. The opposite grades have equal dimensions by duality. Summing gives \(M_d(m)\), including the value and the top degree. With \(D=d-1\) one has
\[
                         \sum_{j=0}^m M_D(m-j)=M_d(m)             \tag{1}
\]
by summing the two binomial coefficients separately.

For the induction, \(m=0\) gives the reduced ground field. In dimension one the algebra is \(\mathbb C[x]/(x^{2m+1})\), obtained by letting \(2m+1\) distinct points coalesce. Assume henceforth \(D\ge1,\ m\ge1\).

## 2. The slice functional and the factor independent of the test monomial

Write \(x\) for the \(D\) coordinates, \(y\) for the last one, and \(R=x_1^2+\cdots+x_D^2\). Choose distinct rational \(c_0,\ldots,c_m\). Seek polynomials \(A_j(s),B_j(s)\) through degree \(m-j\), with \(B_j(0)=c_j\). For a nonzero parameter \(\epsilon\), put
\[
 \Lambda_\epsilon(P)=\sum_{j=0}^m \epsilon^{-2j}
   \lambda_{D,m-j}\left(
      b_j A_j(R/\epsilon^2)
      P\big(x,\epsilon B_j(R/\epsilon^2)\big)\right),\qquad
 b_j=2^j(D/2+m-j)_j .                                            \tag{2}
\]
Here \((a)_j\) is the rising factorial and \(b_0=1\). This convention puts the absorbed factors **outside** the series to be solved.

For a monomial \(x^\alpha y^b\) with \(|\alpha|=2k\le2m\), put \(n=m-k\), and \(\mu_\alpha=\mathbb E[G^\alpha]\) in dimension \(D\). For each \(j\le n\) only the coefficient of \(s^{n-j}\) can contribute. The Gaussian identity
\[
   \mathbb E[G^\alpha R(G)^h]=2^h(D/2+k)_h\,\mu_\alpha
\]
follows by integration by parts applied successively to homogeneous polynomials of degrees \(2k,2k+2,\ldots\). In particular
\[
           b_j\, 2^{n-j}(D/2+k)_{n-j}=2^n(D/2+k)_n ,
\]
because \(k+n=m\). Thus
\[
 \Lambda_\epsilon(x^\alpha y^b)
  =\epsilon^{b-2n}\mu_\alpha\,2^n(D/2+k)_n
       \sum_{j=0}^n [s^{n-j}]A_j(s) B_j(s)^b .                    \tag{3}
\]
If some \(\alpha_i\) is odd, every slice vanishes by parity. If \(|\alpha|>2m\), every slice also vanishes. These cases include odd total degree in \(x\) and no assumption on the parity of \(b\) is needed.

We require the triangular system
\[
 \sum_{j=0}^n [s^{n-j}]A_j B_j^b
    =t_n\,\mathbf 1_{\{b=2n\}},\qquad 0\le b\le 2n,\quad 0\le n\le m,
 \qquad
 t_n=\frac{(2n-1)!!}{2^n(D/2+m-n)_n}.                            \tag{4}
\]
Take \(t_0=1\). Equation (3) then vanishes identically for \(b<2n\), gives the required moment for \(b=2n\), and tends to zero for \(b>2n\) even without any condition in (4). Thus \(\Lambda_\epsilon(P)\) is regular at zero and specializes to \(\lambda_{d,m}(P)\) for **every** polynomial \(P\). This includes the extra products of basis elements by a coordinate needed for the multiplication matrices.

## 3. Existence of the triangular coefficients without genericity

At \(n=0\) put \(A_0(0)=1\). At step \(n\ge1\), the unknown coefficients are \([s^{n-j}]A_j,[s^{n-j}]B_j\) for \(j<n\) and the single scalar \(A_n(0)\). Their columns on test polynomials \(P(T)\) of degree at most \(2n\) are
\[
           P(c_j),\quad A_j(0)P'(c_j)\quad(j<n),\qquad P(c_n).
\]
All remaining terms are already known. The two new coefficients for \(j<n\) enter linearly since \(n-j\ge1\). If all earlier \(A_j(0)\ne0\), the square system is invertible. Indeed a polynomial in its left kernel has double zeros at the first \(n\) locations and a zero at the last, exceeding its degree.

There is also an argument by generic parameters. If the \(t_i\) are first treated as free parameters, test the system at step \(n\) against \(\prod_{j<n}(T-c_j)^2\). All the unknown earlier-location coefficients drop out. The coefficient of \(t_n\) in \(A_n(0)\) is \(1/\prod_{j<n}(c_n-c_j)^2\ne0\), so the solution exists on a nonempty Zariski open set. Section 5 explains the specialization step. Sections 4 and 6 bypass genericity altogether.

**Indexing caution.** Equation (4) constrains \([s^n]M_b(s)\) for \(2n\ge b\), where \(M_b(s)=\sum s^j A_j(s) B_j(s)^b\). It makes no demand for \(2n<b\). Thus \(u^{-b}M_b(u^2)\) can contain negative powers around zero. Its constant term alone cannot be treated as a limit there. The Jacobi construction below gives exact series identities instead.

## 4. A Jacobi realization at the actual target

Let \(X\) be a standard Gaussian in \(\mathbb R^D\) and \(Y\) an independent standard real Gaussian. Under the probability measure tilted by \(R(X)^m/\mathbb E[R(X)^m]\), the ratio \(T=Y/\sqrt{R(X)}\) has even moments
\[
 \mathbb E_{\rm tilt}[T^{2n}]
   =\frac{\mathbb E[R(X)^{m-n}Y^{2n}]}{\mathbb E[R(X)^m]}
   =t_n,\qquad 0\le n\le m.
\]
All odd moments through this range vanish. This measure has full support on \(\mathbb R\), hence its moment pairing is positive definite on polynomials of degree through \(m\). No higher moments are needed.

Take the orthonormal polynomials \(p_0,\ldots,p_m\) with positive leading coefficients. By symmetry they alternate parity. Let \(J\) be the symmetric tridiagonal matrix with diagonal zero and entries \(J_{j-1,j}=J_{j,j-1}>0\) for \(1\le j\le m\), given by the adjacent recurrence coefficients. Indeed \(Tp_i\) for \(i<m\) is orthogonal to \(p_j\) with \(j<i-1\) by moving \(T\) to the other factor, its own parity rules out the diagonal, and the leading coefficient fixes the positive next coefficient. The last diagonal of \(J\) is **set** to zero, so no moment of degree \(2m+1\) is required. With \(e_0\) the first coordinate vector, \(J^n e_0\) is the coefficient vector of \(T^n\) through degree \(n\le m\). Therefore
\[
          (J^{2n})_{00}=\|J^n e_0\|^2=t_n\quad(0\le n\le m).
                                                                    \tag{5}
\]

Set \(K(u)=\operatorname{diag}(c_0,\ldots,c_m)+uJ\). Its eigenvalues are simple for small \(u\) and analytic by the implicit function theorem at the distinct \(c_j\). Conjugation by \(\operatorname{diag}((-1)^j)\) replaces \(u\) by \(-u\), so they are functions \(B_j(u^2)\). The spectral projection onto the \(j\)-th branch has \((0,0)\) entry \(u^{2j}A_j(u^2)\) with
\[
              A_j(0)=\frac{\prod_{a=1}^j J_{a-1,a}^2}
                            {\prod_{a=0}^{j-1}(c_j-c_a)^2}>0 .      \tag{6}
\]
To check the order and coefficient, choose an analytic eigenvector with entry \(j\) fixed to one. Its entries at distance \(l\) from \(j\) start at order at least \(l\), by solving the tridiagonal equation in increasing powers of \(u\). Going from \(j\) down to zero, the leading step from \(a+1\) to \(a\) multiplies the preceding coefficient by \(J_{a,a+1}/(c_j-c_a)\). Square the resulting entry at zero and divide by the squared bilinear norm, which has constant term one. The projection entry is even by the same conjugation, proving (6).

Now
\[
                     M_b(u^2)=(K(u)^b)_{00}
\]
has degree at most \(b\) in \(u\). Its coefficient at \(u^{2n}\) when \(b=2n\) is (5). This is exactly (4). Truncating \(A_j,B_j\) at the prescribed orders does not change those equations. In particular, (6) keeps every confluent Vandermonde system invertible for the original \(t_n\). Since the systems have rational data, these truncated coefficients can all be computed rationally for rational \(c_j\).

## 5. From the slice functional to a flat family

For \(\epsilon\ne0\), the functional (2) is pulled back from the product of the \(m+1\) algebras \(A_{D,m-j}\). The map to factor \(j\) fixes \(x\) and sends \(y\) to \(\epsilon B_j(R/\epsilon^2)\). It is onto because \(x\) already generates the factor. The map to the product is onto by the Chinese remainder theorem, since \(y-\epsilon c_j\) becomes nilpotent on this factor and these scalars are all distinct. The polynomial \(A_j(R/\epsilon^2)\) is a unit because \(R\) is nilpotent and \(A_j(0)\ne0\). Multiplication of a Frobenius functional by a unit and a nonzero scalar preserves nonsingularity. Thus the radical quotient for \(\Lambda_\epsilon\) is exactly that product, of length (1).

Choose monomials \(P_i\) giving a basis of the target quotient. The matrix \(H_\epsilon=(\Lambda_\epsilon(P_iP_j))\) is regular and invertible at zero, and hence nearby. By equality of lengths the same monomials form a basis of each nearby quotient. The multiplication matrices \(H_\epsilon^{-1}(\Lambda_\epsilon(P_iP_j\,z_a))\) for each coordinate \(z_a\) are regular at zero and specialize to those of the target. This proves a flat degeneration of the product. By induction its factors are smoothable, and simultaneous disjoint smoothing at the different \(y\)-locations smooths the product. Closedness gives the desired result.

If one instead uses generic \(t_n\), (3) defines a homogeneous degree-\(2m\) functional at zero for every parameter. Its middle determinant is nonzero on an open set containing the desired target. On that set the length remains (1) by the proof in Section 1. Restrict further to the open chart where the chosen monomials are a basis, still containing the target. The multiplication matrices vary regularly there. The inverse image of the smoothable locus contains a dense open subset by the generic construction, so contains the target. This verifies both closure steps.

## 6. Shorter proof by commuting block matrices

The following implementation of the same mechanism avoids analytic series, generic parameters and a varying choice of basis. It gives matrices affine in the deformation variable.

Write \(S=\mathbb C[x_1,\ldots,x_D]\), \(I_r=\operatorname{Ann}(q_D^r)\), and \(V_j=A_{D,m-j}=S/I_{m-j}\). For \(r\ge1\) the identity
\[
                 \lambda_{D,r}(R P)=(D+2r-2)\lambda_{D,r-1}(P)
                                                                    \tag{7}
\]
holds for every polynomial \(P\). It implies \(I_r\subset I_{r-1}\) and \(R I_{r-1}\subset I_r\) by testing all multiples. The maps
\[
 S/I_r\longrightarrow S/I_{r-1},\quad f\longmapsto f,
 \qquad S/I_{r-1}\longrightarrow S/I_r,\quad f\longmapsto Rf
\]
are therefore well-defined \(S\)-module homomorphisms.

Let \(V=\bigoplus_{j=0}^m V_j\), with the diagonal action of \(S\), and \(\beta_j=J_{j-1,j}^2\). Let \(Y_\epsilon\) have diagonal blocks \(\epsilon c_j\operatorname{id}_{V_j}\), blocks \(j-1\to j\) the natural quotient maps, and blocks \(j\to j-1\) the multiplication maps by \(\beta_j R\). All other blocks are zero. This commutes with \(S\). The vector \(e=(1,0,\ldots,0)\) is cyclic for the resulting \(S[y]\)-action. In fact \(Y_\epsilon^j e\) has entry one at position \(j\) and has no later positions. Successively subtracting the earlier components shows that \(e\) generates every summand. Thus this family is a quotient algebra with fixed underlying vector space and unit \(e\). Lifting any basis of each \(V_j\) to polynomials \(P\in S\), the monomials or polynomials \(P y^j\) give a basis throughout by block triangularity.

**Special fiber.** Take the functional on \(V\) which reads \(\lambda_{D,m}\) on block zero. At \(\epsilon=0\) the returning walks in \(Y_0^{2n}\) are precisely the nearest-neighbor walks from zero back to zero in \(2n\) steps. Each upward and downward traversal of the same edge gives the factor \(\beta_j\) in total. Each return step contributes one \(R\). More formally a path on a polynomial representative composes the quotient and multiplication maps, yielding the same representative times the product of these factors in the terminal quotient. This calculation is legitimate even when an intermediate class vanishes, by (7). Thus
\[
       (Y_0^{2n}e)_0=(J^{2n})_{00}R^n,\qquad
       (Y_0^{2n+1}e)_0=0 .
\]
For \(n>m\) the factor \(R^n\) is zero. By (5) and (7), the induced functional on \(S[y]\) is exactly \(\lambda_{d,m}\), since \(t_n 2^n(D/2+m-n)_n=(2n-1)!!\). The kernel of the cyclic representation is contained in the radical of this functional. Their two quotient dimensions agree by (1), so the special fiber is \(A_{d,m}\).

**Nonzero fibers.** Filter by horizontal degree in \(S\). On a fixed horizontal degree the associated graded operator is block lower triangular with scalar diagonals \(\epsilon c_j\), since the reverse steps multiply by \(R\) and raise degree by two. Thus the generalized eigenspace for \(\epsilon c_j\) has dimension \(\dim V_j\). Let \(\Pi_j\) be its projector, a polynomial in \(Y_\epsilon\) by the univariate Chinese remainder theorem. The map
\[
      V_j\ \xrightarrow{\text{include}}\ V\
             \xrightarrow{\Pi_j}\ V\
             \xrightarrow{\text{project}}\ V_j
\]
is the identity modulo strictly degree-raising terms. On the associated graded its diagonal block is the projector polynomial evaluated at \(\epsilon c_j\), equal to one. The displayed map is therefore invertible, so \(\Pi_j\) maps the included \(V_j\) isomorphically as an \(S\)-module onto the entire generalized eigenspace. Each such module is the regular \(S/I_{m-j}\) module. Every endomorphism commuting with \(S\) is multiplication by an element of that algebra, determined by the image of one. In particular adjoining \(Y_\epsilon\) does not enlarge the image of \(S\) on a single eigenspace. The projectors separate the factors. The nonzero fiber is precisely \(\prod_{j=0}^m A_{D,m-j}\).

This proves the induction. For distinct real \(c_j\) all operators are real. The direct product can be approximated by real split algebras by applying the induction on each factor and taking their direct product. In terms of point schemes one can lift the image of \(y\) on each factor to a polynomial in \(x\) and use its graph over a smoothing of that factor. Distinct limiting \(y\)-coordinates keep these graphs disjoint. The \(\epsilon\to0\) limit then gives real smoothability in the Euclidean sense. Over \(\mathbb C\) this implies the usual Zariski closure assertion.

## 7. Closed recurrence weights

For implementing Section 6, the exact rational weights are
\[
 \boxed{\displaystyle
   \beta_j=\frac{j(2L-j+1)}{4(L-j)(L-j+1)},\qquad
   L=m+D/2,\quad 1\le j\le m.}                                    \tag{8}
\]
They are positive even at \(D=1,\ j=m\). To derive the formula, the tilted ratio from Section 4 has density proportional to \((1+T^2)^{-L-1/2}\). Indeed set \(Y=\sqrt{R}\,T\) in the Gaussian density and integrate the radial variable \(\sqrt R\). Denote this density by \(w\). The operator
\[
 \mathcal D=(1+T^2)\partial_T^2-(2L-1)T\partial_T
           =w^{-1}\partial_T\!\big((1+T^2)w\,\partial_T\big)
\]
is symmetric between any two polynomials whose degrees sum to at most \(2m\), since the boundary terms are \(O(|T|^{2m-2L})\) or smaller. Its diagonal in the monomial basis is \(-j(2L-j)\). For \(0\le j\le m\), the monic eigenpolynomials \(P_j\) are the monic orthogonal polynomials, of parity \(j\). Comparing the two leading coefficients yields
\[
             P_j(T)=T^j-\frac{j(j-1)}{4(L-j+1)}T^{j-2}+\cdots .
\]
For \(j=m+1\) use the same polynomial construction within its parity. The diagonal differs from the diagonal at every smaller degree of this parity, since the sum of the degrees is at most \(2m<2L\). This last eigenpolynomial is orthogonal to all degrees at most \(m-1\) by the same symmetry argument, which is all that is needed. For \(1\le j\le m\), the polynomial \(T P_j-P_{j+1}\) has degree at most \(j-1\) and is orthogonal to degrees at most \(j-2\), so equals \(\beta_j P_{j-1}\). Pairing with \(P_{j-1}\) gives the squared norm ratio and hence the square of the orthonormal off-diagonal coefficient. Comparing degree \(j-1\) gives (8). This derivation never assumes that \(P_{m+1}\) has finite squared norm.

## 8. A weighted version gives the middle-catalecticant border rank

**Claim.** For every nonsingular complex quadratic \(q\) of dimension \(d\ge1\) and every \(m\ge1\),
\[
             \underline{\operatorname{R}}_{\rm sym}(q^m)
                  =r_d(m):=\binom{d+m-1}{m}.
\]
Here the left side means the border Waring rank over \(\mathbb C\). The proof gives an apolar smoothable scheme of this length. In the real signature \((d-1,1)\) model below it also gives a limit of real *signed* sums of powers. It makes no real border-rank assertion for the positive definite form in dimension at least two.

The lower bound follows from the nonsingular middle pairing in Section 1, since a power of one linear form has middle matrix of rank one and the rank bound for sums is closed. Dimension one is immediate. In dimension two reduce to \((x_0y)^m\) and take the \(m\)-th forward difference in \(h\) of \((x_0+h y)^{2m}\) at zero, scaled by the step to the power \(-m\) and the reciprocal of \(m!\binom{2m}{m}\). This uses \(m+1\) powers. The limiting scheme in the chart with first coefficient one has ideal \((Y^{m+1})\).

For \(d\ge3\), put \(D=d-2\). Choose coordinates over \(\mathbb C\) in which
\[
         q=x_0 y+Q(z),\qquad Q(z)=\tfrac12\sum_{i=1}^D z_i^2 .
\]
The factorials of the distinguished variable \(x_0\) are essential. Introduce the polynomial and affine functional
\[
 f(y,z)=\sum_{n=0}^m \binom mn n!\,y^n Q(z)^{m-n},
 \qquad
 \ell(P)=\frac{P(\partial_z,\partial_y)f(0)}{m!},
 \qquad P\in S[Y],\quad S=\mathbb C[X_1,\ldots,X_D].
\]
The notation for the derivative means evaluate at zero after applying the operator. Writing \(\mu_\alpha=\mathbb E[G^\alpha]\) for a standard Gaussian in dimension \(D\), one obtains
\[
                  \ell(X^\alpha Y^b)
           =\begin{cases}
                b!\mu_\alpha,& |\alpha|+2b=2m,\\
                0,&\text{otherwise}.
             \end{cases}                                          \tag{9}
\]
Indeed \(\partial_z^\alpha Q(z)^{m-b}(0)=(m-b)!\mu_\alpha\) at the relevant degree. The factor \(b!\) from differentiation in \(y\) remains. In particular \(f\) is weighted homogeneous with weights \(1\) on \(z\) and \(2\) on \(y\).

For every homogeneous \(H(X_0,Y,X)\) of **ordinary** degree \(2m\) we have
\[
     H(\partial_{x_0},\partial_y,\partial_z)q^m(0)
                      =m!\,\ell\big(H(1,Y,X)\big).                \tag{10}
\]
On monomials a nonzero pairing requires the exponent on \(X_0\) to be the exponent \(b\) on \(Y\). Its derivative contributes the extra \(b!\) absorbed in \(f\). Homogenize a pair of polynomials of ordinary degrees at most \(m\) separately to degree \(m\) using \(X_0\), then apply (10) to their product. The resulting Gram matrix for \(\ell\) is the invertible middle matrix of \(q^m\) divided by \(m!\). Consequently the ordinary monomials of degree at most \(m\) in \(X,Y\) are independent in \(\operatorname{Ap}(f)\), giving length at least \(r_d(m)\). The construction below attains this length.

### Weighted Jacobi moments

Write \(R=\sum_i X_i^2\), \(k=\lfloor m/2\rfloor\), and
\[
    h_b=\frac{b!}{2^b(D/2+m-b)_b},\qquad 0\le b\le m .
\]
Tilt the Gaussian measure on \(G\) by \(R(G)^m/\mathbb E[R(G)^m]\) as in Section 4. Let \(E\) be an independent standard exponential random variable of mean one. Then \(T=E/R(G)\) has moments \(h_b\) through \(m\), since \(\mathbb E[E^b]=b!\). Its support is the positive half-line, so the moment pairing through degree \(k\) is positive definite.

Form orthonormal polynomials \(p_0=1,p_1,\ldots,p_k\) with positive leading coefficients. Write \(J\) for the symmetric tridiagonal matrix for multiplication by \(T\) in this basis, with off-diagonal entries \(\sqrt{\gamma_j}>0\) between positions \(j-1,j\) and diagonal \(a_j=\mathbb E_{\rm tilt}[Tp_j(T)^2]\) whenever \(2j+1\le m\). If \(m\) is even **set** \(a_k=0\). If \(m\) is odd the last diagonal is specified by the formula. Tridiagonality holds by transfer of the factor \(T\) to the lower-degree polynomial. For \(i\le k\), the coordinates of \(T^i\) are \(J^i e_0\), because the products needed to reach degree \(i\) use only degrees below \(k\) before the final multiplication. Therefore
\[
                 (J^b)_{00}=h_b\qquad(0\le b\le m).               \tag{11}
\]
For \(b=2i\), pair \(T^i\) with itself. For \(b=2i+1\), pair \(T^i\) with \(T\cdot T^i\). In the latter case each matrix entry used is an actual moment pairing, even at \(i=k\) when \(m\) is odd. The artificial last diagonal in the even case is never used. In particular no moment of order beyond \(m\) is required.

### Weighted block deformation

Now set
\[
     U_j=A_{D,m-2j},\qquad 0\le j\le k,\qquad U=\bigoplus_{j=0}^k U_j.
\]
These are the homogeneous algebras of Sections 1–7. The length calculation is
\[
 \dim U=\sum_{j=0}^k M_D(m-2j)
    =[t^m]\frac{1+t}{(1-t)^{D+1}(1-t^2)}
    =[t^m](1-t)^{-D-2}=r_d(m).                                   \tag{12}
\]
Let the \(X_i\) act as before by diagonal multiplication. Prescribe the \(S\)-linear operator representing \(Y\) by
\[
 \begin{array}{rll}
       U_j\longrightarrow U_j       & a_jR+\epsilon c_j, &0\le j\le k,\\
       U_{j-1}\longrightarrow U_j   &\text{natural quotient}, &1\le j\le k,\\
       U_j\longrightarrow U_{j-1}   &\gamma_j R^2, &1\le j\le k ,
 \end{array}                                                       \tag{13}
\]
where \(c_0,\ldots,c_k\) are distinct rationals. The two off-diagonal maps are well defined by iterating (7) twice. All unspecified blocks vanish. Write \(Y_\epsilon\) for this matrix. Exactly as in Section 6, \(e=(1,0,\ldots,0)\) is cyclic throughout, so these are flat quotient algebras with fixed vector space \(U\) and fixed \(S[Y]\)-polynomial basis.

At \(\epsilon=0\), a walk of length \(b\) returning to zero uses as many forward as reverse steps. A stationary step contributes \(a_j R\) while a matched pair contributes \(\gamma_j R^2\). Thus the scalar product of edge coefficients is the same as in \(J\), and every path contributes the common factor \(R^b\). Iterating (7) justifies this calculation even when some intermediate representative is zero in a quotient. It follows that
\[
               (Y_0^b e)_0=(J^b)_{00}\,R^b\text{ in } U_0 .
\]
For \(b>m\) this vanishes. Read \(\lambda_{D,m}\) on block zero. By (7) and (11) this induces the functional (9) on every monomial, since multiplying by \(R^b\) gives the factor \(2^b(D/2+m-b)_b\). The kernel of the cyclic representation therefore lies in the radical of \(\ell\). Its quotient has dimension \(r_d(m)\) by (12), and the radical quotient has dimension at least that large by (10). The kernels agree and the special fiber is \(\operatorname{Ap}(f)\).

At \(\epsilon\ne0\) the associated graded operator for horizontal degree in \(X\) again has block lower triangular form with scalar diagonals \(\epsilon c_j\), because the \(a_jR\) terms and the \(\gamma_j R^2\) terms strictly raise horizontal degree. The projector argument of Section 6 identifies this quotient algebra as \(\prod_{j=0}^k A_{D,m-2j}\). These algebras are smoothable by Section 6. Lifting the element representing \(Y\) on each factor to a polynomial in \(X\), and using its graph over point smoothings, gives smoothability of \(\operatorname{Ap}(f)\) in the same affine space. This also covers \(k=0\), when the product has a single factor.

### Returning to powers

The ordinary monomials \(\mathcal B=\{X^\alpha Y^b:|\alpha|+b\le m\}\) now form a basis by (10) and (12). In the smoothability limit keep this basis, which is valid nearby by openness of its determinant. Fix the covector with entries \(\ell(B)\) for \(B\in\mathcal B\) on the deformed algebras. Its values on all polynomials converge to those of \(\ell\) by convergence of coordinate multiplication matrices in this basis. On a reduced fiber of \(r_d(m)\) distinct points, a covector is a linear combination of evaluations at those points. Hence
\[
     q^m=\frac{m!}{(2m)!}\,
       \ell\!\left((x_0+yY+z\cdot X)^{2m}\right)                   \tag{14}
\]
is a limit of sums of at most \(r_d(m)\) weighted powers by (10). Complex coefficients can be absorbed into the linear forms. All smoothing operations in this coordinate model can be done over the reals with real weights by Section 6. This proves the claim.

For the projective apolar interpretation take the scheme in the chart \(X_0=1\) defined by the radical of the **pairing** for \(\ell\), which can be a nonreduced ideal. If a homogeneous test of degree \(i\le2m\) vanishes on this scheme, its product with any homogeneous test of degree \(2m-i\) pairs to zero with \(q^m\) by (10). This is the apolar ideal containment. Equation (14) independently supplies the border-rank conclusion without an assumption about arbitrary limits of spans.

## 9. Rational coefficients for the weighted recurrence

With \(L=m+D/2\), the entries in (13) have the closed forms
\[
 \boxed{\begin{aligned}
   a_j&=\tfrac12\left(\frac{(j+1)^2}{L-2j-1}
                          -\frac{j^2}{L-2j+1}\right),
        && 0\le 2j+1\le m,\\
   \gamma_j&=\frac{j^2(L-j+1)^2}
       {4(L-2j)(L-2j+1)^2(L-2j+2)},
        &&1\le j\le \lfloor m/2\rfloor .
 \end{aligned}}                                                   \tag{15}
\]
As above, take \(a_{m/2}=0\) for even \(m\). Extending the first line to that index can create a spurious zero denominator at \(D=2\). Every denominator in the stated ranges is strictly positive.

To prove the formulas first let \(D\) be a sufficiently large positive integer, so all moments through \(2k+2\) exist and \(L>2k+2\). Under the tilted measure \(R(G)/2\) has gamma distribution of shape \(L\) and rate one. Thus \(u=2T=E/(R(G)/2)\) has density \(w(u)=L(1+u)^{-L-1}\) on \(u>0\), by integrating the exponential survival function. The operator
\[
     \mathcal D=u(1+u)\partial_u^2+(1+(1-L)u)\partial_u
             =w^{-1}\partial_u\big(u(1+u)w\,\partial_u\big)
\]
is symmetric for polynomials of degree through \(k+1\), since the boundary term vanishes at zero and is \(O(u^{2k+2-L})\) at infinity. Its value on \(u^j\) is \(j(j-L)u^j+j^2u^{j-1}\). Distinct diagonal entries imply the monic eigenpolynomials are the monic orthogonal polynomials. Comparing coefficients gives
\[
  P_j=u^j+C_j u^{j-1}+D_j u^{j-2}+\cdots,\qquad
  C_j=-\frac{j^2}{L-2j+1},\qquad
  D_j=\frac{j^2(j-1)^2}{2(L-2j+1)(L-2j+2)} ,
\]
with terms of negative degree omitted. The coefficient on \(P_j\) in \(uP_j-P_{j+1}\) is \(C_j-C_{j+1}\), and the coefficient on \(P_{j-1}\) is
\[
 D_j-D_{j+1}-(C_j-C_{j+1}) C_j
     =\frac{j^2(L-j+1)^2}{(L-2j)(L-2j+1)^2(L-2j+2)}.
\]
The latter coefficient equals the ratio of consecutive monic squared norms by pairing with \(P_{j-1}\). Scaling from \(u\) to \(T=u/2\) divides the diagonal coefficient by two and the squared off-diagonal coefficient by four. This gives (15) for large \(D\).

For a fixed \(m\), all the coefficients in the specified ranges are rational functions of \(D\) by Gram–Schmidt in monic normalization. They use moments only through degree \(m\). These rational functions have no pole at positive integer \(D\) by strict Gram positivity there. Agreement at infinitely many large integers proves (15) for every positive integer \(D\). Equivalently the return-walk identities (11) for the displayed entries are rational identities directly, since each edge is traversed equally in both directions.

## 10. A pencil of quadratic forms

Fix \(d\ge3\) and notation as in Section 8. For arbitrary complex \(c=(c_0,\ldots,c_m)\), define
\[
             F_c=\sum_{b=0}^m c_b (x_0y)^b Q^{m-b}.
\]
Then \(\underline{\operatorname{R}}_{\rm sym}(F_c)\le r_d(m)\). Equality holds whenever the middle catalecticant is invertible. In particular the bound applies to every product \(\prod_{i=1}^m(Q+\lambda_i x_0y)\).

Indeed, in Section 8 replace the coefficient \(\binom mb\) in \(f\) by \(c_b\). This multiplies the corresponding entry of (9) and hence the required moment \(h_b\) by \(c_b/\binom mb\). Near the real binomial vector, normalize by \(c_0\) and restore this global scalar in the covector. The real moment Gram matrix on degrees through \(k\) stays positive definite, by continuity. The middle pairing also stays nonsingular. Gram–Schmidt and the proof of (11) require only this finite Gram positivity and the prescribed additional odd moment when \(m\) is odd. Thus all such nearby real coefficient vectors have the upper bound. A real open set in coefficient space is Zariski dense over \(\mathbb C\), while the border-rank upper bound is Zariski closed. This proves the corollary, with equality following from the middle rank lower bound.

If the middle pairing is nonsingular, the associated factorial-adjusted affine algebra is smoothable throughout that locus as well. To see this, every finite minor of order \(r_d(m)+1\) of its affine moment pairing vanishes identically in the \(c_b\), since it vanishes on the real open set above. On the nonsingular locus the ordinary monomials up to degree \(m\) are therefore a basis by (10). Their multiplication matrices depend regularly on \(c\) there, by the Gram inverse formula of Section 5. The closed smoothable locus pulls back to a closed subset containing the same dense set, proving the assertion. No smoothability assertion for these specific algebras on the singular locus is needed.

## 11. Checks and scope

The companion script [check_blocks.py](check_blocks.py) uses only integer and rational arithmetic. It verifies (8), (11), (12) and (15) through tests of return moments and dimensions for \(D\in\{1,2,3,4,11\}\), \(0\le m\le12\), both constructions. It checks all potentially nonzero monomial pairs of the factorial identity (10) for \(1\le D\le5\), \(0\le m\le6\). In dimension \(D=1\), it independently implements the two block deformations for \(0\le m\le5\), checking commutation, cyclic bases, special-fiber moments, and independent cyclic submodules on the nonzero fiber killed by the appropriate shifted powers. These small checks guard the formulas and indexing. The proof applies independently of their range.

[Flavi's theorem on ternary forms](https://arxiv.org/abs/2208.07921) already gives the dimension-three border rank. [Flavi, Jelisiejew and Michałek, Theorem 1.8 and Example 1.9](https://arxiv.org/pdf/2408.02754#page=4) obtain the analogous statement in arbitrary dimension for the twist dividing each coefficient by the factorial of its distinguished exponent. Section 8 instead adjusts the affine inverse polynomial by multiplying by this factorial before the deformation, and (10) recovers the original homogeneous power. Their [Theorem 2.13](https://arxiv.org/pdf/2408.02754#page=11) gives the classical middle-rank lower bound, also proved directly here in Section 1. These references document the distinction of the constructions. This note makes no priority claim. It establishes no exact Waring decomposition at the lower bound and gives no stability guarantee for numerical extrapolation of colliding points.
