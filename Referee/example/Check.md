# Exact graph check for five variables and a cube

Private computational supplement to [the draft](../Ordinary-powers.tex), §§2–5. This checks one instance over the rationals. It makes no inference about other dimensions, exact Waring rank or floating-point stability.

Run from the workspace root with Python 3.9+ and python-flint (tested with 3.9.6 and 0.6.0).

```sh
python3 -B Referee/example/check.py
```

[The recorded output](check.log) lists each graph polynomial in ascending powers of \(R\). The last line reports the assertions passed.

### Graphs at splitting parameter one

Write \(k\) for the Gaussian count **before** splitting, \(Z=X_k\), \(R=2B+\sum_{i<k}X_i^2\), and choose \(c_j=j\). For \((k,r)=(3,3)\), the factors have lengths \(20,10,4,1\). Their equations over the respective old algebras are \(Z=h_j(R)\), where
\[
 h_0=-R/8-R^2/128-R^3/512,\quad h_1=1-R/4-R^2/16,\quad
 h_2=2-5R/8,\quad h_3=3 .
\]

The script computes \(\beta_0=0\) and \(\beta_i=\|p_i\|^2/\|p_{i-1}\|^2\) from the draft's inner product. Starting with \(d_{-1}=0,d_0=1\), it uses
\[
 d_{i+1}=(Z-i)d_i-\beta_i R d_{i-1}.
\]
At \(R=0\), \(d_{r+1}\) has simple roots \(0,\ldots,r\). Lift root \(j\) coefficient by coefficient modulo \(R^{r-j+1}\), which vanishes in the old factor.

**Independent check of the lifts.** At every node, the script computes multiplication matrices from the full moment pairing through weight \(2r\), checking rank and an invertible minor on ordinary degrees through \(r\). It verifies the old module inclusions and checks that the deformed orbit matrix \(P\) at one is unitriangular. Let \(E\) evaluate the same monomials on the candidate graphs. The script inverts \(W=EP^{-1}\) and verifies that it takes the unit to the tuple of units and intertwines every coordinate matrix. This certifies the entire algebra split, including nilpotents.

### Distinct points and homogeneous limit

For local parameter \(s\), descend with child parameter \(s^{2r+1}\) and row covector multiplied by \(H(s)^{-1}W^{-1}\). Lift child points by the graph and then scale each coordinate by \(s^{w_Y}\). At the companion leaf, evaluation on \(B=as\) scales \(B^i\) by \(s^i\). Thus the common pole bound for the weights \(\lambda_q(t)\) is \(D=6(1+7+7^2)+3\cdot7^3=1371\).

The 35 point vectors are pairwise distinct modulo \(t^{D+1}\), hence distinct generically. All weights are nonzero rational functions. The script checks all 210 coefficients of
\[
 t^D\frac{3!}{6!}\sum_q\lambda_q(t)(u+vB_q+x\cdot X_q)^6
 \equiv t^D\left(uv+\tfrac12\sum_i x_i^2\right)^3\pmod{t^{D+1}}.
\]
The congruence tests every possible negative power of the unscaled sum as well as its constant term.
