# Ordinary powers of nonsingular complex quadrics

Internal literature check, 12 December 2026. I found no public proof or counterexample in the sources checked for
\(\underline{\mathrm R}_{\rm sym}(Q^d)=\binom{m+d-1}{d}\)
for every \(m\)-variable nonsingular \(Q\) and \(d\ge1\), or for smoothability of the specific local scheme below in all dimensions. Priority remains unverified. Page numbers refer to the linked versions.

## Scope of the results

* [Flavi, Thm. 4.5, p. 14](https://arxiv.org/pdf/2208.07921v2#page=14) proves ordinary symmetric border rank for ternary quadrics. [Flavi, 2025, pp. 79–80, Cor. 5.39](https://arxiv.org/pdf/2411.03161v2#page=79) distinguishes exact Waring rank 11 from border rank 10 for a nonsingular ternary cube.
* [Kapustka–Kapustka–Ranestad, v1, Prop. 1.1, p. 2](https://arxiv.org/pdf/2409.13352v1#page=2) give ordinary cactus rank, middle catalecticant rank and the Hilbert function. [§2, pp. 5–7](https://arxiv.org/pdf/2409.13352v1#page=5) constructs the local Gorenstein scheme \(\Gamma_0\) at an isotropic point. For \(Q=uz+q(x)\), its affine inverse system is \(\sum_k\binom dk k!\,q^{d-k}z^k\). The displayed expansion fixes the factorial convention. The leading terms listed on p. 6 overlap, so a standalone proof should independently justify the length.
* KKR use \(n=m-1\). Their [p. 3](https://arxiv.org/pdf/2409.13352v1#page=3) smoothability sentence cannot be used for arbitrary finite schemes in \(\mathbb P^3\). For \(m\le4\), **Gorenstein** suffices by [Casnati–Notari, Prop. 2.3 and Cor. 2.4, p. 5](https://arxiv.org/pdf/0803.1135#page=5). Thus the four-variable conclusion follows already by combination.
* [Flavi–Jelisiejew–Michałek, final v2, Thms. 1.1, 1.8 and Ex. 1.9, pp. 2–4](https://arxiv.org/pdf/2408.02754v2#page=2) prove smoothability of \(\operatorname{Spec}\operatorname{Ap}((q+z)^d)\), apolar to \(\operatorname{tw}(Q^d)\) with \(u^k\)-coefficients **divided** by \(k!\). [Prop. 2.8, Thm. 2.13 and (2.14), pp. 10–11](https://arxiv.org/pdf/2408.02754v2#page=10) give the twist correspondence, ordinary lower bound and border ≤ smoothable. [Ex. 5.4, p. 23](https://arxiv.org/pdf/2408.02754v2#page=23) obstructs removing the twist for a cubic base. It leaves quadrics open.

## Search and limitations

Searched public web and arXiv full text for both titles and IDs, powers of quadrics or quadratic forms, border Waring rank, smoothability and apolar schemes. Checked [KKR history](https://arxiv.org/abs/2409.13352) and [FJM history](https://arxiv.org/abs/2408.02754) against the [journal listing](https://doi.org/10.1093/imrn/rnaf277). OpenAlex returned [zero citing KKR](https://api.openalex.org/works?filter=cites:W4403755312) and [three citing FJM](https://api.openalex.org/works?filter=cites:W4414437680), namely KKR, [Doležálek–Michałek, p. 3](https://arxiv.org/pdf/2602.12762#page=3) on apolarity terminology and [Alman–Li, Remark 30, p. 22](https://drops.dagstuhl.de/storage/00lipics/lipics-vol383-ccc2026/LIPIcs.CCC.2026.36/LIPIcs.CCC.2026.36.pdf#page=22) on a partition tensor.

Following Flavi citations, [Mańdziuk, pp. 2–3](https://arxiv.org/pdf/2609.12121#page=2) proves lower bounds for different tensors. [Flavi–Obcowska–Seynnaeve, p. 1](https://arxiv.org/pdf/2606.23814#page=1) classify certain concise forms of border rank \(m\), below the target for \(m,d>1\). A nonsymmetric upper bound alone would not imply the symmetric one.

OpenCitations showed zero for both seed DOIs, Crossref zero for FJM and Semantic Scholar rate-limited arXiv requests. Citation lag and unindexed manuscripts remain possible. Raw public search records are retained separately in the working directory.
