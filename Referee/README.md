# Ordinary powers of complex quadrics

[Four-page private note](Ordinary-powers.pdf) · [LaTeX source](Ordinary-powers.tex) · [Source check](Literature.md)

**Status as of 12 December 2026.** The proof survived internal mathematical review by AI agents. No external referee has evaluated this manuscript. Nothing has been submitted or posted. The public literature search found no exact general match in the sources checked and cannot establish priority. The LaTeX file contains the complete mathematics. The PDF adds running heads and page numbers.

For a nonsingular complex quadratic in \(d\) variables and \(m\ge1\), the proposed proof gives symmetric border rank \(\binom{d+m-1}m\) for the ordinary power. The case \(d=1\) is immediate. The proof for \(d\ge2\) smooths the corrected local apolar scheme of Kapustka, Kapustka and Ranestad. Their earlier construction, length and cactus rank are credited on the first page. The note rederives the length. The more general smoothability claim for the full homogeneous apolar algebra is outside the scope of these four pages.

## Reading the argument

| Where | Point to check | Resolution |
|---|---|---|
| §1 | Which power is represented? | The inverse system has coefficients \(m!/(m-b)!\) on \(h^{m-b}v^b\). The derivative in \(v\) supplies \(b!\). |
| §2, (2)–(3) | Orthogonal subspaces could be smaller than the claimed regular modules | Monicity covers low weights. Positivity and perfect pairing cover high weights. Only then do the restricted pairings identify both inclusions of each kernel. |
| §3, (5) | A module deformation need not give an embedded algebra | A commuting tuple acts on a cyclic vector. Polynomial orbit columns are unitriangular. The kernel is an ideal and the quotient is a free module over the parameter ring. |
| §3, last two paragraphs | A spectral summand is initially only an old-ring module | The filtered projector is invertible on the indicated summand onto its image. The new operator acts by an element of the old quotient. The projected unit generates the whole component, giving the graph ideal. |
| §4, (6) | Nonzero fibers from §3 can be nonreduced | Smooth the graph factors at the fixed separation parameter one. A weighted dilation of that polynomial family has the required special fiber and distinct generic points. No choice of graph representatives varying with the separation parameter is needed. |
| §5, (7) | A limit of spans can lose information | A single covector is held fixed on the matrix space. Its polynomial moments converge even if evaluation weights diverge. The elementary Gaussian middle pairing gives the lower bound. |

## Review history

1. A [blind reconstruction](internal/BlindReconstruction.md) began with only the factorial moment functional and a smoothability question. The reviewer proposed a recurrence in a radial variable. This is an alternative internal argument and is not a dependency of the note.
2. The same reviewer then opened the [earlier proof](../Review/OneStep.md) and recorded a [second-stage check](internal/BlindAfter.md). A different reviewer saw that proof from the start and supplied a [line-by-line algebra audit](internal/AlgebraAudit.md), including the single-parameter construction.
3. A [fresh internal reader](internal/FirstReport.md) evaluated the standalone proof before the final clarifications. The note incorporates the discriminant argument and explicit matrix expression recommended there. The cited literature was checked separately.
4. The [earlier comparison](../Review/Prior.md) also addresses the square case and the distinction from the twisted local algebra for higher powers.

The theorem concerns limits over the complex numbers. It gives no matching general upper bound for exact Waring rank, and no claim of stable floating-point evaluation.

## One exact example

[Five variables, third power](example/Check.md) · [Exact script](example/check.py) · [Recorded output](example/check.log)

At the first split the 35-dimensional quotient separates into graphs of lengths 20, 10, 4 and 1. Exact rational calculations check the coordinate intertwiners throughout the recursion and the final 210 homogeneous coefficients, including cancellation of every possible negative Laurent power. A rerun matched the log exactly. This is a finite check of formulas and conventions, separate from the proof.
