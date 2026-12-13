# Symmetric border rank of ordinary powers of quadrics

**Private AI-assisted mathematical draft · 13 December 2026.** The argument has received internal review only. Independent expert review and priority remain open.

For a nonsingular complex quadratic form $Q$ in $d$ variables and a positive integer $m$, the [four-page manuscript](Referee/Ordinary-powers.pdf) proposes

$$
\underline{\mathrm R}_{\mathrm{sym}}(Q^m)=\binom{d+m-1}{m}.
$$

The candidate contribution is a polynomial family that deforms a known local apolar scheme to distinct points. The construction of that scheme, its length and the cactus-rank result are credited to Kapustka, Kapustka and Ranestad in the [source comparison](Referee/Literature.md). The asserted upper bound allows limits of sums of powers. Exact Waring rank and stable floating-point evaluation are separate issues.

## Read and review

- [LaTeX source](Referee/Ordinary-powers.tex) contains the full argument. The [proof guide](Referee/README.md) maps each delicate step to its section.
- [Algebra audit](Referee/internal/AlgebraAudit.md) examines the embedded deformation. [Internal reader report](Referee/internal/FirstReport.md) records feedback on an earlier version.
- [Longer derivation](Proof.md) and [one-coordinate argument](Review/OneStep.md) provide background. The four-page manuscript sets the scope of this claim.

## Verify the example

Use Python 3.12 and `python-flint==0.9.0` with assertions enabled. From the repository root run

```sh
python3 -B Referee/example/check.py | diff - Referee/example/check.log
python3 -B check_blocks.py
```

The [five-variable example](Referee/example/Check.md) checks 35 distinct point expansions and all 210 coefficients of a sextic over the rationals. The first command should produce no difference. The second checks small instances of the block formulas in the longer derivation. These computations test the formulas in finite cases. The general assertion rests on the proof.

To typeset the source, run `pdflatex Ordinary-powers.tex` twice in a scratch copy of `Referee/` with the standard geometry, AMS and hyperref packages. The supplied PDF includes running heads and page numbers.
