# Unit 2 — Paired bootstrap, Wilcoxon, Holm, "inconclusive", TOST

Goal: be able to say what each test answered in this project, and what a wide interval
that spans zero does and does not let you write.

## Read

1. `src/neurovision/analysis/statistics.py`: `paired_bootstrap_ci` (line 382),
   `wilcoxon_signed_rank` (line 488), `holm_bonferroni` (line 632).
2. `src/neurovision/analysis/equivalence.py`: the module docstring (lines 1–21) and
   `paired_tost` (line 59).
3. `paper/sections/04_methods.tex`, §"Pre-registration and statistics" (line 119),
   especially the paragraph "Reading an interval".
4. `docs/research_docs/claims_and_evidence.md`, claim C1: the headline margin, its noise
   floor (D1, note 49), and the 184-case figures.
5. `docs/research_docs/experiments.md`, note 49 (line 1905), D1: the seed noise floor.
6. Paper: `holm1979simple` in `paper/refs.bib`.

## Do by hand

Made-up numbers. Paired ET Dice differences (model A minus model B) on ten cases:

`+0.03, +0.01, −0.02, +0.04, 0.00, +0.02, +0.05, −0.01, +0.03, +0.06`

1. Compute the mean difference over all ten cases.
2. For the Wilcoxon signed-rank test: drop the zero, rank the absolute values of the
   remaining nine (tied values share the average of their ranks), and compute W+ (sum of
   ranks of positive differences) and W−.
3. A bootstrap draw resamples the ten cases with replacement. The draw is the cases
   numbered 2, 2, 5, 7, 7, 7, 9, 10, 1, 4 (numbering the differences above from 1 to 10).
   Compute the mean difference of that draw. Explain in one line why thousands of such
   draws give an interval.
4. Holm: four comparisons gave raw p-values 0.030, 0.004, 0.011 and 0.20. Compute the
   Holm-adjusted p-values and say which comparisons are significant at 0.05.

## Questions to answer in your half-page

1. Why was the C1 margin quoted on all 189 test cases and again on the 184 cases with
   reference ET? What does each number answer, and why would quoting only the larger one
   be misleading?
2. D1 (note 49) was built to measure the seed-to-seed noise floor. What did it give for
   `dice_ET`, how was that used to read the C1 margin, and what does it not tell you?
3. The paper says "inconclusive" is not "equal". Using a result from this project where
   an interval straddled its margin, explain what you may write and what you may not.
4. How does TOST invert the burden of proof, and why must the margin be fixed before
   the data are seen? Name one place in this project where a margin was fixed in advance.
5. Why was Holm applied within a named family and not across everything the project
   computed? What would be lost if every p-value in the project went into one correction?
6. Wilcoxon and the bootstrap both appeared in the comparison tables. What does each
   one report that the other does not?

## Your half-page

Written: ____ (by the author, without help)

<br>

<details>
<summary>Answer key (check only after writing)</summary>

Exercise 1: 0.021

Exercise 2: ranks of absolute values 0.01, 0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.05, 0.06 are 1.5, 1.5, 3.5, 3.5, 5.5, 5.5, 7, 8, 9. W+ = 40, W− = 5

Exercise 3: 0.033 (drawn differences 0.01, 0.01, 0.00, 0.05, 0.05, 0.05, 0.03, 0.06, 0.03, 0.04; sum 0.33)

Exercise 4: adjusted p 0.016 (for 0.004), 0.033 (for 0.011), 0.060 (for 0.030), 0.20; significant: the first two

</details>
