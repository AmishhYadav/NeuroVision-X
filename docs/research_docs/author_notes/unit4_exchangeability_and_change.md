# Unit 4 — Exchangeability and the three kinds of change

Goal: say exactly which assumption the conformal bound rests on, and sort each failure
the project measured into acquisition, population or label definition.

## Read

1. `paper/sections/03_setting.tex`, §"A taxonomy of change" (line 41) and its table.
2. `paper/sections/05_results.tex`, §"Real cohorts: SSA and PED" (line 49) and §"Label
   definition" (line 62).
3. `docs/research_docs/claims_and_evidence.md`: C14 (the guarantee under change), C36
   (severity ladder), C31 (what local data restored).
4. `docs/research_docs/experiments.md`, note 42 (line 1361) for the first measurement,
   and note 69 for the conformal v2 re-run (C34 points to it).
5. `docs/research_docs/project_review_2026-11-15.md`: look for why the thesis wording
   "fails in proportion to the shift" was retired.
6. Papers: `tibshirani2019covariate` (Conformal Prediction Under Covariate Shift) and
   `barber2023beyond` (Conformal prediction beyond exchangeability) in `paper/refs.bib`.
   Read the introductions only.

## Do by hand

Made-up numbers. A threshold was calibrated so that the target miss rate is α = 0.20.
It was applied frozen to three small cohorts. Per-case miss rates:

| Cohort | Case miss rates |
|---|---|
| X: same scanners and protocol as calibration | 0.10, 0.20, 0.15, 0.25, 0.30 |
| Y: a new scanner, same labels | 0.20, 0.30, 0.35, 0.25, 0.40 |
| Z: same scanner, different label definition | 0.60, 0.55, 0.70, 0.65, 0.50 |

1. Compute the realised mean miss rate of each cohort and compare with α.
2. Exchangeability, concretely: nine calibration cases and one new case are
   exchangeable. If you shuffled the ten losses and read them in order, what is the
   chance that the new case has one of the two largest losses?
3. Label each cohort X, Y, Z with the kind of change it stands for (none, acquisition,
   population, label definition). Then write one sentence on why Z cannot be repaired
   by choosing a different threshold.

## Questions to answer in your half-page

1. State exchangeability without the word "distribution" more than once. Why did the
   bound hold on BraTS test (C13) with no extra assumption about the model?
2. What are the three kinds of change, and which cohort or experiment in this project
   realised each? Which of them was a controlled axis, and which cohorts changed more
   than one thing at once?
3. Why is PED tumour core not "shift" in the sense of a harder version of BraTS? Use
   the label-definition argument and the numbers in C14 for PED tumour core.
4. Why did the project retire the wording "fails in proportion to the shift"? What would
   it take to put that claim back?
5. SSA was called the cleaner covariate-shift evidence in the paper. Why, and what
   still could not be separated even there?
6. C31 reported a recovery for PED tumour core but none for SSA tumour core. What does
   each result tell you about what local data can and cannot repair, and what limit is
   written into the claim's first words?

## Your half-page

Written: ____ (by the author, without help)

<br>

<details>
<summary>Answer key (check only after writing)</summary>

Exercise 1: X 0.20, Y 0.30, Z 0.60

Exercise 2: 0.2

</details>
