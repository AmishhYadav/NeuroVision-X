# Unit 6 — Selective prediction and risk–coverage

Goal: explain what it means for a model to refuse, how a risk–coverage curve is drawn, and
why a refusal gate that works in distribution can still fail silently elsewhere.

## Read

1. `src/neurovision/uncertainty/risk_coverage.py`, module docstring (lines 1–24), then
   `risk_coverage_curve` (line 341), `oracle_curve` (line 381) and `random_curve`
   (line 413).
2. `src/neurovision/analysis/risk_gate.py`, module docstring (lines 1–9): the
   Learn-then-Test gate and what it promises.
3. `paper/sections/04_methods.tex`, §"Gates" (line 84): the deployed gate and the
   risk-targeted gate, and the four outcome cells (correct accept, silent failure,
   over-refusal, correct refusal).
4. `docs/research_docs/claims_and_evidence.md`: C33 (silent failure by cohort), C35
   (which signal detects failures where), C37 (risk-targeted gate).
5. `docs/research_docs/experiments.md`, note 47 (line 1741): the first end-to-end error
   budget.
6. Paper: `geifman2017selective` (Selective Classification for Deep Neural Networks) in
   `paper/refs.bib`. The project's own account of why the oracle and random curves are
   saved is in `docs/research_docs/lessons.md`, the entry beginning "`risk_coverage.csv`
   saves the oracle ceiling".

## Do by hand

Made-up numbers. Ten cases, one uncertainty score and one Dice each, already sorted from
least to most uncertain:

| Rank | Uncertainty | Dice |
|---|---|---|
| 1 | 0.05 | 0.95 |
| 2 | 0.10 | 0.92 |
| 3 | 0.15 | 0.90 |
| 4 | 0.20 | 0.80 |
| 5 | 0.30 | 0.85 |
| 6 | 0.40 | 0.88 |
| 7 | 0.50 | 0.93 |
| 8 | 0.60 | 0.75 |
| 9 | 0.70 | 0.40 |
| 10 | 0.80 | 0.60 |

1. Keep the k least-uncertain cases and compute the mean Dice of the kept cases at
   coverage 1.0, 0.8, 0.6, 0.4 and 0.2 (k = 10, 8, 6, 4, 2).
2. Oracle: at each coverage, keep the k cases with the highest Dice instead. Compute the
   same five means.
3. Random referral: what mean Dice do you expect at each coverage, on average?
4. At which coverages does the uncertainty ranking equal the oracle, and where is the gap
   widest? What in the table causes the gap?

## Questions to answer in your half-page

1. Define selective prediction, coverage and selective risk without using a formula you
   cannot explain. How is "usable" defined in the project's gates?
2. Why are the oracle curve and the random curve saved next to the model curve? What
   would it mean if the model curve sat on the random one?
3. The deployed gate promised nothing about the masks it accepted (§Gates). What does
   the Learn-then-Test gate promise instead, and what did C37 report on BraTS test
   against PED?
4. Note 47 and C33 reported silent failure by cohort. Read the three deployed rates in
   C33 and say why the same gate that looked sound on BraTS test was the worst on PED.
5. C35 found no single signal best everywhere. Which signal led in each cohort, and
   what does that say about relying on one uncertainty score?
6. What is the difference between an over-refusal and a silent failure, and why does
   the project count them separately?

## Your half-page

Written: ____ (by the author, without help)

<br>

<details>
<summary>Answer key (check only after writing)</summary>

Exercise 1: coverage 1.0: 0.798; 0.8: 0.8725; 0.6: 0.8833; 0.4: 0.8925; 0.2: 0.935

Exercise 2: coverage 1.0: 0.798; 0.8: 0.8725; 0.6: 0.905; 0.4: 0.925; 0.2: 0.94

Exercise 3: 0.798 at every coverage

Exercise 4: equal at coverage 1.0 and 0.8; widest gap at coverage 0.4 (0.925 against 0.8925)

</details>
