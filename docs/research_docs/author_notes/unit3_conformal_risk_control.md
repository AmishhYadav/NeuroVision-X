# Unit 3 — Conformal risk control, from the formula, by hand

Goal: compute the project's threshold with a pencil, and say in your own words what the
"+1" does and what the guarantee is about.

## Read

1. `src/neurovision/uncertainty/conformal.py`, `fit_threshold_crc` (line 822) and the
   line `adjusted = (n * risk_curve + bound) / (n + 1)` inside it. Then `fit_threshold`
   (line 497) for the same rule with the full explanation.
2. Same file, `CaseLossCurve` (line 240): what the loss is (the miss rate, false negatives
   over reference voxels) and what happens to a case with an empty reference
   (`empty_gt`, `miss_rate_with`).
3. `paper/sections/04_methods.tex`, §"Risk, CRC and RCPS" (line 4).
4. `docs/research_docs/claims_and_evidence.md`: C13 (in distribution) and C34 (what
   happened when α sat below a model's own miss floor).
5. `docs/research_docs/experiments.md`, note 42 (line 1361), the first conformal run.
6. Paper: `angelopoulos2024crc` in `paper/refs.bib` (Conformal Risk Control). Read the
   statement of the main theorem only.

## Do by hand

Made-up numbers. Ten calibration cases, loss = miss rate of one region. Each row is one
case; each column is a probability threshold τ. A higher τ gives a smaller mask, so the
loss can only go up along a row.

| Case | τ 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 | 0.12 | 0.20 | 0.30 |
| 2 | 0 | 0 | 0 | 0 | 0 | 0.07 | 0.15 |
| 3 | 0 | 0 | 0 | 0.15 | 0.20 | 0.20 | 0.28 |
| 4 | 0 | 0 | 0 | 0 | 0.10 | 0.15 | 0.15 |
| 5 | 0 | 0 | 0 | 0 | 0 | 0.06 | 0.14 |
| 6 | 0 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0.11 |
| 8 | 0 | 0 | 0 | 0.08 | 0.10 | 0.10 | 0.10 |
| 9 | 0 | 0 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| 10 | 0 | 0 | 0 | 0 | 0.06 | 0.10 | 0.10 |

No case has an empty reference. Loss bound B = 1. Target α = 0.1.

1. For each τ, compute the mean loss R(τ) over the ten cases.
2. For each τ, compute the adjusted risk (n × R(τ) + B) / (n + 1), with n = 10.
3. Which τ values satisfy adjusted risk ≤ α? The project takes the largest. Write
   down τ̂.
4. Repeat step 3 without the correction (accept any τ with R(τ) ≤ α). Which τ does that
   pick, and which of the two thresholds would you expect to miss more on a new case?
5. Repeat step 3 with α = 0.05. What happens? Find the smallest adjusted risk anywhere
   on the grid, and link it to the `feasible` field in `ConformalFit`.

## Questions to answer in your half-page

1. In words, what does the threshold guarantee, and for which quantity (a single case,
   or an average over new cases)? Say what the guarantee does not promise for one
   patient.
2. Why is the "+1" (really "+B") in the numerator there? What does it stand for?
3. Why must the loss be non-decreasing in τ, and what does the code do if the data
   violate that?
4. The project excluded cases with an empty reference from the calibration set by
   default. What is the miss rate of such a case, and why was it neither 0 nor 1?
   Find the alternative in `fit_threshold_crc` and say what it changes.
5. C13 reported the bound held in distribution, and C34 reported a few failures in
   distribution. What was special about those cells, and why does that not contradict
   the theorem?
6. Why was a threshold fitted on the validation split and then applied frozen to test?
   What would be wrong with fitting it on test?

## Your half-page

Written: ____ (by the author, without help)

<br>

<details>
<summary>Answer key (check only after writing)</summary>

Exercise 1: R(τ) = 0, 0.002, 0.007, 0.030, 0.065, 0.095, 0.140

Exercise 2: adjusted risk = 0.0909, 0.0927, 0.0973, 0.1182, 0.1500, 0.1773, 0.2182

Exercise 3: τ̂ = 0.4

Exercise 4: 0.7

Exercise 5: no τ is feasible; smallest adjusted risk 0.0909 (at τ 0.2)

</details>
