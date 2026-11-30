# Half-test calibration check — protocol (EXPLORATORY)

**Written:** 2026-12-01 (IST), before any number of this analysis exists. **Label:** exploratory,
outside the six confirmatory families (MasterPlan §B3 rule 4). Not externally registered; ordering
rests on the git history. Raised by internal review round 1, item M7
(`paper/reviews/review_round1_2026-12-01.md`).

## Question

Every checkpoint was selected on the BraTS validation split, and the conformal thresholds were
fitted on that same split (paper §7, "the calibration split is not clean"). Does fitting on cases
the checkpoint never saw during selection change the in-distribution result?

## Method

- Inputs: the saved per-case loss curves on the extended 73-point grid for the 189 BraTS **test**
  cases, three models (`neurovision`, `baseline_unet3d`, `nnunet_gatea`), regions WT, TC, ET, same
  empty-reference convention as conformal v2. No inference.
- 1,000 random halvings of the test split (94 calibration / 95 evaluation), seed 42. On each halving
  fit CRC and RCPS (δ = 0.1) with the conformal v2 fitters on the calibration half; read the mean
  miss rate on the evaluation half. α ∈ {0.05, 0.10, 0.20}.
- Per cell report: feasible fraction, mean realised risk with MCSE, P(realised > α) with MCSE, and the
  same two quantities from the existing val+test re-splits (`results/conformal_v2*/resplits.csv`).
- Reading rule, fixed now: CRC "consistent" if mean realised ≤ α + 2 MCSE; RCPS "consistent" if
  P(realised > α) ≤ δ + 2 MCSE; otherwise "differs". Also report the median fitted threshold on
  test halves against the val-fitted threshold.

## Expected

No material change: val-fitted thresholds were not optimistic on test in v1/v2 (realised risk below
α at point estimate). ET at α 0.05 is expected to fail again at the miss floor, as in the re-splits.
Smallest resolvable effect: with 1,000 halvings the MCSE of the mean realised risk is of order 0.001,
so a shift of ~0.005 in mean risk is visible; half-size calibration sets (94) make RCPS more
conservative than the 187-case val fit, which is a known cost, not a finding.

## What it can and cannot say

It removes checkpoint-selection contamination from the calibration set. It does not add
independent patients (test is still one random split of BraTS 2021), and it is not a per-site check.

## Result (2026-12-01, run after the protocol commit `faa3a91`; script `scripts/conformal_halftest.py`)

53 of 54 cells **consistent**, 1 **differs**: `neurovision` ET RCPS α 0.05 (P(realised > α) 0.204
against 0.1 + 2 MCSE = 0.18, only 93 of 1,000 halvings feasible — the ET miss floor again, as in the
val+test re-splits, where the same cell FAILS at 0.679). Mean realised risk on the evaluation halves
was below α in every cell (CRC by 0.007–0.053, RCPS by 0.004–0.058) and usually 0.003–0.012 below the
val+test re-split mean. Three cells that FAIL in the val+test re-splits are consistent here
(`neurovision` ET α 0.05 CRC, `baseline_unet3d` TC α 0.10 RCPS, nnU-Net ET α 0.05 RCPS). Reading:
fitting on cases never used for checkpoint selection did **not** make the in-distribution bound
look worse; the val-selection caveat stands as a caveat but shows no measurable optimism.
Hand check: an independent CRC implementation with different random draws gave 0.0894 vs 0.0883
(`neurovision` WT α 0.10), within Monte Carlo error. Files: `results/conformal_halftest/`.
