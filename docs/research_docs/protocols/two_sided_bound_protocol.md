# A bound on both kinds of error: protocol (EXPLORATORY)

**Written:** 2026-12-22 (IST), before the script exists. **Label:** exploratory, outside the
confirmatory families (MasterPlan §B3 rule 4). Not externally registered; ordering rests on the git
history. Raised by the mock referee (`paper/reviews/mock_referee_2026-12-11.md`, m3): the paper shows
that a miss-rate bound cannot see over-segmentation and says a second bound is needed.

**Already seen when this was written.** Every published miss-rate cell; median precision, Dice and volume
ratio of the conformal masks (notes 69, 74); the false-core counts on UCSF-PDGM at threshold 0.5 (note 80);
the thick-slice volume change (note 71); two poor recalibrated masks (note 82). Not seen: the mean
over-draw rate defined below in any cohort, any threshold fitted on it, any window.

## Question

1. Can one threshold carry a promise on both errors, missed tumour and tumour drawn where there is none?
2. Does that two-sided promise survive the cohorts where the one-sided one was read?
3. Where it fails, could any threshold repair it, even one fitted on the cohort itself?

## Definitions

For case i, region r, threshold t, reference G and mask M(t) = {p >= t}:

- **miss rate** |G \ M| / |G|, as published (empty reference: ET loss 0; TC and WT excluded).
- **over-draw rate** |M \ G| / |M|, and 0 when M is empty. It is 1 minus precision. It is defined for a
  patient with no reference tumour in that region: any mask there scores 1. **No case is excluded.**

The miss rate never falls as t rises. The over-draw rate usually falls but need not, so it is replaced by its
running maximum over all thresholds t' >= t, which cannot rise with t. The bound on the running maximum also
bounds the over-draw rate itself.

## Method

Inputs: the saved per-case curves used in note 81 (187 validation cases for fitting; BraTS test 189, SSA 60,
PED 99, BraTS-Africa lockbox 34, UCSF-PDGM lockbox 235), extended 73-point grid, three models, three regions.
Same level for both errors, 0.05, 0.10, 0.20. No inference.

1. **Window.** The miss side gives a highest allowed threshold, the over-draw side a lowest allowed one. If the
   lowest is at or below the highest, every threshold between them satisfies both, and that range is the
   window. Otherwise the cell is **infeasible** and no threshold is issued.
   - RCPS (main): each side at delta 0.05, so both hold together with probability at least 0.90 (union bound).
     Same betting bound and case order (seed 42) as the published RCPS.
   - CRC (beside it): each side in expectation, the published rule applied to each loss.
2. **Operating point:** the grid threshold in the window nearest 0.5 (the tool's default); on a tie the lower.
3. **In-distribution check:** validation and test pooled (376) and halved at random 1,000 times, seed 42. RCPS
   holds in a cell if the share of halvings in which a window was issued and either held-out mean exceeds the
   level is at most 0.10 + 2 Monte Carlo standard errors. CRC holds if the mean of each held-out risk over the
   halvings with a window is at most the level + 2 Monte Carlo standard errors. The share of halvings with a
   window is always printed; below 0.90 the cell is "not readable".
4. **Frozen cells:** the window's operating point applied to each cohort. Each side gets the published verdict
   rule (95% bootstrap interval, 10,000 resamples). Two-sided verdict: VIOLATED if either side is, HOLDS if both
   hold, otherwise INCONCLUSIVE. The side that fails is named.
5. **Two-sided floor:** on each cohort, the smallest value over all thresholds of the larger of the two mean
   rates, with a percentile interval (2,000 resamples, minimum retaken in each). It is fitted on the cohort it
   describes, so it flatters the model. If its lower limit is above a level, no threshold, however chosen, keeps
   both errors at that level on that cohort.
6. **What the published bound hides (descriptive):** the mean over-draw rate, with interval, at the published
   CRC threshold for alpha 0.10, on every cohort and on the severity ladder.
7. **Sensitivity:** on an empty reference one stray voxel scores 1. Items 4 to 6 are repeated with masks under
   100 voxels (0.1 cm3) on an empty reference scored 0.

## Expected

- At 0.10 a window exists for WT and TC for all three models; at 0.05 for few or none; ET at 0.05 for none.
- The in-distribution check holds wherever a window is readable.
- UCSF tumour core: the over-draw side is VIOLATED for nnU-Net and the baseline U-Net.
- PED tumour core: the miss side is VIOLATED and the two-sided floor is above 0.20 for every model.
- Thick slices: over-draw rises with level while the miss rate falls.

A prediction that fails is reported as failed.

## What it can and cannot say

It turns "a second bound is needed" into a measured statement on the same cohorts. It is not a new conformal
method: it applies two published bounds and a union bound. Validation has no case without a tumour core, so
the over-draw side cannot have learnt about them; that is part of what is being shown. Averages over cases: one
patient with a wholly false core and one with a slightly loose outline count by their rates, not their volumes.

---

## Result (added 2026-12-22, after the single run)

Run once at `fa4a267`, 16 s, `results/conformal_two_sided/`. Every published one-sided CRC threshold and
mean miss rate was reproduced before anything was written. A second implementation in plain numpy (own
loader, no project code) matched all CRC windows, operating points, frozen means, one-sided over-draw means
and floors: 429 checks, no mismatch.

| Expected | Outcome |
|---|---|
| Window at 0.10 for WT and TC, all three models | **Met for CRC (6 of 6), NOT met for RCPS, the main guarantee (2 of 6: WT for `neurovision` and nnU-Net)** |
| Window at 0.05 for few or none; ET none | Met: none in any region, model or guarantee. ET has none at 0.10 either |
| In-distribution check holds wherever readable | Met: 24 of 24 readable cells hold; the other 30 are not readable |
| UCSF tumour core over-draw VIOLATED for nnU-Net and the baseline | Met wherever a threshold is issued (CRC 0.10 and 0.20, RCPS 0.20). RCPS at 0.10 issues none |
| PED tumour core: miss side VIOLATED, floor above 0.20, every model | Met (floors 0.356, 0.268, 0.486; lower limits 0.305, 0.239, 0.421) |
| Thick slices: over-draw rises while the miss rate falls | Met for WT. For TC over-draw rises, but the miss rate falls only at level 2 and then climbs back; nnU-Net ends above its clean value (0.097 against 0.094) |

Reading and numbers: `experiments.md` note 83, claim C46.
