# Calibration-draw check on the shifted cohorts: protocol (EXPLORATORY)

**Written:** 2026-12-22 (IST), before the script exists. **Label:** exploratory, outside the
confirmatory families (MasterPlan §B3 rule 4). Not externally registered; ordering rests on the git
history. Raised by the mock referee report of 2026-12-11, point 3
(`paper/reviews/mock_referee_2026-12-11.md`).

**Already seen when this was written.** A scratch pre-check on 2026-12-11 resampled the validation set
2,000 times for two models (`neurovision`, `baseline_unet3d`) at α = 0.10: SSA tumour core exceeded α in
every resample, PED whole tumour in 100% and 99%, SSA whole tumour in 83% and 33%. Every published frozen
cell (notes 69, 78, 79) has also been read. Not seen: nnU-Net, α 0.05 and 0.20, both lockboxes, and any
interval that varies the calibration set and the cohort together.

## Question

Conformal risk control promises a mean risk at or below α **averaged over calibration sets**. Each frozen
cell in the paper uses one calibration set (187 validation cases), one threshold, and an interval that
resamples only the cohort. How many of the violations could the choice of calibration set explain?

## Method

- Inputs: saved per-case miss-rate curves on the extended 73-point grid. Calibration: the 187 validation
  cases. Cohorts: BraTS test (189, reference only), SSA (60), PED (99), the BraTS-Africa lockbox (34) and
  the UCSF-PDGM lockbox (235). Three models, regions WT, TC and ET, α ∈ {0.05, 0.10, 0.20}, CRC only,
  same empty-reference convention as conformal v2 (ET empty: loss 0; TC and WT empty: excluded).
  No inference.
- 2,000 bootstrap resamples of the calibration cases (with replacement, same size), seed 42, the same
  resamples for every model. CRC is refitted on each with the published rule.
- Three intervals per cell, all percentile, 95%:
  1. **cohort only**: published threshold, cohort resampled. It should reproduce the published reading;
     it separates the change of interval type (the published ones are BCa) from the effect of interest;
  2. **calibration only**: cohort fixed, threshold refitted on each resample; also the share of resamples
     with risk above α;
  3. **both**: resample `b` of the calibration set paired with resample `b` of the cohort.
- Also the mean over calibration resamples of the risk on the fixed cohort, which estimates the quantity
  the guarantee is about.

## Reading rule, fixed now

- The verdict uses interval 3 and the published rule: VIOLATED if the lower limit is above α, holds if the
  upper limit is at or below α, otherwise inconclusive. The test split gets no verdict.
- A cell is read only if CRC was feasible in at least 95% of the resamples. Otherwise it is "not
  readable", because feasible resamples are the easy ones.
- **Primary count:** of the whole-tumour and tumour-core cells published as VIOLATED on the four shifted
  cohorts, how many stay VIOLATED. ET is reported separately.
- A cell that goes from VIOLATED to inconclusive is reported as "the published reading depends on the
  calibration set", and the paper says so. No published verdict is replaced: those are registered readings
  of the deployed threshold.

## Expected, and what the check can resolve

Tumour core on PED and SSA should stay VIOLATED at every α where it is clear now. Cells whose published
lower limit sits within about 0.01 of α are the ones likely to turn inconclusive (for example
`baseline_unet3d` SSA TC at 0.05 with 0.0504, `neurovision` PED WT at 0.10 with 0.108, UCSF TC at 0.10 with
0.103). Monte Carlo error with 2,000 resamples: at most 0.011 on a share, about 0.002 to 0.005 on a limit.

## What it can and cannot say

It says whether another draw of 187 cases **from the same BraTS population** would change the reading. It
does not cover a different calibration population, another training seed or another checkpoint. Resampling
validation cases cannot repair the fact that the checkpoints were selected on that split (see
`halftest_calibration_protocol.md`). Bootstrap resamples repeat cases, so the refitted thresholds vary a
little differently from thresholds fitted on truly new cases.

## Result (2026-12-22, run after the protocol commit `92b7522`; script at `aa32cc9`)

**Primary count: 27 of 33 stay VIOLATED.** The other six become inconclusive: `neurovision` UCSF TC at 0.10
(joint lower limit 0.0996); `baseline_unet3d` SSA TC, PED WT and lockbox SSA TC at 0.05; nnU-Net PED WT at 0.05
and lockbox SSA WT at 0.10. ET: 18 of 19 stay. Every cell with a published threshold was readable. As expected, tumour core on
PED and on both BraTS-Africa sets at 0.10 and 0.20 stays VIOLATED for every model, and the cells that turn are
ones whose published lower limit was within 0.007 of α. Not expected: `neurovision` PED WT at 0.10 stays.
With the cohort fixed, at least 97.4% of refitted thresholds exceed α in each of the 33 cells. Full reading:
`experiments.md` note 81; claim C45.
