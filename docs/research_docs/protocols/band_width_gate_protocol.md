# Does the width of the volume band show an unusable mask? (EXPLORATORY)

**Written:** 2026-12-31 (IST), before its script exists and before any relation between the band's width and mask quality
was looked at. **Label:** exploratory; every cohort here has been read before. Not deposited; the order rests on the public
repository.

**Why.** The refusal gate is the weakest part of the tool: on SSA it passed 11 of 12 unusable masks (note 47). Every volume
interval of note 85 starts from two volumes the model gives for free, one from a strict and one from a generous threshold.
Where they lie far apart the model itself does not know how large the tumour is. That may be a better warning than the ones
in use.

**Already seen.** The registered comparison of five other signals (note 70: none is best everywhere); the median width of the
fitted interval per cohort (note 85). Not seen: any width beside any Dice or volume error of the same patient.

## Signals, higher means more suspicious

- **BW**: the larger, over WT and TC, of l(V at probability 0.1) - l(V at 0.9), with l(v) = ln(v + 0.5 cm3), raw masks. ET is
  left out, as in the deployed gate.
- **ENT**: mean foreground entropy, and **QC**: minus the smaller predicted Dice over WT and TC, both as registered in
  `preregistration_failure_detection.md`. A case without predicted tumour gets +infinity for ENT.

`neurovision` (deployed) only.

## Comparison

- Unusable masks: Dice below 0.7 on WT or TC (**T-Dice**); volume error above 25% on WT or ET (**T-Vol**). Both as registered.
- Cohorts: BraTS test 189, SSA 60, PED 99, BraTS-Africa held out 34, UCSF-PDGM 235. A cell with fewer than 5 unusable or
  5 usable cases leaves the family.
- Difference in AUROC, BW minus ENT and BW minus QC: at most 20 comparisons, paired bootstrap stratified by outcome (10,000,
  seed 42), one Holm correction. BETTER or WORSE only if the 95% interval excludes 0 and the adjusted p is below 0.05.

## As a gate

Cut-point set as for the deployed signals: refuse the worst 2% of BraTS validation. Read on every cohort: share refused,
share of unusable masks caught, share of usable masks refused; for BW alone, for the deployed predicted-Dice rule, and for
"refuse if either says so".

**The tool adopts BW as a second refusing signal only if**, on the three adult outside cohorts together (SSA, BraTS-Africa held
out, UCSF-PDGM; 329 patients) and for T-Dice, "either" catches at least 25 percentage points more of the unusable masks than
the deployed rule and refuses at most 5% of the usable ones. Otherwise nothing changes in the gate.

## Expected

1. For T-Vol, BW has the higher AUROC than ENT in at least 3 of the 5 cohorts.
2. On PED and T-Dice, BW is not BETTER than QC: the model is sure of itself there and wrong about the definition.
3. The adoption rule is not met: a cut at the worst 2% of BraTS validation is too loose for other hospitals.

A prediction that fails is reported as failed.

## Outputs

`outputs/band_width_gate/` mirrored to `results/band_width_gate/`: `per_case.csv`, `auroc.csv`, `family.csv`, `gate.csv`,
`summary.json`.

## Results

In `../experiments.md`: note 86, claim C50.
