# Can a hospital's unlabelled scans repair the miss-rate limit? (EXPLORATORY)

**Written:** 2026-12-31 (IST), before its script exists and before any weight or weighted threshold was computed.
**Label:** exploratory; every cohort here has been read before. Not deposited; the order rests on the public repository.

**Why.** The paper shows that 5 to 40 outlined local cases restore the whole-tumour limit at a new hospital (C39). An outline costs an
expert about an hour; a scan without one costs nothing. If only the images or the patients changed, and not what the labels mean,
theory offers a repair that needs no outline: count each calibration case by how much it resembles the hospital's own scans (weighted
conformal risk control, Angelopoulos et al. 2024; Tibshirani et al. 2019). The paper lists this as not tried. For volume intervals it
has been tried and helped in part (Lambert et al. 2024); for a miss-rate limit on a segmentation we found no test.

**Already seen.** Every published frozen cell (33 of them VIOLATED on whole tumour and tumour core), the labelled repair (note 74), and
that an image-statistics score separates some cohorts from BraTS (note 56). **Not seen:** any likelihood ratio, any weighted threshold.

## Method

For one model, one hospital, one region and one alpha.

1. **Calibration cases:** the 187 BraTS validation cases with their saved miss-rate curves, as published (TC and WT cases with an empty
   reference left out, ET ones count as loss 0).
2. **The hospital:** SSA (60), PED (99), BraTS-Africa held out (34), UCSF-PDGM (235). Its scans are used without labels to estimate the
   ratio; its labels are used only to read the result.
3. **Likelihood ratio.** A logistic regression tells the hospital's scans from the 189 BraTS test cases (used for nothing else here).
   Both sides are cut into the same 5 folds; the ratio for a patient of fold k comes from the other four. Ratio = p / (1 - p), classes
   balanced, ridge penalty C = 1, no tuning. A constant factor cancels in step 4.
4. **Threshold for patient x:** the largest grid threshold t with (sum_i w_i L_i(t) + w(x)) / (sum_i w_i + w(x)) <= alpha. If none
   qualifies, no promise can be made for that patient.
5. Twenty random fold assignments (seeds 42 to 61). A patient's miss rate is the mean over the assignments in which a threshold exists.

**Two descriptions of a scan**, each fixed now:

- **IMG:** the 46 input statistics of the out-of-distribution score, standardised on the 875 BraTS training cases, first five principal
  components of those cases, each scaled to unit variance.
- **OUT:** what the model itself says, without any reference: for ET, TC and WT the log volume at probability 0.5 and the log ratio of
  the volumes at 0.1 and 0.9, both with l(v) = ln(v + 0.5 cm3); standardised on the 189 BraTS test cases.

**Check before anything is read:** with all weights equal to 1 the script must return every published CRC threshold and miss rate.

**Control:** BraTS test against itself, one half as the hospital and the other as the BraTS side, then swapped. Nothing shifted, so
nothing may break.

## Readings

Per cell (3 models, 4 hospitals and the control, 3 regions, alpha 0.05, 0.10, 0.20, IMG and OUT; WT and TC are the main ones):

- **share** of patients with a threshold, over patients and fold assignments;
- **mean miss rate** with a 95% bootstrap interval over patients (10,000, seed 42); VIOLATED, HOLDS or INCONCLUSIVE as published;
- the cross-fitted AUROC of the classifier, and the effective size of the calibration set, (sum w)^2 / sum w^2, median over patients;
- median volume ratio and median Dice of the masks, beside those of the frozen threshold.

A published violation is **repaired** if at least 90% of the patients have a threshold and the mean miss rate is at most alpha: the
rule that defines "cases needed" for labelled repair.

**Unlabelled scans count as a substitute for outlined ones only if** one and the same description repairs at least 80% of the 24
violated cells that are not paediatric tumour core, and no cell that was not VIOLATED becomes so. Otherwise the advice to a new site
stays as it is: outline local cases.

## Expected

1. IMG tells SSA, PED and the held-out BraTS-Africa cases from BraTS with an AUROC above 0.9, UCSF-PDGM (a training site) below 0.8.
2. With IMG the effective calibration size falls below 20 on SSA and PED, and it repairs fewer than half of the 24 cells.
3. OUT repairs more cells than IMG, but fewer than 80%.
4. Paediatric tumour core is repaired in 0 of 9 cells by either: there the label changed, and no weight on images can see that.
5. No cell that was not VIOLATED becomes VIOLATED, and the control holds.
6. Every repaired cell pays with larger masks than the frozen threshold gave.

A prediction that fails is reported as failed.

## Outputs

`outputs/unlabelled_site/` mirrored to `results/unlabelled_site/`: `cells.csv`, `ratios.csv` (AUROC, effective sizes), `summary.json`
(repaired counts, the decision, the check with equal weights).

## Result (2026-12-31, note 89, claim C53)

Script `d582141`, committed before its run. With equal weights it returned all 135 published cells. A second program written from
this file alone agrees in all 270 cells.

| | IMG | OUT |
|---|---|---|
| Repaired, of the 24 cells outside paediatric core | 11 | 12 |
| Repaired, of the 9 paediatric core cells | 0 | 0 |
| Newly VIOLATED cells | 2 | 10 |

**Unlabelled scans do not count as a substitute for outlined ones.** Written expectations: 3, 4 and 6 met. 1 not met (AUROC 0.94 and
0.94 on the African cohorts, but 0.86 on PED and 0.83 on UCSF-PDGM). 2 met in part (effective size 1.4 on SSA but 21.4 on PED; 11 of
24 is fewer than half). 5 not met: 12 cells broke that had not been broken, though the control held.

**Clarified before the run:** "no cell" in the rule for a substitute counts enhancing tumour and the control too.

## Added after the result was seen (POST HOC, decides nothing)

1. **Other usual settings** of the weights: 27 in all (descriptions IMG, OUT, both; ridge 1, 0.1, 0.01; ratio capped at 10, at 3, or
   not at all). The best repairs 19 of 24 and breaks none (OUT, ridge 0.1, cap 10). None reaches 80%.
2. **The same weights handed to random calibration patients** repair 0 of 24 in 15 of 15 runs and break 4 to 22 cells. So the
   resemblance does carry information; the repair is not only the caution of a small sample.
3. **A stricter level and no scan from the hospital:** the ordinary threshold fitted at half the promised level repairs 20 of 24, and
   by construction breaks none. Beside the repair with outlined local cases (note 74): in 25 of the 26 cells which that repair
   restored with 5 to 50 outlines, half the level keeps the promise too, with the higher median Dice in 22. For enhancing tumour at
   0.20 it is too small on PED (all models) and SSA (two models), and in 4 cells no threshold reaches half the level.

Point 3 was found on cohorts already read. It is asked again, in advance, as question A5 of the Warsaw protocol.
