# Scans after treatment: what the tool does today, one model for before and after, and change between visits (EXPLORATORY)

**Written:** 2026-12-30 (IST), before any code for it exists, before any image of the cohort was opened by us beyond one
mask and one T2 volume read for geometry, and before any model saw one. **Label:** exploratory (outside the
confirmatory families), not deposited; the order rests on the public repository.

**Why.** Every model here was trained on scans from before surgery. Follow-up, where volume matters most, happens
after surgery and radiotherapy. The brain then holds a resection cavity and treatment change that no training case
showed. Today nothing in the tool asks or notices. This study measures what happens, trains one model for both
situations, and asks how large a change between two visits must be to count.

## Data

- **MU-Glioma-Post** version 1, University of Missouri, The Cancer Imaging Archive, DOI 10.7937/7K9K-3C83, CC BY 4.0:
  203 patients, 596 visits after treatment, 594 with all four sequences and a mask. Labels: 1 non-enhancing core, 2
  surrounding FLAIR abnormality, 3 enhancing tissue, 4 resection cavity. Skull-stripped, 1 mm, on the SRI24 grid our
  models use. Masks were made by an nnU-Net and corrected by neuroradiologists, which favours any nnU-Net scored on them.
- Source: TCIA's own transfer server does not deliver here, so the files come from a public copy,
  `sbandred/mu-glioma-post-raw` on Hugging Face, revision `f6acd4d7d19d35304dc4317d9af4bd25094eb6b9`. It is one user's
  upload: every file is hashed, and the voxel counts per label are compared with the volume table the authors publish.
- **Regions:** ET = {3}, TC = {1, 3}, WT = {1, 2, 3}, cavity = {4}, outside WT. Same meaning as the paper's regions.
- **Split by patient**, seed 42, fixed in `configs/data/splits_mu_post.yaml` before any model runs: 40 test, 40
  calibration, the rest training. All visits of a patient stay together.
- Not excluded: that a patient's earlier, pre-operative scan is among BraTS 2021's anonymous cases.

## Part 1. The models of today on scans after treatment

`neurovision`, baseline U-Net and nnU-Net Gate A, frozen, on the calibration and test patients (none of these models
saw either). Each patient counts once: rates are averaged over the visits of a patient, then over patients; intervals
resample patients (10,000, seed 42).

- Dice and volume error per region; share of cavity voxels that each model calls tumour.
- The published miss-rate thresholds (CRC and RCPS, alpha 0.05, 0.10, 0.20): VIOLATED, HOLDS or INCONCLUSIVE by the
  published rule.
- The deployed refusal gate: share refused, silent-failure rate (accepted with WT or TC Dice under 0.7).

## Part 2. One model for before and after

- nnU-Net 2.8.1 `3d_fullres` with the plans of Gate A, unchanged (patch 128, batch 2). Started from Gate A's final
  weights with new output layers (nnU-Net's own rule for pretrained weights), trainer `nnUNetTrainer_250epochs`, its
  default learning rate, fold `all`, final checkpoint only. Four outputs: WT, TC, ET, cavity.
- Training cases: the 875 BraTS 2021 training cases and the training patients' visits, each visit listed twice so that
  both situations weigh about the same.
- One run, one seed. No setting is chosen on calibration or test patients.

**Endpoints.** Primary: mean ET Dice on the test patients, new model minus nnU-Net Gate A, patient bootstrap; TC and WT
beside it; Holm over the three. **No harm before surgery:** on the 189 BraTS test cases, new minus Gate A, passes if
the lower 95% limit is above -0.01 in each region. **False cores:** patients of UCSF-PDGM without a tumour core in whom
a core is drawn (Gate A: 53 of 71). SSA and the BraTS-Africa lockbox, descriptive.

**Does it replace the tool's model before surgery?** Only by the rule already written in `model_choice_protocol.md`
(eligible if no cell of its four cohorts falls more than 0.01 below `neurovision`; then the higher score). For scans
after treatment there is no model today; the new one is offered there if its ET and WT Dice on the test patients beat
Gate A's, and otherwise the tool refuses such scans.

**Resolution.** 40 test patients. With a patient-level SD of 0.20 for a paired Dice difference, the smallest difference
seen with 80% power is about 0.09.

## Part 3. Change between two visits

Consecutive visits of the same patient, calibration patients to fit, test patients to score, new model only. Volumes
on the scale of `volume_interval_protocol.md`, l(v) = ln(v + 0.5 cm3).

- **Interval on one volume**, fitted on the calibration patients: method A of that protocol with each patient
  weighing the same (weights 1/((K+1) n_k) for a patient with n_k visits; hierarchical conformal prediction, Lee,
  Barber and Willett, arXiv 2306.06342).
- **Interval on the change**: residual between reference change and predicted change, same weighting. Compared with the
  change interval one gets by combining two single-volume intervals. If errors in one patient are alike, the first is
  much narrower.
- **The call**: a predicted rise of at least 40%, or a fall of at least 65%, against the same call from the reference
  masks; and how often the interval on the change lies wholly on one side of "no change".

## Expected

1. Tumour core at alpha 0.10 is VIOLATED for all three models of today.
2. The deployed gate refuses under 20% of these visits, and silent failure is above 0.30.
3. The new model beats Gate A in ET on the test patients by more than 0.05, and in TC.
4. It passes "no harm" in all three regions.
5. It draws fewer than 40 false cores in the 71 UCSF patients.
6. For ET the interval on the change is narrower than the combination of two single intervals.

A prediction that fails is reported as failed.

## What it can and cannot say

One hospital, and the same hospital for training and testing: Part 2 and 3 are internal tests. Whether it holds at
another hospital is asked once, on the sealed Warsaw cohort, under its own protocol. The masks were drafted by an
nnU-Net. Visits are months apart and treated in between, so this is agreement with a reference on change, not
repeatability.

## Order of work

Protocol, then hashes and split, then preparation and checks, then training, then one scoring run. Kaggle T4, at most 28
GPU-hours in a week, every session pinned to a commit and logged in `gpu_ledger.md`.

## Details fixed on 2026-12-31, 00:20 IST, before any model output on these scans exists

The data are prepared (594 visits, none excluded: 357 training, 117 calibration, 120 test; every file matches its hash)
and the two GPU sessions are still waiting in Kaggle's queue. The text above left these points open.

1. **Label check.** 1,963 of 1,972 label volumes equal the authors' own table. The nine others belong to three visits, all in
   the training part (MU-0004-1, MU-0051-4, and the cavity only in MU-0041-1). They stay in; they cannot touch a score.
2. **Empty regions**, common after surgery. Dice is 1 when reference and mask are both empty and 0 when only one is (the
   project's rule). Miss rates use the published convention: an empty ET reference counts as no miss, a visit without WT
   or TC is left out for that region.
3. **One patient, one vote** in every average of all three parts, also for pairs of visits and for coverage.
4. **Tests.** Two-sided p from the patient bootstrap, (1 + draws on the other side of zero) x 2 / 10,001, at most 1; Holm
   over WT, TC, ET.
5. **The gate** is read as if nobody had said that the patient was treated: only the predicted-Dice signal acts, at its
   frozen cut-points. Predicted Dice comes from the quality model trained on `neurovision`; for the other two models it is
   transferred and labelled so.
6. **Scale of the call.** Rise and fall are read on the scale of the intervals: (v2 + 0.5)/(v1 + 0.5) at least 1.40, or at
   most 0.35. So no pair needs to be dropped for an empty first visit, and a speck cannot count as progression.
7. **Two single intervals combined.** At level 0.90 each, the change lies between lower2 - upper1 and upper2 - lower1. That
   is the harder comparison for expectation 6, and it is the one that decides it; the promise it makes is only 0.80, so
   the version with 0.95 each is reported beside it.
8. **Pairs** are visits next to each other in time that both have complete data.
9. **Added 2026-12-31, 04:55 IST, before any table of Part 1 was read:** the check of the reference volumes stopped the first
   run. In two of the 237 visits a few reference voxels lie outside the skull-stripped image (5 of 8,051 in MU-0191-3, 1 of
   46,177 in MU-0198-3; also 20 of 25,370 cavity voxels in MU-0038-5) and are cropped away before scoring. Counted in the
   original masks: exactly these voxels. The check now allows 0.1% and names such visits in its log.
10. **Added 2026-12-31, 10:12 IST, post hoc, before it is read:** the threshold fitted on BraTS at half the promised level
    (note 89) on these scans, for the three models of today and CRC, at the levels 0.05, 0.10 and 0.20. Known at this point:
    the published thresholds miss 1.54 to 3.10 times the promise in WT and TC here (below 2 in 8 of the 18 cells), and 1.48 to
    2.03 times in ET. Expected: halving repairs a cell only where that ratio is below about 2, so fewer than half of the 18.

## Results

In `../experiments.md`: Part 1: note 87, claim C51. The threshold at half the level: notes 87 and 89. Parts 2 and 3: open until the new model is scored.
