# Another disease: what the tool does with brain metastases (EXPLORATORY)

**Written:** 2026-12-31 (IST), before any scan of this cohort was opened, before any model saw one, and before the script for the analysis exists.
**Label:** exploratory, not deposited; the order rests on the public repository. The first run on this cohort is the only one that counts.

**Why.** Every model here learned from gliomas. A hospital scans more patients with brain metastases than with gliomas, and whoever uploads
a scan may not know yet what the tumour is. The tool checks age, earlier treatment, sequences and the quality of its own mask. It does not check the
disease. The paper separates four kinds of change (acquisition, population, label definition, treatment); a changed disease is missing.

**Seen before writing:** the data paper, the page of the archive, and the list of file names. **Not seen:** any image, any label count of a patient, any
model output on this cohort or on any other cohort of metastases.

## Data

Pretreat-MetsToBrain-Masks, Yale (Ramakrishnan et al., Sci Data 2024;11:254; TCIA, doi 10.7937/6be1-r748, version 1, CC BY 4.0). 200 adults with metastases
of lung cancer, melanoma, breast, kidney or bowel cancer, before treatment, one examination each, with T1, T1CE, T2 and FLAIR. Outlined by a student,
corrected by two neuroradiologists, not started from the output of a network. The authors prepared the images as BraTS does (rigid registration to SRI24,
1 mm, skull removed) and used our label numbers: 1 necrosis, 2 oedema, 3 enhancing tumour.

So what changes is the disease, and with it the hospital, the scanners and the size of the tumours (many are under 1 cm; the FLAIR is mostly 5 mm thick). The tissue
definitions and the processing stay. It is not a pure change of disease.

The archive needs a download program that does not run on our machines, so a public copy on Kaggle is used. It counts as the original only if every file has the checksum in
the list that the archive ships with its package, and a second copy by another person is the same.

**Left out, counted and named:** a patient whose files fail the checks of the other cohorts (grid, orientation, label values, finite numbers), or who duplicates another
patient or a BraTS 2021 case.

## The one pass

The three published models (`neurovision`, the baseline U-Net, nnU-Net of Gate A) with their published settings, once, by `scripts/severity_ladder.py`
(`clean_only`), after ten BraTS test scans that must reproduce their saved Dice. Saved per patient: Dice, volumes, gate signals, the curve of missed voxels
over the thresholds, and the masks, both as the tool shows them and before it removes pieces under 50 voxels.

## Questions

**Main question. Does the published miss-rate limit hold?** Thresholds of conformal v2 fitted on BraTS (CRC and RCPS; 0.05, 0.10, 0.20; WT, TC, ET),
unchanged. A cell is VIOLATED if the 95% bootstrap interval of the mean miss rate (10,000 resamples of patients, seed 42) starts above the
promised level, HOLDS if it ends at or below it, else INCONCLUSIVE. The six cells CRC, 0.10, WT and TC, three models, decide; the rest is described.

1. **Disease or size?** Patients are grouped by the size of the reference region (under 1, 1 to 5, 5 to 20, over 20 cm3) and read beside BraTS test at the same
   threshold. Then the mean miss rate is taken again with the size mix of BraTS test (each group weighted by its share there; a group that is missing in either cohort is
   left out of both). The share of the excess over BraTS test that disappears is what size explains. Deciding cells only.
2. **Half the level.** The thresholds fitted for half the promised level (note 89): is the mean miss rate at or below the promise?
3. **Ten outlined cases.** The check of note 90 at that threshold, level 0.10: the share of 1,000 random choices of ten patients (seed 42) that sound the alarm.
4. **The volume.** Deployed model, 90% range of the tool (fit F3): the share of patients whose reference volume lies outside, exact 95% interval. "Fails" if it starts above
   10%, "holds" if it ends at or below 10%, else "not decided". WT decides; TC and ET are described.
5. **Does the tool notice?** Deployed gate: refused, cautioned, and silent failures (accepted, but Dice of WT or TC under 0.7). Beside it the entropy cut of note 86.
6. **Which metastases are found?** A lesion is a 26-connected piece of the reference tumour core with more than 2 voxels (the limit of the BraTS metastasis challenge). It is found if the tool's
   core mask touches it. Groups by the diameter of a ball of the same volume: under 5 mm, 5 to 10 mm, over 10 mm. Also: found by the mask before small pieces are removed; covered to at
   least half; pieces of the tool's core that touch no reference core, per patient. The tool removes pieces under 50 voxels, a ball of 4.6 mm, so it cannot show a smaller one.
   Intervals resample patients.
7. **Masks.** Dice for all models, paired differences nnU-Net minus `neurovision`.

## What follows for the tool

The upload page will ask what is known about the disease. A study marked as another tumour than a glioma is **refused**, unless both are true here for the deployed model: whole tumour at 0.10
is not VIOLATED, and at most 10% of the accepted studies have an unusable mask. If both are true it is accepted with a caution that names the share of small metastases missed.

## Expected

1. At least 5 of the 6 deciding cells are VIOLATED.
2. Size explains more than half of the excess for the tumour core of the deployed model.
3. Half the level brings the miss rate under the promise in at most 3 of the 6 deciding cells.
4. Ten outlined cases sound the alarm for the tumour core in at least 80% of the choices, for each model.
5. The volume range for whole tumour fails.
6. The deployed gate refuses fewer than 25% of the patients, and more than 15% of all patients are silent failures.
7. The tool finds fewer than a quarter of the metastases under 5 mm and at least nine in ten over 10 mm.

A prediction that fails is reported as failed.

## Limits known now

One hospital. Metastases only: no meningioma, no lymphoma, no abscess, no healthy brain. Skull-stripped research images, so the front end is not tested. The outlines
of tiny lesions are uncertain by a voxel or two, which is a large part of them.

## Amendment 1 (2026-12-31, 11:59 IST; before any patient was prepared and before any model saw a scan)

Opened for it: the archive's table of patients, and the mask and the T1CE of one patient (BraTS-MET-00089-000).

1. **Is the copy the original?** The checksum rule under "Data" cannot be applied. The archive's list holds the MD5 of packed files; Kaggle unpacks on upload, and
   packing them again does not give the same bytes. The archive's own transfer port did not answer on 2026-12-22 and does not today (the program is installed; the sentence under
   "Data" is wrong about that). Two checks replace the rule, and one failure stops the preparation:
   - two copies uploaded by different people must be the same in all 1,000 files (SHA-256);
   - in every patient the volumes of enhancing tumour, necrosis and oedema counted in the mask must equal the archive's table, which is downloaded from the archive itself
     (`Pretreat-MetsToBrain-Masks_clin_20240410.xlsx`), to its last digit (0.001 mL): 600 numbers. The patient opened agrees (0.487, 0 and 0.267 mL).
2. **Which way round are the images?** The files say "right, front, up"; BraTS is stored "left, back, up". They are turned by their header, as the other cohorts are. In every patient
   the brain must then fit the average brain of 20 BraTS cases better than its front-to-back mirror image does; a patient that does not is left out and named. Left and right
   cannot be told from a brain's outline. They do not matter here: the models were trained on mirrored copies too.
3. The count of lesions in question 6 is set beside the archive's own count (975 enhancing lesions, counted by hand).

## Outputs

`outputs/other_disease/` mirrored to `results/other_disease/`: tables and `summary.json`. No image and no mask of a patient goes into the repository.
