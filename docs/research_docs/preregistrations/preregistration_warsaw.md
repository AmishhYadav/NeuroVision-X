# Pre-registration: one sealed hospital, opened once (Warsaw)

**Written:** 2026-12-31 (IST), before any model has seen an image of this cohort and before anyone here has looked at one.
**Status: NOT DEPOSITED YET.** Until the author deposits it, nothing below may be run. Two entries in the table of frozen
parts are still open (marked OPEN); they are filled from work on other cohorts, and only then is the file deposited.
**External registration:** _DOI, date, release tag and commit go here._

---

## Why

Every outside cohort of this project has been read, most of them several times. Three things have been built or chosen on
them since: a range on the tumour volume, a candidate for a better refusal gate, and candidates for a better model. Each looks
good on data that helped to choose it. This is the one place left to find out.

## The cohort

"Multiparametric MRI, manual segmentations, radiomics and molecular profiles of diffuse gliomas", Medical University of
Warsaw, Zenodo [10.5281/zenodo.22205631](https://doi.org/10.5281/zenodo.22205631), published 2026-09-01, CC BY 4.0. Hashes:
`docs/data_manifests/warsaw_sha256.txt`.

What was read so far (Kaggle CPU notebook `neurovision-warsaw-fetch`, `6995bad`): the tables, every file's header, and the
label counts of the masks. **No image intensity was read.**

| | Before surgery | After surgery |
|---|---|---|
| Examinations with four sequences and a mask | 152 | 160 |
| Patients | 152 | 92 (36 with two or more, 68 consecutive pairs) |
| No whole tumour / no tumour core / no enhancing tumour in the reference | 0 / 26 / 29 | 3 / 38 / 39 |
| Resection bed marked | 0 | 147 |
| WHO grade 2 / 3 / 4 (patients) | 44 / 34 / 74 | 3 / 7 / 82 |
| Field strength 3 T / 1.5 T / other or unknown | 114 / 33 / 5 | 104 / 56 / 0 |

- 192 adults, 19 to 81 years, 187 with at least one usable examination, 57 in both parts. Known days since surgery for 148
  examinations: 78 within 3 days, 61 later than 30 days.
- Every image and mask lies on the 240 x 240 x 155, 1 mm grid with the affine of BraTS. No registration is needed.
- Labels: 1 necrotic core, 2 FLAIR abnormality, 3 enhancing tumour, 4 resection bed. Regions as everywhere here: ET = {3},
  TC = {1, 3}, WT = {1, 2, 3}; the bed belongs to none.
- **The masks were drafted by the FeTS/FL-PoST software and corrected by radiologists.** Networks trained like ours drafted
  them, so agreement is flattered, for nnU-Net-like models most. Contrasts between models carry this bias too.
- The record's text speaks of 156 and 161 examinations; the archives hold 152 and 160, and those count.

## What is frozen

| Part | Value |
|---|---|
| `neurovision` (seed 42), baseline U-Net, nnU-Net Gate A | checkpoints and hashes in `docs/data_manifests/checkpoints.sha256` |
| Model for before and after treatment, `nnunet_prepost` | OPEN: hash of its final checkpoint |
| Miss-rate thresholds | `results/conformal_v2/fits.csv`, `results/conformal_v2_nnunet/fits.csv` (grid `extended`) |
| Volume range before surgery | fit F3, level 0.90, `results/volume_interval/fits.json` |
| Volume range and change range after surgery | OPEN: `results/after_treatment/tool_fits.json`, level 0.90 |
| Deployed gate D | refuse if predicted Dice is below 0.7073707 (WT) or 0.4652027 (TC) |
| Candidate gate E | refuse if the mean foreground entropy is above 0.1689064, or if no tumour is predicted |
| VETO | nnU-Net's mask, with TC and ET cleared when `neurovision`'s own mask has no TC |
| Masks | probability 0.5, components under 50 voxels removed, regions nested |
| Analysis | `scripts/warsaw_apply.py` with `configs/analysis/warsaw_apply.yaml`. It stops without the deposit's DOI, if the scores were not made with the frozen weights (hash written by the scoring pass), if an examination is missing or extra, and if a result already exists |

The cut of gate E is the 95th percentile of entropy among the 169 usable BraTS validation masks. It was chosen on 2026-12-31
from five candidate cuts after looking at cohorts already read. On the 329 adults from outside BraTS it catches 52 of 69 unusable
masks and refuses 22 of 260 usable ones; gate D catches 31 and refuses 48. Because it was chosen there, those numbers prove
nothing; this protocol does.

## Questions, and how each is decided

Dice is 1 when reference and mask are both empty and 0 when one is. An unusable mask has Dice below 0.7 in WT or TC. Bootstrap:
10,000 draws, seed 42, patients resampled.

### Before surgery (152 patients)

- **A1. Does the miss-rate bound hold?** CRC at alpha 0.10, WT and TC, three published models: six cells. VIOLATED if the 95%
  interval of the mean miss rate lies above 0.10, HOLDS if it lies at or below, else INCONCLUSIVE. Patients without the region
  are left out of its miss rate, as before.
- **A2. Does the printed volume range keep its promise?** `neurovision`, WT, TC and ET, level 0.90, nobody left out: three
  cells, Clopper-Pearson 95% on the share of misses, against 0.10.
- **A3. Which gate should the tool have?** On `neurovision`'s masks, exact two-sided McNemar tests. **E replaces D if** either
  (i) E catches more unusable masks with p < 0.05 and refuses at most 10% of the usable ones, or (ii) E catches at least as many
  unusable masks and refuses fewer usable ones with p < 0.05. Otherwise D stays, also if one of the two kinds of mask does
  not occur.
- **A4. Which model should the tool run before surgery?** Candidates VETO and `nnunet_prepost`. **A candidate replaces
  `neurovision` if** no region's mean Dice is more than 0.01 below `neurovision`'s and the mean over WT, TC and ET is higher with
  a 95% paired interval above 0. `nnunet_prepost` must also have passed the rule of `model_choice_protocol.md` on the four earlier
  cohorts (the answer is written into the configuration before the deposit). If both qualify, the higher mean wins; within 0.002, the one that runs fewer networks. After a change, every threshold,
  cut and range is refitted on BraTS validation before the tool shows it.
- **A5. Is a margin of two enough?** On the hospitals already read, thresholds fitted for one level kept the miss rate below
  twice that level in 41 of 42 cells outside paediatric core, and none of the 42 was VIOLATED at twice the level (note 89; found
  by looking, so it proves nothing yet). Here the thresholds frozen for alpha 0.05 and 0.10 are judged at 0.10 and 0.20: CRC, WT
  and TC, three published models, twelve cells, read as in A1. The margin **FAILS** if one cell is VIOLATED, **CARRIES OVER** if all
  twelve mean miss rates are at or below twice the level, and is NOT DECIDED otherwise. If it carries over, a site without
  outlined cases is advised to fit at half the level it wants to promise; if it fails, that advice is withdrawn.

### After surgery (160 examinations, 92 patients; a patient's examinations are averaged first)

- **B1. Does the new model carry over to another hospital?** Mean Dice in ET, TC and WT, `nnunet_prepost` minus nnU-Net Gate A,
  two-sided bootstrap p, Holm over the three.
- **B2. Does its volume range?** WT, TC, ET, level 0.90. VIOLATED if the 95% interval of coverage lies below 0.90, HOLDS if it
  lies at or above, else INCONCLUSIVE.
- **B3. Does its range on the change between two examinations?** The 68 consecutive pairs of 36 patients, same rule.

Described, without a verdict:

- the miss-rate bound at every other level, region and model, before and after surgery;
- the printed range before surgery at the levels 0.80 and 0.95;
- mean Dice of every model by grade (before surgery) and by days since surgery (up to 3, 4 to 30, more than 30), with the share of
  volumes inside the printed range; the new model learned from follow-up scans, not from the first days after an operation;
- after surgery, how much of the resection bed each model calls tumour, and what gate D does;
- false cores in the 26 patients without a tumour core.

Each question has its own rule and no correction runs across questions. All answers are published, whichever way they fall.

## Predictions

1. A1: tumour core is VIOLATED for at least one of the three models, whole tumour for none.
2. A2: whole tumour HOLDS; no cell is VIOLATED.
3. A3: E replaces D.
4. A4: VETO qualifies.
5. A5: the margin of two carries over.
6. B1: the new model is better in ET, by more than 0.05.
7. B2: at least one of the three cells is VIOLATED.
8. B3: the range on the change is narrower than the two single ranges combined, and is not VIOLATED in WT.

## What this cohort can show

- A1: with the spread seen on UCSF-PDGM (SD 0.25 for TC, 0.12 for WT; 126 and 152 patients) a mean miss rate of about 0.145
  (TC) or 0.12 (WT) and more would read VIOLATED.
- A2: at most 7 misses of 152 read HOLDS, 24 or more VIOLATED; in between the answer is "not decided".
- A3: with one patient in five unusable, about 30, a rise in catches from 45% to 75% is found in most repetitions.
- A5: in 4,000 simulated cohorts of this size drawn from the three adult hospitals already read, it carried over in 68% and was
  not decided in 32%; drawn from the worst of them (largest factor 2.16), 20%, 75%, and 5% FAILS. Only a much larger factor is
  likely to read FAILS: a tumour-core miss rate of 0.15 at the level 0.05 does so about 60% of the time in one cell.
- B1: with an SD of 0.20 for a patient's paired difference, a difference of 0.06 is found with 80% power.
- B3: 36 patients. Only a gross failure will read VIOLATED.

## Order of work

1. Fill the two OPEN entries. Rehearse the whole route on cohorts already read (BraTS test as "before", the MU-Glioma-Post test
   patients as "after"): the driver must reproduce their published numbers. First rehearsal on 2026-12-31 with the three published
   models: 63 of 63 numbers reproduced. It is repeated with the new model.
2. **The author deposits** a release that holds this file, the driver and its configuration, and writes the DOI above.
3. Preparation with `scripts/prepare_warsaw.py`, which stops without the DOI. An examination that fails its technical checks
   (same grid, finite and not constant images, skull removed, label counts as committed) is left out and reported. Then a duplicate
   check of every image against BraTS 2021 (1,251 cases) and the calibration and test visits of MU-Glioma-Post (hash and coarse
   correlation, no model); a duplicate is left out and reported too. After the deposit only two entries of the configuration may
   still be filled: the DOI, and `excluded` with the duplicates found here.
4. One scoring pass on Kaggle T4, then `scripts/warsaw_apply.py` once. A crash is recorded here before a rerun.
5. Results backed up the same day; note, claims and paper before anything else is started.

**Not allowed:** a changed cut, level, region, exclusion or question after step 3 has begun; choosing which answers to report;
looking at images before the analysis is done.
