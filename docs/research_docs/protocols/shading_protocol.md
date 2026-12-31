# Uneven brightness: can the tool notice it and remove it? (EXPLORATORY)

**Written:** 2026-12-31, 12:29 IST, before any model saw a repaired image and before the scripts below exist.
**Label:** exploratory, not deposited; the order rests on the public repository.

**Why.** Of five image faults, uneven brightness did the most harm (note 71, C36). At its strongest level the miss-rate limit broke in 12 of 12 cells, and silent failures rose
from 4% to 38% while refusals rose only from 4% to 12%. For the other kinds of change the paper has an answer to "what helps?": a margin, local cases, another
label, another model. For this one it has none. Yet it is the one with a textbook remedy: N4 estimates the smooth brightness field of a scan and divides it out (Tustison et al.,
IEEE Trans Med Imaging 2010). The tool has a switch for it. It is off, because the BraTS images were released without N4 and the models learned from those.

**Known from others.** Training and testing with N4 instead of without hardly changes tumour segmentation (Kondrateva et al., arXiv 2204.05278). We found nobody who asked whether N4 rescues a
shaded scan for a model that is already trained, or what it does to scans that need no rescue.
*(Added 2026-12-31, 15:13 IST, after reading further, still before any repaired image reached a model:* ROOD-MRI (Boone et al., NeuroImage 2023) and Shet et al. (arXiv 2608.13223, BraTS-GoAT)
shade images as well and measure the loss; neither repairs them. In Kondrateva's table nnU-Net is 3 Dice points worse with N4 on glioblastoma, so "hardly changes" is the kind reading.*)*

**Seen before writing:** the ladder's results without repair on the BraTS test split; N4's field on 19 validation scans, as they are and with the strongest made-up field, to choose the settings
below. On 16 of them its strength was 0.14 to 0.28 for scans as they are and 0.33 to 0.54 with the made-up field. **Not seen:** any mask made from a repaired image.

## Method (fixed)

- **Field.** For each of the four sequences: N4 of SimpleITK inside the brain (four levels of 50 iterations, convergence 0.001, every 4th voxel in each direction), on the brightness counted
  from the darkest brain voxel, which is how the ladder made its fields. Kept: the logarithm of the field, mean 0 in the brain, at every 4th voxel, linear in between.
- **Strength** of a scan: the standard deviation of that logarithm in the brain, the largest of the four sequences.
- **Repair:** divide each sequence by its field, then normalise as always.
- **Check:** the strength is above the 98% quantile of the 187 validation scans as they are. It uses no label.

## Step 1: one choice, on validation only

Deployed model, 187 validation scans, as they are and at the ladder's strongest level (same generator, same rule for the seeds). Three options: do nothing; repair every scan;
repair a scan if the check fires. Chosen is the option with the fewest silent failures (accepted by the deployed gate, but Dice of WT or TC under 0.7) over both versions together, among
those whose mean Dice on the scans as they are is at most 0.005 lower than doing nothing, for WT, TC and ET each. On a tie, the option that repairs fewer scans.

## Step 2: one reading, with the chosen option

- **BraTS test (189):** the ladder's own shaded images at levels 0, 2, 3 and 4 for the deployed model, 0 and 4 for nnU-Net. The results without repair are the published ones.
- **Scans of other hospitals as they are:** SSA (60), PED (99), the 34 held-out BraTS-Africa cases and UCSF-PDGM (235), deployed model. All were read before. Here the shading is real, and whatever
  the repair does wrong shows.

**Questions**

1. **Does the limit come back?** The 12 cells of the paper's table (CRC, three levels of promise, WT and TC, two models, strongest shading), frozen thresholds: how many are still VIOLATED, and in how many is
   the mean miss rate at or below the promise?
2. **Silent failures** at levels 2, 3 and 4 with and without the option, same scans, exact McNemar test.
3. **The price:** paired change of Dice on scans as they are (test and the four cohorts), 95% bootstrap interval, 10,000 resamples of patients, seed 42.
4. **The check alone:** share of scans it flags per level and cohort, and the share of silent failures among them, without any repair.

The two other options are reported beside the chosen one, marked as not chosen.

## What follows for the tool

The chosen option goes into the tool only if, on BraTS test, (a) silent failures at the strongest level fall to at most half (from 71 to 35 or fewer), (b) the 95% interval of the Dice change on scans as they
are stays above -0.01 for WT, TC and ET, and (c) in none of the four other cohorts the mean Dice of WT or TC falls by more than 0.01. If (a) holds and (b) or (c) does not, or if (a) fails but the check
flags at least 80% of the scans at the strongest level, the check goes in as a caution without repair. Otherwise nothing changes.

## Expected

1. The check fires in at least 95% of the test scans at level 4 and in fewer than half at level 2.
2. With the chosen option silent failures at level 4 fall below 10%.
3. At most 4 of the 12 cells are still VIOLATED.
4. Repairing every scan costs less than 0.01 Dice for WT and TC on BraTS test as it is.
5. The check fires in more than 10% of the SSA scans.

A prediction that fails is reported as failed.

## Limits known now

The made-up fields are smooth, and N4 looks for a smooth field, so this is a favourable case. Real coils can be steeper near the surface. The images are already normalised, so the true
zero of the brightness is unknown. The test split was read before without repair. N4 can take a large tumour for shading, which is what question 3 looks for.

## Outputs

`outputs/shading/` mirrored to `results/shading/`: tables, `summary.json`. No image and no field of a patient goes into the repository.

## Amendment 1 (2026-12-31, 15:54 IST): a third way, training for the fault

Written before any shaded scan reached the model named here, before any repaired image reached any model, and before anybody looked at the strengths of the test scans.

**Why.** The study above compares doing nothing with repairing the image. The other textbook answer is to train on such images, and the project owns a model that was: `neurovision_heavy_aug` (note 48).
It is the deployed model's network, loss, seed and schedule with four further training transforms, one of them a made-up smooth brightness field on 30% of the patches: the same kind of polynomial
(degree 3) as the ladder's, coefficients from 0 to 0.3, multiplied onto the normalised image. The ladder draws them from -0.3 to 0.3 at level 3 and from -0.5 to 0.5 at level 4 and multiplies the brightness counted from the
darkest brain voxel. On clean test scans its Dice differs from the deployed model's by at most 0.0007. It was trained for another question (Africa, children), and there the answer was no.

**Runs.** BraTS test at levels 2, 3 and 4 without repair, the same images the other models saw. Ten clean scans first, compared with its saved results under the ladder's own rule (mean difference at most
0.003). Its results on clean scans are the saved ones.

**Question 5.**
(a) Unusable masks (Dice of WT or TC under 0.7) at levels 0, 2, 3 and 4: this model against the deployed model on the same scans, both without repair, exact McNemar test; beside them the deployed model with
the chosen option. Unusable, not silent: the gate was built on the deployed model.
(b) Its own thresholds, fitted on the same 187 validation scans by the same rule (saved outputs, CRC, three levels of promise, WT and TC): how many of its 6 cells at level 4 are VIOLATED. For the
deployed model it is 6 of 6.

**What follows.** Nothing for today's tool: this is one training run, and the choice of a model has its own rule (`model_choice_protocol.md`). If its unusable masks at level 4 are at most half the deployed
model's, the next model trained in this project sees shaded images in training, and the paper names training as a way.

**Expected.** 6. At level 3 it has at most half as many unusable masks as the deployed model. 7. At level 4 at least 3 of its 6 cells are VIOLATED. 8. At level 4 the chosen option leaves fewer unusable
masks than this model.

**Limits.** Three other transforms came with the shading, so a gain cannot be put down to the shading alone.
