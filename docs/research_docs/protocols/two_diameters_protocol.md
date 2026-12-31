# Two diameters a doctor can check with a ruler: protocol (EXPLORATORY)

**Written:** 2026-12-31 (IST), before the script exists and before any diameter was computed. **Label:** exploratory,
outside the confirmatory families (MasterPlan §B3 rule 4). Not deposited; the order rests on the public repository.

**Why.** The tool prints a volume in cm3. Nobody can check that number by eye. The measurement in daily use is older and
simpler: the two largest diameters at right angles on one slice. RANO 2.0 keeps it as the primary measurement and calls
volume an option (Wen et al. 2023, doi:10.1200/JCO.23.01059). A line on a slice can be checked with the ruler of any
viewer in seconds, so it is also the quickest check of the mask behind it.

**What is not new.** Taking RANO diameters from an automatic mask: AutoRANO (Chang et al. 2019,
doi:10.1093/neuonc/noz106), AutoRAPNO for children (Peng et al. 2022, doi:10.1093/neuonc/noab151), Nalepa et al. 2023
(doi:10.1016/j.compbiomed.2023.106603), Suter et al. 2023 (doi:10.3389/fradi.2023.1211859), Siakallis and Bisdas 2026
(doi:10.3390/cancers18203383). They report agreement with readers. What we did not find in a non-exhaustive search: an
error range printed beside the diameters with a stated promise, read on populations the model has not seen, and the
product set against the volume at RANO's own cut-offs on the same automatic masks.

**Already seen when this was written.** All volumes, their ratios to the reference and their ranges (note 85), Dice, the
false cores on UCSF-PDGM (note 80), small cores (note 92). **Not seen:** any diameter, of a model or of a reference.

## The measure

The same rule for the tool's mask (deployed post-processing, threshold 0.5) and for the reference outline.

1. **Lesion:** a connected piece (26 neighbours) of the tumour core that contains enhancing tumour. A ring and its dark
   centre are one lesion.
2. **Long diameter** on an axial slice: the largest distance between two enhancing voxels of the lesion, plus one voxel.
3. **Perpendicular diameter** on the same slice: the widest extent at right angles to it. Both ends are enhancing voxels
   of the lesion and lie in one strip, one voxel wide, across the long diameter; plus one voxel. What lies between the
   ends may be necrosis.
4. The slice with the largest product counts for the lesion. Ties (several pairs equally far apart, several slices with the
   same product) go to the first in reading order, for every mask alike.
5. **Measurable** (RANO 2.0): both diameters at least 10 mm on that slice, and the lesion seen on two slices 4 mm apart
   (at least 5 slices of 1 mm).
6. **The pair the tool prints** belongs to the measurable lesion with the largest product; if none is measurable, to the
   lesion with the largest product. (Changed 16:07 IST the same day, before the script existed: a long thin lesion could
   otherwise hide a measurable one.) **Sum of products (SPD):** the up to three measurable lesions with the largest
   products; 0 if none.

Second, for information: the same for the whole tumour (lesion = a connected piece of the whole tumour), the measure RANO
uses for gliomas that do not enhance.

Two choices of ours. RANO 2.0 lets the reader take the plane with the largest extent; we take axial slices of the
atlas-aligned image. RANO 2.0 does not say whether a necrotic centre counts; we include it, because the result would
otherwise depend on where the ring is broken.

## Questions

1. **Measurable or not:** in how many patients do the model and the reference agree?
2. **How far off** are the two diameters, in mm?
3. **Can the pair carry a 90% range** that keeps its promise, and where does it break?
4. **Product or volume:** with the same automatic mask, which of the two is more often off by more than the change RANO
   calls progression?
5. **When only the image changes** (thick slices, noise, uneven brightness): does the product move less or more than the
   volume? This needs masks that were never saved. It is a second part with its own run and its own amendment.

Three models (`neurovision`, baseline U-Net, nnU-Net); BraTS test 189, SSA 60, PED 99, BraTS-Africa lockbox 34,
UCSF-PDGM 235; BraTS validation 187 for fitting. No new inference: the masks are replayed from saved outputs.

## Ranges

- **Patients:** those in whom the model draws a measurable lesion, because only then does the tool print a pair with a
  range. This is a condition on the model's output alone, the same when fitting and when used. The reference pair is that
  of the reference's largest lesion, 0 if there is none.
- **Two scales:** in mm (error = reference minus model) and proportional (ln(d + 1 mm)). Two-sided, ranks as for method A
  of `volume_interval_protocol.md`, levels 0.80, 0.90, 0.95; 0.90 is the main one. The lower limit is cut at 0. The scale
  is chosen on validation alone (`neurovision`, both diameters of the enhancing tumour, 1,000 random halvings, seed 42):
  the smaller mean of the median width in mm at 0.90, provided the mean coverage is at least 0.90 minus 2 Monte Carlo
  standard errors.
- **Fits:** F1 validation; F2 several sources with the target's own source left out, widest side; F3 all adult sources,
  widest, the candidate for the tool. Sources and targets as in the volume protocol.
- **Verdicts** by the published rule: VIOLATED if the lower limit of the Clopper-Pearson 95% interval of the miss share is
  above 0.10, HOLDS if the upper limit is at or below it, otherwise INCONCLUSIVE.

## Product or volume

Patients with a measurable enhancing lesion in the reference. **Product off:** SPD of the model over SPD of the reference
outside 1/1.25 to 1.25. **Volume off:** enhancing volume of the model over that of the reference outside 1/1.40 to 1.40.
Both cut-offs describe the same even growth (1.25 to the power 1.5 is 1.40), so neither has an easier task. Exact McNemar
test per cohort and model, uncorrected.

## What goes into the tool

- **The pair, its slice and the two lines on the picture:** if for `neurovision` the median error of both diameters is at
  most 3 mm in each of the four adult cohorts. The tool measures on the scanner's own T1 with contrast, where the doctor
  looks.
- **A 90% range beside the pair:** only if F2 is VIOLATED in none of the four adult cohorts for either diameter
  (`neurovision`). It would carry fit F3 and is switched on together with the volume ranges, not before.
- Otherwise the pair stands without a range and the page says so.

## Expected

1. On BraTS test `neurovision` and the reference agree on "measurable" in at least 95% of patients.
2. The median error of the long diameter is at most 2 mm on BraTS test and at most 4 mm in every other adult cohort
   (`neurovision`).
3. F1 is VIOLATED for at least one diameter in SSA and in PED, for every model.
4. F2 is VIOLATED in fewer of the cells outside BraTS than F1.
5. On BraTS test the product is off in more patients than the volume, for every model.

A prediction that fails is reported as failed.

## Checks before a result is read

- The replayed masks give the published Dice within 0.001 and the volumes of `results/volume_endpoint/` exactly.
- A second implementation that tries every pair of voxels, written without project code, agrees on at least 60 masks from
  three cohorts.
- Hand-made shapes with known answers (bar, square, disc, ring, two lesions) are in the unit tests.

## What it can and cannot say

The reference pair is measured on the expert's outline by the same rule, not with a doctor's ruler. For the difference
between people: two neuroradiologists' estimates of the change of the product differed by more than 25% in 32% of 106
tumours (Berntsen et al. 2020, doi:10.1007/s00701-019-04110-0), and two raters reached an intraclass correlation of 0.70
in AutoRANO's own study. Whether doctors would draw the tool's lines is a question for the reading study, whose form
therefore asks for both diameters. Every cohort is scanned before treatment; a surgical cavity, which RANO does not
measure, is outside this protocol.

## Outputs

`outputs/diameters/`, mirrored to `results/diameters/` the same day: `per_case.csv`, `agreement.csv`, `coverage.csv`,
`product_or_volume.csv`, `fits.json`, `summary.json`.

## Amendment 1: Part 2, the same patient and another image

Written 2026-12-31, 16:20 IST, before the script of Part 1 had run on any patient.

- **Images:** three faults of the severity ladder at their strongest level on the 189 BraTS test scans: slices of 7 mm, noise,
  bias field. Gamma and motion are left out for cost. Model: `neurovision`. The seeds are those of the published ladder,
  so the masks must reproduce its Dice (mean difference per region at most 0.003, the ladder's own rule).
- **Patients:** those with a measurable enhancing lesion in the model's mask of the unchanged scan.
- **Product moved:** the SPD on the changed image is at least 1.25 times that on the unchanged one. **Volume moved:** the
  enhancing volume is at least 1.40 times. Only growth counts, because growth is what RANO calls progression. Exact
  McNemar test per fault, uncorrected. Described beside it: median and central 95% of both ratios, patients whose
  measurable lesion disappears.
- **Expected.** (6) With 7 mm slices the product moves in fewer patients than the volume: both diameters lie in the slice,
  and thick slices blur across it. (7) Under the bias field the product moves in at least as many patients as the volume: a few
  voxels at one end change a diameter, but hardly a volume.
- **In the tool:** if the pair is shown at all, the comparison of two visits shows the change of the product beside the
  change of the volume, and names every fault that alone moved either of them in more than 10% of patients.

## Results of Part 1 (read once, 2026-12-31, 17:22 IST)

All five expectations met. Tool rule met: median errors of 0.6 to 1.7 mm in the four adult cohorts, so the pair is shown; F2 is VIOLATED
in none of them for `neurovision`, so its range (fit F3, scale mm) may be printed once the volume ranges are switched on. Product and
volume: no difference that survives a correction for 15 tests. Note 94 and claim C58 in `../experiments.md` and `../claims_and_evidence.md`.
Part 2 is open.

## Amendment 2: may a line leave the tumour?

Written 2026-12-31, 17:34 IST, after Part 1 was read, after note 95 (treated patients), and after one untreated study was drawn with both
rules. Nothing else has been measured with Rule 2 before treatment.

**Why.** Part 1 looks only at the ends of a line. On the first real study drawn on its own images, the line across ended on a thin
speck below the tumour: a separate piece on that slice, joined to the tumour only on other slices. A doctor would reject that line at a
glance. Rule 2 of `expert_ruler_protocol.md` (the whole line stays in the lesion, the lines cross) cannot do that, and it came closer to
an expert after surgery. One rule for all patients would also be simpler to explain.

**What is done.** The measuring and reading stages run again with Rule 2 for model and reference: six cohorts, three models, same
seeds, own folder (`outputs/diameters_inside/`). New is one count: in how many patients does a line of Rule 1 leave the tumour core on
its slice (whole tumour for WT), tested as Rule 2 tests it, in the model's mask and in the reference.

**Rule for the tool.** Rule 2 is drawn for every patient if, with it, the median errors of both diameters are at most 3 mm in
each of the four adult cohorts, the limit of Part 1. Its range (fit F3 on Rule 2's own errors) is printed under the condition of Part 1.
Otherwise untreated patients keep Rule 1. The errors of the two rules are reported side by side but do not decide: both are taken
against our own outline, which cannot say which line a doctor would draw. Part 2 (other images) is measured with the rule the tool uses.

**Expected.** (8) The limit is met. (9) On BraTS test a line of Rule 1 leaves the tumour core in at least one patient of five, in the
reference as in the model. (10) In every adult cohort the median errors under the two rules differ by less than 0.5 mm.

