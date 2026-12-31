# An expert's own ruler: protocol (EXPLORATORY)

**Written:** 2026-12-31, 16:47 IST, before any image or mask of the data below was opened and before the script exists. **Label:**
exploratory, outside the confirmatory families (MasterPlan §B3 rule 4). Not deposited; the order rests on the public repository.

**Why.** `two_diameters_protocol.md` compares the two diameters on the tool's mask with the two diameters that the same rule
takes from a reference outline. A doctor does not follow our rule. They look for a slice, draw a line, and a second one
across it. This study asks how far our pair is from the pair that a neuroradiologist wrote down.

## Data

- **LUMIERE** (Suter et al. 2022, doi:10.1038/s41597-022-01881-7; files doi:10.6084/m9.figshare.21249516.v1): 91 patients with
  glioblastoma from Bern, 638 visits, skull-stripped images on the scanner's own grid. The readme allows non-commercial use, the
  Figshare record says CC0; we keep to the stricter of the two.
- **The ruler:** one neuroradiologist with 14 years of experience rated 616 visits by RANO and wrote down both diameters of the
  lesions above RANO's limit. 151 visits of 64 patients carry at least one pair, 199 pairs in all. They are visits after surgery.
- **Two sets of masks come with the data**, from published programs: HD-GLIO-AUTO (enhancing tumour, surrounding
  abnormality) and DeepBraTumIA (necrosis, enhancing tumour, oedema). We use them on the grid of the scanner's T1 with contrast.

**Seen when this was written:** the whole table of ratings with all written numbers, the list of files, the readme, the data
paper, and the abstracts of two papers on the same data (Suter et al. 2023, doi:10.3389/fradi.2023.1211859; Siakallis and Bisdas
2026, doi:10.3390/cancers18203383: median absolute difference of the sum of products 36.8%, concordance 0.680, 84 visits of 47
patients). **Not seen:** any image, any mask, any diameter taken from a mask.

## Part A: the way of drawing, without any model of ours

The masks of the two programs are measured with our module. This tests the rule for the lines, not our segmentation.

**Two rules.** Common to both: the lesion, the slice with the largest product, "measurable", ties and the sum of the up to
three largest products, as in `two_diameters_protocol.md`. HD-GLIO-AUTO has no necrosis label, so there a lesion is a connected
piece of enhancing tumour. Slices: an image with thick slices (longest voxel edge at least twice the shortest) is measured on
the slices as they were acquired, because that is what a reader sees; every other image along the axis closest to head-foot.
(Added 16:51 IST: the masks of two visits had been opened to read their label codes and headers, and one was a coronal scan with
slices of 6 mm. No diameter had been computed.)

- **Rule 1, ends only** (the rule of `two_diameters_protocol.md`): both ends of a line are enhancing voxels of the lesion.
  What lies between does not matter, so after surgery a line may cross the empty cavity.
- **Rule 2, inside:** in addition, the whole line stays in the lesion (enhancing tumour or necrosis) on that slice. Gaps of up to
  two voxels are filled first (one closing with a 3 x 3 square), and the line is tested every half voxel. Its ends are taken from
  the border voxels of the enhancing tumour. RANO does not measure the resection cavity, and this rule cannot cross one. The
  second line must also cross the first, as a doctor draws it (to within half a voxel). (Added 16:49 IST the same day, before any
  mask was opened: a synthetic ring had its two lines on two different sides of the cavity.)

**Compared, per visit with a written pair and a mask on file.** Three visit names stand twice in the table, because two
examinations fell into one week, while the images have one folder each. Which examination the images show cannot be told, so
these names are left out. One of them carries written pairs (Patient-043, week-106). (Added 16:59 IST, before any mask was measured.)

1. **The largest pair** by product, longer with longer, shorter with shorter. Error = mask minus expert, in mm. A mask without
   enhancing tumour counts as 0 and 0. Reported: median error, median absolute error, share within 5 mm.
2. **Sum of products** of the up to three largest pairs, on both sides: median absolute difference in per cent of the expert's
   sum, and Lin's concordance. These are the two numbers the literature gives for this data.
3. **Change:** two consecutive measured visits of a patient. Same class (growth of at least 25%, shrinkage of at least 50%,
   neither) and Spearman's correlation of the change of the sum of products.
4. **Nothing to measure:** visits rated complete response (27), and the first visit after a complete resection of the enhancing
   tumour ("CRET"). Share in which the mask holds a measurable lesion.

Medians and shares are over visits; 95% intervals resample patients (10,000, seed 42).

**Choosing the rule.** The 91 patients are cut into two halves at random (seed 42 over the sorted names). On the first half the
rule with the smaller mean of the two median absolute errors (longer and shorter diameter, averaged over the two programs) is
chosen. It is **confirmed** if the same number is also not larger than that of the other rule on the second half.

## Part B: the tool

The model for scans before and after treatment, if it passes its own rule (`after_treatment_protocol.md`): our registration from
the native images, the mask brought back to the scanner's T1 with contrast, the chosen rule. An amendment fixes the details
before it runs.

## What it changes

- For treated patients the tool draws its lines by the confirmed rule; if none is confirmed, by Rule 1.
- For untreated patients nothing changes: this data has no measurement from before surgery.
- If the tool measures treated patients, the page states the median absolute error against this expert from Part B, never from
  Part A.
- The numbers go into the paper whatever they are.

## Expected

1. Rule 2 is chosen and confirmed.
2. With the chosen rule the median absolute error is at most 6 mm for the longer and at most 5 mm for the shorter diameter, for
   both programs.
3. The pair from the mask is on the whole larger than the expert's, as Chang et al. 2019 (doi:10.1093/neuonc/noz106) found for
   theirs.
4. The median absolute difference of the sum of products lies between 25% and 45%.
5. In at least one complete response of five the programs draw a measurable lesion.

## Limits known in advance

One reader, one hospital, images from 2008 to 2017. The table does not say where a written lesion lies, so "largest with largest"
can pair two different lesions. The plane and the program the expert measured in are not stated. DeepBraTumIA comes from the same
hospital and may have been trained on its patients. RANO in its 2010 form allowed five target lesions, RANO 2.0 allows three.

## Results of Part A (read once, 2026-12-31, 17:16 IST)

150 visits with written pairs (three names stand twice and are left out), 141 of them with a mask from each program, 62 patients.
Tables: `results/expert_ruler/` (`errors.csv`, `change.csv`, `nothing.csv`, `summary.json`, `measured/`).

- **The rule: Rule 2 (inside) is chosen and confirmed.** Mean of the median absolute errors on the choosing half 6.8 mm against 8.5 mm,
  on the other half 4.7 mm against 5.4 mm. The gain comes from HD-GLIO-AUTO's masks (longer diameter 5.2 mm instead of 6.7 mm, shorter
  3.7 mm instead of 5.0 mm); on DeepBraTumIA's masks the rules are alike (8.2 mm and 5.4 mm).
- The masks' pairs are larger than the expert's: the longer diameter by a median 3.2 mm and 6.3 mm.
- Sum of products: median absolute difference 43% and 46%, Lin's concordance 0.61 and 0.55. The literature gives 36.8% and 0.680 for these
  data after bad masks had been taken out by eye; we took none out.
- Change between consecutive measured visits (79 pairs, 36 patients): the same class in 68% and 72%.
- Nothing to measure: a measurable lesion in 0 and 1 of 26 complete responses. Right after a complete resection in 2 and 51 of 78.
- **Expectations:** 1 met, 3 met; 2 not met (8.2 mm and 5.4 mm for DeepBraTumIA), 4 not met (45.6% for DeepBraTumIA, just outside), 5 not
  met (fewer false lesions than expected).

What it decides: for treated patients the tool draws its lines by Rule 2.
