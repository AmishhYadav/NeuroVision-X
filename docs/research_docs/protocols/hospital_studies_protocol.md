# Whole hospital studies with the skull on: does the tool's front end work? (EXPLORATORY)

**Written:** 2026-12-31, 10:55 IST, before any study below was opened. **Label:** exploratory, not deposited; the order rests on
the public repository.

## Why: a mistake in what we believed about our data

Notes 55, 75 and 85 and the paper call the RSNA-MICCAI files the "original DICOM" of these patients. That is wrong. The challenge paper (Baid et
al. 2021, arXiv 2107.02314, section 2.1.1) says how they were made: every image was first processed as for the segmentation task (atlas
registration, 1 mm, skull removed), then moved back to the patient's own space and written as DICOM. The files agree:
ImageType is DERIVED, SECONDARY, 61% to 82% of the pixels in the four studies looked at are exactly zero, and in none of the 90 studies is there more
than 19 mL of signal further than 5 mm outside the brain.

What follows from it:

- Our tool removed the skull from 90 brains that had none. HD-BET was made for whole heads. "The skull-stripping step cut tumour away in 24 of 90
  real studies" (C49) is a fact about running it on bare brains, not about hospital scans.
- `skull_strip_protocol.md` compares brain masks on the wrong input. It can say what to do with a study that is already stripped, not which mask
  a hospital scan needs.
- The disagreement of several millimetres between our atlas registration and the challenge's (notes 55, 57, 75) was measured on bare brains
  registered to a template with a skull. It may have the same cause.
- **Nothing has been measured on a head.** The tool has been run on three (note 45, this same collection, patients 00001 to 00003): one finished, one
  refused by the gate, none with a reference to compare with.

## Data

UPenn-GBM (Bakas et al. 2022, doi 10.1038/s41597-022-01560-7; TCIA, doi 10.7937/TCIA.709X-DN49; CC BY 4.0, public, no agreement needed). Its DICOM has the
skull. Faces were removed by the authors in the original scan space, so that part of the head is missing. Whole examinations: the four sequences the tool
needs, plus diffusion and perfusion, with the scanner's own names and settings.

403 of the 1,251 labelled BraTS patients are in this collection with their own DICOM; the archive publishes the list. We use the examination
whose date the list gives:

- **Choice:** the 64 patients in our validation split.
- **Confirmation:** the 52 patients in our test split. The deployed model has not been trained on them. 32 of them are among the 90 studies above.

This is not external validation: the hospital and the reference labels are those of the training data. It is the first test on what a hospital would send.
Files come from the public mirror of the US National Cancer Institute (`idc-open-data`); the list with every address is
`docs/data_manifests/upenn_dicom_series.csv`. Images stay on Kaggle and on the author's Mac and are not passed on.

**Already seen:** the names, dates and image counts of all series in the collection; one patient of the TRAINING split (BraTS2021_00154), complete. On that
patient the tool did not recognise the T2 series, because a weak timing rule meant for FLAIR suppressed it. That rule is corrected before the run, using training
and validation patients only. **Not seen:** any image or header of a validation or test patient.

## Questions and measures

1. **Finding the sequences.** The complete examination goes in, nothing is named by hand. Reference: the challenge's own four images of the same patient, moved into
   the tool's frame. The series chosen for a sequence is right if, inside the brain, it correlates most with the challenge's image of that sequence. Per study: all four
   right; one missing although present; a wrong series chosen. Test patients are run once, with the final rules.
2. **Input checks.** How many of the 52 are refused, passed with a caution, or passed, and why.
3. **Brain mask.** The candidates of `skull_strip_protocol.md`: B1 to B7 and T1 to T6. Measures as there: lost share of the reference tumour, *bitten* (lost share
   above 0.10), overlap (Dice) with the carried benchmark brain, extra tissue. B8, the toolkit's own default (five networks, mirroring), is reported if computing time allows
   and is not eligible, because the tool must run without a graphics card.
4. **Registration.** Translation and rotation between the tool's atlas position and the challenge's, for the same patient, next to the same numbers for the 90
   stripped studies.
5. **End to end.** The deployed model on the volumes made with today's mask (B1) and with the chosen mask: Dice against the carried reference, next to the same patient's
   benchmark route; share of studies losing more than 30% of the whole tumour; coverage of the 90% volume range (fit F1, method A); the gate's decision.

## Choice of the brain mask, on the 64 validation patients only

Among candidates whose share of bitten studies is within 2 percentage points of the lowest, the highest mean overlap with the carried benchmark brain; if two
are within 0.005 of each other, the one with fewer network passes. If today's mask (B1) wins, nothing changes in the tool.

## Studies that arrive without a skull

The tool gets a check: signal further than 5 mm outside the atlas brain, summed over the volume. Below a limit the study counts as already stripped, HD-BET is
skipped, and the region where the images are not zero becomes the brain mask. The limit is set from the validation patients and the 90 stripped studies: halfway, on a
logarithmic scale, between the largest value of the 90 and the smallest of the 64. Reported on the test patients: how many heads are taken for stripped (must be none).
On the 90 stripped studies the segmentation is repeated with that mask.

## Expected

1. All four sequences right in at least 90% of the test studies that contain them; no wrong series chosen.
2. On heads, today's mask bites at most 5% of the test studies.
3. With the skull on, the median whole-tumour Dice is within 0.05 of the benchmark route.
4. The 90% volume range covers at least 85% of the test studies for the whole tumour.
5. The 90 stripped studies, with HD-BET skipped, lose more than 30% of the whole tumour in at most 2 cases.

A prediction that fails is reported as failed.

## Limits

One hospital, mostly one scanner maker, 3 T, and the same source as part of the training data. The face is missing. The four main series were re-written by the authors' software
after the face was removed, so their headers are not untouched; the diffusion and perfusion series are.

## Changed before the run (2026-12-31, 11:10 IST; only the training patient had been opened)

- **The answer key of question 1** was going to be the archive's table of echo and repetition times. On the training patient the table gives the same settings for T1 and
  contrast T1, so it cannot tell them apart. The challenge's images can: matching pairs correlated 0.82 to 0.95 there, all others at most 0.41.
- **Order:** the validation patients run first and are read; rules may still change on what they show. Then the test patients run once.
- **Registration** uses the tool's deployed settings, seeded, unlike the run of `skull_strip_protocol.md`.
