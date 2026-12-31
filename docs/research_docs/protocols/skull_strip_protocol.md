# The tool cuts tumour away with the skull: finding a better brain mask (EXPLORATORY)

**Written:** 2026-12-30 (IST), before any candidate below was run. **Label:** exploratory, not deposited; the order rests
on the public repository.

**What was found, and how.** The volume analysis (`volume_interval_protocol.md`, real-DICOM arm) read the tool's own
volumes on 90 BraTS test patients, started from their original DICOM. For 24 of them the whole tumour came out at least
30% smaller than the same model measures on the benchmark version of the same scan. In those 24 a median 41% of the
reference tumour lies outside the tool's brain mask, against 5% in the other 66 (Spearman -0.84 between the two). Pictures of four
studies show the enhancing core removed with the skull. The gate accepted most of them.

**Cause to test.** To save time on a CPU the tool runs HD-BET with one of its five networks, no mirroring, on the
contrast-enhanced T1 only. A ring-enhancing or necrotic tumour at the brain's edge does not look like brain there.

**Already seen:** everything about today's mask (B1) on the 90 studies, from an earlier run with unseeded registration.
**Not seen:** any other candidate, on any study.

## Studies

The 90 studies of note 75, original DICOM, through the tool's own ingest and registration (see the change below).
Skull-stripping is left out of that run, so every candidate gets exactly the same four registered volumes. Split at random by
seed 42 into half A (45, choice) and half B (45, confirmation).

**Changed before the run (2026-12-30, 23:40 IST, no candidate had been run):** registration is NOT seeded here. Seeded
ANTs runs on one thread and needs about 5 minutes a study on this Mac (measured) against about half a minute unseeded.
All candidates share the same registered volumes, so the comparison between them is not affected; a second run would
give slightly different volumes.
Registration runs on Kaggle CPU machines from the competition's own copy of the same studies, with the package versions
of `requirements-clinical.txt`, because full-resolution registration would keep this Mac busy for hours.

## Candidates

HD-BET's published networks, no mirroring. A union is followed by hole filling and keeping the largest piece.

| Name | Brain mask | Network passes |
|---|---|---|
| B1 | T1CE, network 0: the tool today | 1 |
| B2 | T1, network 0 | 1 |
| B3 | FLAIR, network 0 | 1 |
| B4 | B1 or B2 | 2 |
| B5 | B1 or B3 | 2 |
| B6 | any of the four sequences, network 0 | 4 |
| B7 | T1CE, all five networks averaged (HD-BET "accurate") | 5 |

One pass takes about 4 minutes on the author's Mac.

## Measures

- **Lost share:** share of the reference whole tumour outside the brain mask. The reference is carried into the tool's
  frame by a rigid registration of the benchmark T1CE to the tool's T1CE, both with their own background, as in note 75
  but against the image that still has its skull.
- **Bitten:** a study whose lost share is above 0.10.
- **Extra:** share of the mask further than 2 mm outside the carried benchmark brain mask.

## Choice, on half A only

Among the candidates whose share of bitten studies is within 2 percentage points of the lowest, take the one with the fewest passes;
on a tie, the smaller mean extra.

## Confirmation, on half B

1. Share of bitten studies, today against the chosen mask, Clopper-Pearson 95%; exact McNemar test.
2. Through the deployed segmentation model: volume against the benchmark-route volume of the same patient (share losing
   more than 30% of the whole tumour, or more than 65% of the enhancing tumour), and coverage of the 90% volume interval
   (fit F1, method A) against the reference volume.

All 90 are reported beside half B, marked as including the half used for the choice.

## An alarm that needs no reference

Even a better mask can fail, so the tool should notice. Statistic: share of the inner brain of the registration atlas
(SRI24 brain, 10 mm in from its surface) that the tool's mask leaves out. Threshold: the largest value among the half A
studies that today's mask does not bite. Reported on half B: how many of today's bitten studies it catches, how many
others it flags, and how often it fires with the chosen mask.

## Expected

1. Today's mask bites at least 20% of half B.
2. The union of four sequences bites at most 5%.
3. A two-pass union is within 2 points of it, so the chosen mask costs two passes.
4. With the chosen mask fewer than 5% of half B lose more than 30% of the whole tumour.
5. The alarm catches at least 80% of today's bitten studies.

A prediction that fails is reported as failed.

## Limits

BraTS patients, so the brains and tumours are like the training data; only the processing is real. The benchmark brain
mask is itself automatic with manual correction. The studies come from one collection (RSNA-MICCAI 2021).

**Noted on 2026-12-31, 01:12 IST, before any candidate mask had been scored:** one pass no longer costs four minutes on the
author's Mac but 8 seconds, because the network's 3D convolutions are now computed in slabs (bit-identical output). The
rule for the choice stays as written above, although its reason, saving passes, has become weak.

## Amendment 1 (2026-12-31, 10:05 IST, after the seven candidates had been scored)

**Read before this was written:** every number of the seven candidates on both halves, and the turned T1CE, T1 and FLAIR masks of three
studies (00651, 00063, 00724).

**A fault in how the tool uses HD-BET.** Its authors require images in the orientation of the MNI152 template. Our registered volumes,
like those of the toolkit the tool is built on, run from front to back, the template from back to front, and nothing turns them.
In the three studies looked at, turning them changed one from 62% of the tumour lost to 5% and left two as bad as before.

**A fault in the rule above.** It judged a mask by the tumour only. FLAIR alone won it, but leaves out a median 26% of the inner
brain. A brain mask has to keep the brain as well.

**Added candidates**, on the same 90 studies and the same halves:

- **T1 to T6:** B1 to B6 with the volumes turned to the template's orientation and the mask turned back.
- **B8:** T1CE with all five networks and mirroring along all axes, HD-BET's own recommended setting. Mirroring averages over both
  orientations, so turning makes no difference to it. It needs a GPU.

**Rule for the tool, replacing the first one:** on half A, among all candidates whose share of bitten studies is within 2 points of the
lowest, the highest mean overlap (Dice) with the carried benchmark brain. B8 is reported but not eligible, because the tool must run
without a graphics card. Half B is no longer unseen for B1 to B7; for T1 to T6 it is, except for the three studies.

The result of the first rule is reported as it came out.

## Amendment 2 (2026-12-31, 10:55 IST): the studies had no skull

The files used here are not what a scanner writes. The challenge removed the skull before it published them as DICOM (Baid et al. 2021, section 2.1.1;
details and evidence in `hospital_studies_protocol.md`). Every candidate above was therefore tried on bare brains, which HD-BET was not made for.

- The results stand as measured, but they answer another question: what happens when a study that is already stripped is stripped again.
- The choice of a mask for the tool (both rules) is void. It is made on whole heads, under `hospital_studies_protocol.md`.
- The turned candidates T1 to T6 were stopped after 13 of 90 studies and B8 before any study was saved. None of their masks has been scored.

## Results

In `../experiments.md`: note 88, claim C52. The mask for the tool is chosen under `hospital_studies_protocol.md`.
