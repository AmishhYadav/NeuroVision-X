# A tumour volume with an interval, and what counts as a change: protocol (EXPLORATORY)

**Written:** 2026-12-30 (IST), before the script exists. **Label:** exploratory, outside the confirmatory families
(MasterPlan §B3 rule 4). Not deposited; the order rests on the public repository. Both lockbox cohorts have already
been read once for the published results; using them here changes nothing published, and they are no longer
untouched data for anything fitted below.

**Why.** A doctor acts on a volume, not on a mask or a miss rate. The tool prints volumes as bare numbers. This
analysis asks whether the number can carry an interval that keeps its promise, where that promise breaks, and how
large a change between two scans must be before it means anything.

**What is not new.** Conformal intervals on tumour volume exist: TriadNet (Lambert et al., UNSURE at MICCAI 2023,
BraTS 2021, in distribution), and Lambert et al., MICCAI 2024, where a 90% interval covered 80 to 81% after the
glioblastoma/meningioma mix was changed and a weighted version recovered most of it; also Alijani et al., arXiv
2610.09392. So neither "an interval on glioma volume" nor "it under-covers under shift" may be claimed. What we did not
find in a non-exhaustive search: the same interval read on real outside cohorts separated by kind of change, a fit
over several hospitals tested on one left out, and the interval set beside how far one patient's volume moves when
only the image changes.

**Already seen when this was written.** The ratio of predicted to reference volume at threshold 0.5 on validation
and test (5th to 95th percentile on test, `neurovision`: WT 0.81 to 1.23, TC 0.71 to 1.21, ET 0.72 to 1.31); the
share of patients within 25% (note 65) and median volume errors on SSA and PED; false cores on UCSF-PDGM (note 80);
the median WT change under thick slices (note 71); over-draw rates (note 83). **Not seen:** any interval, its
coverage in any cohort, any volume from the real-DICOM runs, any per-patient volume change under a corruption.

**Added 2026-12-30, 23:20 IST, before the script was run:** replaying the deployed volumes of the two lockbox cohorts
(needed as input) printed their share of patients within 25% on WT and ET: BraTS-Africa 0.79 / 0.74 / 0.88 and
UCSF-PDGM 0.75 / 0.64 / 0.60 (`neurovision`, baseline U-Net, nnU-Net). Nothing in this protocol was changed after
seeing them.

## Questions

1. In distribution, can a volume be printed with an interval that contains the reference volume in 90% of patients,
   and how wide is it?
2. Does it survive the cohorts where the miss-rate bound was read?
3. Does an interval fitted on several hospitals hold at one that was not used?
4. How far does one patient's measured volume move when only the image changes, against the 40% increase that
   RANO 2.0 proposes for progression by volume (Wen et al. 2023, `volume_threshold_sources.md`)?

## Definitions

- **V**: the volume the tool reports for region r, in cm3: voxels of the deployed, post-processed mask at threshold
  0.5, times the voxel volume (1 mm3 in every cohort, checked). **G**: the reference volume. **No patient is
  excluded**; a missing region is G = 0.
- **Scale**: l(v) = ln(v + 0.5). Errors are proportional for large tumours and absolute for tiny ones, and an empty
  mask stays finite. 0.5 cm3 is a sphere 1 cm across; RANO 2.0 asks for at least 10 mm in each of three directions
  before a lesion counts as measurable by volume (Sakata et al., Jpn J Radiol 2025;43:1557).
- **Width factor**: (upper + 0.5) / (lower + 0.5).

## Intervals

- **A, one percentage for everyone.** Error e = l(G) - l(V). Interval l(V) + [q_lo, q_hi], where q_lo is the
  floor((n+1) a/2)-th smallest and q_hi the ceil((n+1)(1 - a/2))-th smallest calibration error (a = 1 - level). A
  rank outside 1..n leaves that side open. The lower limit is cut at 0.
- **C, a width per patient** (conformalised quantile regression form, the idea behind TriadNet's lower and upper
  masks, here from one model's own probabilities). L = l(volume at threshold 0.9) and
  U = l(volume at threshold 0.1), raw masks; e = max(L - l(G), l(G) - U); Q = the ceil((n+1)(1 - a))-th smallest
  error. Interval [L - Q, U + Q]. The two thresholds are fixed here and not tuned.

Levels 0.80, 0.90, 0.95; **0.90 is the main one**. Both methods promise coverage of at least the level, on average
over patients exchangeable with the calibration set, and nothing beyond that.

**Which method the tool and the main table use** is decided on validation alone, `neurovision` only: 1,000 random
halvings of the 187 cases (seed 42); the method with the smaller mean, over the three regions, of the median width
factor at 0.90, provided its mean coverage is at least 0.90 minus 2 Monte Carlo standard errors in every region.
Both methods are reported everywhere.

## Fits

- **F1, one source:** BraTS validation (n = 187).
- **F2, several sources, one left out:** adult sources are BraTS (validation), Africa (SSA 60 plus lockbox 34) and
  UCSF-PDGM (235). For a target source, fit on each of the others separately and keep the widest side of each (A:
  lowest q_lo, highest q_hi; C: largest Q). Targets: Africa (its two cohorts read separately), UCSF, BraTS test (which
  keeps validation out as well), and PED, for which all three adult sources are used.
- **F3, all three adult sources, widest:** the candidate for the tool. Every adult cohort is in its fit, so its
  coverage there is not evidence; only its width is reported.
- **F4, local:** k in {10, 20, 30, 40} random cases of the target cohort (1,000 draws, seed 42), scored on the rest;
  symmetric form of A (rank ceil((k+1)(1 - a)) of |e|), because two tails at 0.90 need at least 19 cases.

## Cells and verdicts

Three models, three regions; BraTS test 189, SSA 60, PED 99, BraTS-Africa lockbox 34, UCSF-PDGM 235.

- Miscoverage with its Clopper-Pearson 95% interval. VIOLATED if the lower limit is above a, HOLDS if the upper
  limit is at or below a, otherwise INCONCLUSIVE (the published rule). At these sizes HOLDS is rarely reachable: 60
  patients need at most 1 miss at 0.90.
- Every miss is counted by side: reference above the interval (tumour under-measured) or below (over-measured).
- In-distribution check: validation and test pooled (376), 1,000 halvings; passes if mean coverage is at least the
  level minus 2 Monte Carlo standard errors.

**Resolution.** At 0.90 a cell is VIOLATED only if at least 12 of 60, 8 of 34, 17 of 99, 28 of 189 or 34 of 235 patients are missed.

**Real DICOM arm.** The 90 studies of note 75 went from the original DICOM through the tool's own front end
(`neurovision`; 55 as deployed, 35 with the thick-slice refusal overridden). Volume does not change under rigid
registration, so these masks can be compared with the reference volume directly, without the carried reference that
note 75 needed. Only masks were saved, so only interval A applies. These are BraTS test patients: this arm changes the
processing, not the population. Registration was unseeded in that run, so each value is one draw.

## One patient, two images

d = l(V_b) - l(V_a) for the same patient, nothing biological changed:

- *Ladder:* corrupted against clean, five corruption kinds, levels 2 to 4, three models, 189 patients (raw masks at
  0.5, because the ladder saved curves only).
- *Two routes:* original DICOM through the front end against the BraTS-processed images, 90 patients, deployed and
  overridden studies apart.

Reported: median, 2.5th to 97.5th percentile, the 95th percentile of |d| (**no-change limit**), and the share of
patients with a clean volume of at least 0.5 cm3 whose ratio V_b/V_a reaches 1.40 or falls to 0.35, the RANO 2.0
volume cut-offs for progression and partial response, although nothing changed.

## Expected

1. In distribution both methods pass in all nine model-region cells at 0.90.
2. F1 at 0.90 is VIOLATED for PED tumour core in all three models and for UCSF tumour core in nnU-Net and the baseline.
3. F2 is VIOLATED in fewer Africa and UCSF cells than F1, and still VIOLATED for PED tumour core.
4. C is the narrower method on validation.
5. The F1 width factor at 0.90 on BraTS test is below 1.6 for WT and above 1.4 for ET.
6. At ladder level 4, bias or thick slices push ET past 1.40 in more than 5% of patients for some model.

A prediction that fails is reported as failed.

## What it can and cannot say

It applies published conformal methods to a clinical quantity; it is not a new method. The reference is one set of
expert outlines, so the interval is about agreement with those outlines, not about the true tumour. Coverage is an
average over patients, not a promise for one. The RANO cut-offs are a yardstick only: they are written for target
lesions followed after treatment, and we apply them to whole-region volumes before treatment. An interval per scan does
not give an interval on the difference between two scans, because errors in one patient are probably alike; only the
two-image arms speak to change. Those arms are lower bounds on real scan-to-scan variation, because no patient was
scanned twice. For scale: automatic segmentation of 20 recurrent glioblastomas scanned about two days apart had a
repeatability coefficient of 31 to 46% for enhancing tumour and oedema (Abu Khalaf et al., AJNR 2021;42:1080). Every cohort is pre-operative, so nothing here covers a scan after surgery.

## Outputs

`outputs/volume_interval/` mirrored to `results/volume_interval/` the same day: `coverage.csv`, `resplits.csv`,
`local.csv`, `real_dicom.csv`, `two_images.csv`, `fits.json` (the thresholds the tool reads), `summary.json`.
Before anything is written the script checks that its volumes reproduce the published ones: reference voxels equal to
the published curves in every cohort, and the replayed Dice equal to each evaluation's per-case table.

## Result (2026-12-30, one run)

Script `scripts/volume_interval.py` at `6a09665`; note 85; claims C48, C49. All input checks passed. The 180 F1 and F2
cells at 0.90 were recomputed by a second implementation without project code: no difference. Method chosen on
validation: the per-patient width ("band").

| # | Written expectation | Outcome |
|---|---|---|
| 1 | Both methods pass in distribution in all nine cells at 0.90 | **Met** (all 54 cells over the three levels) |
| 2 | F1 VIOLATED for PED tumour core in all three models and UCSF tumour core in nnU-Net and the baseline | **Met** |
| 3 | F2 VIOLATED in fewer Africa and UCSF cells than F1, and still for PED tumour core | **Half met**: 3 of 27 against 7. For PED tumour core still VIOLATED with one percentage and for `neurovision`'s band; for the other two models the band became so wide (about 47 and 186 times) that it covers |
| 4 | The per-patient width is the narrower method on validation | **Met** |
| 5 | F1 width factor on BraTS test below 1.6 for WT, above 1.4 for ET | **Met** (1.38 and 1.81, `neurovision`) |
| 6 | At ladder level 4, bias or thick slices push ET past 1.40 in more than 5% of patients for some model | **Met** (up to 24%) |

**Not expected:** the real-DICOM arm covered 0.59 / 0.81 / 0.67 of patients (WT / TC / ET). The reason found afterwards,
tumour removed with the skull, is followed up under `skull_strip_protocol.md`.

**Correction (2026-12-31).** The "original DICOM" of this arm had no skull: the challenge removed it before publication. The
tool stripped bare brains a second time (note 88). Whole heads: `hospital_studies_protocol.md`.
