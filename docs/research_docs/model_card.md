# Model card — NeuroVision-X (`neurovision`, seed 42)

**Status:** research artifact. **Not a medical device. Not for diagnosis.**
**Last updated:** 2026-12-31 · **Authoritative numbers:** `docs/research_docs/claims_and_evidence.md`
(a claim not in that table does not belong here either) · **Runs:** `docs/research_docs/experiments.md`

---

## 1. What this is

A 3D brain-tumour sub-region segmentation model, and the pipeline wrapped around it. The model is one
component; the deliverable is the pipeline, because the model alone has no way to say when it should
not be trusted.

| | |
|---|---|
| Task | Segment enhancing tumour (ET), tumour core (TC) and whole tumour (WT) from four co-registered MRI sequences (T1, T1CE, T2, FLAIR) |
| Architecture | Dual encoder — 3D CNN + Swin Transformer — into adaptive gated cross-attention fusion at four scales, a U-Net decoder, and three heads (segmentation, confidence, boundary) |
| Parameters | 34,911,341 |
| Output | Three overlapping binary region masks, plus per-voxel probabilities |
| Deployed checkpoint | `neurovision`, seed 42, epoch 69 of 80, selected on `val/dice_mean` |
| Training cost | 23.1 GPU-h on a Kaggle T4, three chained sessions |
| Inference | Sliding window 64³, overlap 0.5, Gaussian blending. ~4 s/case on a T4; measured ~1.4 min/case on an M4 CPU at `sw_batch_size=1` |

## 2. Intended use

**In scope.** Research on tumour segmentation and on uncertainty/refusal behaviour; education and
demonstration; a starting point for method work that cites its measured limits.

**Status of use: research and teaching only. Not for clinical use, and not deployed anywhere.**

**Out of scope, explicitly.** Diagnosis, treatment planning, triage, or any use where a clinician or
patient acts on the output. Every cleared product in this space is clinician/PACS-facing and
regulated; this is neither. Patient-facing framing was rejected as a design decision, and the
rejection is enforced in the UI copy, not only in documentation.

**Patients who have already been treated.** The model has only seen scans from before surgery. On 237 scans
after surgery and radiotherapy (80 patients, one hospital; note 87, C51, exploratory) it calls 48% of the
resection cavity tumour core, 47% of its masks are unusable, and the gate refuses only 18%. Since
2026-12-30 the tool asks whether the patient was treated and refuses if the answer is yes.

**Another disease.** The model has only learned gliomas. A hospital sees more brain metastases, and on a scan the
two can look alike. Since 2026-12-31 the tool asks whether the scan shows a glioma, known or suspected, refuses if the
answer is no, and goes no higher than caution if nobody knows. How it does on 200 patients with metastases is being
measured (`protocols/other_disease_protocol.md`).

**Populations it was not built for.** Paediatric tumours and sub-Saharan African cohorts are both
*measured* here and both are out-of-distribution for this checkpoint — see §5. Paediatric tumour core
in particular scores very low (voxel Dice 0.4394, lesion-wise 0.234). This is largely a label-definition
change, not a model failure alone: the paediatric reference counts most non-enhancing tumour as core,
and the adult convention (which this model learned) calls it oedema (note 58, C14 label addendum). See
§5.

**What the pipeline returns, end to end** (C20, note 47; deployed frozen gate, nothing refit):

| | BraTS test | SSA | PED |
|---|---|---|---|
| Usable mask (WT and TC Dice ≥ 0.7) | 85.2% | 78.3% | 24.2% |
| Silent failure (accepted but unusable) | 4.2% | 18.3% | 49.5% |

On PED the 49.5% is largely the changed TC label (C20 post-review split: with usable = WT alone, silent
failure is 0% / 3.3% / 5.1%). Confidence intervals are in §7.

## 3. Training data

BraTS 2021 training set, 1,251 cases, split randomly and frozen: **875 train / 187 val / 189 test**
(`configs/data/splits.yaml`). Nothing outside `train` was ever fit on — not the model, not the
calibration temperature, not the conformal threshold, not the refusal-gate thresholds.

Preprocessing: reorient to LPS from each file's own affine, 1 mm isotropic, nonzero z-score
normalisation, crop to the nonzero bounding box. Raw data was deleted after preprocessing; SHA-256
manifests are in `docs/data_manifests/`.

Recipe: 64³ patches, 80 epochs, AdamW 1e-4 (weight decay 1e-5, cosine schedule, 5 warm-up epochs),
batch size 1, AMP on, multitask loss (Dice+CE with deep supervision, plus boundary 0.3, confidence
0.05, and a branch term 0.1 that supervises the disagreement module's two per-branch probes). Augmentation:
flips, 90° rotation, ±10% intensity scale/shift, light Gaussian noise.

The U-Net baseline and the capacity controls share the data, augmentation, optimiser, schedule, epochs
and patch size, **but not this loss**: they were trained with Dice+CE on one output, without deep
supervision or auxiliary terms (note 76, `results/recipe_audit/loss_configs.json`).

**The split is a random split of the BraTS *training* set.** Numbers here are therefore **not
comparable to any published BraTS leaderboard number**, which is scored on the official validation
set.

## 4. In-distribution performance (BraTS test, n=189)

| Metric | `neurovision` | Matched U-Net baseline |
|---|---|---|
| Dice ET | **0.8709** | 0.8442 |
| Dice TC | 0.9161 | 0.9058 |
| Dice WT | 0.9321 | 0.9276 |
| HD95 ET (mm) | 4.20 | 4.91 |

The ET margin over the baseline U-Net (same data and schedule, different loss) is +0.0267 (CI [0.0143, 0.0432], p_holm 1.4e-21, n=189 paired); on the 184 cases with reference ET it is +0.0165 [0.0125, 0.0211] — two empty-ET cases carry ~40% of the full-set margin. Quote both. Seed-to-seed noise on test ET is +0.0021 (D1, note 49), and the margin replicates at a second seed pair (+0.0247).

**nnU-Net beats this model** (C29, note 61, Gate A RETIRED): voxel ET Dice 0.8879 vs 0.8709
(−0.0170 [−0.0309, −0.0069], p_holm 1.0e-07) and lesion-wise ET −0.0309 [−0.0605, −0.0020]
(p_holm 4.2e-05), n=189. **The architecture claim is withdrawn.** C1 is quoted only as "over a U-Net
trained on the same data and schedule with a plainer loss", with nnU-Net's 0.8879 beside it, never as
an architecture advance. nnU-Net also beats the baseline U-Net by +0.0437 ET, so the weak link is this
project's 80-epoch/64³ recipe. The comparison is not cost-matched (nnU-Net ~59 GPU-h vs 23.1).

**Why the tool still runs this model** (note 80, C44, exploratory). On UCSF-PDGM, 71 of 235 patients have no
tumour core in the reference. nnU-Net draws one in 53 of them and this model in 24, so nnU-Net's mean Dice
there is lower (TC 0.680 vs 0.791, ET 0.685 vs 0.819). A rule written before any ensemble was scored allows
no cohort-region cell to fall more than 0.01 below the deployed model, and only this model passes it. Part
of the difference may be label convention for non-enhancing tumour. This model still draws a core in 34% of
those patients, so **a small reported core in a non-enhancing tumour needs checking by eye.**

A width-matched capacity control, trained with the U-Net's loss, shows that about 80% (0.79–0.80 over
two draws) of the matched-U-Net margin is **not explained by parameter count**. That remainder is
architecture and training loss together; the two were never separated. Conditioning the gate on
inter-branch disagreement — the project's founding hypothesis — contributes nothing measurable
(+0.0022, CI −0.0067 to +0.0152). Whether gated cross-attention fusion produces the remaining margin is
not established (C3).

**Lesion-wise, the metric BraTS has used since 2023, the same masks score much lower:**
ET **0.755**, TC **0.815**, WT **0.7183**. The WT figure is the one to read: voxel-wise 0.9321 is
dominated by one large component and overstates the result by 0.21 Dice. Report both conventions; the
lesion-wise one is the comparable one.

**No claim is made on WT.** Every WT comparison is inconclusive, voxel-wise and lesion-wise.

## 5. Out-of-distribution performance

External cohorts, nothing fit on any of them. (The held-out cohorts UCSF-PDGM and 34 more BraTS-Africa
cases are in notes 78 to 80, C42 to C44.)

| Cohort | Dice ET | Dice TC | Dice WT |
|---|---|---|---|
| BraTS test (in distribution) | 0.8709 | 0.9161 | 0.9321 |
| BraTS-Africa (SSA, n=60) | 0.7784 | 0.7846 | 0.8959 |
| BraTS-PED (n=99) | 0.5634 | 0.4394 | 0.8490 |
| After surgery (MU-Glioma-Post, 80 patients, 237 scans; a patient counts once) | 0.758 | 0.666 | 0.800 |

**The accuracy gain does not transfer.** The ET advantage disappears under shift, and tumour core is
*significantly worse* than the plain U-Net on pooled shifted data (−0.0333, p_holm 0.0132). Only part
of the external validation was pre-registered: the registered primary test on BraTS-PED was on HD95
(not confirmed); the Dice results, including the pooled figure, are secondary or unregistered (C7).

**PED tumour core is a label-definition change.** The paediatric reference counts the non-enhancing,
T2-bright tumour as core (median 0.84 NCR/NET share, ED < 5% in 75% of cases); the adult convention
calls it oedema. The frozen model's PED TC/WT predicted-voxel ratio is 0.27 (0.95 after fine-tuning).
So the 0.4394 is not a model failure alone. SSA, whose label definition matches BraTS, is the cleaner
covariate-shift evidence (note 58, C14).

## 6. Uncertainty, and the error bound

**Use single-pass predictive entropy.** It is the strongest per-voxel error localiser in this project
and it is free. Three alternatives were measured against it and none beat it: 10-sample MC-dropout is
statistically equivalent (paired TOST, margin 0.03 AUROC), inter-branch disagreement is worse, and the
model's own trained confidence head is worse on all three regions (on WT it is at chance).

**Conformal risk control** (`scripts/conformal.py`) calibrates a decision threshold on val and applies
it frozen, giving a distribution-free bound on the mask's miss rate. **The bound is an average over
studies, not a promise about any one patient**: calibrated at α = 0.10 it means that, over many
in-distribution studies, the conservative mask misses at most 10% of tumour voxels on average — an
individual study can miss far more.

- **In distribution it holds**: realised risk lands at 0.64×–0.96× of nominal α in 6 of 6 cells, for
  this model and for the baseline. It is a theorem, so it holds for an arbitrarily bad model too.
- **Under shift it breaks**: SSA WT ~1.1× nominal, PED WT 1.4–1.9×, PED TC **3.5×–11.5×**. 7 of 12
  cells violated, and the same count for the baseline U-Net and nnU-Net (C14). No ordering by size of
  shift is claimed: three cohorts cannot order shifts, and the PED TC failure is largely a label
  mismatch.

Conformal v2 (note 69, C34, pre-registered): in distribution CRC and RCPS hold in 50 of 54 re-split
cells across three models and three regions; 3 of the 4 failures are ET at α 0.05, where α sits at or
below the model's own miss floor (the fourth is the U-Net's TC at α 0.10 under RCPS). Under shift CRC is violated in 7 of 12 WT/TC cells for every model,
RCPS in 4–5, and PED tumour core at every α for every model and both guarantees.

Severity ladder (note 71, C36, pre-registered, synthetic corruptions): holding patients and labels
fixed, the miss rate is graded with severity for bias field, gamma, Rician noise and motion, but not
for thick slices, where models over-segment and the false-negative bound cannot see it.

Risk-targeted gate (note 72, C37, Learn-then-Test): the selective-risk bound holds on BraTS test in all
5 feasible cells and is violated on PED in all 5; SSA is inconclusive (n=60). The deployed gate stays.

Failure detection (note 70, C35, pre-registered): no label-free signal is the best detector of an
unusable mask in every cohort — ensemble disagreement on BraTS test (AUROC 0.957), plain entropy on
SSA (0.922), the QC model on PED (0.833), where entropy is near chance (0.588).

**What a new site needs** (note 74, C39, counterfactual, not external validation): refitting the
threshold on a site's own labelled cases restored the whole-tumour bound with about 5, 15 to 20 and
25 to 40 cases at α 0.20, 0.10 and 0.05 under CRC, 2–4× as many under RCPS, at a mask cost that grows
as α falls (about 2.2× the tumour volume at α 0.05). PED tumour core and PED ET cannot be restored at
any number of cases for the frozen model. `scripts/onboard_site.py` packages this as one command for
a site with k ≥ 10 labelled cases (capstone kit, spec `docs/research/capstone_onboarding_kit_spec.md`;
it installs the RCPS threshold only where the floor check allows one; in simulation a 10-case site
never got a threshold and was told to label more cases).

Read the second bullet as the operating reality, not the first.

**The size of the tumour, with a range** (note 85, C48, C49, exploratory). A 90% interval on the reported
volume keeps its level on BraTS for every region. On adults from elsewhere it fails in some cells, never for
whole tumour, and on children it fails everywhere. A change of image alone (thick slices, a strong bias
field) moves the measured enhancing volume by more than 40% in up to a fifth of patients. The tool can print
such ranges, but this is **switched off** until they have been checked on whole hospital studies (§7). How wide a
patient's range is does not warn of a bad mask (note 86, C50, negative).

## 7. The clinical pipeline, and what the refusal gate actually does

A real DICOM study goes through: ingest → input QC → co-registration + atlas registration +
skull-stripping → input QC again → segmentation (this checkpoint, pinned) → QC-model estimate and
conformal band → refusal gate → **PROCEED / PROCEED_WITH_CAUTION / REFUSE**. A refusal is a successful
outcome of the job, never an error. Since 2026-09-26 the conformal band is **display-only** — shown on
every job but no longer allowed to refuse (note 51, a post-hoc change; the table below is note 47's
pre-registered measurement with the band still enabled).

Measured end to end with the deployed frozen gate, nothing refit (note 47):

| | BraTS test | SSA | PED |
|---|---|---|---|
| Usable mask returned (WT and TC Dice ≥ 0.7) | **85.2%** [79.9, 89.9] | **78.3%** [66.7, 88.3] | **24.2%** [16.2, 33.3] |
| Silent failure (accepted, but unusable) | 4.2% | 18.3% | 49.5% |

**Do not read the gate as a safety property.** It has decent precision and poor recall, and it is
blind to cohort-level shift: in distribution it refuses 16 usable studies to catch 4 unusable ones; on
SSA it is close to a no-op (2 refusals in 60, 11 of 12 unusable masks passed); on PED its refusals are
mostly correct (precision 0.88) but it catches only 32% of unusable masks, and no operating point on
its coverage curve gets P(usable | accepted) above 0.5. Gate acceptance also does not repair the
conformal guarantee where it is broken (PED TC realised risk 0.651 overall, 0.573 on accepted cases,
at nominal 0.10).

The QC model behind one of those signals beats free entropy on exactly one of five pre-registered
cells (PED·TC, ΔAUROC +0.1686), loses to it significantly on PED·WT (−0.1898, p_holm 0.010) and loses
on SSA·TC by a margin that is inconclusive (−0.1951, p_holm 0.0504). Its bias
also turns **more optimistic** under shift in all six external cells — it grows more confident exactly
where the segmentation is least trustworthy.

### DICOM of the RSNA-MICCAI challenge (C25, C40, note 75)

The challenge's DICOM of 90 BraTS 2021 test-split patients, registered amendment, **not external validation**.
**Corrected 2026-12-31:** these are not the scanners' files. The challenge had removed the skull and written its
finished volumes back into DICOM. Slice thickness and spacing are the hospital's; the head is not there. The
figures below describe studies that arrive already stripped. Whole heads are being measured
(`protocols/hospital_studies_protocol.md`).

- **Refusals.** 35 of 90 studies (39%) are refused at input QC for thick slices.
- **Front-end cost.** Scored against a BraTS reference carried into the pipeline's own atlas space, the
  median WT Dice difference to the research path is −0.034 [−0.056, −0.025] (n = 37). Against the
  registered 0.05 margin this is **inconclusive**.
- **Was refusing right?** With the refusal overridden, 18 of the 20 thick-slice studies that could be
  scored gave a usable mask (WT and TC Dice ≥ 0.7). Another 15 failed the carry check and are
  excluded; counting all of them as unusable (post-hoc) gives 18/35 = 0.51 [0.34, 0.69], which would be
  inconclusive. Scored studies reach 6.5 mm slice spacing. Since 2026-11-30 (W6.3) a thick-slice study up to 6.6 mm gets
  **caution** instead of refusal; beyond that it is still refused. On the same 57 scored studies (post-hoc) this
  moves P(accepted and usable) from 0.51 to 0.79 with the same 6 silent failures. The report and DICOM-SEG
  carry no separate thickness caveat.
- **Gate.** Against the carried reference, 6 of 35 accepted studies are unusable (silent failure 0.08 of
  72 scored studies). In atlas space the same figure is 0.34 of 90, which counts disagreement with
  BraTS's own registration as error.
- **Stripping a brain twice removes tumour.** In 24 of the 90 studies the whole tumour shrank by 30% or more
  against the reference, because HD-BET, made for whole heads, cut into the bare brain (note 85, C49). The tool
  can now recognise such studies and skip the step; the check is off until its limit is set on whole heads.
- **Reproducibility defect, fixed.** Until commits `a5e41f5` / `a2908b3` the front-end registration was
  unseeded and multithreaded, so the same study could give a different mask on each run (WT Dice between
  two runs: median 0.962, range 0.742–0.984, n = 22). After the fix three studies run twice were
  voxel-identical, on one machine only. The figures above come from the run made before the fix.

## 8. Known limitations

1. **Seeds.** A seed-to-seed noise floor now exists: test ET seed43−seed42 = +0.0021 [−0.0018, +0.0068]
   (D1, note 49). Every null is still "no detectable difference at n=189", not equivalence.
2. **Strong baseline.** nnU-Net v2 was run (C29) and beats this model, see §4. Not cost-matched.
3. **No transformer baseline** on our splits (cut for budget).
4. **Metric convention.** Voxel-wise Dice overstates performance by 0.10–0.32 versus lesion-wise here.
5. **Paediatric tumour core is a failure case and a label-definition change**, identically for both
   models (64 of 99 cases are exact ties at lesion-wise Dice 0.234). There is nothing to claim on it in
   either direction.
6. **The anatomical eloquence layer is degenerate** on this cohort (100% "near eloquent"), so it
   carries no per-case information.
7. **The report's molecular panel is not an AI prediction.** It maps clinician-entered pathology to a
   CNS5 name; the AI slot reads "not available — model not trained".
8. **Only scans from before treatment.** After surgery the model draws the resection cavity as tumour (§2).
   A second model for such scans is in training; nothing in the tool uses it.
9. **The DICOM files can be missing, with the reason named.** The mask is carried back onto the uploaded
   slices. If that series cannot be found or its slices do not form one regular grid, no segmentation is
   written, and the report says why. The measurement report (volumes, verdict, research-only notice) needs
   the series but not the segmentation; without one it points at the source images only. Neither file has
   been opened in a hospital's own archive or viewer yet, only read back and checked with software
   (`highdicom`; the report also with `dicom-validator` against DICOM 2026e).

## 9. Provenance and reproduction

| Artifact | Where |
|---|---|
| Deployed checkpoint | `outputs/neurovision/checkpoints/best.pt` |
| Saved fp16 logits (val / test / SSA / PED) | the table in `reproducibility.md` §11; every re-scoring runs off these with zero inference |
| Exact rebuild commands | `docs/research_docs/reproducibility.md` (§5 for the clinical demo) |
| Every measured result | `docs/research_docs/experiments.md`, notes 1–87 |
| What may be asserted | `docs/research_docs/claims_and_evidence.md` |
| Traps that already cost real money | `docs/research_docs/lessons.md` |

Fifteen checkpoints are kept, each hashed in `docs/data_manifests/checkpoints.sha256` and stored in
the private Kaggle dataset `neurovision-checkpoints` (W0.1): `neurovision` and its QC model,
`neurovision_seed43`, `neurovision_heavy_aug`, `neurovision_pooled` (best and last),
`ablation_content_only_gate`, `baseline_unet3d` (seeds 42 and 43), `capacity_control_unet3d_r2`, the
four fine-tuned `neurovision_ft_{ssa,ped}_cf{0,1}` (`last.pt`) and the nnU-Net Gate A model. The
original `capacity_control` checkpoint is permanently lost, with no predictions or logits, so its
published numbers cannot be re-scored under a new metric. The fine-tuned and pooled models were
trained partly on SSA and PED cases; they are never evaluated on those cases as external cohorts.

**Weights release.** Decision pending: BraTS 2021 data-use terms to be checked before any weights are
published (W7.4); checkpoints are currently in a private Kaggle dataset.

**Citation.** `CITATION.cff` at the repo root (Zenodo DOI 10.5281/zenodo.24491280, tag `semester-2026`).
No licence has been chosen yet.
