# DRAFT — Amendment 1 to the W3.1 lockbox protocol: a second held-out cohort, UCSF-PDGM

**Status: DRAFT, not registered.** Written 2026-12-12 by the orchestrator under the author's delegation, on
the author's decision of 2026-12-11 to add UCSF-PDGM. Amends `preregistration_lockbox.md` (Zenodo DOI
10.5281/zenodo.25076626), whose §Cohort allows UCSF-PDGM "only by a registered amendment written before
its download". **No UCSF-PDGM image or label has been downloaded or opened.** Only the metadata CSV was read,
on 2026-11-24 (`lockbox_candidates_2026-11-24.md`, §UCSF-PDGM crosswalk result). The W3.1 protocol and its
Result section are not edited.

Registration sequence, in this order: (1) this draft is committed (the "written before download" record);
(2) the data are downloaded and the §Cohort facts below are filled in, with no model run on any UCSF-PDGM
lockbox case; (3) the author deposits the completed file on Zenodo, as a new version of the W3.1 record or as
a new record, and the DOI goes on the header line; (4) the one pass runs. Nothing below §Cohort facts is
changed after step (3).

---

## What this cohort is, stated first

UCSF-PDGM (TCIA, version 5, 2025-05-30; CC BY 4.0): 501 scans of 495 adult patients with WHO grade 2–4
diffuse glioma, one centre (UCSF), 3 T. **262 UCSF-PDGM scans are BraTS 2021 Training cases, and all 262 are
among our 1,251 BraTS cases**, assigned to train, validation and test by our random seed-42 split
(the count in each split is listed in §Cohort facts; about 15% are expected in each of validation and test).
So UCSF is a site the models were trained on and the thresholds were calibrated with. The patients in this
amendment are new to every model; the site is not.

What it can test: whether the bound holds for new patients from a contributing site whose grade mix differs
from BraTS 2021 (never-BraTS patients: 100 grade 4, 43 grade 3, 56 grade 2, against a BraTS 2021 cohort that
is mostly grade 4). What it cannot test: an unseen site, scanner or population. The paper will not call it
independent external validation.

## Cohort

- **Pool: 235 patients**, from `UCSF-PDGM-metadata_v5.csv` (SHA-256 `afc1c23a…6fd78`): 199 never in BraTS
  2021 and 36 in the BraTS 2021 Validation set (never in our data). Exclusion is **per patient**: an ID is
  stripped of `_FU…` and leading zeros, and every patient with any scan carrying a BraTS 2021 Training ID is
  excluded (the 2026-11-24 crosswalk found five follow-up renames that would otherwise leak).
- **One scan per patient:** the baseline (pre-operative) scan, never a `_FU` scan.
- **Checks before any model output** (W3.1 §Design 1a–1b, unchanged scripts):
  `scripts/lockbox_check.py` with `allowed_label_values=[0, 1, 2, 4]` (BraTS 2021 raw convention; the
  preprocessing remaps 4 → 3 as for BraTS 2021), non-empty whole tumour, four modalities, shapes and affines
  agree. Image-hash and coarse-correlation overlap against all 1,251 BraTS 2021 cases and within the pool
  (`scripts/leakage_check.py`, W2.7 pattern). Any failing or overlapping case is excluded with its reason and
  listed in §Cohort facts. An empty enhancing-tumour reference is kept (ET loss 0 by the registered
  convention); an empty tumour-core reference is excluded from TC cells and counted, as in W2.1.
- **Cohort name in file paths:** `lockbox_ucsf`.

## Source

The TCIA release is one 142 GB Aspera package (images, derived maps and annotations; no sign-up or data use
agreement beyond the TCIA Data Usage Policy and citation). Only T1, T1c, T2, FLAIR and the tumour
segmentation are needed. The author chooses the source before download, and §Cohort facts records it:

- **(a) TCIA Aspera**, primary source. Needs the IBM Aspera Connect plugin and either ~142 GB of free disk or
  a per-file selection in the Faspex package.
- **(b) A third-party Hugging Face copy** of the structural subset (`MedOtter/UCSF-PDGM`, "extracted from
  UCSF-PDGM Version 5 (TCIA)", CC BY 4.0, 495 folders of five NIfTI files, 6.24 GB, no checksums). If used,
  provenance is checked the way the Kaggle copy of BraTS-Africa was (W3.1 §Cohort facts): file count and IDs
  against the TCIA metadata, and the label voxel counts of the 262 BraTS-Training patients against our
  BraTS 2021 copies of the same patients (a match within resampling tolerance supports that the copy holds
  the TCIA content). The remaining weakness is stated in the paper.

## Image space and the native-path bridge (before registration)

TCIA states the images are skull-stripped and "registered and resampled to the 3D space defined by the
T2/FLAIR image (1 mm isotropic resolution)"; BraTS 2021 is in SRI24 space at 1 mm. Our research-path
preprocessing reorients from each affine and normalises intensities; it does not register to an atlas.

**Bridge rule, fixed now.** On the UCSF-PDGM patients whose BraTS 2021 copy sits in **our test split** (no
model trained on them; their BraTS-path outputs already exist), take the first 20 by ID. Preprocess their
UCSF-PDGM files with the research path and run `neurovision` (deployed seed 42) on a Kaggle T4. Compare
per-case Dice against the UCSF-PDGM label with the saved per-case Dice of the same patients on the BraTS path.
- Mean absolute difference ≤ 0.02 in each of WT, TC and ET → **native path accepted** for all five models.
- Otherwise, the clinical front end's seeded rigid SRI24 registration (W3.4, `a5e41f5`) is applied and the
  bridge is run once more on the same 20 patients with the same rule. If it fails too, UCSF-PDGM is dropped and
  the reason recorded; nothing else is tried.

The bridge uses no lockbox case. It is recorded in §Cohort facts with its numbers.

## Design

As W3.1 §Design 3, unchanged except for the cohort:
- **a.** Logits on a Kaggle T4 (four local models, `scripts/evaluate.py save_logits=true`; nnU-Net through
  the W2.6 export route, `scripts/nnunet_predict_probs.py`), pinned `GIT_REF`. The W3.1 GPU bridge (≤ 0.0002
  on SSA-60) carries over; no new GPU bridge.
- **b.** QC and OOD signal files on the author's Mac, with the registered OOD acceptance rule of W3.1 §Design
  3b. If OOD fails it, OOD is not measured.
- **c.** `scripts/lockbox_apply.py cohort=lockbox_ucsf prep_dir=… models.*=… registration_id=<new DOI>`,
  once, on the Mac. Same frozen fits files (`results/conformal_v2/fits.csv`,
  `results/conformal_v2_nnunet/fits.csv`, `results/risk_gate/fits.csv`) at the hashes recorded in the W3.1
  pass. A second run only after a documented crash.
- **d.** `scripts/sync_results.py` the same day; note, claim and board before anything else is launched.

Nothing is fitted, tuned or selected on UCSF-PDGM. No threshold, α, β, signal, endpoint or exclusion changes
after any UCSF-PDGM model output exists.

## Endpoints

L1, L2 and L3 exactly as W3.1 §Endpoints. **Primary cells:** TC and WT at α = 0.10, CRC, three models (6
cells). **Exploratory, descriptive, not gating:** the L1 cells split by WHO grade (2–3 vs 4) from the
metadata CSV's grade column, with no test.

**Predictions, registered (directional, not gating):**

1. The site was in training and calibration, so at α = 0.10 under CRC no primary cell (TC, WT; three models)
   reads VIOLATED.
2. RCPS violates no more cells than CRC.
3. The risk-targeted gate holds or reads inconclusive in every feasible cell (no VIOLATED gate cell).
4. Entropy ranks unusable `neurovision` masks above chance (AUROC > 0.5), if estimable.

A miss is a result, not a reason to re-run.

## Power line (§B3 rule 6)

W3.1 scaled SSA-60's TC interval width (≈ 0.09) to ≈ 0.12 at n = 34; the lockbox showed that this
overstates some cells (nnU-Net WT was 0.035 wide). At n ≈ 235 the same scaling gives ≈ 0.045, so a cell
reads VIOLATED once its miss rate is above roughly **α + 0.025**, and holds once it is below roughly
α − 0.025. L1 is confirmatory for TC and WT. With ≈ 235 cases the gate (L2) can resolve cells whose selective
risk is well away from β, and L3 should clear the estimability floor (≥ 5 unusable, ≥ 5 usable); both stay
descriptive, as in W3.1.

## What would make this invalid

As W3.1 §What would make this invalid, for UCSF-PDGM; plus: a model output on any UCSF-PDGM lockbox case
before the DOI exists; a pool built per scan instead of per patient; a change to the bridge rule after its
result is seen.

## Cost

GPU (Kaggle T4): native-path bridge ≈ 0.2 h; four local models on ≈ 235 cases ≈ 2.2–2.8 h (W3.1 rate: 0.41 h
for 34 cases, part of it fixed start-up); nnU-Net ≈ 0.6–0.8 h (8.24 s/case plus start-up). **Total ≈ 3–4
GPU-h**, against a 28 GPU-h weekly quota. Disk: 6–8 GB of structural NIfTI (or 142 GB for the full TCIA
package); logits ≈ 20 GB in Kaggle outputs, pulled to the Mac only for step c.

## Cohort facts, fixed after download and before any model output

*(to be filled in: source and its checks; the per-patient pool and every exclusion with its reason; label
check; overlap check; bridge result; n)*

## Result

*(written after the single pass; nothing above this line is edited after deposit)*
