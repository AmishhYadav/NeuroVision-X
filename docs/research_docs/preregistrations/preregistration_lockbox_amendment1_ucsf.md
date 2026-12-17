# Amendment 1 to the W3.1 lockbox protocol: a second held-out cohort, UCSF-PDGM

**External registration:** Zenodo DOI [10.5281/zenodo.25112686](https://doi.org/10.5281/zenodo.25112686), deposited 2026-12-12: snapshot of release `w3.1b-prereg` (commit `6da5b7c`). The amendment as registered is the copy in that snapshot; only this sentence was changed afterwards. Written 2026-12-12 by the orchestrator under the author's delegation, on
the author's decision of 2026-12-11 to add UCSF-PDGM. Amends `preregistration_lockbox.md` (Zenodo DOI
10.5281/zenodo.25076626), whose §Cohort allows UCSF-PDGM "only by a registered amendment written before
its download". At the time of writing (commit `4837519`, step 1 below), **no UCSF-PDGM image or label had been downloaded
or opened**; only the metadata CSV had been read, on 2026-11-24 (`lockbox_candidates_2026-11-24.md`,
§UCSF-PDGM crosswalk result). Step 2 was done on 2026-12-12 (§Cohort facts). The W3.1 protocol and its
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

Filled in on 2026-12-12 from two Kaggle notebooks, both pinned to commit `e61a723`:
`neurovision-w31b-ucsf-checks` (version 1, T4, 0.60 GPU-h) and `neurovision-w31b-ucsf-twins` (version 1,
CPU only, 0.34 h). **No model output exists on any pool case.** The only model run on UCSF-PDGM files was the
bridge, on 20 patients who are not in the pool.

**Source.** The author chose (b), the Hugging Face copy `MedOtter/UCSF-PDGM`, on 2026-12-12. Downloaded in
the checks notebook: 2,480 files, 6,235,023,775 bytes, 495 folders of five NIfTI files (T1, T1c, T2, FLAIR,
tumour segmentation). Every file's SHA-256 is in the notebook output `hf_manifest.sha256`; the twins
notebook downloaded the 260 Training patients' files again and all 1,300 matched that manifest. The copy's
`UCSF-PDGM-metadata_v5.csv` has SHA-256 `afc1c23a0eb0597b56e603741e72f2308b4860281187cd3808e05b7a0116fd78`,
identical to the file fetched from TCIA on 2026-11-24.

**Provenance check of the copy** (the 260 BraTS 2021 Training patients with a baseline folder in the copy):
all 260 are 240 × 240 × 155 at 1 mm; label values {0, 1, 2, 4} in 250 and {0, 2, 4} in 10; the per-label
voxel-count ratio against our BraTS 2021 copy of the same patient has median 1.000, and is within 5% for NCR
in 95.4%, ED in 98.8% and ET in 99.2% of patients. The label files are byte-identical to our BraTS copies in
52 of 260 patients. In the rest the two copies hold the same tumour volumes but are **not voxel-aligned**:
whole-tumour Dice between the two copies, on the same grid after our preprocessing, has median 0.589
(5th percentile 0.326, minimum 0.053). The cause is not established (a different registration or resampling
in the TCIA release is the likely one). It does not affect the native-path bridge below, which compares each
copy's prediction with that copy's own label. *Correction:* a first version of this check, in the checks
notebook, also found a median of 0.59, and the working notes then put it down to an orientation bug in the
check. The twins notebook, which compares the two copies after the same preprocessing, gives the same
number, so that explanation was wrong; the misalignment is in the data.

**Pool, per patient.** 501 metadata rows, 495 patients. 262 rows carry a BraTS 2021 Training ID, 36 a BraTS
2021 Validation ID; 199 patients have no BraTS 2021 ID. Every patient with any scan carrying a Training ID is
excluded. **Pool: 235 patients** (199 never in BraTS 2021 and 36 BraTS 2021 Validation), each with its
baseline folder present; none was missing. WHO grade from the metadata: 136 grade 4, 43 grade 3, 56 grade 2.
For context, the UCSF patients among our 1,251 BraTS 2021 cases fall 184 in train, 30 in validation and 48 in
test of our seed-42 split.

**Label check** (`scripts/lockbox_check.py`, `allowed_label_values=[0, 1, 2, 4]`): all 235 pass (1,175 files
hashed). **Exclusions: none.**

**Overlap check** (`scripts/leakage_check.py` over 1,506 cases: the 1,251 BraTS 2021 cases, the 235 pool cases
and the 20 bridge cases): 0 flagged cross-split pairs and 0 split overlaps. The exact-hash step found 6
groups, all of them a bridge patient's label file identical to its BraTS 2021 copy (UCSF-PDGM-0065,
0074, 0092, 0093, 0167, 0194); no pool case is in any exact group. The highest cross-split image score was
0.714, against a flag threshold of 0.99. **Positive control:** the coarse-correlation step flagged none of
the 20 bridge patients against their own BraTS copies, so across the two copies only the exact-hash step
detects a duplicate, and it caught 6 of 20. The overlap check therefore rules out exact copies, not
re-processed ones.

**Added screen, not applied.** Because of that weakness a label-only screen was run before registration
(`neurovision-w31b-ucsf-twins`), with the 260 Training patients as a positive control and its rule fixed in
the notebook before the pool was scored: a pool case is a possible duplicate if its best full-grid
whole-tumour Dice against the top five BraTS 2021 candidates (by coarse tumour score) is at least
min(0.80, 5th percentile of the twins' own Dice), or its label file matches a BraTS 2021 file. The control
failed: a twin's own BraTS copy ranked first among 1,251 candidates for 56 of 260 twins and in the top five
for 119; the twins' median tumour score with their own copy (0.743) was below their median best score with
some other patient (0.809); and the threshold came out at 0.326. Applied as written, the rule would flag 210
of the 235 pool cases (best Dice median 0.607, maximum 0.812) and most of the 1,246 within-pool candidate
pairs, which says only that unrelated patients overlap at that level. A screen that cannot tell a patient's own copy from a
stranger cannot support an exclusion, so **no case is excluded on it**. No label file in the pool matches a
BraTS 2021 file.

What the pool rests on, then: the data provider's BraTS 2021 ID column in the TCIA metadata, plus the exact
hash check. A pool patient who is in BraTS 2021 Training under an ID the metadata does not record cannot be
ruled out by imaging. The paper states this.

**Bridge** (rule above; the first 20 UCSF-PDGM patients by ID whose BraTS 2021 copy is in our test split; no
follow-up scans; `neurovision`, seed 42, Kaggle T4): mean absolute per-case Dice difference against the BraTS
path **WT 0.0017** (maximum 0.0166), **TC 0.0007** (0.0043), **ET 0.0008** (0.0050). All three are under 0.02,
so the **native path is accepted** for all five models and no registration is applied. Bridge patients:
UCSF-PDGM-0014, 0020, 0029, 0030, 0044, 0065, 0074, 0077, 0092, 0093, 0109, 0111, 0118, 0139, 0149, 0156,
0167, 0183, 0191, 0194.

**n = 235.** The cohort file is `configs/data/splits_lockbox_ucsf.yaml` (every case in `test`, `train` and
`val` empty; SHA-256 `e6ca3904264d246fc56fd3598f97c0dab1f433fa34e388855c4ccc9f7bf80424`). Empty
tumour-core and enhancing-tumour references are counted by the driver at the pass, under the convention
in §Cohort. The power line above was written for n ≈ 235 and stands.

## Result

*(written after the single pass; nothing above this line is edited after deposit)*

Written 2026-12-15 from the single pass, read from `results/lockbox_apply/lockbox_ucsf/` (commit `ac9595a`).

**The run.** `scripts/lockbox_apply.py` ran once on the author's Mac, 2026-12-14 13:09:38–14:30:48 UTC, exit 0,
`registration_id=10.5281/zenodo.25112686`, `cohort=lockbox_ucsf`. It logged that `out_dir` held no earlier run.
235 cases per model, identical case sets across the three models. Code checks: the driver and its config are the
registered blobs (`624fcf6b3daf`, `139580e20616`). `git diff 6da5b7c` (the Amendment 1 snapshot) over
`scripts/`, `src/`, `configs/` and the three frozen fits tables is empty at the run's commit `4ed2fe7`. The frozen
fits files' SHA-256 in `run_meta.json` equal the files at `6da5b7c` and at the W3.1 registration `0a8929f`. No
re-run, no crash.

**Deviations from the text above, all before the pass, none touching a threshold, signal, endpoint or exclusion:**
(1) `kaggle kernels output` stalled repeatedly on the ≈ 35 GB pull, so the Mac session fetched the same kernel
outputs with a resumable downloader (fresh listing per pass, `.part` files renamed on completion) and checked
every `.npy` header against its size: 2,605 files intact, five eval dirs × 235 logits, 235 preprocessed cases.
(2) Step 1 of `w31b_ucsf_mac_steps.md` placed the files with `cp -cR` (APFS clones, identical bytes, no extra
disk) instead of `cp -R`, because a plain copy would not have fitted on the disk. (3) QC (SHA-256 `4e1b08df…`) and
OOD were made on the Mac. OOD **passed** the acceptance rule of W3.1 §Design 3b: all ten checks true, largest
relative precision difference 1.7e-11. So OOD is measured.

**L1 — conformal bound.** 54 cells: CRC 2 VIOLATED / 10 holds / 13 inconclusive / 2 infeasible; RCPS 0 / 17 / 8 /
2. The four infeasible cells are ET at α 0.05 for `neurovision` and nnU-Net under both guarantees (infeasible
frozen fits; the miss floor of C34). Every verdict re-derived from its CI with the V2 rule: 0 mismatches. 71 of
235 cases have an empty tumour-core reference and are excluded from TC under the registered convention, so TC
cells have n = 164; WT and ET have n = 235.

At α = 0.10, CRC (primary cells marked P; mask cost beside each):

| Model | Region | Miss rate [95% CI] | Verdict | Precision | Dice | Volume ratio (median) |
|---|---|---|---|---|---|---|
| `neurovision` | TC (P) | 0.139 [0.103, 0.179] | **VIOLATED** | 0.829 | 0.796 | 0.978 |
| `baseline_unet3d` | TC (P) | 0.126 [0.093, 0.162] | inconclusive | 0.654 | 0.634 | 0.992 |
| nnU-Net | TC (P) | 0.109 [0.080, 0.142] | inconclusive | 0.711 | 0.684 | 0.983 |
| `neurovision` | WT (P) | 0.095 [0.080, 0.112] | inconclusive | 0.942 | 0.914 | 0.960 |
| `baseline_unet3d` | WT (P) | 0.086 [0.071, 0.103] | inconclusive | 0.929 | 0.914 | 0.987 |
| nnU-Net | WT (P) | 0.075 [0.062, 0.089] | holds | 0.946 | 0.928 | 0.978 |
| `neurovision` | ET | 0.082 [0.060, 0.107] | inconclusive | 0.818 | 0.814 | 1.075 |
| `baseline_unet3d` | ET | 0.081 [0.061, 0.104] | inconclusive | 0.632 | 0.639 | 1.068 |
| nnU-Net | ET | 0.063 [0.047, 0.081] | holds | 0.668 | 0.674 | 1.046 |

**Primary cells: 1 of 6 VIOLATED** (`neurovision` TC), four inconclusive, nnU-Net WT holds. The other CRC
violation is the same model and region at α 0.05 (0.094 [0.058, 0.133]). The power line assumed n ≈ 235 for every
cell; with 71 empty tumour cores the TC intervals are 0.062–0.076 wide rather than ≈ 0.045, while WT is 0.027–0.031.
Every cell, both guarantees, all three α: `realised.csv`.

**L2 — risk-targeted gate (descriptive).** At the frozen `lam`:

| Pipeline | β | Accepted / 235 | Unusable accepted | Selective risk [Clopper–Pearson] | Silent failure | Over-refusal | Verdict |
|---|---|---|---|---|---|---|---|
| NV-ENT | 0.05 | 115 | 3 | 0.026 [0.005, 0.074] | 0.013 | 0.302 | inconclusive |
| NV-ENT | 0.10 | 210 | 28 | 0.133 [0.090, 0.187] | 0.119 | 0.004 | inconclusive |
| NV-ENSPD | 0.05 | 150 | 5 | 0.033 [0.011, 0.076] | 0.021 | 0.162 | inconclusive |
| NV-ENSPD | 0.10 | 173 | 15 | 0.087 [0.049, 0.139] | 0.064 | 0.106 | inconclusive |
| NN-ENT | 0.05 | — | — | — | — | — | no gate (fit infeasible on validation, C37) |
| NN-ENT | 0.10 | 166 | 16 | 0.096 [0.056, 0.152] | 0.068 | 0.026 | inconclusive |

**L3 — failure detection (descriptive).** Target T-Dice (`neurovision` WT or TC Dice < 0.7): 52 unusable of 235.
AUROC / AURC (random AURC 0.221, oracle 0.027): ENT 0.938 / 0.046, QC 0.800 / 0.075, ENS-PD 0.854 / 0.095,
ENS-ENT 0.923 / 0.046, OOD 0.545 / 0.177. As in W3.1, this protocol has no Holm family on a lockbox, so the
driver's `detection_family.csv` is not quoted.

**Predictions:**

1. **Not met.** `neurovision` TC reads VIOLATED (0.139 [0.103, 0.179]). The other five primary cells do not: four
   inconclusive, nnU-Net WT holds.
2. **Met.** RCPS violates 0 cells, CRC 2.
3. **Met for every gate that exists.** All 5 feasible cells inconclusive; the sixth (nnU-Net entropy, β 0.05) has
   no frozen cut-point (C37), so no verdict.
4. **Met.** Entropy AUROC 0.938 for `neurovision`, with 52 unusable and 183 usable cases.

**Reading.** On 235 UCSF patients that no analysis had touched, from a site that was in training and
calibration, the frozen threshold still breaks the tumour-core miss rate for the deployed model, though by less
than on BraTS-Africa (0.139 here, 0.191 on the W3.1 lockbox). The other two models' TC cells and every WT and ET
cell at α 0.10 are inconclusive or hold. A same-site cohort does not make the tumour-core bound safe for
`neurovision`. This cohort is new patients, not a new site (§What this cohort is). Per-case results:
`results/lockbox_apply/lockbox_ucsf/`; signal files and per-model eval summaries: `results/lockbox_ucsf/`.

**Exploratory WHO-grade split (§Endpoints; added 2026-12-17, descriptive, no test).** Run on the Mac from the stored
per-case curves at the frozen thresholds, with grades from `UCSF-PDGM-metadata_v5.csv` (`1a7e958`;
`results/lockbox_apply/lockbox_ucsf/grade_split.csv`, script and output in `w31b_ucsf_grade_split_script.md`). Before
splitting, every one of the 50 cells with a threshold reproduced its pooled miss rate and n exactly. Grades: 56 grade 2,
43 grade 3, 136 grade 4. All 71 empty tumour-core references are grade 2–3, so grade 2–3 TC cells have n = 28.
At α = 0.10, CRC (mean miss rate, 95% percentile bootstrap, 10,000 resamples, seed 42):

| Model | TC grade 2–3 (n 28) | TC grade 4 (n 136) | WT grade 2–3 (n 99) | WT grade 4 (n 136) |
|---|---|---|---|---|
| `neurovision` | 0.475 [0.326, 0.629] | 0.070 [0.054, 0.090] | 0.108 [0.080, 0.143] | 0.084 [0.072, 0.098] |
| `baseline_unet3d` | 0.393 [0.255, 0.540] | 0.070 [0.053, 0.091] | 0.093 [0.063, 0.130] | 0.081 [0.069, 0.094] |
| nnU-Net | 0.321 [0.198, 0.455] | 0.065 [0.049, 0.085] | 0.075 [0.051, 0.104] | 0.074 [0.063, 0.088] |

Reading, exploratory: the tumour-core misses sit in the 28 lower-grade cases that have a tumour-core reference; on the
136 grade-4 cases every model's TC interval lies below α. Twenty-eight cases and no test, so this is a lead for the
paper's discussion, not a finding.

**Manifest:** `results/MANIFEST.sha256` regenerated by the 14 Dec sync committed in `845d5a5`, `.DS_Store` line dropped,
all 1,418 hashes checked against the files. `grade_split.csv` is not listed in it yet; the next sync should add it.
