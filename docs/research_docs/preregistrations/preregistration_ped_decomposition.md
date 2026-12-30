# Pre-registration — PED tumour-core miss decomposed by 2024 sub-region (MasterPlan W3.3)

**Status: FIXED 2026-12-30 (IST) by a public commit, before the analysis script existed. Not deposited, no DOI.** §3 is
unchanged since 2026-12-07 except the pinned thresholds. The §2 data check was run on 2026-12-22 (results in §2a). The
prediction in §4 was made stricter on 2026-12-22, after the label volumes were seen. No model output has been compared
with the new masks. **Label: exploratory** (outside the six confirmatory families, MasterPlan §B3 rule 4).

**Changed on 2026-12-30, before the run:**

1. *Registration route.* The draft asked for a GitHub release and a Zenodo DOI. A deposit is public and permanent and
   the project reserves it for the author, who was away. The order "protocol, then script, then run" rests instead on
   the public repository, whose push times are recorded by the host. The paper must say "fixed in the public repository
   before the run", never "deposited" or "registered".
2. *Thresholds pinned* in §3, and the tool's default 0.5 added as a third operating point (descriptive).
3. *Case-mean miss rate* per sub-region added (descriptive), because the published bound is an average over cases while
   §4 pools voxels. Baseline U-Net added as a fourth model (descriptive).
4. *Resolution* stated: on the 90 accepted patients the published pooled TC miss rate at the lowest threshold has a 95%
   interval of about 0.07 either side (0.263 [0.199, 0.338] for `neurovision`, from the published counts). A difference
   between tissues below about 0.10 will not be resolved.

## Why

Paediatric tumour core (TC) is the worst conformal cell in the paper: the miss rate cannot be pushed
below a floor of 0.356 (`neurovision`) / 0.486 (nnU-Net) at any threshold (C14, C30, C34). The paper
attributes this mostly to a **label-definition mismatch**: the adult BraTS training labels define the
tumour core differently from the paediatric annotators. That attribution is currently an argument, not
a measurement. The 2024 BraTS-PEDs release splits the old non-enhancing class into **non-enhancing
tumour** and **cystic component**, so for the patients who appear in both releases we can see which
tissue the missed TC voxels are.

## 1. Data (fill in at download; these facts are not results)

- Source (**changed 2026-12-22**): The Cancer Imaging Archive, BraTS-PEDs version 1 (2025-12-19), DOI
  10.7937/DX5C-TJ86, CC BY 4.0. 257 training patients with masks, 91 validation patients without. The Synapse
  route planned before is gone: the challenge page says the data are no longer downloadable there, the public
  folder `syn68156871` holds only a README and a citation file, and the 2025 and 2026 pages point to TCIA.
- Labels: 1 ET, 2 non-enhancing tumour (NET), 3 cystic component (CC), 4 oedema (ED). Integers read on the
  BraTS-PEDs 2025 and 2026 challenge pages; TCIA gives the names only. Check on the first file.
- The TCIA masks are a later version of the annotations (2024 release had 261 training patients). Wherever this
  protocol says "2024", read "TCIA version 1". **The patient numbers were
  reassigned**: the same ID is usually a different child in the two releases (§2a).
- Files used: the `seg` file per case only. Images are not downloaded. TCIA offers one 32.7 GB package, so the
  masks are picked out by path (`docs/research/ped_labels_download_guide.md`).
- Terms: CC BY 4.0, cite the TCIA DOI and Fathi Kazerooni et al., MELBA 2025.
- Local path: `data/raw/brats_ped_2024/` (gitignored). SHA-256 manifest committed to
  `docs/data_manifests/brats_ped_2024_seg_sha256.txt` before any file is read by analysis code.
- Our side of the grid is already on disk: `meta.json` of each case holds the original shape (240×240×155),
  affine and crop box of the 2023 release.
- Downloaded 2026-12-22: 257 masks, 14.7 MB, each file's SHA-256 equal to the one listed. TCIA's transfer server was
  not working, so the files come from a public copy, `Astride1/brats-peds-v1` on Hugging Face, revision
  `803bb170b678e4bb0cb2e4b2ffc74b01735b6edc`. It is one user's upload. §2a shows that the merged labels are the
  real ones; it cannot show that the split between NET and CC is unaltered. **Before the result enters the paper, the
  files are compared with TCIA's own, or the text states that this was not possible.**

## 2. Matching and alignment (a data check, run before §4)

Our 99 PED cases are the 2023 release (3 labels: 1 NCR/NETC, 2 ED, 3 ET after our remap), preprocessed
and cropped on the SRI24 grid.

1. **Grid check, first case only:** the 2024 seg's shape and affine are compared with the 2023 raw
   grid (240×240×155, SRI24). If they differ, stop: the protocol is amended (resampling rule) before
   any further case is touched.
2. **Merge rule:** 2024 → 2023 scheme as ET → ET, NET ∪ CC → NCR/NETC, ED → ED. Apply our 2023 crop.
3. **Patient match (changed 2026-12-22, before registration):** never by ID. Each 2023 case is paired with the new
   mask of highest whole-tumour Dice on the shared 240×240×155 grid, among all 257. Each new mask is used once: if two
   2023 cases claim it, the lower 2023 ID keeps it. The first version matched by ID where possible.
4. **Accept a pair** only if merged-2024 vs 2023 Dice ≥ 0.95 for WT **and** TC. Every case below is
   excluded and listed with its Dice. The 2023 duplicate pair and the second same-patient pair
   (notes 58, 66) follow the same handling as in the published PED analyses.
5. **Stop rule:** if fewer than 50% of the 99 cases pass, the merge rule or the grid assumption is
   wrong. Stop and amend. Do not tune the rule on outcomes.

### 2a. Result of the data check (2026-12-22, labels only)

- Grid: shape and affine equal on the first case, then on all.
- By ID, 3 of 97 pairs pass the 0.95 rule (median whole-tumour Dice 0.02). By shape, 91 of 99 pass (median 0.9998; 23
  are identical voxel for voxel after the merge). For the 91, the best match is at least 0.969 and the runner-up at
  most 0.931. Apart from the duplicate below, the matched cases keep the same order in both numberings.
- BraTS-PED-00121-000 and -00137-000 are the known exact duplicate (note 58) and claim the same new mask. 00121 stays.
- **Accepted: 90 patients.** Excluded for Dice below 0.95 in WT or TC: 00008, 00019, 00057, 00062, 00110, 00112, 00131,
  00132. The rule was not adjusted; 00062 misses it at TC 0.9455. The stop rule (50%) is not triggered.
- ET differs in ten accepted pairs: in nine, 1 to 57 stray ET voxels were removed; in one, 2,950 became 2,904.
- Seen before registration: the voxel count of each new label per case. 50 of the 91 passing cases contain CC.
- Full table: `docs/data_manifests/brats_ped_2023_to_tcia_v1_crosswalk.csv`. The driver must rebuild it exactly.

## 3. Models and thresholds (frozen; nothing is refitted)

- `neurovision` (deployed, seed 42), nnU-Net Gate A, and the PED fine-tuned models (`ft_ped_cf0`,
  `ft_ped_cf1`) from their saved PED logits.
- Baseline U-Net, seed 42 (added 2026-12-30, descriptive).
- Operating points, a mask being {p >= t}: **t_min = 0.0001**, the lowest threshold of the published grid (where the
  floor is read); **t(0.20)**, the published CRC threshold for alpha 0.20, `empty=exclude`; and 0.5.
  t(0.20) is 0.98 for `neurovision`, 0.97 for the baseline U-Net and 0.995 for nnU-Net (extended grid,
  `results/conformal_v2*/fits.csv`), and 0.95 for the fine-tuned pair
  (`results/conformal/neurovision_ft_ped/fit.json`, note 63; that is the top of the older grid).

## 4. Analysis (descriptive, one stated prediction)

For each model, at each operating point of §3:

- Per 2024 sub-region s in {ET, NET, CC} inside the 2023 TC: voxel miss rate (true TC voxels in s not
  predicted as TC, divided by TC voxels in s), pooled over accepted cases, with a case-level bootstrap
  95% CI (10,000 resamples, seed 42). 2023 TC voxels that the new mask does not label ET, NET or CC form a
  fourth group, "unassigned", reported beside the others.
- Share of all missed TC voxels falling in each sub-region (voxel-weighted, per lessons.md trap 4).
- Per-case table: case ID, TC voxels by sub-region, misses by sub-region.
- Case-mean miss rate per sub-region, over accepted cases that contain it, same bootstrap (added 2026-12-30).

- **What the model calls the missed voxels (added 2026-12-22):** the share of missed TC voxels that lie inside the
  model's own whole-tumour mask (probability 0.5), so it saw tumour there but not core, against the share outside it,
  so it saw nothing. Per sub-region and in total, same bootstrap.

**Prediction (fixed before the run).** The label-definition explanation holds if, for `neurovision` at τ_min, all three are true:

1. the miss rate of NET ∪ CC minus that of ET is above 0, with a 95% CI that excludes 0 (paired bootstrap over cases);
2. the CC miss rate is above the ET miss rate, with non-overlapping 95% CIs;
3. more than 50% of missed TC voxels lie inside the model's own whole-tumour mask, lower 95% CI bound above 0.50.

If only some hold, the result is "partly supported" and each is reported. If none holds, the paper's attribution is
withdrawn. In every case the text is softened to match.

**Why the prediction changed.** The 2026-12-07 version asked for NET ∪ CC to hold at least 50% of missed voxels, plus
point 2. The new masks show that NET ∪ CC is 80% of all TC voxels in the 90 accepted patients (NET 71%, CC 10%, ET
20%), so that share would pass even if the model missed every tissue equally. Point 1 removes the effect of volume.
Point 3 is the direct test: a definition mismatch means the tumour was seen and named differently. The original share
is still reported, next to the 80% it must be read against. Already known: the published PED whole-tumour results.

Not claimed: anything about images, about the new release's patients outside our 99, or about a retrained
model.

## 5. Outputs

`outputs/ped_decomposition/` → mirrored to `results/ped_decomposition/` the same day
(`scripts/sync_results.py`). Note in `experiments.md`; C14 addendum in `claims_and_evidence.md`.
Bridge: the driver, fed the **2023** labels, must reproduce the published per-case 2023 TC counts (tumour voxels and
missed voxels, all 99 patients, every operating point on the published grid) exactly, as integers, or the run is not
reported. It must also rebuild the crosswalk of §2a exactly.
The merged-2024 TC miss rate on the accepted cases is then reported beside it; the two differ only by
the < 5% annotation difference the §2 gate allows.

---

## Result (added 2026-12-30, after the single run)

Run once at `4281574` (script `a7c3184`), `results/ped_decomposition/`. The crosswalk was rebuilt exactly and all 1,584
published integers were reproduced before anything was written.

| Condition (`neurovision`, lowest threshold) | Outcome |
|---|---|
| 1. NET with CC missed more than ET | **Held:** +0.306 [0.236, 0.384] |
| 2. CC missed more than ET, intervals apart | **Failed:** 0.018 [0.008, 0.035] against 0.017 [0.008, 0.031] |
| 3. More than half of the missed core inside the model's own whole tumour | **Held:** 0.761 [0.702, 0.808] |

**Verdict: partly supported.** The original share (NET with CC of all missed voxels) is 0.987, to be read against their
0.803 of the core. TC miss rate against the merged new masks: 0.264, against 0.263 with the 2023 labels.
Reading: `experiments.md` note 84, claim C47.
