# Pre-registration — lockbox external cohort, one frozen pass (W3.1)

**Written:** 2026-12-03; cohort facts and execution details completed 2026-12-10, after the download and
before any model was run on a lockbox case (§Cohort facts).
MasterPlan W3.1; one of the six analysis-budget families named in §B3 rule 4 (the last to run). **External registration:**
Zenodo DOI [10.5281/zenodo.25076626](https://doi.org/10.5281/zenodo.25076626), deposited 2026-12-11: snapshot
of release `w3.1-prereg` (commit `0a8929f`). The protocol as registered is the copy in that snapshot; only
this line was added afterwards. Driver as registered: `scripts/lockbox_apply.py` (blob `624fcf6b3daf`) and
`configs/analysis/lockbox_apply.yaml` (blob `139580e20616`) at `0a8929f`; run with
`registration_id=10.5281/zenodo.25076626` (§B3 rule 3).

**Decisions taken before deposit (2026-12-03, by the orchestrator under the author's delegation):**
(1) cohort: BraTS-Africa extra adult glioma, 35 candidates (n = 34 after the overlap rule), only. UCSF-PDGM is not pursued for this paper
(≈ 66 GB against 43 GiB free, and its SRI24 re-registration would be new, unbridged code); it stays
available only through a registered amendment. (2) The power line below is accepted as written: TC
and ET are confirmatory, WT, the gate and failure detection are descriptive.

**What is already known, stated so it cannot be re-discovered as a result:** on the 60 SSA cases
already used, at the frozen BraTS-val threshold and α = 0.10 under CRC, TC and ET read VIOLATED for all
three models and WT reads inconclusive (note 69, C34; `results/conformal_v2/realised.csv`,
`results/conformal_v2_nnunet/realised.csv`). The risk-targeted gate read inconclusive in 5/5 SSA cells
(note 72, C37). The best failure detector on SSA was entropy (note 70, C35).

---

## Why this run exists

Every external number in the paper so far comes from two cohorts (SSA, PED) that were examined many
times while the methods were being built. Review round 1 (M5) flagged it: §B2 item 3 rests on cohorts
that are not untouched. This pass applies everything already fitted — conformal thresholds (W2.1), the
risk-targeted gate (W2.4), the failure-detection signals (W2.3) — once, unchanged, to cases no
analysis has seen.

## Cohort

**Primary: BraTS-Africa extra adult glioma, 35 candidates, n = 34** (`docs/research_docs/lockbox_candidates_2026-11-24.md`):
the BraTS 2023 SSA cases on TCIA (CC BY 4.0, 1.6 GB package) that are not among our 60. Same label
protocol as our 60 (checked on the text, lockbox file §Label definition check); same BraTS
preprocessing (skull-stripped, co-registered, 1 mm). **What it is, honestly:** held-out cases from the
same population and acquisition setting as SSA-60. It tests whether the SSA reading replicates on
untouched cases. It is not a third kind of change and the paper will not call it one.

**Optional second lockbox: UCSF-PDGM never-BraTS patients** (up to 235 clean at patient level, ≈ 66 GB).
Different institution, same label definition, BraTS 2021 label values {0, 1, 2, 4}; needs SRI24
re-registration. Only by a registered amendment written before its download, because the
re-registration step is new code with its own failure modes.

## Cohort facts, fixed 2026-12-10 before any model output

- **Source.** TCIA's download servers were unreachable from the author's machine on 2026-12-10, so the
  package was taken from a Kaggle copy (`pralhads/brats-ssa-2023-glioma`, zip SHA-256
  `fcf2af8af00af2b49179e70feeaa5dc0223c58fc4248f49a2fc2334e2650753b`). Evidence that it is the TCIA content:
  all 300 files of our 60 known cases match the SHA-256 manifest taken from the original download on
  2026-08-19; two further uploads by other accounts hold the same 730 files (every CRC-32 and size equal);
  the 95 glioma IDs equal TCIA's own sheet. The 35 new cases cannot be checked against TCIA's bytes
  directly. That is the remaining weakness of this source, and it is stated in the paper.
- **Label check:** 35 of 35 pass (values within {0, 1, 2, 3}, non-empty, geometry agrees).
  `docs/data_manifests/lockbox_ssa35_sha256.txt`.
- **Overlap rule fired once.** `BraTS-SSA-00198-000` has images byte-identical to `BraTS-SSA-00141-000`,
  one of our 60 (the label maps differ). Excluded under step 1b. **n = 34.** No other pair is flagged within
  the 95 (next-highest cross image correlation 0.755, flag at 0.99). Against all 1,251 BraTS 2021 cases
  (train, val and test; image hash and coarse correlation, no model; Kaggle session
  `neurovision-w31-prereg-checks`, 2026-12-10, `GIT_REF 7e4ca1e`): 0 exact groups, 0 flagged pairs, 0
  split-overlap cases, so no further exclusion (`docs/research_docs/w31_prereg_checks_2026-12-10.md`).
- **Metadata mismatch, kept:** TCIA's sheet gives one sub-region for `BraTS-SSA-00129-000` with the comment
  "Looks like optic nerve grade 1 astroctoma"; its label map holds two (oedema and enhancing tumour). It is on
  TCIA's glioma list and passes every registered check, so it stays in. The sheet's count agrees for the
  other 34 of the 35 candidates.
- **Preprocessing bridge:** three known cases taken from the same zip and preprocessed with the same command
  reproduce the stored SSA-60 arrays byte for byte.
- **GPU bridge (§Design 3), PASS for all four models:** on the first 15 SSA-60 cases (not lockbox data) on a
  Kaggle T4, mean absolute Dice difference from the saved CPU per-case Dice was at most 0.0002 in any region
  (`neurovision` ≤ 0.00004, `neurovision_seed43` ≤ 0.00007, `neurovision_heavy_aug` ≤ 0.0002, `baseline_unet3d`
  ≤ 0.00007; bar 0.001). All four run on the T4 in the one pass. Same session as above;
  `docs/research_docs/w31_prereg_checks_bridge.json`.
- The cohort keeps the name `lockbox_ssa35` in file paths; it holds 34 cases.

## Design

1. **Before any model output exists** (allowed before registration):
   a. Download; `scripts/lockbox_check.py` writes the SHA-256 manifest and the label check (values
      exactly {0, 1, 2, 3}, non-empty, four modalities, shapes and affines agree). The manifest is
      committed to `docs/data_manifests/`. A failing case is excluded with its reason, before step 2.
   b. Overlap check against our 60 SSA cases by ID and by image hash (`scripts/leakage_check.py`
      pattern, note 66). Any overlap → that case is excluded and reported.
   c. Research-path preprocessing (`scripts/preprocess.py`), as for SSA-60.
2. **Registration** (this file, deposited; DOI on the header line; driver commit SHA recorded).
3. **One pass** (after registration). Model inference runs on a Kaggle T4, not the Mac CPU (changed 2026-12-10,
   before registration, for load). Bridge, before registration: each of the four local models on the first 15
   SSA-60 cases on the T4 must match the saved CPU per-case Dice with mean absolute difference ≤ 0.001 in every
   region. A model that fails runs on the CPU instead. Step c runs on the Mac:
   a. `scripts/evaluate.py` with `save_logits=true` for `neurovision` (deployed seed 42),
      `neurovision_seed43`, `neurovision_heavy_aug` (the two extra ensemble members W2.3 needs) and
      `baseline_unet3d`. nnU-Net logits via one Kaggle predict session (`scripts/nnunet_predict_session.py`,
      pinned SHA, `docs/gpu_session_checklist.md`).
   b. QC and OOD per-cohort signal files from the existing, unchanged scripts. The OOD model is refitted from
      the train features on every run and is deterministic only up to linear-algebra round-off (rehearsal on
      SSA-60, 2026-12-10: largest score difference 1.2e-14, flags identical). Acceptance rule: `center` and
      `scale` equal, `precision` within 1e-9 relative, both cuts within 1e-9, and the test, SSA and PED scores
      within 1e-9 of `outputs/ood/` with identical flags. Otherwise OOD is reported as not measured.
   c. `scripts/lockbox_apply.py`: frozen thresholds from `results/conformal_v2/fits.csv` (and the
      nnU-Net fits), frozen gate `lam` from `results/risk_gate/fits.csv`; writes realised risk, gate
      cells, signals and detection metrics. It refuses to run twice (no re-runs except a documented
      crash, recorded in this file).
   d. `scripts/sync_results.py` the same day; note and claim before anything else is launched (§B3
      rules 1–2).
   e. **Exploratory, capstone only, after (d) is committed:** the site onboarding kit
      (`scripts/onboard_site.py`, `docs/research/capstone_onboarding_kit_spec.md`) run once on the
      lockbox as a simulated new site, `neurovision` logits from (a). The kit's code and config are
      frozen at this protocol's release tag (verdict rule `v2-floor-ci`, `install_guarantee: rcps`,
      `configs/onboarding/default.yaml`); nothing in it changes after any lockbox output exists. It adds
      nothing to L1–L3 and is never quoted as confirmatory.

**Driver bridge (done 2026-12-03, before registration, on SSA-60 — not lockbox data).**
`lockbox_apply.py` run with `cohort=ssa` on the 60 SSA cases reproduced the published tables: all 54
conformal cells match `results/conformal_v2{,_nnunet}/realised.csv` exactly in threshold, mean miss
rate, Dice and volume ratio, with identical verdicts; bootstrap CI ends differ by ≤ 0.0028 (the single
generator is advanced over one cohort instead of three, so the draws differ — expected); all 6 gate
cells match `results/risk_gate/cells.csv` exactly; ENT/ENS-ENT/ENS-PD signals and their AUROC/AURC
match `results/failure_detection/` exactly. QC and OOD were not supplied, so they read "not measured".

Nothing is fitted, tuned or selected on the lockbox. No threshold, α, β, signal, endpoint or exclusion
rule changes after any lockbox output exists.

## Endpoints and decision rules

**L1 — conformal bound (confirmatory).** Per model × region (WT, TC, ET) × α ∈ {0.05, 0.10, 0.20} ×
guarantee (CRC, RCPS), at the frozen threshold: W2.1's V2 rule unchanged — VIOLATED if the 95%
bootstrap CI lower bound > α (10,000 resamples, seed 42); holds if the upper bound ≤ α; else
inconclusive. Infeasible frozen fits are reported as infeasible. Mask cost (precision, Dice, volume
ratio) beside each cell. **Primary cells:** TC and WT at α = 0.10, CRC, three models (6 cells).

**L2 — risk-targeted gate (descriptive, see power line).** W2.4's cells at the frozen `lam`:
coverage, selective risk with Clopper–Pearson interval, silent failure, over-refusal, verdict by
W2.4's rule.

**L3 — failure detection (descriptive).** AUROC and AURC per signal against the registered unusable
target (Dice < 0.7, W2.3), estimable only with ≥ 5 cases in each class (W2.3's rule). No Holm family
on the lockbox.

**Predictions, registered (directional, not gating):**

1. SSA replicates: TC and ET VIOLATED at α = 0.10 under CRC for all three models; WT not VIOLATED.
2. RCPS violates no more lockbox cells than CRC.
3. Every gate cell reads inconclusive.
4. Entropy ranks unusable cases above chance (AUROC > 0.5) for `neurovision`, if estimable.

Agreement or disagreement with these is reported cell by cell; a miss is a result, not a reason to
re-run.

## Power line (§B3 rule 6)

From SSA-60, the 95% CI on the mean TC miss rate at α = 0.10 was about 0.09 wide (e.g. `neurovision`
[0.129, 0.222]). Scaling by √(60/34) ≈ 1.33 gives ≈ 0.12 at n = 34, so a cell reads VIOLATED only if
its realised miss rate is above roughly **α + 0.06**. This is an approximation (the bootstrap interval
is asymmetric) and is stated as such.

- **TC, ET:** plausible effect (SSA-60: TC 0.17–0.18, ET 0.19–0.26 at α = 0.10) is above the
  resolvable ≈ 0.16. Resolvable → L1 is confirmatory for TC and ET.
- **WT:** plausible effect (0.095–0.121) is below resolvable. WT can only read inconclusive or holds;
  stated now so that an inconclusive WT is not later read as "holds".
- **Gate (L2):** SSA-60 accepted 6 of 60 at β = 0.05; at n = 34 a few accepted cases give
  Clopper–Pearson intervals near [0, 0.6]. Unresolvable → descriptive only.
- **Detection (L3):** SSA-60 Dice-usable was 0.80 (note 65), so ≈ 7 unusable of 34 — at the
  estimability floor. Descriptive only.

The confirmatory content of this pass is therefore six-plus cells of L1 (TC and ET). That clears the
power line; L2 and L3 run because they cost nothing extra once the logits exist.

## What would make this invalid

- Any model output on a lockbox case before the registration DOI exists.
- A case that overlaps SSA-60 by ID or image hash and was not excluded.
- A changed threshold, signal, endpoint or exclusion after any lockbox output exists.
- A case-set mismatch between models (the driver raises; the run stops).
- A second run of `lockbox_apply.py` other than after a documented crash.

## Cost

GPU: one session for the four local models and one nnU-Net predict session, ≈ 1 GPU-h each or less. Disk: ≈ 1.6 GB raw + preprocessed.

## Result

*(written after the single pass; nothing above this line is edited after deposit)*

Written 2026-12-11/12 from the single pass, read from `results/lockbox_apply/lockbox_ssa35/` (commit `3ab5458`).

**The run.** `scripts/lockbox_apply.py` ran once on the Mac, 2026-12-11 18:15:41–18:17:58 UTC, exit 0,
`registration_id=10.5281/zenodo.25076626`; it logged that `out_dir` held no earlier run. 34 cases per model,
identical case sets across the three models. Code checks: the driver and its config are the registered blobs
(`624fcf6b3daf`, `139580e20616`); `git diff 0a8929f` over `scripts/`, `src/`, `configs/` and the three frozen
fits tables is empty; the frozen fits files' SHA-256 in `run_meta.json` equal the files at `0a8929f`. The run
was at `3428627` (`main` after documentation-only commits). No re-run, no crash.

**Deviations from the text above, all before the pass, none touching a threshold, signal, endpoint or exclusion:**
(1) nnU-Net logits came from `scripts/nnunet_predict_probs.py`, the W2.6 route, on a Kaggle T4 (0.14 GPU-h;
code path unchanged since W2.6), not from `nnunet_predict_session.py` as step 3a names; the eval-dir layout is
the one the config documents. (2) QC and OOD signals were made on the Mac (runbook step 8). OOD **passed** the
acceptance rule of step 3b on the Mac: all ten checks true, largest relative precision difference 1.7e-11. An
earlier Kaggle-CPU attempt failed the same rule (precision 3.9% relative) and was not used
(`w31_lockbox_nnunet_signals_2026-12-11.md`). The Mac QC table (SHA-256 `9c5c12cf…`) differs byte-wise from the
unused Kaggle-CPU one; the Mac file is the one the pass read. (3) The pass ran inside a git worktree on the Mac,
so the paths in `run_meta.json` and the logs point there.

**L1 — conformal bound.** 54 cells: CRC 15 VIOLATED / 1 holds / 9 inconclusive / 2 infeasible; RCPS 7 / 4 / 14 / 2.
The four infeasible cells are ET at α 0.05 for `neurovision` and nnU-Net under both guarantees (infeasible frozen
fits; the miss floor of C34). Every verdict re-derived from its CI with the V2 rule: 0 mismatches.

At α = 0.10, CRC (primary cells marked P; mask cost beside each):

| Model | Region | Miss rate [95% CI] | Verdict | Precision | Dice | Volume ratio (median) |
|---|---|---|---|---|---|---|
| `neurovision` | TC (P) | 0.191 [0.130, 0.262] | VIOLATED | 0.926 | 0.830 | 0.928 |
| `baseline_unet3d` | TC (P) | 0.173 [0.125, 0.231] | VIOLATED | 0.908 | 0.841 | 0.919 |
| nnU-Net | TC (P) | 0.195 [0.136, 0.269] | VIOLATED | 0.946 | 0.861 | 0.902 |
| `neurovision` | WT (P) | 0.143 [0.099, 0.195] | inconclusive | 0.966 | 0.899 | 0.941 |
| `baseline_unet3d` | WT (P) | 0.095 [0.079, 0.115] | inconclusive | 0.952 | 0.927 | 0.959 |
| nnU-Net | WT (P) | 0.123 [0.106, 0.142] | **VIOLATED** | 0.980 | 0.924 | 0.910 |
| `neurovision` | ET | 0.195 [0.121, 0.286] | VIOLATED | 0.873 | 0.813 | 0.982 |
| `baseline_unet3d` | ET | 0.135 [0.098, 0.183] | inconclusive | 0.857 | 0.839 | 0.986 |
| nnU-Net | ET | 0.186 [0.133, 0.254] | VIOLATED | 0.896 | 0.845 | 0.921 |

**Primary cells: 4 of 6 VIOLATED** (TC for all three models, WT for nnU-Net); the other two inconclusive. The
power line said WT could read only inconclusive or holds. That was wrong for nnU-Net: its WT miss rate (0.123,
close to SSA-60's 0.121) has a CI of width 0.035 on the lockbox against the ≈ 0.12 assumed (SSA-60: 0.062), so
0.023 above α was enough. Every cell, both guarantees, all three α: `realised.csv`.

**L2 — risk-targeted gate (descriptive).** At the frozen `lam`:

| Pipeline | β | Accepted / 34 | Unusable accepted | Selective risk [Clopper–Pearson] | Silent failure | Over-refusal | Verdict |
|---|---|---|---|---|---|---|---|
| NV-ENT | 0.05 | 7 | 0 | 0.000 [0.000, 0.410] | 0.000 | 0.647 | inconclusive |
| NV-ENT | 0.10 | 31 | 2 | 0.065 [0.008, 0.214] | 0.059 | 0.000 | inconclusive |
| NV-ENSPD | 0.05 | 25 | 1 | 0.040 [0.001, 0.204] | 0.029 | 0.147 | inconclusive |
| NV-ENSPD | 0.10 | 30 | 2 | 0.067 [0.008, 0.221] | 0.059 | 0.029 | inconclusive |
| NN-ENT | 0.05 | — | — | — | — | — | no gate (fit infeasible on validation, C37) |
| NN-ENT | 0.10 | 29 | 1 | 0.034 [0.001, 0.178] | 0.029 | 0.088 | inconclusive |

**L3 — failure detection (descriptive).** Target T-Dice (`neurovision` WT or TC Dice < 0.7): 5 unusable of 34,
exactly the estimability floor. AUROC / AURC (random AURC 0.147, oracle 0.014): ENT 0.869 / 0.041, QC 0.862 /
0.035, ENS-PD 0.952 / 0.021, ENS-ENT 0.848 / 0.049, OOD 0.510 / 0.114. With five positives these are point
estimates. The driver also writes `detection_family.csv` with Holm-adjusted contrasts; this protocol has no
Holm family on the lockbox, so that file is not quoted.

**Predictions:**

1. **Partly not met (7 of 9 cells as predicted).** TC VIOLATED for all three models, as predicted. ET VIOLATED
   for `neurovision` and nnU-Net, as predicted; `baseline_unet3d` ET inconclusive (0.135 [0.098, 0.183]). WT not
   VIOLATED for `neurovision` and `baseline_unet3d`, as predicted; nnU-Net WT VIOLATED (0.123 [0.106, 0.142]).
2. **Met.** RCPS violates 7 cells, CRC 15.
3. **Met for every gate that exists.** All 5 feasible cells inconclusive; the sixth (nnU-Net entropy, β 0.05)
   had no feasible frozen cut-point before registration, so it has no verdict.
4. **Met.** Entropy AUROC 0.869 for `neurovision`, estimable with 5 unusable cases (the minimum).

**Reading.** On 34 cases no analysis had touched, the SSA finding replicates where it was confirmatory: the
frozen BraTS-validation threshold does not keep the tumour-core miss rate at α = 0.10 for any of the three
models, and ET breaks for two of three. The one new violation is nnU-Net's whole tumour, at a miss rate that
matches SSA-60's and is only 0.023 above α. Per-case results: `results/lockbox_apply/lockbox_ssa35/`; signal
files and per-model eval summaries: `results/lockbox_ssa35/`.

**Closed later:** `results/MANIFEST.sha256` was committed on 2026-12-17 (`845d5a5`). Step 3e, the exploratory
onboarding kit on the lockbox, ran once on 2026-12-22 (note 82, `results/onboarding/lockbox_ssa35/`) and is never
quoted as confirmatory. Nothing in this protocol is open.
