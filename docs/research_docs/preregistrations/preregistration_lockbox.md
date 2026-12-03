# Pre-registration — lockbox external cohort, one frozen pass (W3.1)

**Written:** 2026-12-03, DRAFT. No lockbox case has been downloaded, opened or run through any model.
MasterPlan W3.1; one of the six analysis-budget families named in §B3 rule 4 (the last to run). **External registration:** NOT YET —
this protocol becomes binding only when deposited (Zenodo snapshot of a release tag, as for W2.4 and
W3.4) and the DOI is written on this line. Nothing in §Design may run on lockbox data before that
(§B3 rule 3; `scripts/lockbox_apply.py` refuses to run without a `registration_id`).

**Decisions taken before deposit (2026-12-03, by the orchestrator under the author's delegation):**
(1) cohort: BraTS-Africa extra adult glioma, n = 35, only. UCSF-PDGM is not pursued for this paper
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

**Primary: BraTS-Africa extra adult glioma, n = 35** (`docs/research_docs/lockbox_candidates_2026-11-24.md`):
the BraTS 2023 SSA cases on TCIA (CC BY 4.0, 1.6 GB package) that are not among our 60. Same label
protocol as our 60 (checked on the text, lockbox file §Label definition check); same BraTS
preprocessing (skull-stripped, co-registered, 1 mm). **What it is, honestly:** held-out cases from the
same population and acquisition setting as SSA-60. It tests whether the SSA reading replicates on
untouched cases. It is not a third kind of change and the paper will not call it one.

**Optional second lockbox: UCSF-PDGM never-BraTS patients** (up to 235 clean at patient level, ≈ 66 GB).
Different institution, same label definition, BraTS 2021 label values {0, 1, 2, 4}; needs SRI24
re-registration. Only by a registered amendment written before its download, because the
re-registration step is new code with its own failure modes.

## Design

1. **Before any model output exists** (allowed before registration):
   a. Download; `scripts/lockbox_check.py` writes the SHA-256 manifest and the label check (values
      exactly {0, 1, 2, 3}, non-empty, four modalities, shapes and affines agree). The manifest is
      committed to `docs/data_manifests/`. A failing case is excluded with its reason, before step 2.
   b. Overlap check against our 60 SSA cases by ID and by image hash (`scripts/leakage_check.py`
      pattern, note 66). Any overlap → that case is excluded and reported.
   c. Research-path preprocessing (`scripts/preprocess.py`), as for SSA-60.
2. **Registration** (this file, deposited; DOI on the header line; driver commit SHA recorded).
3. **One pass** (after registration), CPU, one job at a time, `sw_batch_size=1`:
   a. `scripts/evaluate.py` with `save_logits=true` for `neurovision` (deployed seed 42),
      `neurovision_seed43`, `neurovision_heavy_aug` (the two extra ensemble members W2.3 needs) and
      `baseline_unet3d`. nnU-Net logits via one Kaggle predict session (`scripts/nnunet_predict_session.py`,
      pinned SHA, `docs/gpu_session_checklist.md`).
   b. QC and OOD per-cohort signal files from the existing, unchanged scripts.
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
[0.129, 0.222]). Scaling by √(60/35) ≈ 1.31 gives ≈ 0.12 at n = 35, so a cell reads VIOLATED only if
its realised miss rate is above roughly **α + 0.06**. This is an approximation (the bootstrap interval
is asymmetric) and is stated as such.

- **TC, ET:** plausible effect (SSA-60: TC 0.17–0.18, ET 0.19–0.26 at α = 0.10) is above the
  resolvable ≈ 0.16. Resolvable → L1 is confirmatory for TC and ET.
- **WT:** plausible effect (0.095–0.121) is below resolvable. WT can only read inconclusive or holds;
  stated now so that an inconclusive WT is not later read as "holds".
- **Gate (L2):** SSA-60 accepted 6 of 60 at β = 0.05; at n = 35 a few accepted cases give
  Clopper–Pearson intervals near [0, 0.6]. Unresolvable → descriptive only.
- **Detection (L3):** SSA-60 Dice-usable was 0.80 (note 65), so ≈ 7 unusable of 35 — at the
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

CPU: 4 local models × 35 cases × ~1.4 min ≈ 3.3 h, serial. GPU: one nnU-Net predict session, < 1 GPU-h
(W4 order 3). Disk: ≈ 1.6 GB raw + preprocessed.

## Result

*(written after the single pass; nothing above this line is edited after deposit)*
