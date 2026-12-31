# Phase 2: from a mask to a measurement, before and after treatment

**Written 2026-12-30 (IST) by Claude, on the author's handover** ("take full control", "find new things that can be
added", "improvements on the deep learning model itself", "I approve everything", every increment goes into the paper).
This handover lifts, for the items below only, the tool freeze (MasterPlan §B3 rule 5), the ban on model work (rule 8)
and the matching lines of the cut list (§B7). Every other rule stands. The board stays in `MasterPlan.md` §B5.

## The direction in one paragraph

The project can already say how far its safety wrapper can be trusted. What it hands a doctor is still a mask and a
bare volume, for scans before surgery only. A neuro-oncologist needs three other things: a volume with an honest error,
an answer to "has it changed, or is that measurement noise?", and a tool that works on scans after surgery and
radiotherapy, because that is where most brain-tumour follow-up happens. Phase 2 builds those three, measures where
each one breaks, and puts the result in the paper as the same question asked of a number a doctor uses.

## Why this and not something else

- **It is where the need is.** 60% of 220 European centres report glioma follow-up in words only (Thust et al., Eur
  Radiol 2018). Cleared products give volumes and compare visits; none of nine FDA summaries searched mentions an
  uncertainty.
- **It is where the gap in the literature is.** Conformal volume intervals exist and are known to under-cover under
  shift. Not found: an audit on real outside cohorts by kind of change, or an interval on one patient's change.
- **It answers open referee points.** No unseen cohort; the paediatric core failure is argued, not shown; the bound is
  one-sided. A volume interval sees missed and wrongly drawn tumour alike.
- **More Dice on BraTS would change nothing for a user.** nnU-Net already showed that ceiling.

## Work items

| ID | Item | Data | Cost | Needs the author |
|---|---|---|---|---|
| P1 | Which tissue is the missed paediatric tumour core (W3.3) | 90 patients, on disk | CPU | no |
| P2 | Volume with an interval; how far a volume moves when only the image changes | all saved outputs | CPU | no |
| P3 | Scans after treatment: what today's tool does with them, one model for before and after, change between visits | MU-Glioma-Post: 203 patients, 594 exams (CC BY 4.0) | about 20 GPU-h on Kaggle | no |
| P4 | **One sealed hospital, opened once**: every frozen part of the tool on the Warsaw cohort (152 exams before and 158 after surgery, CC BY 4.0, published 2026-09-01) | sealed until its protocol is deposited | about 2 GPU-h | **yes: the public deposit** |
| P5 | Tool: safety defects first, then the interval, the visit comparison and the after-treatment mode | | CPU | no |
| P6 | Onboarding kit: never "install" a threshold that ruins the mask, medians, local volume interval | | CPU | no |
| P8 | Can a hospital's **unlabelled** scans repair the miss-rate limit? (added 2026-12-31) `[x]` no, note 89, C53; a margin of two does more and is now question A5 of the Warsaw protocol | saved curves and image statistics | CPU | no |
| P9 | What should a new hospital do with a few **outlined** cases: check, or refit? (added 2026-12-31) `[x]` check; 10 cases expose a changed label (note 90, C54) | saved curves | CPU | no |
| P7 | Paper, supplement, ledger, model card in step with each item | | | author facts, submission |

### P5, safety defects found on 2026-12-30 by reading the code (to be confirmed one by one before fixing)

1. Nothing checks that the four series belong to one patient and one study.
2. Live jobs use a sliding-window overlap of 0.25; the gate and the bound were fitted at 0.5.
3. No question or warning about earlier surgery or radiotherapy.
4. No patient identity or scan date in the job list, viewer or report.
5. The gate's verdict is missing from the report file and the DICOM segmentation once they leave the tool.
6. The report does not say which model, settings or code version produced the numbers.
7. Uploads cannot be deleted from the page; several uploads run at once on one machine.
8. The "error bound" card shows two volumes that read like a range and are not one.

### P5, added on 2026-12-31

- **The volumes as a DICOM measurement report** (structured report, template TID 1500) beside the segmentation. A PDF or a web page
  stays outside a hospital's records; this file can be stored and found again in the image archive, with the verdict and the
  research-only notice inside. Not in the first list; added because `path_to_practice.md` asks for results a hospital can keep.
- **Registrations side by side**, one process each. Same result to the bit (two real studies, every image and transform compared),
  about half the waiting in that step.
- **The opened 3D brain hid tumours.** The view cut the tumour with a plane fixed in the room, so one in the right half vanished.
  Each part now moves with its own half of the brain.
- **Left and right are written on the images.** No slice and no 3D view carried orientation letters (R, L, A, P, H, F), which every
  radiology screen has; a wrong side is one of the worst mistakes a viewer can invite. A test ties the letters to the stored geometry.

### Beyond this phase

What it takes to put the tool in front of doctors (rules in India, audit, silent run, licence, and the three steps only
the author can take) is in `path_to_practice.md`, written 2026-12-31 from the regulator's own documents.

## Rules for this phase

- Protocol first, in the public repository, then the script, then one run. These analyses are labelled exploratory.
  Nothing here is called registered unless it has a deposit.
- The Warsaw cohort is downloaded, hashed and checked for label values only. No model touches it before the deposit.
- The tool's model for scans before surgery changes only if the new one passes the rule written in
  `protocols/model_choice_protocol.md` (no cohort-region cell more than 0.01 below today's model).
- Kaggle: at most 28 GPU-hours a week, T4, watchdog on, SHA pinned. Mac: one heavy job at a time.
- An item is finished when its note, claim, board mark and paper text are committed together.

## What would make this phase fail

- The after-treatment model does worse than a plain warning would. Then the tool refuses such scans and says why.
- The interval is too wide to use. Then the tool prints it anyway: a wide honest range is the finding.
- Warsaw contradicts the earlier cohorts. It is reported as it falls; nothing is retuned.

## Where this stands, and how to continue (2026-12-31, 06:30 IST)

Everything done is committed on branch `measurement-phase`; no pull request is open yet. Notes 84 to 87 and 89 and claims C47 to C51 and
C53 are in the ledger and in the paper. Note 88 and claim C52 are kept for the brain mask.

**Running on Kaggle, each stops by itself:** `neurovision-skull-strip` (GPU, seven brain masks on 90 real studies) and
`neurovision-prepost-s1` (GPU, training). Quota at 05:09: 6.9 of 30 GPU-hours used, new week 2027-01-02, 05:30 IST.

Next steps, in this order. Builders run from `scripts/kaggle_kernels/`, `SHA` is a pushed full commit (`2657e6c` or later):

1. **Brain mask.** The registrations are done (90 studies, files in `outputs/skull_strip/registered/`). When `skull-strip` is
   complete: pull `masks/*.npz` into `outputs/skull_strip/masks/` and `scored/` into `outputs/skull_strip/scored/`, run
   `scripts/skull_strip_score.py`. Note 88, claim C52. Then set `brain_mask_method` and `inner_brain_missing_max` in
   `configs/clinical/default.yaml`; switch `volume_interval` on only if the ranges hold on real DICOM. In the paper: "Real DICOM" in
   both texts, and the item "Not read yet" in `paper/sections/appendix_a.tex`.
2. **The new model.** When `prepost-s1` ends (about 11:20 IST): read `prepost_session1_summary.json`, then
   `build_prepost_session.py 2 SHA amishyadav123 <end epoch> <hours>`, then `build_prepost_eval.py SHA amishyadav123 2`. Back the
   checkpoint up to `outputs/nnunet_prepost/fold_all/checkpoint_final.pth`, add its line to `docs/data_manifests/checkpoints.sha256`,
   put the hash in `tool_fits.checkpoint_sha256` (`configs/analysis/after_treatment.yaml`), run Parts 2 and 3. Only if it passes its
   rule: `clinical.after_treatment.enabled: true`.
3. **Tool:** the pages for scans after treatment are built and stay hidden until step 2 passes. Everything else of P5 is in use.
4. **Warsaw.** The one-pass analysis is written and rehearsed (`scripts/warsaw_apply.py`; 63 of 63 published numbers reproduced). Fill
   the two OPEN entries of `preregistrations/preregistration_warsaw.md`, set `prepost_passed_earlier_rule`, repeat the rehearsal with
   the new model, **the author deposits**, and only then `build_warsaw_prep.py` and `build_warsaw_score.py` with the DOI.
5. Status page, GPU ledger outcomes, full test run, pull request to `main` (the merge is the author's).

For a hospital, later: `hospital_audit_protocol_draft.md` is a first draft for the author, a neuroradiologist and an ethics committee.
