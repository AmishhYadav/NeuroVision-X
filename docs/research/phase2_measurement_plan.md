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
| P10 | **A reading kit for radiologists** (added 2026-12-31): the tool's outline and the reference side by side, blinded, on public whole-head examinations; one offline page, key kept apart, scoring script | 52 UPenn-GBM test patients (CC BY 4.0) | CPU | **yes: two readers, the protocol, its deposit** |
| P11 | **From a hospital's folder of examinations to the audit's answers, in two commands** (added 2026-12-31): runs the tool over the folder, a radiologist outlines on the aligned images, the second command answers the two questions of the audit draft and fills the onboarding kit. Specification: `hospital_audit_commands_spec.md`. `[x]` tried on one real head, DICOM to report: 193 s | public examinations as a rehearsal | CPU | a hospital, for the real audit |
| P12 | **Another disease** (added 2026-12-31): what the tool does with brain metastases, which a hospital sees more often than gliomas; the fifth kind of change for the paper, and a question at upload. Protocol: `other_disease_protocol.md`; analysis `scripts/other_disease.py`, committed before any model saw a scan; the question at upload is in the tool | 200 untreated adults, Yale (CC BY 4.0), prepared like BraTS, same labels | about 1.5 GPU-h | no |
| P13 | **Uneven brightness: notice it and remove it** (added 2026-12-31): the image fault that did the most harm (silent failures 4% to 38%) and has a textbook remedy, N4, which nobody seems to have tested on a model that is already trained. Protocol: `shading_protocol.md` | BraTS validation and test, the four outside cohorts | about 4 GPU-h | no |
| P14 | **Two diameters a doctor can check with a ruler** (added 2026-12-31): the everyday measurement (RANO: the two largest diameters at right angles on one slice) beside the volume, with its slice and its lines. First measured on all saved masks: how far off, does a 90% range keep its promise, and is the product or the volume the steadier one. Protocol: `two_diameters_protocol.md` `[x]` Part 1 read 2026-12-31 (note 94, C58): median errors of 0.6 to 1.7 mm in the four adult cohorts, so the tool shows the pair; Part 2 (`build_diameters.py`) and the tool are open | The saved masks of all six cohorts, three models | none for the first part, about 1.3 GPU-h for the second | no |
| P15 | **An expert's own ruler** (added 2026-12-31): the same two diameters against the ones a neuroradiologist wrote down at 151 follow-up visits of 64 patients (LUMIERE, Bern, public). Part A tests our way of drawing the lines on masks that come with the data; Part B the tool's own model for treated patients Protocol: `expert_ruler_protocol.md`. `[x]` Part A read 2026-12-31 (note 95, C59): 5 to 8 mm from the expert's longer line; for treated patients the lines must stay inside the tumour. Part B waits for the new model | LUMIERE masks and ratings (never into the repository) | Part B about 0.5 GPU-h | no |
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
- **Whole heads** (found 2026-12-31): the 90 "real" DICOM studies had no skull. The tool learned to recognise such studies, an ordinary T2
  with a long repetition time is no longer reported missing, a head is no longer warned about for having a skull before registration,
  and what the tool noticed while preparing the images (an age that differs, a missing skull) is shown on the page.

## Where this stands, and how to continue (2026-12-31, 15:44 IST)

Everything done is committed on branch `measurement-phase`; no pull request is open yet. Notes 84 to 90 and 92, claims C47 to C54 and C56 are
in the ledger and in the paper (note 88 only in the extended report so far). Note 91 and claim C55 are kept for the whole heads.

**On Kaggle, each stops by itself:** `neurovision-prepost-eval` (GPU, the single scoring pass of the new model, from 14:49 IST),
`neurovision-hospital-val-0` to `-4` (CPU, the 64 validation patients with their heads). Waiting for a CPU slot: `neurovision-mets-prep` (built in
`outputs/kaggle_kernels/`). On the Mac: the brightness fields (`outputs/shading/fields/`, commands in `reproducibility.md` §13). GPU quota at 14:45: 17.4 of 30 h used, new week 2027-01-02, 05:30 IST; own limit 28 h.

Next steps, in this order. Builders run from `scripts/kaggle_kernels/`, `SHA` is a pushed full commit:

1. **Hospital studies** (`protocols/hospital_studies_protocol.md`, binding). When the five `val` kernels are complete: pull `registered/`
   and `masks/` into `outputs/hospital_studies/val/`, run `scripts/hospital_studies_score.py`, look at the pictures. It chooses the brain
   mask and sets `no_skull_max_ml`. Every patient with a missing sequence is looked up by hand; a sequence that the examination does not
   contain goes into `docs/data_manifests/upenn_absent_sequences.json`. Freeze, then `build_hospital.py test k 5 269abd94… amishyadav123`
   (the same commit as `val`, so both are read alike) once. End to end on the 52 test patients with the deployed model.
2. **Note 91, claim C55:** the whole heads. Then `configs/clinical/default.yaml` (`brain_mask_method`, `brain_mask_to_template`,
   `no_skull_max_ml`, perhaps `inner_brain_missing_max`) and `volume_interval.enabled` only if the ranges hold on whole heads. In the paper, together
   with note 88: "The front end on DICOM studies" in both texts and the item "Not read yet" in `sections/appendix_a.tex`.
3. **The new model.** Trained; weights on the Mac, hashed, in the private dataset `neurovision-checkpoints-2`. When `prepost-eval` ends: pull
   `scored/` to `outputs/after_treatment/scored/`, put the hash in `tool_fits.checkpoint_sha256` (`configs/analysis/after_treatment.yaml`), run
   `scripts/after_treatment.py overwrite=true` for Parts 2 and 3. Only if it passes its rule: `clinical.after_treatment.enabled: true`.
4. **Another disease (P12).** When `mets-prep` ends: read its summary (duplicates, left-out patients), pull `report/` to `outputs/other_disease/report`,
   build and push `build_mets_score.py SHA amishyadav123`, pull to `outputs/other_disease/scored/`, run `scripts/other_disease.py` once.
5. **Uneven brightness (P13).** When the fields are ready: upload them as the private dataset `neurovision-shading-fields`, `build_shading.py val SHA
   amishyadav123`, read step 1 (`scripts/shading_effect.py stage=val`), commit its choice, and only then `build_shading.py test …` and `stage=test`. The
   gate already holds the check as its eighth signal, off (`clinical.gatekeeper.uneven_brightness`); the study's rule says whether it goes on.
   Amendment 1, a model trained with such faults: `neurovision-shading-trained` (GPU, pushed 15:56 IST) → `outputs/shading/scored/test_trained`; its own
   thresholds (`results/conformal_v2_heavy_aug/fits.csv`) come from its saved validation outputs with `scripts/conformal_v2.py`. Question 5 is in `stage=test`.
5a. **Two diameters (P14).** Part 1 is read (note 94) and in the paper. Open: the pair and its lines in the report, measured on the scanner's own T1 with contrast
   (`reporting/scan_diameters.py`); then Part 2: push `outputs/kaggle_kernels/diameters` in a new quota week, `scripts/two_diameters.py stage=images`.
5b. **An expert's ruler (P15).** Part A is read (note 95) and in the paper. Part B only if the new model passes its rule for treated patients (step 3): amendment first, then our registration of the native images and the model.
6. **Warsaw.** The one-pass analysis is written and rehearsed (`scripts/warsaw_apply.py`; 63 of 63 published numbers reproduced). Fill
   the two OPEN entries of `preregistrations/preregistration_warsaw.md`, set `prepost_passed_earlier_rule`, repeat the rehearsal with
   the new model, **the author deposits**, and only then `build_warsaw_prep.py` and `build_warsaw_score.py` with the DOI.
7. Status page, GPU ledger outcomes, full test run, pull request to `main` (the merge is the author's).

For a hospital, later: `hospital_audit_protocol_draft.md` is a first draft for the author, a neuroradiologist and an ethics committee.
