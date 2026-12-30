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
