# Goal check — did the MasterPlan reach the goal it was written for? (2026-12-03, IST)

Written by Claude (orchestrator) at the author's request. Checks the plan (`MasterPlan.md`) against
the reason it exists (`docs/research_docs/project_review_2026-11-15.md`, §A0 and issues S1–S13,
P1–P7) and against its own deliverables (§B1), claims (§B2) and verification list (§B10). Every
"done" below names its evidence; nothing is marked done on a unit test alone.

## The goal, in one line

Turn a project with strong engineering and weak science (review §A0) into **one honest, defensible
paper answering one question**, backed by results that cannot be lost, registered outside the
author's own control, owned by the author, and submitted by 2027-04-15; then a capstone built on it.

## Verdict

**Mostly achieved, not finished.** The science and the engineering parts of the goal are met:
one question, every planned CPU and GPU analysis run, registered and written up, the paper condensed
to the target journal's free page budget with every number audited, and the whole thing rebuilt
from a fresh clone. Three things still stand between "mostly" and "achieved", and none of them can be
done by Claude alone:

1. **The lockbox (W3.1)** — the one cohort never seen during development. Without it every external
   result is on SSA and PED, which the project had already read (review S4, S6). Blocked on the TCIA
   download (author); everything after the download is ready (protocol, `lockbox_check.py`,
   `lockbox_apply.py`, the kit frozen at the registration tag).
2. **Author ownership (W8, review P5)** — the weakest part. The author waived the full reading
   (W5.1) and asked Claude to write the Introduction and abstract; no section has had its explain-back
   (W8.3); the six worksheet half-pages are blank (W8.1). In a viva or reviewer reply the author must
   defend conformal risk control, Holm families and the label-definition argument alone. The plan
   called this "not optional" and it is still open.
3. **Release decisions (W7.4)** — code licence, data terms, what to do about image-derived files
   already in the public repository (`paper/submission/release_decisions.md`). Legal choices for the
   copyright holder.

Two smaller items need the author too: the four-label PED labels (W3.3, Synapse account) and the
lockbox protocol deposit.

## The review's issues, one by one

| Issue | What the plan promised | State | Evidence |
|---|---|---|---|
| S1 Question chosen by elimination | One question, fixed before new data | **Done** | §B1; paper built on it; nine hypotheses cut to four (outline) |
| S2 "Fails in proportion to shift" unsupported | Retire it; measure a controlled ladder | **Done** | W0.3 grep clean; W3.2, note 71, C36: graded per kind and region, not for thick slices |
| S3 Headline is label shift | Split covariate vs label claims; decompose PED | **Mostly** | Paper §III taxonomy, C14 addendum; the four-label decomposition (W3.3) is not done |
| S4 Covariate evidence is one cohort of 60 | Lockbox, per-site, ladder | **Partly** | Ladder done (C36); W2.2 dropped (no crosswalk, Shahid cited); **lockbox not run** |
| S5 Wrong model audited | nnU-Net co-primary | **Done** | W2.6: every reliability table has a nnU-Net row (notes 67–69, 72, 73) |
| S6 No untouched data | Lockbox; cross-fitting | **Partly** | Half-test calibration check (note 77, C41); fine-tune cross-fitted; **lockbox not run** |
| S7 Architecture comparison weak | Demote to an appendix, no more GPU | **Done** | Supplement Appendix B; rule 8 held; loss mismatch disclosed (note 76) |
| S8 Conformal design gaps (6) | Conformal v2 | **Done** | W2.1, note 69, C34: ET in, grid extended, RCPS, 1,000 re-splits, mask cost, post-processed masks, 3 models |
| S9 Gate not risk-controlled | Detection benchmark; LTT gate | **Done** | W2.3 (C35), W2.4 (C37); deployed gate kept by the registered rule |
| S10 "Usable" ungrounded | Volume endpoint; inter-rater anchor | **Done, honestly negative** | W2.5, C32; source check found neither 25% nor 0.7 anchored; both stated as project conventions |
| S11 Real DICOM measured the wrong thing | Carried reference; overridden refusals; all patients | **Done** | W3.4, note 75, C25, C40; thick-slice rule changed (W6.3); seeding defect fixed |
| S12 Samples below the claims | Power line in every protocol | **Done for new work** | Rule 6; every protocol since 11-15 states its resolvable effect; lockbox power line accepted |
| S13 Neighbours unread | Full read + citation audit | **Audit done; reading by Claude** | `related_work.md` §1/§4; audit has no open entry (Holm closed 2026-12-03); author's own reading waived |
| P1 Results on one disk | `results/` tracked, checkpoints off-laptop | **Done** | W0.1; fresh clone 2026-12-03 rebuilt every table byte-identically |
| P2 Finished work not closed | Rule 2 | **Done** | No run is unread; every run has a note and a claim |
| P3 Scope creep | Feature freeze, cut list | **Held** | `app/` changed only for measured defects and honest labels (W6.2, W6.3) |
| P4 Self-registration | External deposits | **Done for new protocols** | Zenodo DOIs 24491280, 24498229, 24519277; lockbox deposit pending (author) |
| P5 Ownership | W8 explain-back, author-written sections | **Not met** | See verdict item 2 |
| P6 False compute assumption | Record the GPU outcome | **Done** | W0.5 closed; total GPU stayed inside §B6 |
| P7 Documents disagree | Rule 10, number audits | **Done** | Report and paper audits: 0 mismatches; main text and supplement: 0 mismatches |

## The paper's claims (§B2)

| # | Claim as planned | What the data said | State |
|---|---|---|---|
| 1 | In distribution the bound holds, 3 models, CRC + RCPS, with mask cost | Held in 50 of 54 re-split cells; the 4 failures at the ET miss floor plus one borderline RCPS cell | Done (C34) |
| 2 | Realised risk rises with severity | Graded for 4 of 5 kinds per region; thick slices invisible to a miss-rate bound | Done (C36) |
| 3 | Real cohorts: bound degrades modestly and **a stronger model degrades less** | Degraded for every model (7 of 12 CRC cells each); a stronger model changed the size cell by cell, **not the count** | Measured; the planned wording was **refuted** and the thesis corrected (review M4, 2026-12-03). Lockbox part open |
| 4 | Label-definition change: fails for every model; four-label release shows which tissue | Fails at every α for every model, floor 0.356–0.486 | First half done (C30); decomposition open (W3.3) |
| 5 | Local recalibration restores with k cases; fine-tuning repairs the label case | ~5 / 15–20 / 25–40 cases (CRC, WT); PED TC unrestorable until fine-tuned | Done (C39, C27) |
| 6 | Failure detection and a risk-targeted gate | No signal best everywhere; LTT gate holds on test, violated on PED | Done (C35, C37) |
| 7 | Front-end cost on original DICOM | E1 inconclusive; thick-slice refusal turned away usable studies. *Corrected 2026-12-31: the files had no skull, so this is not the cost on a hospital's own files (note 88)* | Done (C25); whole heads: `hospital_studies_protocol.md` |
| 8 | Architecture study as appendix | Supplement Appendix B | Done |

Claim 3 is the plan working as intended, not a failure: the plan said to measure whether a stronger
model helps, the measurement said "not in the way expected", and the thesis was changed to match.

## Deliverables (§B1)

| ID | Deliverable | State |
|---|---|---|
| D-A | Semester report + demo, 2026-11-24 | Delivered; tag `semester-2026` |
| D-B | Journal paper, submit 2027-04-15 | Draft complete except the lockbox paragraph; main text 8 pages (JBHI free budget) + 34-page supplement; internal review 7/10, major revision only for the missing lockbox (`paper/reviews/review_round1b_2026-12-03.md`); submission pack drafted for JBHI. Ahead of schedule |
| D-C | Release with DOI, model card, weights decision | Model card current (2026-12-03); licence, data terms and weights decision are the author's (`release_decisions.md`) |
| D-D | Capstone | Site onboarding kit built, bridged and simulated (2026-12-03), months early; lockbox-as-a-site run waits for W3.1 |

## §B10 verification list

| Check | Result |
|---|---|
| W0.1 fresh clone reproduces from `results/` | Pass, 2026-12-03 (`a9528fe`): every table byte-identical; only the recorded command line in two figure sidecars differs (expected: the clone's path) |
| W0.2 Result sections, notes 62–63, C30–C31 | Pass |
| W0.3 retired wording grep | Pass |
| W1 audit zero mismatches, tag on remote | Pass |
| Every W2/W3 analysis: additivity, real re-run, hand check, registration before output | Pass for W2.1, W2.3, W2.4, W3.2, W3.4 (notes 69–75) |
| W3.1 one results directory per cohort after registration | Not yet (blocked on download) |
| W5 `paper/` builds from a clean clone; audit 0; citation audit complete | Pass (re-checked after the 2026-12-03 split into main text and supplement) |

## What happens next, in order

1. Author: TCIA download of the 35 BraTS-Africa lockbox cases (W3.1).
2. Author: deposit the lockbox protocol (GitHub release + Zenodo), Claude prepares it.
3. Claude: `lockbox_check.py`, preprocessing, one frozen pass, note, claim, main-text paragraph,
   then the kit's lockbox run (exploratory).
4. Author: explain-back of each section (W8.3) and the six worksheet half-pages (W8.1) — this is what
   turns "mostly achieved" into "achieved".
5. Author: licence and data-terms decisions (W7.4); Synapse account for W3.3.
6. Round 2 review (2027-03), outside reader (W5.7), submission 2027-04-15.
