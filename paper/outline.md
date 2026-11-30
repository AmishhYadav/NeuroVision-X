# Paper outline: DRAFT for author approval (MasterPlan W5.2)

**Status:** drafted 2026-11-30 by the orchestrator. **Not approved.** W5.2 is done only once the author
approves it (rule 9: the author must be able to explain each section back).
**Target:** MELBA, LaTeX (`github.com/melba-journal/submission`), about 20 pages plus appendix.
**Working title:** *Where a conformal guarantee breaks: acquisition, population and label-definition
change around a brain-tumour segmentation model*

**Rule for every sentence:** it quotes a claim row (C-id) in `docs/research_docs/claims_and_evidence.md`
at that row's strength, or it does not go in. Each C-id below sets what the section may say.

## The question (MasterPlan §B1)

When a brain-tumour segmentation model is wrapped in a conformal miss-rate bound and a refusal gate,
which kinds of deployment change break the wrapper? The candidates are acquisition change, population
change and a change in what the label means. Does a better model help, and what does a new site need
to restore the bound?

## Hypotheses: cut from nine to four

| H | Statement (as registered) | Outcome | Claim |
|---|---|---|---|
| H1 | The conformal bound holds in distribution for all three models, under CRC and RCPS | Holds in 50/54 cells; 3 of the 4 failures are ET at α 0.05, at or below the model's miss floor, the fourth is the U-Net's TC at α 0.10 (RCPS) | C34, C13, C30 |
| H2 | The realised risk rises with controlled acquisition severity | GRADED for bias, gamma, Rician and motion; NOT for thick slices (over-segmentation) | C36 |
| H3 | Under real cohort change the bound degrades, and a stronger model degrades less | Violated in 7/12 WT+TC shifted cells for **all three** models; the stronger model is not uniformly better | C34, C14 |
| H4 | A label-definition change breaks the bound for every model at a floor no threshold removes, and local labels do not repair it | PED TC fails at every α and every model; it cannot be restored at any k | C14, C30, C39, C31 |

Retired and not used as hypotheses: the architecture claim (now Appendix B), "fails in proportion to
the shift", and "safe to deploy".

## Sections

1. **Introduction** (*author writes this, W1.6/W8.3*). Deployment-time guarantees for segmentation; the
   three kinds of change; contributions as §B2 items 1–7, stated at ledger strength.
2. **Related work.** Conformal risk control (CRC) and risk-controlling prediction sets (RCPS) (Angelopoulos
   2024; Bates 2021); conformal methods for segmentation; failure detection (Zenk 2025); Shahid
   (per-institution shift); nnU-Net Revisited; the BraTS-Africa and BraTS-PEDs cohorts. Source: `related_work.md` §4.
3. **Setting.**
   - 3.1 The models: matched U-Net, dual encoder, nnU-Net (C29, given as context, not as a contribution).
     "Matched" means data and schedule, not the training loss (note 76); say so where the model is introduced.
   - 3.2 The cohorts: BraTS 2021 split, SSA (n 60), PED (n 99). PED's TC label composition (note 58).
   - 3.3 A taxonomy of change: acquisition (the severity ladder, real DICOM); population (SSA); label
     definition (PED).
4. **Methods.**
   - 4.1 The false-negative-rate risk; CRC and RCPS (WSR, δ 0.1); the threshold grid; the empty-region convention.
   - 4.2 The severity ladder: five corruption kinds × levels {0, 2, 3, 4} (level 1 cut, Amendment 3), Page's L test.
   - 4.3 Local recalibration: Monte Carlo over k.
   - 4.4 Failure detectors: entropy, SegQC, ensemble disagreement, OOD score; AUROC and AURC; Holm correction.
   - 4.5 Gates: the deployed quantile gate, and a risk-targeted Learn-then-Test (LTT) gate.
   - 4.6 The clinical front end on real DICOM, with the carried reference.
   - 4.7 Pre-registration and statistics: Zenodo DOIs, Table A-I.
5. **Results** (in §B2 order).
   - 5.1 In distribution (C34, C13, C30, and C15 for the mask cost). **Fig 1** realised vs nominal ✔ built.
   - 5.2 Severity ladder (C36). **Fig 2** dose–response (`results/severity_ladder_analysis/`, to restyle).
   - 5.3 Real cohorts SSA/PED (C34, C14). Fig 1 again, shifted columns.
   - 5.4 Label definition (C14 addendum, C31). The four-label decomposition (W3.3) goes here if it
     arrives; otherwise state it as a limitation.
   - 5.5 What a site needs (C39, C24, C27). **Fig 3** recalibration k and its cost.
   - 5.6 Case-level failure detection and gates (C35, C38, C37, C21). **Fig 4** four-outcome bars for the two gates.
   - 5.7 Front-end cost on real DICOM (C25 v2, W3.4). **Fig 5** three-column comparison.
   - 5.8 The end-to-end error budget (C20, C33, C32).
6. **Discussion.** The site recipe with its costs. What exchangeability buys. Why a better model does
   not fix a label definition. The miss-rate bound cannot see over-segmentation (thick slices).
7. **Limitations.** Numbered and specific: single-author tool with no clinician; SSA n 60 is
   underpowered; synthetic corruptions; one front end; SegQC trained on one model; no per-site
   analysis (W2.2 dropped, cite Shahid); the lockbox cohort is pending (W3.1); the real-DICOM study is
   not external validation; the matched U-Net and capacity controls did not share the dual encoder's loss
   (note 76).

**Appendix.**
- A. Protocols and their timeline (Table A-I).
- B. The architecture study as a worked example: C1–C3, C10–C12, C29. "A gain that did not survive a strong baseline."
- C. Engineering traps (`lessons.md`, top ten).
- D. Full per-cell tables generated from `results/`.

## Mapping from the semester report

| Report § | Goes to |
|---|---|
| 1.x | §1 (rewritten by the author) |
| 2.1–2.3 | §2, shortened |
| 2.4–2.5 | §2 |
| 3.x | §3.2, plus an ethics/data paragraph in §3 |
| 4.1–4.4 | §3.1, short; architecture detail to App. B |
| 4.5–4.6 | §4.7 |
| 4.7–4.10 | §4.1, §4.3–4.5 |
| 5.x (software, web app) | cut; one paragraph in §4.6, the code DOI in the availability statement |
| 6.1–6.4 | App. B |
| 6.5–6.10 | §5 |
| 6.11 | App. A |

## Open for the author

1. Approve or edit the four hypotheses.
2. Approve the title.
3. Decide whether nnU-Net is "co-primary" in the abstract (W2.6 says yes).
