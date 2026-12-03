# Internal review, round 1 (W5.6) — 2026-12-01

Reviewer: Claude (Opus 5.5), simulated MELBA peer review of `paper/sections/02`–`07` and appendices
as of `f1976d6`+. Introduction and abstract not yet written (author), so originality is judged from
§2 and the outline. Number audit at the time of review: **0 mismatches** in every section registry.

## Overall

- **Recommendation:** Major revision (expected for a draft without introduction).
- **Score:** 6/10.
- **Summary:** An unusually honest, carefully pre-registered audit of a conformal bound and a refusal
  gate under three kinds of change, on three models. Strength: every claim is scoped, intervals
  everywhere, negative results reported. Weakness: the contribution is not yet stated, the external
  evidence is thin (SSA n=60, no lockbox), the text is long and still carries internal project IDs.

## Major

| # | Dim. | Issue | Suggested fix | Owner |
|---|---|---|---|---|
| M1 | Writing | Internal IDs in the paper body: 62 claim-ledger references "(C34)" etc. in §3–§7, plan IDs W2.2, W3.1, W3.3, W7.3 in §5–§7. A reader cannot resolve them. | Keep until the author's explain-back (they help the audit), then strip by script; replace plan IDs with plain words ("a planned per-site analysis was dropped"). | Claude, after W8.3 |
| M2 | Methods/Writing | "Matched U-Net" is used throughout, but note 76 says the arms did not share a loss. A reader takes "matched" to mean matched recipe. §3 explains it once; every later use re-implies it. | Rename to "baseline U-Net" in the paper (and ledger/figures for consistency, rule 10). | **Author decides** the name; Claude applies |
| M3 | Originality | No contribution list yet; §2 correctly disclaims "first" claims, so the paper must say what is new. Candidate list: (i) the three-kind taxonomy measured on three models of different strength; (ii) the label-definition failure with a measured floor that no threshold or stronger model removes; (iii) the site cost of local recalibration (k, annotator-hours, mask cost) under CRC and RCPS; (iv) the cohort-dependence of failure detectors; (v) the front-end cost on real DICOM with registration disagreement separated. | Author writes it in the Introduction. | Author |
| M4 | Results | **Thesis overclaims vs results.** The B1/CLAUDE.md thesis says "a stronger model shrinks the damage". The results say: same violation count (7/12) for all three models; nnU-Net lower in 6/6 PED cells but higher in 4/6 SSA cells; ladder secondary: flatter on rician and gamma-WT, steeper on motion. Outline H3 already reads "not uniformly better". | Introduction and abstract must use the results wording ("changed the size of the violation cell by cell, not the count"). Consider correcting the B1 thesis sentence too. | **Author** (thesis wording) |
| M5 | Results | External evidence is thin: SSA n=60 leaves most SSA cells inconclusive; the lockbox (W3.1) and the PED four-label decomposition (W3.3) are not done, so B2 items 3 and 4 rest on SSA/PED only, cohorts examined before. | Run W3.1 before submission (blocked on the Aspera download). If it cannot happen, the abstract must say "two external cohorts, both examined earlier". | Author (download) |
| M6 | Writing | Length. Main text ≈ 16k words (Results 4.6k), plus 4 appendices; MELBA guidance is ~20 pages. | Move §5.5 detail (E3 columns, registration-seed defect) and the nnU-Net exploratory detection paragraph to appendices; cut duplicated caveats between §5 and §7 (several limits are stated three times). | Claude can draft cuts after M3 |
| M7 | Methods | Calibration split not clean (checkpoints selected on val, thresholds fitted on val). Acknowledged in §7.8, but a reviewer will ask for a check. | Exploratory, CPU-only, from saved curves: fit on one half of **test**, evaluate on the other half, compare with the val-fitted realised risk. Needs labelling as exploratory (rule 4). | Author approves; Claude runs |
| M8 | Related work | Weighted (covariate-shift) conformal (Tibshirani et al. 2019) appears only once in §2. The obvious reviewer question: why not reweight SSA? §3 argues it cannot fix PED TC; say explicitly that it was not tried for SSA and why. | One sentence in §7. | Claude |

## Minor

| # | Issue | Status |
|---|---|---|
| m1 | `04_methods.tex`: an inline `% TODO(author)` comment swallowed the rest of the deployed-gate paragraph in the PDF (everything from "We report P(accepted ∧ usable)…" to the Dice-bar sweep). | **Fixed 2026-12-01** (comment moved to its own line). No other mid-line `%` in sections or tables. |
| m2 | Ladder Methods said "thresholds of Section 4.1" (the v2 extended grid) while the protocol and Fig. 2 caption use the v1 thresholds. Checked: at α=0.10 all six WT/TC thresholds are identical (0.725/0.600, 0.625/0.675, 0.875/0.900). | **Fixed** (wording states v1 and the equality). |
| m3 | §5.1 mixes v1 ("first conformal run … 0.64 to 0.96 times nominal") with v2. | Move the v1 sentence to Appendix A or drop it. |
| m4 | §5.1: "therefore … therefore" in two consecutive sentences (C15 paragraph). | Edit. |
| m5 | Captions: "10000" without thousands separator (Fig. 1, 3); Fig. 2 caption says "nominal alpha" in plain text and "v1 conformal risk control". | Regenerate captions consistently ("first-run CRC", `$\alpha$`, 10{,}000). |
| m6 | Discussion ¶2 and ¶6 are ~400 words each. | Split. |
| m7 | §5.7 nnU-Net error budget: paired intervals unadjusted — stated, fine; the CI now has a tracked source (`results/paper_provenance/`). | Done. |
| m8 | Data-use/ethics statement (§3 TODO) and code DOI (§4.6 TODO) still open. | Author. |

## What is already strong

Pre-registration with external deposits and honest deviations (§7.6); verdict language that never
reads "inconclusive" as "holds"; every number traced to `results/` (404-entry registry, 0
mismatches); negative results in the main text (thick slices, OOD score, 4 of 6 ladder predictions
unmet); the architecture margin withdrawn rather than defended.

## Resolutions (2026-12-03)

- **M2 resolved:** renamed "matched U-Net" to "baseline U-Net" in the paper sections, the generated tables
  (label in `configs/analysis/paper_tables.yaml`, regenerated byte-identical to the hand edit), the three
  figures that carry the label (`configs/analysis/paper_figures.yaml`, regenerated), `claims_and_evidence.md`,
  `model_card.md`, `MasterPlan.md` and `CLAUDE.md`. Historical notes, pre-registrations and the semester
  report keep the old name. ("width-matched" for the capacity control is unchanged.) The quotes above keep
  the old name because they record what the review saw.
- **M4 resolved:** thesis second clause now reads "a stronger model changes the size of the violation cell
  by cell, not the count" (`MasterPlan.md` §B1, `CLAUDE.md`, outline H3, C30 note). Numbers re-checked
  from `results/conformal_v2*/realised.csv`: 7/12 VIOLATED for each model; nnU-Net lower in 6/6 PED, higher in
  4/6 SSA cells. The Introduction and abstract (author) must use this wording.
