# Internal review, round 1 repeated (W5.6) — 2026-12-03

Reviewer: Claude (Opus 5.5), simulated IEEE JBHI peer review (`paper-review` skill) of the condensed
main text (`paper/main.pdf`, 8 pages, from `paper/main_text/`) with the supplement
(`paper/supplement.pdf`, 34 pages: the former long sections and Appendices A–D). Round 1
(`review_round1_2026-12-01.md`) ran before the Introduction and abstract existed; this repeats it on
the complete draft. Round 2 (MasterPlan 2027-03) runs after the lockbox result lands.

Number audit at the time of review: **0 mismatches** in every main-text registry
(`number_registry/main_*.yaml`, 70 entries carried over from the long-form registries) and in every
supplement registry; the numbers the script cannot express were checked by hand
(`number_registry/untraceable.md` §C).

## Overall

- **Recommendation:** Major revision (driven by M5 below, which is blocked on data, not on writing).
- **Score:** 7/10 (round 1: 6/10).
- **Summary:** A careful, pre-registered audit of a conformal miss-rate bound and a refusal gate
  under three kinds of change, on three models. The draft now states its contributions at the
  strength of its evidence and fits the JBHI page budget. What keeps it at major revision is that
  both external cohorts were examined during development, and that the contribution is a
  measurement, which a JBHI reviewer may find incremental beside the 2026 preprints.

## Scores

| Dimension | Score | Note |
|---|---|---|
| Originality | 6 | Empirical: a taxonomy of change measured on one wrapper and three models, plus site cost. No new method, stated plainly |
| Methodology | 8 | Registered rules, Holm families, interval verdicts, inconclusive never read as a hold, nnU-Net as co-primary |
| Results | 7 | Negative results in the main text; strong on PED, thin on SSA (n = 60), no unseen cohort yet |
| Writing | 8 | Condensed text reads cleanly; claim IDs gone from the main text; every number traced |

## Major

| # | Dim. | Issue | Action | Owner / status |
|---|---|---|---|---|
| R1 | Originality | The contribution is a measurement. Shahid (per-site CRC failure), Adhikary et al. (local re-certification cost) and Liu et al. (certified selective risk) cover neighbouring ground, all as 2026 preprints. | Keep the novelty statement as written (Intro last paragraph, Related work last paragraph): three kinds of change separated on one wrapper and three models, the label-definition floor, and the site cost. No "first" claim. The cover letter must say the same. | Author defends it at the W8.3 explain-back; cover letter drafted for JBHI |
| R2 | Results | No cohort unseen during development (round 1 M5, carried). | W3.1 lockbox: protocol and tools ready; blocked on the TCIA download. Main text states it (Limitations 1, abstract "both examined during development"). | Author (download), then Claude |
| R3 | Results | Shifted-cohort, gate and ladder results rest on one checkpoint per model. | Stated (Limitations 3). No training allowed (MasterPlan §B3 rule 8); nnU-Net and the baseline act as the model-variation check. | Accepted limitation |

## Minor

| # | Issue | Status |
|---|---|---|
| m1 | Abstract was 252 words. | **Fixed:** 240 words; "held on BraTS test" clause dropped (it is in the Results). |
| m2 | "Data use and ethics" printed as an empty heading. | **Fixed:** one supported sentence (public releases, no new patient data, not for clinical use); dataset terms stay `TODO(author)` in a comment. |
| m3 | Methods said Amendment 3 was "registered before the main run"; the record shows a cut made before the main run in the protocol's registered order. | **Fixed** wording. |
| m4 | Author affiliation, conflict-of-interest and acknowledgment text are author placeholders. | Author. |
| m5 | The gate-outcome figure did not fit the 8-page budget (9 pages with it, $250 over-length charge). | Moved to the supplement (S-IV, with its caption); the gate numbers stay in the main-text paragraph. |
| m6 | Claim identifiers such as "(C34)" (round 1 M1). | **Main text: none.** Supplement keeps them by design; its preface says they refer to the claims record archived with the code. |
| m7 | Main-text Methods compress the decision rules. | Each subsection points to supplement S-III, which keeps every rule in full. Acceptable for JBHI. |
| m8 | Figures 1–3 printed at 0.7 of the text width. | Legible on screen at 100%; author to confirm at print size. |
| m9 | References listed every BraTS author (50+ names). | **Fixed:** IEEEtran control entry, 6 authors then "et al." (`paper/IEEEcontrol.bib`); this alone took the main text from 9 to 8 pages. |

## Round-1 items, final state

M1 main text done (m6); M2 done 2026-12-03; M3 done (contribution list in the Introduction); M4 done
2026-12-03; M5 open (R2); M6 done (8 pages + supplement); M7 done (note 77, C41; Limitations 3); M8
done (Limitations 4). Minors m1–m8 of round 1: done or author-owned as listed there.

## What is strong

Verdicts never read "inconclusive" as "holds"; the architecture claim is withdrawn, not defended; the
negative results (thick slices, OOD score, PED floor, gate under shift) are in the main text; every
number traces to a tracked file.
