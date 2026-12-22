# Mock referee report, IEEE JBHI — 11 Dec 2026

Reviewer: Claude (Opus 5.5), acting as a hostile JBHI referee on the condensed main text
(`paper/main.tex` + `paper/main_text/`) with the supplement. Asked for by Amish on 11 Dec 2026.

**Conflict, stated first.** The same AI system helped draft this paper and wrote rounds 1 and 1b.
This is not an independent review. A human reader is still needed.

**Results pending.** The W3.1 lockbox (34 BraTS-Africa cases) has not been evaluated. Nothing here
read, ran or looked at any lockbox output. Every point below is about the draft as it stands.

## Verdict

**Major revision, with a real chance of reject on significance.** The methods are careful and honest
(registered rules, Holm families, interval verdicts, inconclusive never read as a hold, negative
results in the main text). A JBHI referee will not doubt the bookkeeping. The risk is that they
doubt the *point*: no new method, cohorts seen during development, and a headline failure (PED
tumour core) that a sceptic can call predictable.

| Dimension | Score | One line |
|---|---|---|
| Originality | 5 | A measurement study; Shahid 2026 and Adhikary et al. 2026 cover neighbouring ground |
| Methodology | 7 | Rigorous rules; one calibration draw and one checkpoint per model under shift |
| Results | 6 | Strong on PED, thin on SSA (n = 60, many inconclusive), no unseen cohort |
| Writing | 8 | Clear, numbers traced, claims at the strength of the evidence |

## The three points most likely to sink it

**1. No unseen cohort, and the registered lockbox cannot fully fix that.** Both external cohorts were
examined during development (the paper says so). The lockbox is 34 further BraTS-Africa cases, the
same population as SSA-60 (preregistration_lockbox.md). It can test whether the SSA readings
replicate. It cannot test the PED or label-definition results, which carry the headline. With SSA at
n = 60 already giving inconclusive WT cells, n = 34 will likely give more inconclusive cells.
A referee will still write "no independent external validation".
*Fixed in text:* Limitations 1 (main text and supplement) now says what the lockbox can and cannot
test. *Author decision:* whether to add a second, independent cohort (the protocol's optional
UCSF-PDGM lockbox) before submission, or submit and defend.

**2. "The label-definition failure is true by construction."** The model was never trained to call
paediatric non-enhancing tumour "core", PED TC equals PED WT (median TC/WT 1.00), so a threshold on
TC probabilities cannot reach it. A referee can call the largest result a label-mapping artefact
rather than a finding about conformal methods, and ask why the authors mapped PED to the adult
regions at all. Paired with "we introduce no new method", this reads as incremental.
*Suggested (not done, it is framing the author must own):* present PED TC explicitly as a positive
control for label mismatch: the one cell where the theory says no threshold can work, used to show
the floor diagnostic catches it. Lead the significance argument with what is not obvious: the site
cost (5 / 15–20 / 25–40 cases), the one-sided blind spot under thick slices and at α = 0.05
(masks 2.2× the tumour), and the gate seeing masks but not cohorts. The pending four-label
decomposition is the analysis that would turn "consistent with a label mismatch" into evidence.

**3. What a frozen "VIOLATED" verdict means, statistically.** CRC promises E[L] ≤ α averaged over
calibration draws. The frozen cells hold one threshold fixed and bootstrap the test cases. A
conformal referee will say a single-draw violation is not a refutation of a marginal guarantee, and
ask how much of the SSA TC excess (0.171–0.182 vs 0.10) the calibration draw at n = 187 could
explain. Add to that: one checkpoint per model under shift, checkpoints selected on the calibration
split, and synthetic corruptions.
*Fixed in text:* Methods (main text and supplement) now says the interval holds the threshold fixed,
so a frozen verdict is about the threshold a site would deploy, and only the in-distribution
re-splits vary the calibration draw. *Not done (would be a new analysis, author's call):* resample the
validation set, refit the threshold, and report the spread of shifted-cohort risk. It runs on saved
logits on the Mac, no GPU.

## Other points a referee will raise

| # | Point | Status |
|---|---|---|
| m1 | Intro contribution 6 gave the favourable E2 denominator only (18 of 20); Results give the sensitivity (18 of 35, inconclusive). | **Fixed:** intro (main and supplement) now gives both. |
| m2 | Abstract said the miss rate "rose with severity" for four kinds; on tumour core Rician (nnU-Net) and motion (dual encoder) were not graded, and bias and gamma ran on two models. | **Fixed:** abstract now says "whole-tumour miss rate", which is true for every model measured. 241 words. |
| m3 | No precision-side bound: the paper shows the miss-rate bound is blind to over-segmentation but offers nothing for it. Expect "why not a two-sided or Dice-based risk?" | **Answered 2026-12-22:** built and run as an exploratory analysis (note 83, C46). In the main Results, the Discussion and supplement Section S-IV. |
| m4 | "Usable" = Dice ≥ 0.7 on WT and TC is a convention; gate quantiles (2 %, 10 %) are arbitrary. | Disclosed (Limitations 5). |
| m5 | No clinician co-author; JBHI likes clinical framing. | Disclosed (Limitations 7). |
| m6 | Author placeholders: affiliation and e-mail, conflict of interest, acknowledgment, dataset terms. | Author. |
| m7 | Page count: a 9th page costs an over-length charge. | **Checked:** rebuilt with TeX Live 2023 in the cloud after all edits: main text 8 pages, 0 overfull boxes, 0 undefined references; supplement 34 pages (only the pre-existing small-caps italic font warnings). |

## What a referee will like

Verdicts that never read inconclusive as a hold; the architecture claim withdrawn, not defended;
negative results in the main text; nnU-Net as co-primary; every number traced to a tracked file
(number audit after these edits: 0 mismatches in the edited sections).

## Changes in this PR

Writing only. No number, table, figure or result changed.

1. `main.tex` abstract: ladder sentence scoped to whole tumour (m2).
2. `main_text/01_introduction.tex`, `sections/01_introduction.tex`: E2 sensitivity added (m1).
3. `main_text/04_methods.tex`, `sections/04_methods.tex`: what a frozen verdict tests (point 3).
4. `main_text/07_limitations.tex`, `sections/07_limitations.tex`: what the lockbox can test (point 1).

## Fixes made after Amish's "Fix papers and then merge all" (11 Dec 2026)

| Point | Change |
|---|---|
| 2. "True by construction" | Introduction contribution 4 (main text and supplement): says PED tumour core is the outcome the theory predicts and is reported as a positive control for the floor, which flags from labelled local cases a failure no threshold can repair. Setting already said the expectation was stated and tested. |
| m7 | PDFs rebuilt and checked (above). |

Number audit after all edits: 0 mismatches in every edited section.

### Point 3: an exploratory pre-check, not in the paper

To see whether the shifted-cohort violations could be a calibration-draw artefact, the CRC fit was
repeated on 2,000 bootstrap resamples of the 187 validation cases, from the saved per-case curves
in `results/conformal_v2/curves/` (dual encoder and baseline U-Net; numpy only; it reproduces the
published thresholds 0.6 and 0.725 and the SSA TC miss rate 0.171 on the full validation set). At
α = 0.10: SSA tumour core exceeded α in every resample for both models; PED whole tumour in 100%
(dual encoder) and 99% (baseline U-Net); SSA whole tumour in 83% and 33%, matching its
"inconclusive" reading. So the tumour-core and PED violations are not a calibration-draw artefact;
the SSA whole-tumour reading is genuinely unsettled.

This was run once, in a scratch folder, during the mock review, so it is **not** in the paper. To
put it there under the project's rules it needs a protocol labelled exploratory (stating that this
pre-check was seen first), a script in `scripts/` from `py-implementer`, a note in
`experiments.md` and a claim row, run on the Mac where the environment exists (the cloud session has
no torch, and installing the project's requirements needs the author's yes). Then one sentence in
Methods or Limitations answers referee point 3 directly.

### Still a risk after these fixes

- Point 1 (no unseen cohort) stands until a second independent cohort is added; the lockbox answers
  only the SSA cells.
- Point 2 remains a judgement call for the referee; the four-label PED decomposition is the analysis
  that would strengthen it.
- Author placeholders (affiliation, e-mail, conflicts, acknowledgment, dataset terms).

### Point 3, done (2026-12-22)

Run under a committed exploratory protocol (`docs/research_docs/protocols/calibration_draw_protocol.md`), for all three
models and both held-out cohorts: 27 of the 33 published whole-tumour and tumour-core violations stay violated when the
calibration cases are resampled together with the cohort. UCSF-PDGM tumour core for the dual encoder does not (0.0996
against 0.10). In the paper: main Limitations 3 and Methods, supplement Section "UCSF-PDGM" and Limitations. Note 81, C45.
Points 1 and 2 stand. m3 was answered the same day: a bound on both errors holds on BraTS on average and breaks for
tumour core on every shifted cohort (note 83, C46).
