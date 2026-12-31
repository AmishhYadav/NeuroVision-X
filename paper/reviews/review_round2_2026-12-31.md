# Internal review, round 2 — 31 Dec 2026

Reviewer: Claude (Opus 5.6), with the `paper-review` skill, on `paper/main.tex` + `paper/main_text/`
and the supplement, calibrated to IEEE JBHI.

**Conflict, stated first.** The same assistant drafted this paper and ran most of its analyses. This is
not an independent review. A human reader is still needed (W5.7).

**State reviewed.** Main text 8 pages, supplement 6. Since round 1b the paper gained two held-out cohorts,
the bound on both errors, the volume interval, scans after surgery, and what a site can do without labels.

## Verdict

**Major revision, for structure rather than for evidence.** The results answer the question. A reader could
not find the answer in one place, and one of the strongest results stood only in the Discussion.

| Dimension | Before | After the fixes | One line |
|---|---|---|---|
| Originality | 6 | 7 | Kinds of change side by side, with the price of each repair; neighbouring preprints are named |
| Methodology | 8 | 8 | Rules fixed in advance for the core; exploratory parts labelled |
| Results | 7 | 8 | Five cohorts and a treated one; small cohorts stay a limit |
| Writing | 6 | 8 | See the major points |

## Major points

1. **No table answers the title.** Six contribution items repeated the results in prose. → **Fixed.** Table I: per kind of
   change, cells violated, measured over promised miss rate, and how many the halved level repairs. Generated from the
   result files (`scripts/paper_tables.py`, `kinds`). The list became two short paragraphs.
2. **The result after surgery first appeared in the Discussion.** → **Fixed.** Own Results subsection; the cohort is in the
   Setting; the Discussion only interprets it.
3. **"Check it on a few outlined cases" had no number.** A site cannot follow that. → **Fixed by a new analysis** (note 90,
   C54, protocol before script): ten cases expose a changed label in at least 99% of draws; used to refit they give
   a working threshold in 23 of 60 cells. The paper also says what a few cases cannot do: confirm.
4. **The front end is measured, its brain mask is not.** The volume work found tumour cut away before the model sees it. →
   **Open** until note 88. Following it up showed why: the DICOM studies had no skull, so the tool had stripped bare
   brains. The paper says so now; 116 examinations with the whole head are being measured.

## Minor points

- Why is the dual encoder deployed if nnU-Net is stronger? → Fixed in the Setting: false tumour cores.
- Where do the three levels come from? → Fixed in the Methods: a range of strictness, none is a clinical standard.
- The half level was called sufficient for a site, without its failure after surgery. → Fixed: 2 of 18 cells, in the text and in Table I.
- Related work spent space on what every reader of this journal knows. → Shortened; five references went.
- The Discussion repeated numbers of the Results. → Shortened.

## What a human reviewer will still say

- **No clinician has seen the output.** True, stated in the limitations. Only the author can change it.
- **The label result is predictable.** It is presented as a positive control for the floor, and since round 1b its cause is
  shown tissue by tissue.
- **One checkpoint per model under change.** True, stated.
- **The practical advice was found on cohorts already read.** True, stated. The sealed Warsaw cohort asks the same
  question in advance (question A5); it needs the author's deposit first.

## Checks behind this round

Every number in the main text, supplement and extended report was recomputed from its result file by
`scripts/audit_report_numbers.py`: 0 mismatches. Abstract 248 words (limit 250). Main 8 pages, supplement 6 (limit 14
together).
