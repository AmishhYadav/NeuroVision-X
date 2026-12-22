<!--
Draft cover letter, MasterPlan W5.8. Machine-drafted 2026-11-30, rewritten for IEEE JBHI 2026-12-03 and again
2026-12-22 (held-out cohorts, new supplement, journal rules read that day: availability.md Part 5).
Not approved, not signed, not sent. Every [AUTHOR: ...] marker is for the author.
Result sentences follow claims_and_evidence.md rows C34, C14, C36, C39, C42, C43, C45, C46, C37, C25.
-->

[AUTHOR: date]

To the Editor-in-Chief,
IEEE Journal of Biomedical and Health Informatics

Dear Editor,

I submit the manuscript "Where a conformal guarantee breaks: acquisition, population and label-definition change
around a brain-tumour segmentation model" as a regular paper. The main text is 8 pages and the supplementary
material 5, within the journal's limit of 14.

A conformal bound promises that a segmentation model misses no more than a chosen fraction of the tumour, on
condition that new patients resemble the calibration patients. A hospital adopting such a model cannot take that
condition for granted. The manuscript measures where the promise breaks, separately for a change of scanner, of
population and of what the reference label means, and what local data restores it.

**What is new.** Recent preprints have shown conformal bounds failing between hospitals or organs. This study
separates the three kinds of change with one wrapper and three models, including nnU-Net, and measures the number
of local labelled cases a site needs. It proposes no new conformal method.

**Main results.**

- On data like the calibration set, the bound held in 50 of 54 cells.
- On an adult sub-Saharan African and a paediatric cohort it was violated in 7 of 12 whole-tumour and tumour-core
  cells for every model. The strongest model changed the size of the violations, not their number.
- Two further cohorts were each evaluated once under a protocol deposited beforehand. On 34 held-out BraTS-Africa
  cases tumour core was violated for all three models. On 235 patients from a hospital that contributed to
  training, one of six primary cells was violated, narrowly, and that reading does not survive resampling of the
  calibration set.
- Where the paediatric label is defined differently, no threshold restored the bound at any number of local cases.
  For whole tumour, about 5 to 40 local cases did.
- A miss-rate bound cannot see tumour drawn where there is none. An exploratory bound on both errors held on
  average in distribution and failed for tumour core in every shifted cohort.

**Fit to the journal.** The paper concerns the safe use of learned models on clinical images. It gives a site a
concrete order of work: confirm the label definitions, recalibrate on local cases, check the size of the mask.

**Limits.** This is a research prototype by a single author without a clinical co-author, not evaluated with
clinicians. The external cohorts are small, and no paediatric cohort was held out. The rules of the confirmatory
analyses were written before their runs, several after related results were known, and only the later ones were
deposited externally first; the supplement lists each protocol with its deviations.

**Statements.**

- [AUTHOR: confirm.] The manuscript is original, has not been published and is not under consideration elsewhere.
- [AUTHOR: confirm.] Related material is public: a course report of November 2026 and, in the code repository, an
  extended report with the full-length methods and tables. [AUTHOR: name any preprint.]
- [AUTHOR: funding. Conflicts of interest.]
- The study used public, de-identified data and collected no new patient data. [AUTHOR: confirm that your
  institution required no review.]
- An AI assistant drafted the text and wrote most of the code. The acknowledgment names the system and the extent
  of its use.
- Data sources, code address and the reason the weights are not released are in the manuscript. [AUTHOR: final
  release DOI.]

**Suggested reviewers.** [AUTHOR: four independent reviewers with e-mail and affiliation, no recent co-authors or
colleagues. Useful fields: conformal prediction in imaging, brain-tumour segmentation, failure detection.]

Sincerely,

[AUTHOR: name, signature]
[AUTHOR: affiliation]
[AUTHOR: corresponding email]
[AUTHOR: ORCID, if used]
