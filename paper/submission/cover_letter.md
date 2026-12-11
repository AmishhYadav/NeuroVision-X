<!--
Draft cover letter, MasterPlan W5.8. Machine-drafted 2026-11-30, rewritten for IEEE JBHI 2026-12-03
(working venue, MasterPlan W5.9). Not approved, not signed, not sent. Every [AUTHOR: ...] marker is
for the author. Re-check JBHI's current cover-letter and AI-use policy at submission.
Result sentences are held to the strength of docs/research_docs/claims_and_evidence.md rows
C34, C14, C36, C37, C21, C39, C29, C25. Re-check them against the final manuscript.
-->

[AUTHOR: date]

To the Editor-in-Chief,
IEEE Journal of Biomedical and Health Informatics

Dear Editor,

[AUTHOR: I / we] submit the manuscript "Where a conformal guarantee breaks: acquisition, population
and label-definition change around a brain-tumour segmentation model" for consideration as a regular paper in IEEE JBHI. The main text is eight pages; the full-length
methods and results, the protocol timeline and the per-cell tables are in the supplementary material.

The manuscript asks which kinds of deployment change break a safety wrapper placed around a brain
tumour segmentation model: a conformal bound on the mask's miss rate and a refusal gate. It measures
the same wrapper under a change of acquisition, a change of population and a change in what the
reference label means. The conformal analyses cover three segmentation models, including nnU-Net.
The study uses no new conformal method.

The main results are these.

- In distribution, the bound held in 50 of 54 re-split cells across three models and three tumour
  regions. The failures sat mostly in enhancing tumour at the strictest level; our explanation for
  them is exploratory.
- On the two external cohorts the bound under conformal risk control was violated in 7 of 12 whole
  tumour and tumour core cells for every model. Paediatric tumour core, where the reference label is
  defined differently, was violated at every level for every model.
- In a controlled ladder of synthetic image corruptions, the miss rate rose with severity for four of
  five corruption kinds, in specific tumour regions (two of the four kinds were run on two models
  only), and not for thick slices, where the models over-segmented and a miss-rate bound cannot see
  the error.
- A risk-targeted refusal threshold held on every feasible in-distribution cell and was violated on
  every paediatric cell; the cells for the second external cohort were inconclusive.
- A descriptive, counterfactual analysis estimates how many local labelled cases a site would need to
  restore the bound; for the frozen models, paediatric tumour core could not be restored with any
  number.

The confirmatory analyses of the main results were written down before their own numbers existed,
several of them after related results had been seen, and the later ones were deposited externally
before their runs. Supplementary Appendix A gives the full timeline, including the protocols that rest on the
author's own commit history, the amendments and the deviations. A deviation from a registered verdict
rule, found while drafting, is reported in the manuscript.

The limits matter and are stated in the manuscript. The system is a research prototype without a
clinical co-author, it was not evaluated with clinicians, and it is not for clinical use. The external
cohorts are small. The real-DICOM measurement uses patients from the test split and is not external
validation. The one cohort held out until a single registered evaluation, 34 further BraTS-Africa cases, shares the SSA population, so it replicates the SSA reading (tumour core violated for all three models) and not the paediatric results. An architecture study that preceded this
work did not survive comparison with nnU-Net and is reported only as a worked example in the supplementary material.

[AUTHOR: confirm each of the following statements, or edit it.]

- [AUTHOR: The manuscript has not been published and is not under consideration elsewhere. State any
  preprint here with its identifier, and say whether any part overlaps the course report submitted in
  November 2026.]
- [AUTHOR: funding statement.]
- [AUTHOR: conflicts of interest.]
- [AUTHOR: ethics statement. The study used public challenge data and collected no new patient data;
  confirm the wording the journal requires.]
- AI assistance was used extensively for code and drafting. [AUTHOR: attach or summarise
  `ai_assistance.md` after completing it, and check JBHI's current policy.]
- Code and data availability: see the manuscript's statement. [AUTHOR: insert the final release DOI.]

[AUTHOR: suggested reviewers or reviewers to exclude, if the journal asks.]

Sincerely,

[AUTHOR: name, signature]
[AUTHOR: affiliation]
[AUTHOR: corresponding email]
[AUTHOR: ORCID, if used]
