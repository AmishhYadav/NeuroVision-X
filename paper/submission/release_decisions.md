# Release decisions (MasterPlan W7.4)

Draft for the author, 2026-11-30. These are choices only the author can make. No `LICENSE` file has
been created and nothing has been published. The recommendations are not legal advice. Where a data
provider's terms matter, the repository records only a summary of them, so reading the terms comes
before any decision.

## Order

1. Read and save the data terms (Decision 0).
2. Deal with image-derived files already in the repository (Decision 1).
3. Choose the code licence (Decision 2).
4. Decide on weights (Decision 3).
5. Mint the release DOI (Decision 4).

## Decision 0: what do the data terms say?

**Recorded.** BraTS data terms forbid redistribution (semester report 3.4, `docs/kaggle_workflow.md`,
MasterPlan W7.5). The RSNA-MICCAI DICOM is Kaggle competition data, rules accepted 2026-09-26.
UPENN-GBM fixtures are CC BY 4.0. SRI24 is CC BY-SA. All seven Kaggle datasets holding project data
were confirmed private on 2026-11-30 (W7.5).

**Found 2026-12-22** (`availability.md` Part 2): BraTS 2021 is free for research use with citation. The TCIA
releases of BraTS-Africa, BraTS-PEDs and UCSF-PDGM are CC BY 4.0. The BraTS 2023 copies we used (SSA, PED) are
CC BY-NC 4.0 under the post-challenge terms, with a fixed credit sentence now in the manuscript. The Kaggle rules
could not be read by script.

**Unknown.** The Kaggle text; whether any of
the terms says anything about trained weights, figures that show images, or derived files such as meshes
and per-case tables; whether the Kaggle copy of BraTS 2021 that was used is an authorised
distribution; whether the college has its own intellectual-property rule for student work.

**Recommendation.** Save a dated copy of each set of terms under `docs/`, quote the clauses that bear
on weights and figures, and ask the provider in writing where they are silent. Ask the supervisor
about institutional ownership.

## Decision 1: image-derived files already tracked

**Recorded.** The repository tracks `app/frontend/public/hero/` (an image slice, its label and label
points naming `BraTS2021_00000`), `app/frontend/public/twin/` (brain and tumour surfaces from the same
case), an SRI24-derived mesh, MRI figure panels (`paper/figures/fig_failure_montage.*` and the semester
report's example figure) and per-case result tables under `results/`. The semester report says no image
or label is published with the report or the code, which does not match these files. The Kaggle
notebooks clone the repository by a plain HTTPS address.

**Unknown.** (The repository is public, checked 2026-12-22.) Whether the `semester-2026` Zenodo snapshot contains
these files (they should be checked in the record itself) and whether its files are open; what the
terms permit.

**Options.**

| Option | Effect | Cost |
|---|---|---|
| a. Keep, if the terms permit | Demo and figures stay as they are | Needs a clause or a written permission, and the attribution it requires |
| b. Replace patient-derived front-end assets with atlas-derived ones (CC BY-SA, with attribution) or synthetic ones | Removes the clearest case of redistributed image and label data | Code and asset change under the tool freeze; it is a licensing fix |
| c. Also remove the files from git history and ask Zenodo about the deposited snapshot | Fullest correction | Rewrites commit hashes that the protocols and notes cite, and a published deposit cannot simply be edited |

**Recommendation.** Check the Zenodo record and the repository's visibility first. Unless the terms
clearly permit it, do (b) before any release, and correct the sentence in the next version of the
report and paper. Do not rewrite history without deciding what happens to the cited hashes. For the
publication figure, get the clause or the permission that covers showing case images.

**Done 2026-12-07 (option b, current tree only):** the landing slice is now the SRI24 atlas with a
synthetic lesion (`scripts/build_hero_slice.py`, CC BY-SA attribution in its meta and caption); the
unused `hero-points-*` files and the whole `public/twin/` folder (BraTS2021_00000 brain shell and
tumour meshes; only a fallback used the brain shell) are deleted; captions say "not a patient".
Still open: the files remain in git history and in the `semester-2026` Zenodo snapshot (option c, the
author's call), the paper's MRI figure panels (`fig_failure_montage`) and the semester report figure.

## Decision 2: code licence

**Recorded.** No licence has been chosen (`CITATION.cff`, model card). The repository depends on
third-party libraries, and the front-end lock file lists packages under MIT, Apache-2.0, OFL-1.1, ISC,
BSD-3-Clause and MPL-2.0 licences (first 150 entries read). `paper/TEMPLATE.md` records that the MELBA
class file has no stated licence.

**Unknown.** The licences of the Python dependencies, of HD-BET and its model parameters, of the
registration and preprocessing front end and of nnU-Net were not read for this draft. Whether any
source file was adapted from other code. Whether the institution or a funder constrains the choice.
How AI-written code affects the author's rights under the applicable law and the assistant's terms.

**Options.**

| Option | Good for | Watch |
|---|---|---|
| Apache-2.0 | Reuse with an explicit patent grant and a notice of changes | Slightly more paperwork |
| MIT | Shortest permissive licence | No explicit patent grant |
| GPL-3.0 | Keeps derivatives open | Limits reuse by others |
| None | Nothing to decide | Readers may not reuse the code, which works against the availability statement |

**Dependency licence check, done 2026-12-07** (installed-package metadata in `.venv`, `.venv-analysis`,
`.venv-clinical`; `app/frontend/package-lock.json`, all 202 entries):

- Python: everything is MIT / BSD / Apache-2.0 / PSF / MPL-2.0 / ISC, except
  `connected-components-3d` (LGPL-3.0-or-later; imported, not modified, which LGPL permits under any
  licence), `text-unidecode` (Artistic or GPL, a transitive dependency; the Artistic option is
  permissive) and `dcm2niix` (a separate binary that is run, not linked; several authors, mostly BSD).
- **`brainles_hd_bet` 0.0.11 is ambiguous:** its package metadata says AGPL-3.0, while the `LICENSE`
  file shipped in the same wheel is Apache-2.0. The clinical front end uses it through
  `brainles-preprocessing` (Apache-2.0). Upstream `hd_bet` 2.0.1 is Apache-2.0. If AGPL applies, a
  distributed or network-served program that includes it must offer its full source under AGPL, which
  this public repository already does in practice, but the licence label would have to say so. Action:
  read the licence on the brainles-hd-bet source repository and, if still contradictory, ask its
  maintainers which one governs. The HD-BET model weights' licence was not found in the wheel; check it
  at the same time.
- Front end: MIT 137, Apache-2.0 28, MPL-2.0 24 (all `lightningcss`, a build-time tool, not shipped),
  ISC 7, BSD-3-Clause 2, OFL-1.1 2 (the Atkinson Hyperlegible fonts, which are shipped in the built
  site, so the OFL notice must travel with them), 0BSD 1, unknown 1 (`webgl-constants`, transitive).
- Nothing found blocks Apache-2.0 for our own code, apart from the HD-BET question above.

**Recommendation.** Apache-2.0 for the code, subject to a dependency licence check and the supervisor's
answer. Say in the README that the licence covers code only: not the datasets, not the SRI24 atlas or
its derivatives (CC BY-SA), not the journal's class file, and not model weights. Keep the
research-only, not-for-clinical-use statement in the README and model card; it is a statement of
intended use, and adding it to a standard licence as a condition would change the licence.

## Decision 3: publish model weights?

**Recorded.** Weights are not released until the data terms have been checked (semester report 3.4,
model card, W7.4). Checkpoints are in a private Kaggle dataset, with hashes in
`docs/data_manifests/checkpoints.sha256` (15 files, including a quality-control model, fine-tuned
and pooled-training models and an nnU-Net model). The fine-tuned and pooled models were trained partly
on SSA and PED cases. The model card records measured failures: paediatric silent-failure rate 49.5%,
and nnU-Net beating the deployed model.

**Unknown.** Whether any of the three data terms allows distributing weights trained on the data;
whether they require a particular citation, licence or non-commercial condition on weights; whether
weights could leak training images (no test of this was run).

**Options.**

| Option | Reproducibility | Risk |
|---|---|---|
| a. Release nothing; publish hashes, configurations and per-case results | Statistics can be checked; inference cannot be rerun | None from the data terms |
| b. Release on written confirmation, only the checkpoints behind the paper's tables, with the model card and a research-only notice | Full | Depends on the terms; a release cannot be recalled |
| c. Share on request under a data-use agreement | Partial | Needs someone to answer requests; still needs the terms to allow it |

**Recommendation.** (a) at submission. Move to (b) only with a clause or a written answer from each
provider whose data trained the checkpoint in question, and treat the fine-tuned and pooled models
separately. State the choice and the reason in the availability statement.

## Decision 4: release DOI

**Recorded.** 10.5281/zenodo.24491280 is a snapshot of tag `semester-2026` only. W7.4 requires a DOI
for code, `results/` and protocols.

**Recommendation.** After Decisions 1 to 3, tag the submission state, deposit it, and update
`CITATION.cff` (version, date, DOI, licence), the model card and the manuscript. Check first that the
deposit excludes anything Decision 1 removed. TODO(author): whether to add an ORCID.

## Also open

- Raw BraTS 2021 has no SHA-256 manifest (W7.6); write one on the next download.
- Model card checkpoint list brought in line with the hash manifest (15 files) on 2026-12-03.
- Fresh-clone environment rehearsal (W7.2) passed on 2026-11-30
  (`docs/research_docs/environments/README.md`).
