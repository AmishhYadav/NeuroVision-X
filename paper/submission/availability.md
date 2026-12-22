# Data and code availability

For MasterPlan W5.8. Drafted 2026-11-30, rewritten 2026-12-22 by the AI assistant after the web pages named
below were read. `TODO(author)` marks what only the author can settle. Web terms can change: read them again
in the week of submission.

## Part 1. Statement in the manuscript

`paper/main.tex`, section "Data, code and ethics". It is the only copy; edit it there. It says that BraTS 2021
is free for research use with citation, that BraTS-Africa and UCSF-PDGM are released under CC BY 4.0, that no
image volumes are redistributed, that a few archived figures show single slices, where the code is, and that
the weights are not released.

TODO(author): confirm that no institutional review was needed, and add the final release DOI.

## Part 2. Datasets

| Data | Used for | Copy used | Terms found (2026-12-22) | Must cite | Integrity record |
|---|---|---|---|---|---|
| BraTS 2021 Task 1 training set, 1,251 cases | Training, validation, test | Kaggle `dschettler8845/brats-2021-task1` | Free for research use with citation. Whether this Kaggle copy is an authorised distribution was not established | Baid 2021, Menze 2015, Bakas 2017 (paper); data DOIs 10.7937/K9/TCIA.2017.KLXWJJ1Q and 10.7937/K9/TCIA.2017.GJQ7R0EF | No manifest of the raw files (W7.6). A re-download is checked byte for byte after preprocessing |
| BraTS 2023 SSA, 60 cases | External evaluation, fine-tuning, pooled training | Synapse challenge release | CC BY-NC 4.0, non-commercial use, fixed credit sentence naming syn51156910 (post-challenge terms, read 2026-12-22 on the Data Access page). The TCIA release of the same collection is CC BY 4.0 | Adewole 2023; Adewole 2025 (Radiology: AI); MedPerf (Karargyris 2023) for any BraTS dataset | `docs/data_manifests/external_sha256.txt` |
| BraTS 2023 PEDs, 99 cases | External evaluation, fine-tuning, pooled training | Synapse challenge release | Same BraTS 2023 terms. The later TCIA release of BraTS-PEDs is CC BY 4.0, DOI 10.7937/DX5C-TJ86 | Kazerooni 2023; Kazerooni 2025 (MELBA); MedPerf (Karargyris 2023) | `docs/data_manifests/external_sha256.txt` |
| BraTS-Africa, 34 held-out cases | One registered evaluation (note 78) | Kaggle copy of the TCIA collection | CC BY 4.0, DOI 10.7937/v8h6-8x67 | Adewole 2025 and the TCIA DOI | The 60 known cases match the challenge checksums; the 34 could not be compared with TCIA's own bytes |
| UCSF-PDGM, 235 patients | One registered evaluation (note 79) | Hugging Face copy of the TCIA collection | CC BY 4.0, version 5, DOI 10.7937/tcia.bdgf-8v37; institutional approval with a waiver of consent | Calabrese 2022 and the TCIA DOI | Metadata file identical to TCIA's |
| RSNA-MICCAI radiogenomic DICOM, 90 studies | Front-end measurement | Kaggle competition data, rules accepted 2026-09-26 | Rules text could not be read by script. TODO(author): save a copy of the rules page | Baid 2021 | `docs/data_manifests/rsna_w34_studies_sha256.txt`, `rsna_p12_studies_sha256.txt` |
| TCIA UPENN-GBM, 3 studies | Software demonstration; in no statistic | TCIA public API, 2026-09-18 | CC BY 4.0 | None needed in the paper | `docs/data_manifests/fixture_dicom_upenn_gbm_*_sha256.txt` |
| SRI24 atlas | Atlas space, anatomical report | NITRC, `scripts/fetch_atlas.py` | CC BY-SA as recorded earlier; the NITRC page blocked the check | Rohlfing 2010 | Not committed; a derived mesh and slice are |

## Part 3. Code, results and protocols

| Item | State |
|---|---|
| Repository | `https://github.com/AmishhYadav/NeuroVision-X`, public (checked 2026-12-22) |
| Code licence | None. Without one a reader has no stated right to reuse the code. TODO(author): Decision 2 in `release_decisions.md` |
| Snapshot | 10.5281/zenodo.24491280, tag `semester-2026`, 2026-11-24. It does not contain the held-out cohorts, the later analyses or this manuscript |
| Protocol deposits | 10.5281/zenodo.24498229 (risk-targeted gate), 24519277 (real DICOM, Amendment 1), 25076626 (held-out BraTS-Africa), 25112686 (held-out UCSF-PDGM) |
| Extended report | `paper/extended.tex` (`make -C paper extended`): full-length methods and results, 27 protocols, every per-cell table. Archived with the code, not submitted |
| Result files | `results/`. Volume-sized outputs are rebuilt from checkpoints (`docs/research_docs/reproducibility.md`) |
| Regeneration | `scripts/reproduce.sh paper` rebuilds tables, figures and the three PDFs. A fresh clone gave byte-identical tables on 2026-12-03. The failure-montage figure needs local images |
| Environment | Python 3.11; `docs/research_docs/environments/`. Fresh-clone rehearsal passed 2026-11-30 |
| Weights | Not released. Hashes: `docs/data_manifests/checkpoints.sha256` |
| Final release DOI | TODO (W7.4) |

A reader without the checkpoints can check every reported statistic against the committed per-case tables but
cannot rerun inference.

## Part 4. Open point: figures and files that show images

The patient-derived front-end files were replaced by atlas-derived ones on 2026-12-07. They remain in the git
history and in the November snapshot. Still tracked, with MRI slices in them:

- `paper/figures/fig_failure_montage.*` (not used by the paper, the supplement or the extended report)
- `results/figures/qualitative_best_median_worst.png`, `results/paper/figures/qualitative_panel.png`
- `docs/research_docs/semester_report/figures/fig_examples_deployed.png`

Per-case tables under `results/` are keyed by the datasets' case identifiers.

TODO(author): keep or remove these (Decision 1 in `release_decisions.md`). If they go, also cut the words "a few
archived figures show single slices" from the manuscript.

## Part 5. Journal rules checked (IEEE JBHI, 2026-12-22)

| Rule | Where we stand |
|---|---|
| Regular paper at most 14 pages, supplementary material included | 8 + 5 = 13 |
| Overlength charge above 8 pages: $250 a page for 9 and 10, $350 from 11 | Main text is 8. TODO(author): ask the editorial office whether supplement pages are charged; not established |
| Abstract at most 250 words, no abbreviations, footnotes, references or equations; objective, methods, results, conclusion, significance | 248 words |
| Cover letter: innovation, fit to the journal's scope, originality, not under review elsewhere | `cover_letter.md` |
| Public datasets need source and citation | Done |
| ORCID and an institutional e-mail | TODO(author) |
| Four independent reviewers suggested | TODO(author) |
| One major revision round only | Nothing to do now |
| AI-generated text, figures and code disclosed in the acknowledgment, naming the system, the sections and the level of use | Done; the author's own role is open |
| Earlier online publication | The journal's wording is strict. TODO(author): the November course report and the public extended report overlap this paper; declare both in the cover letter |
| Submission site | The IEEE Author Portal on one page, ScholarOne on another. Follow the live link |

Pages read: the JBHI author pages on embs.org and the IEEE Author Center pages on AI use and on preprints.
