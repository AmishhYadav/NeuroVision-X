# Data and code availability

Draft for MasterPlan W5.8. Machine-drafted 2026-11-30 from files in the repository. Nothing here was
checked against an outside web page. Access terms are given only as the repository records them;
`TODO(author)` marks what it does not record.

## Part 1. Statement for the manuscript

`melba.cls` defines a `\data{...}` command. `paper/main.tex` does not use it yet. The text below is
meant for it.

> **Data availability.** All imaging data are existing public, de-identified research releases; no new
> patient data were collected. The training, validation and in-distribution test cases come from the
> BraTS 2021 Task 1 training set, split once at random into 875, 187 and 189 cases; the split file is
> part of the code repository. The external cohorts are the BraTS 2023 Sub-Saharan Africa (60 cases)
> and paediatric (99 cases) challenge training releases. The real-DICOM measurement used studies from
> the RSNA-MICCAI Brain Tumor Radiogenomic Classification competition data. We do not redistribute
> these datasets; they must be obtained from their providers under their terms.
>
> **Code availability.** Source code, configurations, pre-registered protocols and the small result
> files behind the reported numbers are available at TODO(author): repository URL and release tag,
> archived at TODO(author): final release DOI. A snapshot taken before several of the analyses (tag
> `semester-2026`) is archived at doi:10.5281/zenodo.24491280. Trained model weights are not released
> (TODO(author): confirm after the decision in `release_decisions.md`).

Before using this text, resolve the redistribution point in Part 4. The sentence "We do not
redistribute these datasets" is not true of the repository as it stands.

## Part 2. Datasets, as the repository records them

| Data | Used for | Where it came from | Terms as recorded | Integrity record |
|---|---|---|---|---|
| BraTS 2021 Task 1 training set (1,251 cases) | Training, validation, test | Kaggle `dschettler8845/brats-2021-task1` (13.4 GB archive; no Synapse registration) | "Data terms forbid redistribution" (semester report 3.4; `docs/kaggle_workflow.md`; MasterPlan W7.5). TODO(author): the terms' text, their version and URL are not in the repository, and the repository does not record whether the Kaggle copy is an authorised distribution | No manifest of the raw files (MasterPlan W7.6, open). A re-download is checked by preprocessing it and comparing byte for byte with the preprocessed copy |
| BraTS 2023 SSA (BraTS-Africa), 60 cases | External evaluation; fine-tuning and pooled-training analyses | Synapse challenge release (semester report 3.4) | Covered by the same recorded no-redistribution statement. TODO(author): exact terms. A 2026-11-24 web survey (`lockbox_candidates_2026-11-24.md`) says the TCIA package of BraTS-Africa is CC BY 4.0; that is a different distribution from the one used, and the survey marks its facts as needing verification | `docs/data_manifests/external_sha256.txt` |
| BraTS 2023 PEDs, 99 cases (one duplicated pair and a second same-patient pair, notes 58 and 66) | External evaluation; fine-tuning and pooled-training analyses | Synapse challenge release (semester report 3.4) | TODO(author): exact terms | `docs/data_manifests/external_sha256.txt` |
| RSNA-MICCAI radiogenomic classification DICOM (90 studies of test-split patients) | Real-DICOM front-end measurement | Kaggle competition data; rules accepted 2026-09-26 | Competition rules. TODO(author): the rules' text on redistribution and publication is not in the repository | `docs/data_manifests/rsna_w34_studies_sha256.txt` (50 study files of the amendment) and `docs/data_manifests/rsna_p12_studies_sha256.txt` (the 40 P1.2 studies plus the pilot, hashed 2026-12-07 from the files on disk, not at download) |
| TCIA UPENN-GBM, 3 studies | Software demonstration only; enters no statistic. At least one is a confirmed training-set patient | TCIA public REST API, fetched 2026-09-18 | CC BY 4.0 | `docs/data_manifests/fixture_dicom_upenn_gbm_*_sha256.txt` |
| SRI24 atlas | Atlas space and anatomical report | NITRC, downloaded by `scripts/fetch_atlas.py` | CC BY-SA | The atlas volumes are not committed; a surface mesh derived from the template is (Part 4) |

Citations required by each provider: TODO(author). The manuscript's reference list is being checked
separately.

## Part 3. Code, results and protocols

| Item | State recorded in the repository |
|---|---|
| Repository | `https://github.com/AmishhYadav/NeuroVision-X` (`CITATION.cff`). TODO(author): confirm it is public and is the address to publish |
| Code licence | None chosen (`CITATION.cff`, model card, MasterPlan W7.4 open). Without a licence, readers have no stated right to reuse the code |
| Snapshot DOI | 10.5281/zenodo.24491280: tag `semester-2026` (commit `894a607`), deposited 2026-11-24. It is a snapshot of that tag only. It does not contain later analyses, results or this manuscript. TODO(author): confirm that the record's files are openly accessible |
| Protocol-only deposits | 10.5281/zenodo.24498229 (risk-targeted gate, release `w2.4-prereg`); 10.5281/zenodo.24519277 (real-DICOM Amendment 1, release `w3.4-prereg`) |
| Final release DOI | TODO (MasterPlan W7.4) |
| Result files | `results/` mirrors the small result files; volume-sized outputs (logits, predictions) are not included and are rebuilt from checkpoints (`docs/research_docs/reproducibility.md`) |
| Regeneration | `scripts/reproduce.sh paper` rebuilds the paper's tables and figures. On 2026-11-30 the board records figures regenerated and an empty table diff on a clean clone on one toolchain; the PDF step needs TeX; the item is still partly open (W7.1). The failure-montage figure needs local image data and saved logits, so a clean clone cannot rebuild it |
| Environment | Python 3.11; package snapshots in `docs/research_docs/environments/` (taken 2026-11-24). The fresh-clone environment rehearsal (W7.2) is open |
| Model weights | Not released. Checkpoint hashes: `docs/data_manifests/checkpoints.sha256`; the files are in a private Kaggle dataset. The first capacity-control checkpoint was lost |

A reader without the checkpoints can check reported statistics against the committed per-case tables
but cannot rerun inference with the trained models.

## Part 4. Open point: image-derived files are in the repository

The semester report states that no image or label is published with the report or the code. The
repository's tracked files do not match that statement:

- `app/frontend/public/hero/hero-image.bin` and `hero-label.bin`: a T1ce axial slice and its label,
  with `hero-meta.json` naming `BraTS2021_00000`.
- `app/frontend/public/twin/`: surface meshes of a brain and its reference tumour, with
  `twin-meta.json` naming `BraTS2021_00000`.
- `app/frontend/public/hero/hero-points-*`: points whose metadata names the reference label of the
  same case.
- `app/frontend/public/hero/sri24-cortex-*`: a mesh derived from the SRI24 template (CC BY-SA).
- `paper/figures/fig_failure_montage.*` and the semester report's example figure: MRI slices with
  reference and predicted masks from the BraTS 2021, SSA and PED cohorts.
- `results/`: per-case tables keyed by the datasets' case identifiers.

TODO(author): decide, against each dataset's terms, which of these may be distributed, and check
whether the `semester-2026` snapshot already contains them. Figures in a publication may be treated
differently from data files; the repository records no terms text that settles either.
