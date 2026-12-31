# Specification: from a hospital's folder of examinations to the audit's answers (plan item P11)

**Written 2026-12-31 (IST), before the code.** It is the text the module is built from; if the module is ever rewritten, start here.

## Why

`hospital_audit_protocol_draft.md` asks two main questions of about 100 past examinations. The onboarding kit (`scripts/onboard_site.py`)
starts from preprocessed volumes, saved model outputs and labels. A hospital has a folder of DICOM examinations and a radiologist who outlines.
Nothing connects the two. This module does, in two commands. The first also serves the silent run of stage 2: call it again and it reads only
what is new.

```
.venv-clinical/bin/python scripts/audit_studies.py run     --studies <folder> --out <audit> --prior-treatment none --diagnosis glioma
.venv-clinical/bin/python scripts/audit_studies.py compare --out <audit> --references <folder>
```

## Files to write

| File | Content |
|---|---|
| `src/neurovision/onboarding/audit.py` | All logic that needs no pipeline. Imports numpy, pandas, nibabel and project code only. Never imports `app` or pydicom |
| `scripts/audit_studies.py` | argparse command line (as `scripts/reader_kit.py`), the call into the clinical pipeline, writing of files |
| `tests/test_audit_studies.py` | Synthetic tests, CPU, each under one second, running in both `.venv` and `.venv-clinical` |

## What a finished job leaves on disk (facts, checked on a real job)

`<out>/jobs/<job_id>/` is the tool's own job store (`NVX_JOB_DIR`). For a job that got a mask (state `done`, or `refused` with stage
`gatekeeper`), with `J` the job id, which is also the case id:

| Path | Content |
|---|---|
| `clinical_prep/_brainles_tmp/atlas-correction/atlas_corrected__t1ce.nii.gz`, `atlas_corrected__t1ce__{t1,t2,flair}.nii.gz` | the four sequences registered to the atlas grid (240, 240, 155), 1 mm, **skull still on** |
| `clinical_prep/brain_mask.nii.gz` | brain mask on that grid |
| `clinical_prep/brain_mask.json` | may be absent; `sequences_without_skull` is a non-empty list if the study arrived without a skull |
| `prep/J/image.npy` | float32 `(4, D, H, W)`, the cropped frame; background is 0 |
| `prep/J/meta.json` | `bbox` (three `[start, end)` pairs into the atlas grid), `original_shape`, `cropped_shape`, `affine`, `spacing`, `has_label`, `label_voxel_counts`, ... |
| `cache/neurovision/logits/J.npy` | float16 `(3, D, H, W)`, channels **(ET, TC, WT)**, cropped frame |
| `cache/neurovision/J.npy` | uint8 class map, values 0..3, cropped frame |

Regions: WT = {1,2,3}, TC = {1,3}, ET = {3} (`neurovision.anatomy.burden.region_mask`).

## Command 1: `run`

Arguments: `--studies`, `--out`, `--prior-treatment {none,yes,unknown}` and `--diagnosis {glioma,other,unknown}` (both required, no default: the auditor must decide), `--ages` (optional CSV
with columns `study,age_years`, for exports whose age was removed), `--limit N` (stop after N new studies), `--keep-dicom` (flag),
`--accept-new-version` (flag).

1. `find_studies(folder)`: every direct sub-folder or `.zip` is one examination. Its name (without `.zip`) is the **study number** and must match
   `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`. Hidden entries are ignored, other files are an error, two entries with one number are an error, an empty
   folder is an error. Sorted by name.
2. `<out>/frozen.json` is written at the first run: code revision and modified flag (`neurovision.utils.provenance.git_revision`), SHA-256 of the
   deployed checkpoint, SHA-256 of the composed clinical config (as sorted JSON), the volume-range settings used, the UTC start time.
   A later run compares the first four. A difference stops the run with a message that names what changed, unless
   `--accept-new-version` is given; then the new state is appended to a list `changes` with its time. Reason: an audit whose program changed half
   way answers nothing.
3. For each study without `<out>/studies/<number>.json`:
   - a folder is packed into a temporary `.zip` inside `<out>` (`ZIP_STORED`, removed afterwards even on error); a `.zip` is passed as it is;
   - `clinical_jobs.create_clinical_job(settings, path, entered_age_years=..., prior_treatment=..., diagnosis=...)`, then
     `clinical_jobs.run_clinical_job(settings, job.job_id)`, which is synchronous and never raises for a job-level outcome;
   - `<out>/studies/<number>.json` gets the record (below), written to a temporary name and renamed, so a killed run never leaves half a record;
   - `<out>/for_reader/<number>/{t1,t1ce,t2,flair}.nii.gz`: the four registered volumes with the skull, for studies that got a mask (an outline of any other could not be compared). The radiologist outlines on these: all four are aligned, and
     tumour that the tool's brain mask would cut away is still visible;
   - unless `--keep-dicom`: delete the job's own copies `raw_dicom/`, `ingest/`, `clinical_prep/_brainles_tmp/` and `clinical_prep/intermediate/` (after the copy
     for the reader). Never touch the `--studies` folder.
   - an exception in one study is logged by type, recorded as `state = "failed"`, and the next study is read. `KeyboardInterrupt` is not caught.
4. After every study `<out>/studies.csv` is rewritten from all records, sorted by study number.

`NVX_JOB_DIR` must be set to `<out>/jobs` (absolute) and the environment's `bin` folder must be on `PATH` before anything from `app.backend` is
imported; `scripts/run_clinical_study.py::run_study` shows both, and why.

**The record.** `study, state, decision, stopped_at, reasons, job_id, seconds, age_known, slice_mm_t1, slice_mm_t1ce, slice_mm_t2, slice_mm_flair,
arrived_without_skull, vol_{WT,TC,ET}_ml, range_lo_{WT,TC,ET}_ml, range_hi_{WT,TC,ET}_ml, has_mask, code_revision, finished_utc`.

- `decision`: from `job.gatekeeper_decision["decision"]`, or null. `stopped_at`: `job.stage` for a job that is not done, else null.
- `reasons` is a list of short texts **without any identifier**. Gate: `"<signal>: <message>"` of every verdict that is not `proceed`. Input QC: the messages of the
  findings with severity `refuse`. Stage `ingest`: `"the files belong to more than one patient or day"` when
  `job.ingest_result["identity"]["conflict"]` is set (its own text can hold patient IDs), otherwise `job.error`. State `failed`: `"the program failed"` and
  nothing else. Never copy `patient_id`, `study_date`, `study_uid` or a series description.
- `slice_mm_<role>`: the largest of the three voxel edges in the finding `spacing_range` (`detail["spacing_mm"][role]`) of `job.input_qc_pre`.
- Volumes: voxels of the class map times the voxel volume from `meta.json`.
- Ranges: `neurovision.reporting.clinical_block.volume_ranges` with `clinical.volume_interval.{fits, level, fit}` of the composed config, **whether
  or not the tool prints them yet** (`enabled` is ignored on purpose). Null when the fits were made for another checkpoint, as in
  `clinical_jobs._fits_match_this_setup`.

## Command 2: `compare`

Arguments: `--out`, `--references` (files `<number>.nii.gz` or `<number>.nii`), `--second-references` (optional, a second reader on some of the
same studies), `--site-name` (default `site`).

1. Every reference must belong to a record with a mask. A reference with no such record is an error. A record with a mask but no reference is
   counted and listed as "not outlined", never silently dropped. **All problems of all files are collected and reported in one error.**
2. `read_reference(path, grid_path)`: loads the outline and `for_reader/<number>/t1ce.nii.gz`. If the axis directions differ but the grid is the same,
   it is turned (`nibabel.orientations`). After that the shape must be equal and every corner of the grid must agree within 0.1 mm, else the
   outline "was not drawn on the images in for_reader". Values must be whole numbers in {0,1,2,3,4}; 4 means 3 (the old BraTS code) and may not
   occur together with 3. An outline without any tumour is an error (an unfinished file). Returns uint8 `(240, 240, 155)`.
3. Per study: Dice for WT, TC, ET (1.0 if both are empty) on the **full** grid, so tumour outside the tool's image counts as missed; reference volumes;
   ratio tool / reference (null if the reference region is empty); `inside_range_{R}`; share of the reference whole tumour outside the brain mask;
   `usable` = Dice of WT and of TC at least 0.7; `accepted` = state `done`; `outcome` in {`usable and accepted`, `silent failure`, `usable but refused`,
   `unusable and refused`}.
4. **Folder for the onboarding kit**, all studies with a mask and a reference: `<out>/site/prep/<number>/{image.npy, label.npy, meta.json}`,
   `<out>/site/eval/logits/<number>.npy`, `<out>/site/eval/per_case_metrics.csv` (`case_id, dice_WT, dice_TC, dice_ET`). The frame is the smallest box holding both the
   job's `bbox` and the reference tumour. What is added is padded: image with 0, logits with -20 (the program saw no brain there, so it draws nothing at
   any threshold). Without this, tumour cut away with the skull would vanish from the reference too, and the audit would look better than it is.
   `meta.json` is copied with `case_id`, `bbox`, `cropped_shape`, `has_label` and `label_voxel_counts` updated (format: `neurovision.data.preprocessing.preprocess_case`).
   The folder must load with `neurovision.onboarding.site_cohort.load_site_cohort`.
5. `<out>/comparison.csv`, `<out>/audit_summary.json`, `<out>/audit_report.md`; the last lines of the log give the finished `onboard_site.py` command.

**The two questions** (rule of the protocol draft): `judge_share(k, n, allowed=0.10)` with the exact 95% interval
(`neurovision.uncertainty.volume_interval.clopper_pearson`): `"yes"` if its upper end is at most `allowed`, `"no"` if its lower end is above it, else
`"not decided"`; `n = 0` gives `"not decided"` with a null interval.

1. *The range holds:* `k` = accepted studies whose reference WT volume lies outside the range (the same for TC and ET, marked as description).
2. *Few silent failures:* `k` = accepted studies that are not usable.

Described without a verdict: refusals by stage and reason; how many refused-by-the-gate studies were usable; median and quartiles of Dice and of the volume ratio;
the two questions by thickest slice (up to 3 mm, above 3 mm); studies with more than 10% of the tumour outside the brain mask; with a second reader,
on the studies both outlined: median absolute WT volume difference between the readers and between the tool and the first reader, both in percent of the first reader.

`audit_report.md` is one page in plain words, starts with the two answers as a table, names the program version from `frozen.json`, says how many
examinations were read, refused, failed, outlined and not outlined, and ends with "Research use only. This is not a clinical validation."

## Rules

- Nothing in `studies.csv`, `studies/`, `comparison.csv`, `audit_summary.json`, `audit_report.md`, `for_reader/` or the log carries a patient name, ID, date or UID. `jobs/`
  does, and the report says so in one line.
- JSON is written without NaN (`null` instead), times in UTC with the word `utc` in the key.
- Type hints, short Google docstrings, `logging` in the library; ruff and black (line length 100) clean. No new dependency.

## Tests that must exist

`find_studies` (folders and zips, bad name, duplicate, stray file, empty); a run of three fake studies (done, refused at ingest with a conflict whose text holds an ID,
failing pipeline) with `clinical_jobs.create_clinical_job` / `run_clinical_job` replaced: three records, the ID in none of the written files, a second call reads nothing
again, a new folder is then read alone; the DICOM copies are gone and the source folder is untouched, and with `--keep-dicom` they are still there; a changed
checkpoint hash stops the run and names it, `--accept-new-version` records it; `read_reference` (same grid, flipped axes give the same array, shifted grid refused, label 4,
labels 3 and 4 together refused, empty refused, half values refused); hand-computed Dice, volumes and share outside the brain; tumour outside the image counts as missed and the
padded site folder loads with `load_site_cohort` and gives the miss rate computed by hand; `judge_share` at (4, 100) yes, (5, 100) not decided, (16, 100) not decided, (17, 100) no, (0, 0);
the four outcomes; all reference problems reported in one error; the report names both answers and the closing sentence.
