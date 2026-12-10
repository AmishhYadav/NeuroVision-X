# Lockbox runbook (W3.1) — the day the data lands

Protocol: `preregistrations/preregistration_lockbox.md`. Candidates and IDs:
`lockbox_candidates_2026-11-24.md`. Written 2026-12-03, before any download. Steps 1–4 may run
before registration (no model output). **Steps 6 onward only after the DOI is on the protocol's
header line.** Mac, CPU, one heavy job at a time, `.venv/bin/python`. Cohort name throughout:
`lockbox_ssa35`.

## 1. Download (author)
**Done 2026-12-10**, from a Kaggle copy because TCIA was unreachable (evidence: protocol §Cohort facts):
`kaggle datasets download pralhads/brats-ssa-2023-glioma -p data/raw/brats_ssa_lockbox`. Only the 35
candidate cases were extracted (`cases35/`; after step 3 renamed `cases34/`, with the excluded case in
`excluded/`).

## 2. Exclude our 60 and check labels (no model output)
```bash
# our 60 SSA IDs, from the frozen split file (the one used in every SSA analysis)
grep -o "BraTS-SSA-[0-9]*-[0-9]*" configs/data/splits_ssa.yaml | sort -u > outputs/lockbox_ssa35_exclude_ids.txt
wc -l outputs/lockbox_ssa35_exclude_ids.txt          # must print 60

.venv/bin/python scripts/lockbox_check.py \
    raw_dir=data/raw/brats_ssa_lockbox/cases35 \
    exclude_ids_file=outputs/lockbox_ssa35_exclude_ids.txt \
    out_dir=outputs/lockbox_check/lockbox_ssa35 \
    'label_glob="*-seg.nii"' \
    'modality_globs={t1: "*-t1n.nii", t1ce: "*-t1c.nii", t2: "*-t2w.nii", flair: "*-t2f.nii"}'
```
Check by eye: `label_check.csv` — 35 glioma rows (the package also holds 51 non-glioma cases; if
they are in the download, list the 35 IDs from `lockbox_candidates_2026-11-24.md` in a
`case_ids_file` instead and re-run), every `status` `ok`, `label_values_found` `0 1 2 3`.
Copy `sha256_manifest.txt` to `docs/data_manifests/lockbox_ssa35_sha256.txt` and commit it.

## 3. Overlap by image hash
Run `scripts/leakage_check.py` in its image-hash mode against `data/preprocessed/brats_ssa` (note 66
pattern; read its config first). Any match → add that ID to the exclude list, re-run step 2, record it
in the protocol.

## 4. Preprocess (research path, same as SSA-60)
`scripts/preprocess.py` with `data.root_dir=data/raw/brats_ssa_lockbox`
`data.preprocessing.out_dir=data/preprocessed/lockbox_ssa35`, using the SSA data config the 60 were
preprocessed with (check `outputs/eval_ssa_neurovision/eval_config.yaml` for the exact `data.*`
values). Then write `configs/data/splits_lockbox_ssa35.yaml` in the format of `splits_ssa.yaml`:
every case in `test`, `train` and `val` empty.

## 5. Register (author)
Commit everything above; tag a release `w3.1-prereg`; Zenodo snapshot; DOI on the protocol header
and as `registration_id` below. Record the driver SHA in the protocol.

## 6. Logits — four local models
**Changed 2026-12-10: run on a Kaggle T4** (the Mac could not carry the load; protocol §Design 3 has the
bridge rule). The overrides below are unchanged; the CPU command is the fallback (~50 min per model).
For each `(EXP, CKPT)` in
`neurovision outputs/neurovision/checkpoints/best.pt`,
`neurovision_seed43 outputs/neurovision_seed43/checkpoints/best.pt`,
`neurovision_heavy_aug outputs/neurovision_heavy_aug/checkpoints/best.pt`,
`baseline_unet3d outputs/checkpoints/baseline_unet3d/best.pt`:
```bash
.venv/bin/python scripts/evaluate.py +experiment=$EXP \
    data.preprocessing.out_dir=data/preprocessed/lockbox_ssa35 \
    data.splits.path=configs/data/splits_lockbox_ssa35.yaml \
    inference.evaluation.split=test \
    inference.evaluation.checkpoint=$CKPT \
    inference.evaluation.out_dir=outputs/lockbox_ssa35/eval_$EXP \
    inference.evaluation.save_logits=true \
    inference.sliding_window.sw_batch_size=1 data.num_workers=0 wandb.mode=disabled
```
There is no `configs/experiment/neurovision_seed43.yaml`: for seed 43 use
`+experiment=neurovision experiment_name=neurovision_seed43`. Before each model's run, compare its
composed config (`scripts/show_config.py` with the same overrides) against that model's SSA
`eval_config.yaml` (`outputs/eval_ssa_<EXP>/eval_config.yaml`); only paths and the split file may differ.

## 7. nnU-Net logits — one Kaggle session (< 1 GPU-h)
`scripts/nnunet_predict_session.py` exactly as W2.6 (`outputs/kaggle_kernels/w26-nnunet-probs/`),
pinned `GIT_REF` SHA, `docs/gpu_session_checklist.md`, the preprocessed lockbox uploaded as a
**private** Kaggle dataset. Output to `outputs/lockbox_ssa35/eval_nnunet_gatea/` in the layout of
`outputs/nnunet_gatea_probs/eval_ssa/`.

## 8. QC and OOD signals (frozen models)
- QC: `scripts/validate_qc.py model=segqc` (without `model=segqc` it builds the wrong network config and
  stops) with `analysis.qc_validate.cohorts` overridden to the one lockbox
  cohort (`eval_dir=outputs/lockbox_ssa35/eval_neurovision`, `prep_dir=data/preprocessed/lockbox_ssa35`)
  and `out_dir=outputs/lockbox_ssa35/qc` — frozen checkpoint `outputs/neurovision/qc/best.pt`, nothing
  refitted. Gives `per_case_<cohort>.csv` (`qc_pred_WT`, `qc_pred_TC`).
- OOD: `scripts/ood_score.py` refits its Gaussian from the train features on every run (deterministic).
  Run with `analysis.ood.out_dir=outputs/lockbox_ssa35/ood` and the lockbox **appended** to the three default
  `score_cohorts` (the script stops if test, ssa or ped is missing). The refit equals the frozen model only
  up to round-off, so compare `model.json`, `thresholds.json` and the test/SSA/PED scores with
  `outputs/ood/` under the tolerance registered in the protocol (§Design 3b), not with `cmp`.
- Both commands were rehearsed on SSA-60 on 2026-12-10: QC table byte-identical to
  `results/qc_validation/per_case_ssa.csv`; OOD scores within 1.2e-14.

## 9. The one pass
```bash
.venv/bin/python scripts/lockbox_apply.py \
    registration_id=<DOI> \
    qc_csv=outputs/lockbox_ssa35/qc/per_case_lockbox_ssa35.csv \
    ood_csv=outputs/lockbox_ssa35/ood/lockbox_ssa35_ood_score.csv
```
(the YAML defaults already point at `outputs/lockbox_ssa35/eval_*` and `data/preprocessed/lockbox_ssa35`).
It refuses a second run. A crash: record it in the protocol, delete `outputs/lockbox_apply/lockbox_ssa35`
by hand, re-run once.

## 10. Same day
`scripts/sync_results.py`; Result section of the protocol (cell by cell against the four registered
predictions); note; claim; board. Nothing else launched until those are committed (§B3 rule 2).
