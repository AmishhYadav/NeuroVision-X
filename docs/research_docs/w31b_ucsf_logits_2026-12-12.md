# W3.1b UCSF-PDGM one pass, step a: logits on the 235 UCSF-PDGM lockbox cases — 2026-12-12

Registered protocol: W3.1 (`docs/research_docs/preregistrations/preregistration_lockbox.md`, Zenodo DOI
10.5281/zenodo.25076626) as amended by Amendment 1
(`docs/research_docs/preregistrations/preregistration_lockbox_amendment1_ucsf.md`, Zenodo DOI
10.5281/zenodo.25112686, release `w3.1b-prereg`, snapshot `6da5b7c`). This is the first step that touches
UCSF-PDGM lockbox images with a model. It ran once, after registration, and is not to be re-run (§Design c:
no re-runs except a documented crash).

## Sessions

All three: "Save & Run All" version 1, GPU T4 x2 (one T4 used), internet on,
`GIT_REF 401b7a9f2a15dbd1c3b9d1f6d79e747e4b5a3a82` (the commit that writes the Amendment 1 DOI into its header;
merged to `main` as `39025fe`, same content). Each notebook asserts, before anything else runs, that the W3.1
header carries its DOI and no "NOT YET", and that the Amendment 1 header carries its DOI and no "DRAFT" or
"not registered"; each log shows `registered: 10.5281/zenodo.25076626` and `registered: 10.5281/zenodo.25112686`.
Inputs: the output of `neurovision-w31b-ucsf-checks` (the preprocessed UCSF-PDGM arrays; each notebook asserts
that a `preprocessed` dir whose case set equals `configs/data/splits_lockbox_ucsf.yaml` test, n = 235, exists)
plus `neurovision-checkpoints` (in-house) or the `neurovision-gatea-s7` output (nnU-Net).

The four in-house models are split over two kernels because of Kaggle's 20 GB output limit per session.

| Kernel | Models | Runtime | GPU-h |
|---|---|---|---|
| `amishyadav123/neurovision-w31b-ucsf-logits-a` | `neurovision`, `neurovision_seed43` | 86 min 25 s | 1.44 |
| `amishyadav123/neurovision-w31b-ucsf-logits-b` | `neurovision_heavy_aug`, `baseline_unet3d` | 63 min 28 s | 1.06 |
| `amishyadav123/neurovision-w31b-ucsf-nnunet` | nnU-Net Gate A | 50 min 48 s | 0.85 |

Both in-house kernels waited about 3 h in Kaggle's GPU queue before starting; the nnU-Net kernel could only be
submitted once one of them finished (Kaggle allows 2 batch GPU sessions at once), and then waited about 8 h in the
queue (submitted 10:57 UTC, started about 18:53 UTC). Queue time is not billed: the account's GPU counter read 2:29 h
used for the week while it waited. Total for the three kernels: 3.35 GPU-h.

nnU-Net ran in ten `nnUNetv2_predict_from_modelfolder` calls (nine of 25 cases, one of 10) at 8.3–9.1 s per case (10.1 for the short last call),
the W2.6 rate (8.9–9.1). The script's early whole-tumour sanity floor (0.3, checked internally; the value is not
printed) did not stop the run.

## What ran

In-house: `scripts/evaluate.py`, `save_logits=true`, split `test` of `splits_lockbox_ucsf.yaml`, with the same
overrides as the W3.1 in-house pass (`sw_batch_size=4`, `num_workers=2`, `device=cuda`, `wandb.mode=disabled`);
only the prep dir, split file and out dirs differ. nnU-Net: `scripts/nnunet_predict_probs.py` (the W2.6 export
route) with the Gate A `checkpoint_final.pth`, mirroring TTA on, `min_dice_wt_sanity=0.3` (W2.6's floor for the
shifted cohorts); the notebook asserts `git diff ca6c9db..401b7a9` over that script, its imports, the metrics
package and `requirements.txt` is empty (log: `NVX_CODE_DIFF_VS_W26: ''`).

| Model | Checkpoint (dataset file) | Exit | Logits | Minutes |
|---|---|---|---|---|
| `neurovision` (deployed, seed 42) | `neurovision__checkpoints__best.pt` | 0 | 235/235 | 42.7 |
| `neurovision_seed43` | `neurovision_seed43__checkpoints__best.pt` | 0 | 235/235 | 42.5 |
| `neurovision_heavy_aug` | `neurovision_heavy_aug__checkpoints__best.pt` | 0 | 235/235 | 44.8 |
| `baseline_unet3d` | `checkpoints__baseline_unet3d__best.pt` | 0 | 235/235 | 17.9 |
| `nnunet_gatea` | `neurovision-gatea-s7` `checkpoint_final.pth` | 0 | 235/235 | 48.9 |

## Configuration check

As in W3.1, each in-house notebook compared every run's `eval_config.yaml` with the matching SSA evaluation
config and printed the keys that differ (`NVX_CFG`). The lists hold the same config-growth categories as the
W3.1 record (`analysis.*`, `calibration.*`, `clinical.*`, `data.augment.*`, `explainability.*`, `hero*`,
`inference.evaluation.lesionwise.*`, `inference.tta.*`). The W3.1 record resolved these offline at `b4a1bfe`
for the keys that can change a prediction (`model.*`, `data.*` except augmentation,
`inference.sliding_window.*`, `inference.postprocess.*`, `inference.tta.*`, `seed`) and found no
prediction-relevant change. Between `b4a1bfe` and `401b7a9`, `git diff --stat -- src scripts configs
requirements.txt` shows one change only: `configs/data/splits_lockbox_ucsf.yaml` added. So that resolution, and
the W3.1 GPU bridge (largest mean |ΔDice| 0.0002 on SSA-60, which Amendment 1 §Design a carries over), cover
these runs unchanged.

## Outputs, and what was not looked at

Each kernel output holds `lockbox_ucsf/eval_<model>/` (fp16 logits, `eval_config.yaml`, and the per-case
metrics the scripts always write) and a `run_status` JSON. The logits are pulled because the protocol needs them
(§Design a–c); they go to `outputs/`, never `results/`. No UCSF-PDGM lockbox metric was opened or printed in any
session; the notebooks filter Dice lines out of the logs. The first lockbox numbers anyone reads come from
`scripts/lockbox_apply.py`.

To pull (on the Mac): see `w31b_ucsf_mac_steps.md` step 1.

## Still to do

1. QC and OOD signal files on the Mac, with the W3.1 §Design 3b OOD acceptance rule (Amendment 1 §Design b).
2. `scripts/lockbox_apply.py cohort=lockbox_ucsf … registration_id=10.5281/zenodo.25112686`, once, on the Mac.
3. `scripts/sync_results.py` the same day; then the Result section of Amendment 1.
