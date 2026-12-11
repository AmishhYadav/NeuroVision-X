# W3.1 lockbox one pass, step 3a (in-house models): logits on the 34 lockbox cases — 2026-12-11

Registered protocol: `docs/research_docs/preregistrations/preregistration_lockbox.md`, Zenodo DOI
10.5281/zenodo.25076626 (release `w3.1-prereg`, `0a8929f`). This is the first step that touches lockbox
images with a model. It ran once, after registration, and is not to be re-run (§Design 3c: no re-runs
except a documented crash).

## Session

- Kaggle kernel `amishyadav123/neurovision-w31-lockbox-logits`, version 1 ("Save & Run All"), GPU T4 x2
  (one T4 used), internet on, watchdog 2 h.
- `GIT_REF b4a1bfea3f9b65dcc16da3e9688229e04dd0ddd9` (the commit that writes the DOI into the protocol
  header). The notebook asserts the protocol header at that SHA carries the DOI and no "NOT YET" before
  anything else runs; the log shows `registered: 10.5281/zenodo.25076626`.
- Inputs: `neurovision-lockbox-ssa34-prep` (the 34 preprocessed lockbox cases; the notebook asserts the
  case set equals `configs/data/splits_lockbox_ssa35.yaml` test, n = 34) and `neurovision-checkpoints`.
- Runtime 24 min 44 s (0.41 GPU-h).

## What ran

`scripts/evaluate.py`, `save_logits=true`, split `test` of `splits_lockbox_ssa35.yaml`, with exactly the
overrides the GPU bridge passed on 2026-12-10 (`sw_batch_size=4`, `num_workers=2`, `device=cuda`,
`wandb.mode=disabled`); only the prep dir, split file, `save_logits` and out dirs differ from the bridge.

| Model | Checkpoint (dataset file) | Exit | Logits | Minutes |
|---|---|---|---|---|
| `neurovision` (deployed, seed 42) | `neurovision__checkpoints__best.pt` | 0 | 34/34 | 7.2 |
| `neurovision_seed43` | `neurovision_seed43__checkpoints__best.pt` | 0 | 34/34 | 6.8 |
| `neurovision_heavy_aug` | `neurovision_heavy_aug__checkpoints__best.pt` | 0 | 34/34 | 6.7 |
| `baseline_unet3d` | `checkpoints__baseline_unet3d__best.pt` | 0 | 34/34 | 3.3 |

nnU-Net Gate A logits (the other half of step 3a) are **not** in this session; they need the raw lockbox
images in nnU-Net layout and `scripts/nnunet_predict_session.py`, which is still to do.

## Configuration check

The notebook compared each run's `eval_config.yaml` with the matching `results/eval_ssa_<model>/` config
(all keys except paths, split and the bridged GPU settings) and printed every key that differs. The list
is long because the config tree has grown since the SSA evaluations (new `analysis.*`, `clinical.*`,
`hero*`, `explainability.*`, `data.augment.*`, `inference.tta.*`, `inference.evaluation.lesionwise.*`
keys). To separate growth from real change, the same configs were composed offline at `b4a1bfe` and
resolved (2026-12-11). Keys that can change a prediction (`model.*`, `data.*` except augmentation,
`inference.sliding_window.*`, `inference.postprocess.*`, `inference.tta.*`, `seed`):

- `neurovision`, `neurovision_seed43`: no difference.
- `neurovision_heavy_aug`: `inference.evaluation.save_predictions` false → true (output only).
- `baseline_unet3d`: `data.patch_size` [96,96,96] → [64,64,64]. `evaluate.py` reads it only through
  `inference.sliding_window.roi_size`, which resolves to [64,64,64] in both configs, so inference is
  unchanged.
- `inference.tta.enabled` is new and `false` (default), i.e. the SSA behaviour.

The code at `b4a1bfe` differs from the bridge session's `7e4ca1e` in documentation only (5 files under
`docs/research_docs/`), and the bridge ran the same `evaluate.py` overrides, so the bridge PASS
(largest mean |ΔDice| 0.0002) covers these runs.

## Outputs, and what was not looked at

The kernel output holds `lockbox_ssa35/eval_<model>/` (fp16 logits, `eval_config.yaml`, and the
per-case metrics `evaluate.py` always writes) plus `lockbox_ssa35/run_status.json`. Logits are pulled
because the protocol needs them (§Design 3a–c); they go to `outputs/`, never `results/`. The lockbox
per-case metrics were **not** opened in this session; the first lockbox numbers anyone reads should come
from `scripts/lockbox_apply.py` and §Design 3d.

To pull (on the Mac, before step 3b):

    kaggle kernels output amishyadav123/neurovision-w31-lockbox-logits -p outputs/

This lands at `outputs/lockbox_ssa35/eval_{neurovision,neurovision_seed43,neurovision_heavy_aug,baseline_unet3d}/`,
the paths `configs/analysis/lockbox_apply.yaml` reads.

## Still to do before `lockbox_apply.py`

1. nnU-Net Gate A logits on the lockbox (`outputs/lockbox_ssa35/eval_nnunet_gatea`).
2. QC and OOD signal files (§Design 3b, with the OOD acceptance rule).
3. Then `scripts/lockbox_apply.py registration_id=10.5281/zenodo.25076626`, once.
