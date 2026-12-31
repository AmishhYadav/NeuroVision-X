# Reproducibility

Everything needed to re-derive a NeuroVision-X number: seeds, package versions,
hardware, and measured runtimes.

`scripts/reproduce.sh` is the executable companion to this document — it holds
the command sequence, this file holds the environment those commands ran in.
Start with `./scripts/reproduce.sh` (no arguments) to see which stages have
already produced output on this machine.

Everything below marked **measured** was read off a real artifact in this repo
(`outputs/wandb_offline/`, `outputs/eval_test/`, file mtimes, a live `pytest`
run) on 2026-08-06. Everything marked *estimate* is arithmetic, and says so.

---

## 1. What is currently reproducible

| Artifact | State |
|---|---|
| Preprocessed BraTS 2021 cache (1251 cases) | **Reproducible.** Deterministic transform, no RNG involved |
| Frozen split 875 / 187 / 189 | **Reproducible.** Seed 42, and the file is checked in |
| `baseline_unet3d`, `neurovision`, `capacity_control_unet3d` training runs | **Re-runnable, not bit-exact.** See §4 and §8 |
| Test metrics for all three runs | **Reproducible from the checkpoint.** Inference is deterministic |
| Calibration / temperature scaling, MC-dropout risk-coverage, boundary-stratified error, fusion gate maps, explainability | **Produced.** `scripts/calibrate.py`, `scripts/evaluate.py` (`mc_dropout`, `boundary_bands`), `scripts/extract_gates.py`, `scripts/explain.py` — all CPU |
| Anatomical localisation, involvement layer, burden profile, per-case report | **Produced.** `scripts/validate_atlas.py`, `scripts/localize.py` (Phases 1 and 3b), `scripts/burden.py`, `scripts/report.py` — all CPU. Five report sets exist over the test split: ground truth plus `neurovision`, `baseline_unet3d`, `capacity_control_unet3d` and the superseded 96³ run |
| Report agreement and population anatomy (Phase 5) | **Produced.** `scripts/report_agreement.py` (GT-derived vs prediction-derived reports, paired statistics) and `scripts/population_stats.py` (all 1,251 cases) — all CPU. Results in `docs/research_docs/experiments.md` notes 22–25 |
| `baseline_swinunetr`, `ablation_content_only_gate`, the 6-row ablation grid | **Not run.** Cut or unstarted for GPU budget — see `docs/research_docs/experiments.md` § Planned |

Four training runs of record now exist: the superseded 200-epoch/96³ U-Net,
and the three 80-epoch/64³ runs `baseline_unet3d`, `neurovision`, and
`capacity_control_unet3d`. §8 documents the first one and where it diverges
from the checked-in config, and every run's row lives in `docs/research_docs/experiments.md`.

---

## 2. Data provenance

| | |
|---|---|
| Dataset | BraTS 2021 Task 1 training set |
| Source | Kaggle `dschettler8845/brats-2021-task1` (13.4 GB, one `BraTS2021_Training_Data.tar`) — no Synapse registration needed |
| Naming | 2020-style `_t1` / `_t1ce` / `_t2` / `_flair` / `_seg` suffixes, matched **exactly**, never by substring (`"_t1" in name` is also true of `_t1ce.nii.gz`) |
| Raw size on disk | 25 GB unpacked — **measured** |
| Cases scanned | 1251 |
| Cases preprocessed | 1251, 0 failed — **measured** (`data/preprocessed/brats/metadata.csv`, 1251 rows) |
| Preprocessed size | 34 GB, ~28 MB/case (float16 image + uint8 label) — **measured** |
| Upload to Kaggle | `amishyadav123/neurovision-brats-prep`, private, 11.3 GB zipped — **measured** from the upload log |

Preprocessing per case: nonzero z-score per modality, crop to the nonzero bbox
of the **raw** image (not the normalized one — a constant-foreground channel has
`std == 0` and would vanish from the union bbox), label remap `{0,1,2,4}` →
`{0,1,2,3}`, then `image.npy` (float16) + `label.npy` (uint8) + `meta.json`.

`meta.json`'s `bbox` and `original_shape` are load-bearing: `evaluate.py`
uncrops predictions back into original 240×240×155 BraTS geometry with them, and
`uncrop_to_original` raises if the two disagree rather than writing a plausible
but spatially shifted volume.

**Label statistics, measured on all 1251 cases** (`metadata.csv`):

| | Count | Fraction |
|---|---|---|
| Cases with zero enhancing tumor (`n_class_3 == 0`) | 33 | 2.6% |
| Cases with zero necrotic core (`n_class_1 == 0`) | 43 | 3.4% |
| Cases with an entirely empty label | 0 | 0% |

This matters because metrics use `ignore_empty=False` (the BraTS convention): a
region absent from the ground truth scores Dice 1.0 if the prediction is also
empty. The widely quoted "~35% of BraTS cases have no ET" does **not** hold for
this training set, so the convention moves headline ET Dice by well under a
point here. It must still be stated in the paper — the choice is invisible
otherwise — but it is not load-bearing. Re-measure if the dataset changes.

---

## 3. Splits

```yaml
# configs/data/splits.yaml — checked in, frozen
train: 875
val:   187
test:  189
meta:  {seed: 42, fractions: [0.7, 0.15, 0.15], n_cases: 1251}
```

The split seed (`data.splits.seed`) is **separate from the run seed** (`cfg.seed`)
and does not change when you sweep seeds. `make_splits` raises rather than
overwriting an existing file; regenerating takes an explicit
`data.splits.overwrite=true` and invalidates every number already measured
against the old split.

Case ids are sorted before shuffling, so the split does not depend on filesystem
iteration order.

---

## 4. Seeds and determinism

**Seed of record: 42.** Set in `configs/config.yaml`, applied by
`neurovision.utils.seed.set_seed(cfg.seed)` at the top of both
`scripts/train.py` and `scripts/evaluate.py`, before any dataset or model is
constructed.

`set_seed` seeds, in order: Python `random`, NumPy's legacy global RNG,
`torch.manual_seed`, `torch.cuda.manual_seed_all` (skipped with no CUDA
device), and MONAI's `set_determinism` — which is the only thing that reaches
the RNG state MONAI's random transforms carry internally.

### What seeding guarantees

Reproducible data order, augmentation choices, weight initialization, and
crop positions.

### What it does not guarantee

**Bit-exactness on a GPU.** Several 3D CUDA convolution and pooling backward
kernels have no deterministic implementation at all. `set_determinism` sets
`cudnn.deterministic = True` and `cudnn.benchmark = False`; this project
restores `benchmark = True`, because disabling autotuning costs throughput on
fixed 96³ patches without buying a guarantee that was never available.
`torch.use_deterministic_algorithms(True)` is deliberately *not* called — it
would raise on those kernels rather than make them deterministic.

Consequence for the paper: report **mean ± std across seeds**, never a single
run's number as if it were exact. Two runs of the same config at seed 42 will
differ. Treat a gap smaller than roughly a Dice point as unresolved until it
has been re-run at 3 seeds.

### Resume preserves RNG state

Checkpoints carry Python, NumPy, torch and CUDA RNG states plus the epoch,
global step and W&B run id, so a run split across Kaggle sessions is one
continuous trajectory rather than a fresh RNG at each restart. Resume is
**epoch-granular**: dataloader position inside an epoch is not recoverable with
`num_workers > 0`, so a kill mid-epoch loses that epoch (bounded by
`save_every_n_epochs: 1`).

`start_epoch = saved_epoch + 1` — the saved epoch already completed, and
resuming *at* it would retrain it and desynchronize the epoch-indexed LR
schedule.

### Known caveat: the augmentation stream depends on `data.num_workers`

`scripts/train.py` uses `torch.utils.data.DataLoader` (not `monai.data.DataLoader`)
with no `worker_init_fn`. Torch reseeds `random`, `torch` and `np.random`
per worker, but MONAI's random transforms draw from their **own** private
`np.random.RandomState`, which those reseeds do not touch — each worker
process inherits an identical copy of it.

So the augmentation applied to a given case is a function of how many workers
there are. This is deterministic and therefore reproducible, but `num_workers`
is a variable, not a performance knob: **keep `data.num_workers=2` when
reproducing the run of record.** (`monai.data.DataLoader` exists precisely to
fix this, via a `worker_init_fn` that reseeds each transform. Switching to it
would change results and so has not been done mid-experiment.)

### Other RNG surfaces

| Surface | Seeding |
|---|---|
| MC-dropout (`inference.mc_dropout.seed`) | `null` — leaves the global torch RNG alone. An int seeds it before the N passes and restores the prior state afterwards, so a per-case loop does not depend on how many cases ran before it |
| Integrated Gradients noise baseline | Takes an explicit `generator` argument |
| Bootstrap CIs in `analysis/statistics.py` | Explicit `rng` argument; the paper's default is stated wherever a CI is reported |

---

## 5. Software versions

Two environments, deliberately different. `requirements.txt` is a **dev
lockfile for Python 3.11**; Kaggle runs Python 3.12 with a curated,
mutually ABI-compatible scientific stack, and installing our pins over it
breaks things that do not look like install failures (our `torch` pin replaces
the CUDA build with a CPU wheel; our `numpy` pin breaks Kaggle's
ABI-linked `scipy`). The Kaggle notebooks therefore install
`requirements.txt` **minus** the packages named on its own
`# kaggle-exclude:` line — one source of truth, no second pinned file to drift.

### Local (macOS dev + all CPU work) — measured

| Package | Version | | Package | Version |
|---|---|---|---|---|
| python | 3.11.15 | | hydra-core | 1.3.4 |
| torch | 2.13.0 | | omegaconf | 2.3.1 |
| monai | 1.6.0 | | wandb | 0.28.1 |
| numpy | 2.4.6 | | einops | 0.8.2 |
| scipy | 1.17.1 | | captum | 0.9.0 |
| pandas | 3.0.5 | | matplotlib | 3.11.1 |
| nibabel | 5.4.2 | | tqdm | 4.70.0 |
| SimpleITK | 2.5.6 | | pytest / ruff / black | 9.1.1 / 0.16.1 / 26.5.1 |
| scikit-image | 0.26.0 | | | |

### Kaggle (the run of record) — measured

Read from `outputs/wandb_offline/offline-run-20260802_064314-nz5y7li7/files/requirements.txt`,
i.e. the environment the training process actually saw.

| Package | Version | Note |
|---|---|---|
| python | 3.12.13 | Kaggle image; `pyproject.toml` pins `<3.12`, so the notebooks use `sys.path` rather than `pip install -e` |
| torch | 2.10.0+cu128 | **Kaggle's build.** Never overwritten — a CPU wheel silently loses the GPU |
| torchvision | 0.25.0+cu128 | Kaggle's |
| numpy | 2.0.2 | Kaggle's. Overwriting it breaks Kaggle's `scipy.ndimage` at import |
| scipy | 1.16.3 | Kaggle's |
| pandas | 2.3.3 | Kaggle's |
| scikit-image | 0.25.2 | Kaggle's |
| matplotlib | 3.10.0 | Kaggle's |
| monai | 1.6.0 | **Installed from our pins** — identical to local |
| nibabel | 5.4.2 | Installed from our pins |
| SimpleITK | 2.5.6 | Installed from our pins |
| hydra-core | 1.3.4 | Installed from our pins |
| einops | 0.8.2 | Installed from our pins. A hard requirement — `SwinUNETR.forward` calls `einops.rearrange`, so a missing einops fails at *run* time, not import time |
| wandb | 0.28.1 | Installed from our pins |

The version skew between the two columns is real and is why the CPU suite
cannot be treated as a proxy for the GPU environment (see §8).

Two dependency traps worth naming, because both were hit and both are dormant
rather than fixed:

- **`scikit-image`** is deprecating `remove_small_objects(min_size=...)` in
  favour of `max_size`, with flipped semantics (the new one removes objects
  smaller than *or equal to*). `inference.postprocess.min_component_size: 50`
  currently drops 49-voxel components and keeps 50-voxel ones; after that
  migration the same number would drop 50 too, shifting every reported HD95.
  Check before bumping the pin.
- **CuPy** — MONAI's `compute_hausdorff_distance` uses a CuPy distance
  transform when its inputs are on CUDA, and on the Kaggle T4 image that JIT
  fails outright (`CompileException: Thrust requires at least C++17`). Both
  `Trainer.validate` and `scripts/evaluate.py` therefore move tensors to CPU
  before scoring. Do not "optimize" that away.

---

### The four environments — which file is for what

Added 2026-08-23 with Milestone 4. There is no single environment that can hold
all of this project's dependencies, and the reason is measured rather than
stylistic: `panoptica` declares `numpy<2.3, pandas<3.0`, while the training
lockfile pins `numpy==2.4.6, pandas==3.0.5`. Forcing them together downgrades
numpy under a scipy that was compiled against the newer one, which is the exact
failure §5 already documents for Kaggle.

| File | Virtualenv | Python | Holds | Resolved numpy / pandas / scipy |
|---|---|---|---|---|
| `requirements.txt` | `.venv` | 3.11 | The fixed training + dev stack. Kaggle installs this minus its `kaggle-exclude` line | 2.4.6 / 3.0.5 / 1.17.1 |
| `requirements-analysis.txt` | `.venv-analysis` | 3.11 | Lesion-wise metrics (`panoptica`), `statsmodels`, plus the torch/MONAI subset that `evaluate.py` and `replay_logits.py` need to run there, plus `nnunetv2` (Gate A's strong-baseline comparator, added 2026-08-31 — resolution re-checked, no pin above moved) | 2.2.6 / 2.3.3 / 1.17.1 |
| `requirements-clinical.txt` | `.venv-clinical` | 3.11 | Real-MRI ingest: `brainles-preprocessing`, `antspyx`, `HD-BET`, `dcm2niix`, `highdicom`, plus `monai`/`einops`/`hydra-core` so `app/backend/clinical_jobs.py` runs in this same env | 2.3.5 / 3.0.5 / 1.15.3 |
| `app/backend/requirements.txt` | any of the above | 3.11 | FastAPI demo server only | inherits |

Resolved columns are **measured** — `uv pip compile <file> --python-version 3.11`
on 2026-08-23, not read off the pins.

```bash
uv venv --python 3.11 .venv-analysis
.venv-analysis/bin/pip install -r requirements-analysis.txt -e .

uv venv --python 3.11 .venv-clinical
.venv-clinical/bin/pip install -r requirements-clinical.txt -e .
```

**Which env runs which command.**

| Command | Env |
|---|---|
| `scripts/train.py`, everything on the GPU | `.venv` (or Kaggle) |
| `scripts/evaluate.py` with `inference.evaluation.lesionwise=false` — i.e. every number published so far | `.venv` |
| `scripts/evaluate.py` with `lesionwise=true`, `scripts/replay_logits.py` lesion-wise re-scoring | `.venv-analysis` |
| DICOM ingest, registration, skull-stripping, DICOM-SEG (Phase E) | `.venv-clinical` |
| `app/backend` demo server, serving ONLY precomputed cases (`/cases/*`; the plain `/upload` NIfTI path was removed 2026-09-18 — nothing called it) | any of `.venv` / `.venv-analysis` / `.venv-clinical` (`app/backend/requirements.txt` on top) |
| `app/backend` demo server, serving the **clinical DICOM pipeline** (`app/backend/clinical_jobs.py`, `/clinical/*` routes) | **`.venv-clinical` only**, with `app/backend/requirements.txt` additionally installed into it. This is the one place the "any of the above" rule above does not apply: `clinical_jobs.py` needs `pydicom`/`dcm2niix`/`brainles-preprocessing`/`HD-BET` (only in `.venv-clinical`) in the SAME process that also runs segmentation inference (needs `torch`/`monai`, present in `.venv-clinical` transitively via its pinned `monai==1.6.0`, verified 2026-08-26: `.venv-clinical/bin/python -c "import torch"` succeeds) |
| plain `pytest` | `.venv` for the whole suite; `.venv-analysis` additionally, for the lesion-wise tests, which skip when `panoptica` is absent |

```bash
# Serving the full clinical pipeline (once, per machine):
uv pip install -r app/backend/requirements.txt --python .venv-clinical/bin/python
.venv-clinical/bin/uvicorn app.backend.main:app --reload
```

**Serving the tool (from 2026-12-22): `app/start.sh`, then <http://localhost:8000>.** One process, no
variables: the defaults are the deployed `neurovision` run, its reports and `outputs/clinical_jobs`.

The same thing spelled out, as it was served on 2026-09-18 (the `neurovision` run of record on the
research viewer, clinical jobs under their own root so a restart rehydrates them — T0.5):

```bash
NVX_EXPERIMENT=neurovision \
NVX_EVAL_DIR=outputs/neurovision/eval_test \
NVX_CHECKPOINT=outputs/neurovision/checkpoints/best.pt \
NVX_REPORT_DIR=outputs/report_neurovision/reports \
NVX_JOB_DIR=outputs/clinical_jobs \
.venv-clinical/bin/uvicorn app.backend.main:app --port 8000
# and, in app/frontend:  npm run dev
```

`NVX_CLINICAL_CHECKPOINT` defaults to `outputs/neurovision/checkpoints/best.pt`
and is the only segmenter a clinical job ever uses.

**Registration atlas, pinned.** `clinical_preprocess.resolve_atlas_image` reads `brats_sri24.nii` from
`.venv-clinical/lib/python3.11/site-packages/brainles_preprocessing/registration/atlases/15236131_v2.0.0/`
(Zenodo record 15236131, version 2.0.0; SHA-256 `50ceb5c1f1b727bf578110bea92d80ed801cf6d3207e08b619db548a27023b1b`). It contacts
Zenodo only if that file is missing. On 2026-12-22 the library's own download failed (Zenodo's reply no
longer carries the archive link brainles 0.6.13 expects), so **on a new machine copy this folder across**.

### Real-DICOM fixtures and HD-BET weights (T0, 2026-09-18)

- **Fixtures:** `data/fixtures/dicom/UPENN-GBM-0000{1,2,3}/` plus the `.zip` of
  each (gitignored under `/data/`). Source: TCIA UPENN-GBM collection via its
  public REST API, no login, CC BY 4.0. SHA-256 manifests are committed at
  `docs/data_manifests/fixture_dicom_upenn_gbm_0000{1,2,3}_sha256.txt`. The
  RSNA-MICCAI Kaggle `train/00000` fixture the plan named still returns 403
  until the competition rules are accepted in a browser; T0.4 waits on it.
- **HD-BET weights** download on the first `HDBetExtractor()` call into the
  package itself, not `~/hd-bet_params`:
  `.venv-clinical/lib/python3.11/site-packages/brainles_hd_bet/model_weights/{0..4}.model`
  (5 × 65 MB). A fresh `.venv-clinical` re-downloads them on first use; nothing
  to copy. `configs/clinical/default.yaml` runs `hd_bet_mode: fast`,
  `hd_bet_tta: false` — the CPU floor cannot afford accurate+TTA (note 45, F2).
- **One study, end to end, as a command** (writes `summary.json` beside the job):

  ```bash
  .venv-clinical/bin/python scripts/run_clinical_study.py \
      +clinical.study_dir=data/fixtures/dicom/UPENN-GBM-00002 \
      +clinical.out_dir=outputs/clinical_jobs
  ```

  361 s on the M4 (279 s of it HD-BET + ANTs). No venv activation needed: the
  script puts its own interpreter's `bin/` (where `dcm2niix` lives) on `PATH`.

Two consequences worth stating plainly, because both are easy to trip over:

- **A lesion-wise number and a voxel-wise number are produced under different
  numpy versions.** They are not bit-identical stacks. This is fine for metrics
  computed from `uint8` masks, and it is *not* fine for anything comparing
  floating-point logits across the two — do not do that.
- **`src/neurovision/metrics/lesionwise.py` must import `panoptica` lazily**, so
  that `.venv` can still import the metrics package with the dependency absent.
  The suite asserts this rather than trusting it.

### Re-running the real-DICOM studies (notes 55 and 75)

Both runs used the old thick-slice rule (REFUSE). The default is now
`clinical.input_qc.thick_slice_policy: caution` (W6.3), so
`scripts/validate_real_dicom.py` (note 55) and `scripts/real_dicom_v2.py`
(note 75) reproduce that rule only:

- at the original run commits: `b3f9edf` for P1.2; `aa5fd0a`, then `e3e1ccf`
  after the carry fix, for W3.4; or
- with `thick_slice_policy: refuse` edited into `configs/clinical/default.yaml`
  for the run (do not commit the edit).

**A command-line override does not work.**
`clinical.input_qc.thick_slice_policy=refuse` changes only the script's own
config; each clinical job composes its own and still reads `caution` (checked
2026-11-30, both scripts). Under `caution`, a W3.4 re-run would accept 34 of the
35 formerly refused studies (a replay of the input-QC rule only), and the
override run of the remaining one raises `ValueError` (it raises
`spacing_max_mm` to 1000, above `thick_slice_max_mm`), so that job ends
`failed`. Under `refuse` the override run does not raise.

Use a fresh output directory (`analysis.real_dicom_validation.out_dir`,
`analysis.real_dicom_v2.out_dir`): existing `result.json` files are skipped.
Restoring the rule does not restore the numbers at current HEAD:
`intended_use` was enabled after P1.2 (`05d2c4a`) and the front-end
registration is now seeded and single-threaded (`a5e41f5`, `a2908b3`). The
original runs were not run-to-run reproducible (note 75, deviation 2).

---

## 6. Hardware

### Local — MacBook Pro M4

macOS 26.5.1, arm64. Runs all code, all preprocessing, all tests, all figure
and table generation, and the paper. **Use `device="cpu"`, never MPS** — MPS
support for 3D convolutions is incomplete and fails silently or obscurely. The
Mac is a correctness harness, not a compute device.

### Kaggle — the run of record, measured

Read from `wandb-metadata.json` for both sessions of run `nz5y7li7`:

| | |
|---|---|
| GPU | **Tesla T4** (sm_75), 16 GB. 2 present on the machine; the code uses one |
| CPU | 2 physical / 4 logical |
| RAM | 33.66 GB — **measured**, and notably *not* the ~13 GB this project's notes assumed. `data.num_workers=2` and `dataset_type: dataset` were both chosen under the smaller figure and are therefore conservative, not tuned |
| OS | Linux 6.12.90, glibc 2.35 |
| Session limit | 12 h hard kill; `training.max_hours: 11.0` stops cleanly below it |
| Output quota | ~20 GB on `/kaggle/working` — this is what constrains `keep_last_n: 2`, and is a *different* limit from the 200 GB per-dataset upload ceiling |

**The P100 is not usable.** Measured 2026-08-01 on a real session: the stock
image's PyTorch targets sm_70+ and the P100 is sm_60, giving
`Tesla P100-PCIE-16GB with CUDA capability sm_60 is not compatible with the
current PyTorch installation`. Request `machine_shape: NvidiaTeslaT4` in
`kernel-metadata.json`. `torch.cuda.is_available()` returns `True` on that
broken P100 — the only honest check is executing a kernel, which
`notebooks/kaggle_train.ipynb` cell 5 does.

---

## 7. Measured runtimes

### Local (M4, CPU)

| Step | Wall time | How measured |
|---|---|---|
| Preprocess 1251 cases, `num_workers=8` | **~5 min** | Span of `image.npy` mtimes: 17:14:18 → 17:19:15, 2026-08-01 |
| `pytest` (1373 tests) | **~25 s** | Live run, 2026-08-19 |
| `npm test` in `app/frontend` (76 vitest) | **~0.12 s** | Live run, 2026-08-19; plain Node, no jsdom |
| `npm run test:e2e` (46 checks, headless Chrome) | **~9 min** | Live run, 2026-08-19; needs the backend and dev server up |
| `python scripts/smoke_test.py` | **3.7 s** | Live run, 2026-08-06 |
| Package for Kaggle | minutes | Hardlinks, so it does not copy 34 GB |
| Upload 11.3 GB zipped | ~1 h | Upload log; bandwidth-bound |
| Paper figures + tables | CPU-only, minutes | `notebooks/09_paper_figures.ipynb`; `figures.py` never imports torch |
| `scripts/localize.py`, 189 cases | **47.6 s** | Live run, 2026-08-19, ground-truth labels, involvement on. Atlas load dominates the fixed cost |
| `scripts/burden.py`, 189 cases | ~3 min | Observed span of a full test-split run, 2026-08-18 |
| `scripts/report.py`, 189 cases | **0.93 s** | Live run, 2026-08-19. It is a CSV join: no atlas, no checkpoint, no volume |
| `scripts/report_agreement.py`, 3 models + 3 paired comparisons at `n_boot=10000` | **1.41 s** | Live run, 2026-08-19 |
| `scripts/population_stats.py`, all 1,251 cases + 2 figures | **1.24 s** | Live run, 2026-08-19 |

`pytest` from the repo root works with no `PYTHONPATH` (`pythonpath = ["src"]`).
Note `pyproject.toml` already sets `addopts = "-q"`, so an extra `-q` stacks to
`-qq` and silently drops the "N passed" line — run plain `pytest`.

### Kaggle T4 — `baseline_unet3d`, run `nz5y7li7`, measured

One run, two sessions, resumed via `last.pt`:

| | Session 1 | Session 2 | Total |
|---|---|---|---|
| Started (UTC) | 2026-08-01 16:30:31 | 2026-08-02 06:43:14 | |
| Wall clock | 39,357.9 s = **10.93 h** | 19,950.8 s = **5.54 h** | **16.47 GPU-h** |
| Global step at end | 114,625 | 175,000 | |
| Epochs | 1 – 131 | 132 – 200 | **200 / 200** |
| Mean s/epoch (incl. validation) | 300 s | 289 s | ~295 s |
| Last logged `train/epoch_time_seconds` | 239 s | 343 s | |
| Peak VRAM | 1.167 GB | 1.166 GB | |

875 optimizer steps per epoch = 875 train cases × `samples_per_volume: 4` ÷
`batch_size: 1`, flattened by `list_data_collate` into 4 patches of 96³ per
step. `175000 / 875 = 200` exactly, which is what pins the epoch count.

**Peak VRAM of 1.17 GB against a 16 GB card is the headline number for
planning.** The 3D U-Net leaves enormous headroom; SwinUNETR-B (62.19M params,
~754 MB checkpoints) and NeuroVision-X (34.91M) will not.

**The pre-run activation estimate for NeuroVision-X was wrong, and it cost two
OOM'd probes.** This section used to project ~4.5–5.5 GB at 96³ / 4 patches per
step from CPU saved-tensor byte counts. Measured on a real T4: the model OOM'd
mid-forward at 14.22 GiB, because a T4's *usable* capacity is **14.56 GiB, not
16**, and the AMP conversion factor for this architecture is ≈1.0× the fp32
saved-tensor figure plus ~1.6 GB of weights, Adam moments and workspace — not
the 0.5–0.6 rule of thumb. At the shipped 64³ schedule, measured: **1.12 s/step,
peak 6.17 GiB allocated / 7.31 GiB reserved**, gradient checkpointing off.

Evaluation: **~1.3 s/case on a T4** (from `notebooks/kaggle_evaluate.ipynb`'s
header, not a timing instrument), and **~4 s/case on the M4 CPU** — 15 cases per
minute, so a 189-case split takes ~25 min locally. The `capacity_control_unet3d`
test evaluation was run that way and took ~24 min at 7.5 s/case. Deterministic
evaluation therefore does not need a GPU session; MC-dropout at N=10 does
(measured 83 s/case on a T4 for `neurovision`, 48 s/case on CPU for the U-Net).

### Kaggle T4 — the remaining runs, measured

| Run | GPU-h | Basis |
|---|---|---|
| `neurovision`, 80 ep / 64³ | **23.1**, measured | Three chained sessions, W&B `cc2l5j1c` |
| `capacity_control_unet3d`, 80 ep / 64³ | **~8**, approximate | One session under `max_hours: 10.5`; the kernel log was not retained, so this is bounded above by 10.5 rather than read off a clock |
| `baseline_unet3d`, 80 ep / 64³ | **~3.2**, measured | |
| `baseline_swinunetr` | not run | Cut for budget: ~25 h, 42% of the total, and it proves nothing about the mechanism |
| `ablation_content_only_gate` | not run | ~23 h estimated; same architecture as `neurovision` to within 0.018% of its parameters |

Free-tier Kaggle is ~30 GPU-hours per week, and the 60-hour budget for this
milestone is spent (~62 h including 10.5 h lost to the fp16-entropy NaN — see
`docs/research_docs/experiments.md` § Abandoned / failed runs).

---

## 8. The FIRST run of record — and where it diverges from the checked-in config

**Read this before comparing anything to it. This run is superseded** — it is
the 200-epoch / 96³ U-Net, and the comparison baseline for every current result
is the 80-epoch / 64³ `baseline_unet3d` row in `docs/research_docs/experiments.md`. The
section is kept because the divergence documented below is exactly why that
re-run was necessary, and because the superseded run still appears in the
report-agreement analysis (`docs/research_docs/experiments.md` note 18).

| | |
|---|---|
| `experiment_name` | `baseline_unet3d` |
| Model | `unet3d` — MONAI `UNet`, 12.87M params, channels `[32,64,128,256,320]`, `num_res_units: 2`, instance norm, dropout 0.1 |
| Seed | 42 |
| W&B | project `neurovision-x`, run id `nz5y7li7`, mode `offline` (synced afterwards). Entity `amishyadav126-svkm-s-narsee-monjee-institute-of-manageme` |
| Evaluated | `scripts/evaluate.py`, **test** split, 189 cases, `best.pt`, sliding-window overlap 0.5, gaussian blending |

The run did **not** use `+experiment=baseline_unet3d`. It composed the root
config plus CLI overrides, and three values differ from what that experiment
file now specifies:

| Key | Run of record | `configs/experiment/baseline_unet3d.yaml` |
|---|---|---|
| `training.epochs` | **200** | 100 |
| `training.val_interval` | **2** | 5 |
| `training.scheduler.warmup_epochs` | **10** | 5 |
| `training.sliding_window.overlap` (validation) | **0.5** | 0.25 |

`_baseline_common.yaml` was written on 2026-08-02, after this run started on
2026-08-01. So `+experiment=baseline_unet3d` today produces a **different,
shorter run** than the one in `outputs/eval_test/`.

Two honest options, and they must not be mixed:

1. Re-run `baseline_unet3d` under the experiment file, at 100 epochs, and
   discard the numbers below. This is the right choice if the baseline table
   is to be internally consistent, since `baseline_swinunetr` and
   `neurovision` will both run 100 epochs from `_baseline_common`.
2. Keep the 200-epoch number and state the schedule difference wherever it
   appears. A 200-epoch baseline against a 100-epoch proposed model is a
   comparison that favours the baseline, so it is at least not
   self-serving — but it is still not a controlled comparison.

Option 1 is the recommendation. The point of `_baseline_common.yaml` is that a
Dice/HD95/ECE gap between the two baselines is attributable to the architecture.
That does not extend to `neurovision`: its experiment file overrides the training
loss, so a gap against it is architecture and loss together (`experiments.md`
note 76).

### Test-split results as they stand — measured, `outputs/eval_test/summary.csv`

| Metric | ET | TC | WT | mean |
|---|---|---|---|---|
| Dice | 0.8587 | 0.9157 | 0.9354 | 0.9033 |
| IoU | 0.7893 | 0.8659 | 0.8837 | 0.8463 |
| HD95 (mm) | 4.018 | 5.209 | 5.356 | 5.009 |

n = 189 for every row except **HD95 ET, where n = 183**: 6 cases are NaN
because exactly one side of the region was empty, which `hd95()` deliberately
does not collapse into a number. Both-empty is overridden to 0.0 (correctly
predicting "no tumor here" is not a boundary error and must not vanish from a
NaN-skipping mean). The old BraTS 373.13 mm penalty is deliberately not used —
it turns HD95 into a high-variance Dice proxy and would undercut the
boundary-accuracy claim.

`gt_empty_ET` on the test split is 0.0265 (5 of 189 cases), so those five score
ET Dice as empty-vs-empty rather than by real overlap.

HD95 is in **millimetres** here because `evaluate.py` passes `spacing` from
`meta.json`. The trainer's validation HD95 is in **voxels** and is a monitoring
signal only — it must never enter a results table. Same for `val/dice_mean`,
which the run of record logged at overlap 0.5 but which `_baseline_common`
computes at 0.25; only `scripts/evaluate.py` output is reportable.

### Known reproducibility gaps in this run

1. **No commit SHA was recorded.** `notebooks/kaggle_train.ipynb` clones
   `GIT_REF = "main"`, and W&B captured no git metadata, so the exact source
   revision that produced `nz5y7li7` is not recoverable — only that it was
   `main` between 2026-08-01 16:30 and 2026-08-02 12:15 UTC (commits `3144175`
   through `9665c70`). **Fix for every future run: set `GIT_REF` to a commit
   SHA, not a branch name.** `scripts/reproduce.sh train` prints this reminder.
2. Neither the training nor the evaluation notebook writes its own wall-clock
   timing; the numbers in §7 were reconstructed from W&B's `_runtime`.
3. The `epochs=200` / `val_interval=2` overrides were typed into the notebook's
   `OVERRIDES` list for that session and are not preserved anywhere in the
   repository — they were recovered for this document from the W&B config
   snapshot. An experiment file, or a checkpoint-config diff printed at
   startup, would have made this unnecessary.

---

## 9. Conventions that change the numbers

These are choices, not defaults, and each one is invisible in a results table
unless stated:

| Convention | Setting | Effect if changed |
|---|---|---|
| Empty-region scoring | `ignore_empty=False` (BraTS) | Region absent from GT scores Dice 1.0 when the prediction is also empty. Affects 2.6% of cases (ET) |
| Discretization | sigmoid + per-channel threshold 0.5. **No argmax anywhere** | The three regions are nested and overlapping; argmax is wrong twice over |
| Component filtering | `min_component_size: 50`, `connectivity: 1`, `keep_largest_only: false` | Speckle removal costs HD95 far more than Dice |
| Nesting | `enforce_nesting: true`, applied **last**, unioning inner into outer | Intersecting instead would delete confident ET voxels because the weaker TC channel missed them |
| ET volume trick | `et_min_volume: 0` — **off** | Turning it on buys headline ET Dice by zeroing small ET predictions. It launders the exact overconfidence the calibration claim exists to expose. If ever used, say so |
| Evaluation geometry | Metrics in **cropped** space, predictions saved **uncropped** | Numerically identical either way; uncropping matters only for the saved artifact being valid BraTS geometry |
| Sliding window (reporting) | roi 96³, overlap **0.5**, gaussian blending | Training-time validation uses a cheaper overlap and is not comparable |

Statistical reporting (`src/neurovision/analysis/statistics.py`): every "A beats
B" claim goes through `compare_models`, which pairs on `case_id`, resamples
**case indices** into the difference array (not the two score arrays
independently), reports a paired bootstrap CI *and* a Wilcoxon signed-rank test,
and applies Holm–Bonferroni across the whole table in one family. The family
must be fixed **before** looking at p-values. `verdict` is conservative:
`inconclusive` if *either* the CI contains 0 or the adjusted p exceeds alpha.

---

## 10. Verifying a fresh checkout

```bash
git clone https://github.com/AmishhYadav/NeuroVision-X.git
cd NeuroVision-X
uv venv --python 3.11 .venv
# `uv venv` creates no pip, so install through uv. app/backend/requirements.txt
# (FastAPI, uvicorn, python-multipart) is needed by the app tests in the suite.
uv pip install --python .venv/bin/python -r requirements.txt -r app/backend/requirements.txt -e .

./scripts/reproduce.sh verify     # ~2,460 tests ~75 s, smoke test ~4 s, ruff
./scripts/reproduce.sh            # what has and has not been produced here

# The interpretable pipeline, all CPU. `pipeline` runs once per segmentation.
./scripts/reproduce.sh atlas      # SRI24 download + the Phase 0 alignment gate
PIPELINE_TAG=gt ./scripts/reproduce.sh pipeline
PIPELINE_SOURCE=prediction PIPELINE_TAG=neurovision \
  PIPELINE_EVAL_DIR=outputs/neurovision/eval_test ./scripts/reproduce.sh pipeline
./scripts/reproduce.sh phase5     # report agreement + population anatomy
```

**Rehearsed from a clean clone 2026-09-27 (P2.5b):** 2456 passed, 37
skipped, smoke test passed, ruff clean -- after three stale points were fixed:
the install line (no pip in a `uv venv`; the backend requirements were
missing, so two app test modules failed to import), a gatekeeper test that
read the gitignored calibrated `thresholds.json` (it now skips without it),
and one E501 that failed `verify`'s ruff step. `thresholds.json` itself cannot
be regenerated on a fresh clone -- it needs the QC-model checkpoint and saved
val logits, which do not travel with the repository (§11); the clinical gate
works on a fresh clone only after those are restored and
`python scripts/calibrate_gatekeeper.py model=segqc` is re-run.

`scripts/smoke_test.py` runs the real pipeline — real `Dataset`, real MONAI
transforms, real registry-built model and loss, real `Trainer`, real
checkpointing, real sliding-window validation — against two synthetic
preprocessed cases, in about 4 seconds. Run it before every Kaggle session.

**What a green CPU suite does not prove.** Three CUDA-only faults have shipped
past it: a metrics device mismatch in `evaluate.py`, the CuPy HD95 failure in
`Trainer.validate`, and an RNG-restore `TypeError` on GPU resume (found at
epoch 130 of a real run, after 296 local tests passed). Any code touching
`.numpy()`, a device transfer, or a MONAI metric needs to be read with "what if
this tensor is on CUDA?" in mind, because no local test will ask.

---

## 11. Regenerable artifacts and how to rebuild them

On 2026-08-19 this project reclaimed 75 GB by deleting volume-sized artifacts
(free space went from 58 GiB to 133 GiB). If a directory named below is
missing, it was deleted deliberately, not lost — this section is how to get it
back.

**The principle.** `logits/`, `predictions/`, `uncertainty/` are **caches, not
results**. They cost 3.4 GB per model per split and are rebuilt on demand.
Results are `per_case_metrics.csv`, `summary.csv`, `eval_config.yaml` and the
`compare_*` tables — all under 1 MB and kept permanently.

### Saved logits: what exists

**Saved fp16 logits, the artifact every re-scoring plan runs on** (inventory checked 2026-12-22; note
that `neurovision`'s live directories are nested one level deeper than the others, so a
`outputs/*/logits` glob misses them):

| Run | val (187) | test (189) | SSA (60) | PED (99) |
|---|---|---|---|---|
| `neurovision` | `outputs/neurovision/eval_val/logits` | `outputs/neurovision/eval_test/logits` | `outputs/eval_ssa_neurovision/logits` | `outputs/eval_ped_neurovision/logits` |
| `baseline_unet3d` | `outputs/eval_val_baseline_unet3d/logits` | `outputs/eval_test_baseline_unet3d/logits` | `outputs/eval_ssa_baseline_unet3d/logits` | `outputs/eval_ped_baseline_unet3d/logits` |
| `neurovision_heavy_aug` | `outputs/eval_val_neurovision_heavy_aug/logits` | `outputs/eval_test_neurovision_heavy_aug/logits` | `outputs/eval_ssa_neurovision_heavy_aug/logits` | `outputs/eval_ped_neurovision_heavy_aug/logits` |
| `neurovision_seed43` | `outputs/eval_val_neurovision_seed43/logits` | `outputs/eval_test_neurovision_seed43/logits` | `outputs/eval_ssa_neurovision_seed43/logits` | `outputs/eval_ped_neurovision_seed43/logits` |
| nnU-Net Gate A (TTA on; W2.6, note 68) | `outputs/nnunet_gatea_probs/eval_val/logits` | `outputs/nnunet_gatea_probs/eval_test/logits` | `outputs/nnunet_gatea_probs/eval_ssa/logits` | `outputs/nnunet_gatea_probs/eval_ped/logits` |
| `baseline_unet3d_seed43` | — | `outputs/eval_test_baseline_unet3d_seed43/logits` | `outputs/eval_ssa_baseline_unet3d_seed43/logits` | `outputs/eval_ped_baseline_unet3d_seed43/logits` |
| `capacity_control_unet3d_r2` | — | `outputs/eval_test_capacity_control_r2/logits` | — | — |
| `ablation_content_only_gate` | — | — | — | — |
| `capacity_control` (original) | — | — | — | — |

Also saved: `outputs/eval_ft_*`, `outputs/eval_d2_heldout_*`, `outputs/eval_pooled_test_neurovision_pooled` and
`outputs/lockbox_{ssa35,ucsf}/eval_*`, each with a `logits/` directory.

About 91 GB by `du` for every `logits/` directory under `outputs/` (2026-12-22). Check free space with `df -h` before a
large pull or run. The "What was deleted" lists below say what each disk reclaim removed. The five
rows with all four splits mean lesion-wise re-scoring and the whole conformal phase need **zero inference**.
`ablation_content_only_gate` has no saved volume artifact at all but its checkpoint survives, so it costs one CPU pass
per split to bring back: ~4.5 h for test at the measured ~1.4 min/case.

### Rebuild commands

| Artifact | Rebuild command | Cost |
|---|---|---|
| `predictions/` | Reconstruct from `logits/` via `postprocess_logits`, using that run's own `eval_config.yaml` | Verified exact: recomputed test Dice reproduced the published `summary.csv` value to a delta of 0 (ET 0.870859 vs 0.870859) |
| `logits/` | `scripts/evaluate.py` with `save_logits` enabled, on the Mac CPU | ~1.4 min/case → ~4.5 h for a 189-case split (note 48). Requires the run's checkpoint to still exist |
| `uncertainty/` | `scripts/evaluate.py` with `inference.mc_dropout.enabled=true` | 48 s/case on the Mac CPU at N=10 → ~2.5 h for a 189-case split |
| `outputs/burden_*` | `scripts/burden.py` | Cheap CPU regeneration from predictions |
| `outputs/localize_*` | `scripts/localize.py` | Cheap CPU regeneration from predictions |
| `outputs/report_*` | `scripts/report.py` | Cheap CPU regeneration from `burden.csv` + `anatomy.csv` + `anatomy_summary.csv` |
| `outputs/calibration_*` | `scripts/calibrate.py` | Cheap CPU regeneration from per-case metrics / logits |
| `outputs/replay_lesionwise/*` | `scripts/replay_logits.py analysis.replay.lesionwise.enabled=true`, **from `.venv-analysis`** | ~1.8 s/case → ~30 min for all 1,070 cases across both models and four splits. Rebuilt from `logits/` alone, no checkpoint needed |
| `outputs/conformal/*` | `scripts/conformal.py calibration.conformal.calib_dir=... apply_dirs=[...]` | ~0.73 s/case for the loss curves, plus ~1.8 s/case for the self-consistency replay. ~10 min per model for all four splits |
| `outputs/confidence/*` | `scripts/score_confidence.py` | One sliding-window pass per case on CPU. Requires a checkpoint with a confidence head — `neurovision` only, never `baseline_unet3d` |

**A note on `curves.npz`, because it is a new KIND of artifact here.** Everything
above this line is either a cache (regenerable, volume-sized) or a result
(small, permanent). `outputs/conformal/*/curves.npz` is neither: it is a
**sufficient statistic** — a few hundred integers per case recording, at each
threshold in the grid, how many voxels the mask holds and how many true voxels
it misses. Every conformal number derives from it by arithmetic, so
recalibrating at a new α costs milliseconds rather than another full pass over
17 GB of logits. It is ~100 KB per split, so keep it permanently; it is the
one artifact here that makes Phase B cheap to revisit.

### Precondition: the checkpoint must still exist

A cache is only regenerable while its checkpoint exists. Before deleting any
volume dump, resolve the `checkpoint:` path inside that run's own
`eval_config.yaml` and confirm the file is still present.

**Two checkpoints in this project are permanently lost:**

| Checkpoint | Was written to |
|---|---|
| `capacity_control_unet3d` | `/tmp/capout/checkpoints/best.pt` |
| `baseline_unet3d` (the superseded 200-epoch run) | `~/Downloads` |

The two surviving checkpoints:

| Checkpoint | Path | Size |
|---|---|---|
| `neurovision` | `outputs/neurovision/checkpoints/{best,last}.pt` | 405 MB each |
| `baseline_unet3d` (80-epoch / 64³) | `outputs/checkpoints/baseline_unet3d/{best,last}.pt` | 147 MB each |

### What was deleted on 2026-08-19, and why

| Deleted | Reason |
|---|---|
| `BraTS2021_Training_Data.tar` (12 GB) | Redundant — byte-identical content to the extracted tree, verified by member count 6255 = 1251 cases × 5 files |
| `predictions/` for 9 of 10 eval directories | Each had an intact sibling `logits/`, so it is exactly reconstructible (see above) |
| `data/raw/` and `data/external/` (42 GB) | Re-downloadable; SHA-256 manifests committed to `docs/data_manifests/` |
| Volume dumps of `eval_test_capacity_control` and `baseline_unet3d_e130` | Checkpoints no longer exist for either run — irrecoverable, kept only as long as they were unneeded |

**One deliberate exception: `outputs/eval_test/predictions` was kept.** It has
no sibling `logits/` and its checkpoint is gone, so it is irreplaceable — and
it backs the patch-size hypothesis recorded in `docs/research_docs/experiments.md` note 18
(the superseded 96³ U-Net produces the better structured report despite lower
Dice).

See `docs/gpu_session_checklist.md` for the companion rule: only checkpoints
and logs come back from a GPU box, never caches.

### What was deleted on 2026-09-15, and why

Second reclaim: **83 GB** (free space 36 GiB → 119 GiB; `outputs/` 128 GB → 23 GB).
Every entry is a cache whose result is already a small CSV or a numbered note,
and whose checkpoint (where one is needed to rebuild) still exists.

| Deleted | Size | Why it was safe | Rebuild |
|---|---|---|---|
| `outputs/ambiguity_*/**/*.npz` (87 dirs) | 45 GB | Branch-disagreement analysis closed — notes 35, 37, 38 (Gate 1 partial, Gate 2 partial, P2 null). The `ambiguity_summary.csv` / `ambiguity_manifest.csv` per dir were **kept** | `scripts/extract_ambiguity_serial.py`, `neurovision` best.pt, ~94 s/case on the M4 |
| `data/raw/brats2021_dl` | 12 GB | Re-downloaded 2026-09-01 only to feed the nnU-Net export; SHA-256 manifests in `docs/data_manifests/` | Re-download |
| `outputs/nnunet_raw` | 10 GB | G1 export; GPU track parked | `scripts/export_nnunet_dataset.py` after the re-download, minutes |
| `uncertainty/` under `eval_test_baseline_unet3d`, `baseline_unet3d_80ep_mc/eval_test`, `mc_ped`, `mc_ssa` | 9.6 GB | MC-dropout caches; note 39 settled that single-pass entropy is equivalent. `uncertainty_summary.csv` and `per_case_metrics.csv` **kept** | `scripts/evaluate.py inference.mc_dropout.enabled=true`, ~2.5 h per 189-case split on CPU |
| `outputs/gates_*/**/*.npz`, `outputs/gatespred_*/**/*.npz` | 1.9 GB | Exploratory gate read-out (note 34). The `gate_*.csv` results **kept** | `scripts/extract_gates.py` |
| `outputs/roi_sweep/neurovision_roi96/predictions` | 1.6 GB | Inference-ROI hypothesis refuted (note 36); CSVs kept | `scripts/evaluate.py` at ROI 96³, ~25 min |
| `outputs/kaggle_kernels/d0-probe/kernel_output/{checkpoints,repo,wandb}`, `nnunet-probe/kernel_output/nnUNet_preprocessed` | 1.6 GB | 2-epoch probe checkpoints and nnU-Net's preprocessed cache; logs kept | Not needed |
| `outputs/ablation_content_only_gate/.../epoch_0078.pt`, `epoch_0079.pt` | 0.8 GB | `last.pt` *is* epoch 79 (verified by loading); `best.pt` kept | — |
| `outputs/kaggle_upload/` | 0 GB real | Hard-link tree of `data/preprocessed/brats` (same inodes), staged for the upload that already happened. `data/preprocessed/brats` untouched — 1,253 entries after deletion | — |

**Kept on purpose:** all eight `logits/` directories (~19 GB — the re-scoring
artifact, listed under "Saved logits" above), the three surviving checkpoints, the
irreplaceable `outputs/eval_test/predictions`, and `outputs/conformal/*/curves.npz`.

### What was deleted on 2026-09-27, and why

Third reclaim: **~13 GiB** (free space 52 GiB → 65 GiB). Nothing here needs a
rebuild to reproduce any published number.

| Deleted | Size | Why it was safe | Rebuild |
|---|---|---|---|
| `outputs/kaggle_kernels/d0-run3/kernel_output/checkpoints/{best,last}.pt` | 0.8 GB | Byte-identical (`cmp`) to `outputs/neurovision_heavy_aug/checkpoints/{best,last}.pt`, which are kept | — |
| `outputs/kaggle_kernels/d0-run2/kernel_output/checkpoints/*.pt` | 1.6 GB | D0 session-2 checkpoints (epoch 68/69), superseded by the epoch-79 final | — |
| `outputs/kaggle_kernels/d1-seed43-s1/kernel_output/checkpoints/*.pt` | 1.6 GB | D1 session-1 checkpoints (epoch 32/33), superseded by `outputs/neurovision_seed43/checkpoints/best.pt` (epoch 79) | — |
| `predictions/` under `eval_{test,ssa,ped}_{neurovision,baseline_unet3d}_seed43` | 5.9 GB | Each has its sibling `logits/`, so exactly reconstructible | `postprocess_logits` from `logits/` with that run's `eval_config.yaml` |
| `outputs/clinical_jobs/` except `9c2cc294…` | 1.1 GB | Old demo upload jobs; `9c2cc294` kept for the P0.7 twin eyeball | Re-upload the DICOM zip at `/clinical` |

Kernel logs, `repo/` and `wandb/` under each `kaggle_kernels/*` dir were kept.

---

## 12. D3 cross-fitted fine-tune (note 58): regenerating the numbers

The four fine-tunes ran on Kaggle (`GIT_REF fb8b1b4`, `save_logits=true`). Their logits were pulled to
`outputs/eval_ft_{ssa,ped}_cf{0,1}/`. Everything below runs on the Mac CPU from those logits; no
checkpoint is needed.

**The four fine-tuned `last.pt` checkpoints were copied off Kaggle on 2026-10-04** to
`outputs/neurovision_ft_{ssa,ped}_cf{0,1}/checkpoints/last.pt` (405 MB each; verified loadable, epochs
119 / 119 / 66 / 67). A second copy stays in the kernel outputs `amishyadav123/neurovision-d3-{ssa,ped}-cf{0,1}`.
The logits and per-case tables are local (`outputs/eval_ft_{ssa,ped}_cf{0,1}/`).

| Step | Command |
|---|---|
| Lesion-wise columns, once per fold (`<cohort>` = `ssa` or `ped`, `<f>` = 0 or 1) | `.venv-analysis/bin/python scripts/replay_logits.py +analysis.replay.eval_dir=outputs/eval_ft_<cohort>_cf<f> analysis.replay.prep_dir=data/preprocessed/brats_<cohort> analysis.replay.out_dir=outputs/replay_lesionwise analysis.replay.lesionwise.enabled=true data.num_workers=0` |
| Primary family (8 comparisons, one Holm correction) | `.venv/bin/python scripts/compare_family.py` (the config block in `configs/analysis/default.yaml` is the D3 family) |
| Conformal curves of the pooled fine-tuned PED logits | `.venv/bin/python scripts/conformal.py calibration.conformal.calib_dir=outputs/neurovision/eval_val calibration.conformal.calib_prep_dir=data/preprocessed/brats 'calibration.conformal.apply_dirs=[outputs/eval_ft_ped_pooled]' 'calibration.conformal.apply_prep_dirs=[data/preprocessed/brats_ped]' calibration.conformal.out_dir=outputs/conformal/neurovision_ft_ped data.num_workers=0` |
| Local recalibration (counterfactual) on those curves | `.venv/bin/python scripts/local_recalibration.py '~analysis.local_recalibration.models' '+analysis.local_recalibration.models={neurovision_ft_ped:{conformal_dir:outputs/conformal/neurovision_ft_ped,cohorts:{ped:eval_ft_ped_pooled}}}' analysis.local_recalibration.out_dir=outputs/local_recalibration_ft_ped` |

`outputs/eval_ft_ped_pooled` is a pooled directory: symlinks to the logits of both PED folds plus the two
`per_case_metrics.csv` files concatenated. The conformal fit is on the frozen BraTS val split
(`outputs/neurovision/eval_val`); only the PED curves are used downstream. Outputs:
`outputs/compare_family/d3_finetune_crossfit/family.csv`, `outputs/conformal/neurovision_ft_ped`,
`outputs/local_recalibration_ft_ped`. The duplicate-case sensitivity family
(`outputs/compare_family/d3_finetune_crossfit_sens_nodup`, n = 97) drops BraTS-PED-00121-000 and
BraTS-PED-00137-000 (an upstream byte-identical duplicate) from every table via
`compare_family.exclude_case_ids`; an id matching no row raises, and the empty default is byte-identical
to the primary run (checked with `cmp`):

```
.venv/bin/python scripts/compare_family.py \
  'analysis.compare_family.exclude_case_ids=[BraTS-PED-00121-000,BraTS-PED-00137-000]' \
  analysis.compare_family.name=d3_finetune_crossfit_sens_nodup
```

The post-hoc label-composition table in note 58 (reference NCR/ED/ET shares from `meta.json`, predicted
TC/WT voxel ratios from saved logits at logit > 0) is regenerated by
`.venv/bin/python scripts/label_composition.py` (config `analysis.label_composition`), writing
`outputs/label_composition/{summary,reference_per_case,prediction_per_case}.csv`.

## 13. Phase 2 (notes 84 onwards): regenerating the numbers

Each analysis below reads tracked files under `results/` unless the last column says otherwise, runs on the Mac CPU,
refuses a non-empty output folder unless `overwrite=true`, and is mirrored with `scripts/sync_results.py`.

| Result | Command | Also needs |
|---|---|---|
| Paediatric core by tissue (note 84) | `.venv/bin/python scripts/ped_decomposition.py` | `data/raw/brats_ped_2024` (hashes in `docs/data_manifests/brats_ped_2024_seg_sha256.txt`), `data/preprocessed/brats_ped`, the saved PED logits of §11 |
| Tumour volume with an interval (note 85) | `.venv/bin/python scripts/volume_interval.py` | the masks of the two RSNA-MICCAI DICOM runs (`outputs/real_dicom_validation*`) for the DICOM arm |
| Width of the volume band as a warning (note 86) | `.venv/bin/python scripts/band_width_gate.py` | nothing |
| Unlabelled scans in place of outlined ones, and the halved level (note 89) | `.venv/bin/python scripts/unlabelled_site.py` | nothing |
| The halved level on scans made worse on purpose (note 89, addition) | `.venv/bin/python scripts/ladder_margin.py` | nothing |
| A few outlined cases: check or refit (note 90) | `.venv/bin/python scripts/margin_check.py` | nothing |
| Very small tumour cores (note 92) | `.venv/bin/python scripts/small_core.py` | nothing |
| Onboarding kit v4 (`results/onboarding/*_v4`) | `scripts/onboard_site.py`, commands in `docs/research/capstone_onboarding_kit_spec.md` | the cohort's preprocessed cases |
| Before/after treatment, Parts 1 to 3 | `.venv/bin/python scripts/after_treatment.py` | `outputs/after_treatment/scored/`, from the notebooks below |
| Skull removed from scans that had none (note 88) | `.venv/bin/python scripts/skull_strip_score.py --masks outputs/skull_strip/masks outputs/skull_strip/masks_outline` | `outputs/skull_strip/{registered,masks,masks_outline,scored}`, from the notebooks below; `masks_outline` is each study's own non-zero region |
| Two diameters (`two_diameters_protocol.md`) | `.venv/bin/python scripts/two_diameters.py` (stage `measure` about 40 minutes and resumable, stage `read` seconds) | the saved logits of §11 and the preprocessed cohorts; Part 2, `stage=images`, needs `outputs/diameters/scored/` from `build_diameters.py` |
| An expert's own ruler (`expert_ruler_protocol.md`) | `.venv/bin/python scripts/expert_ruler.py stage=fetch`, then `stage=measure` (about four minutes), then `stage=read` (seconds) | public files of LUMIERE on Figshare (non-commercial use; masks and the expert's table stay in `outputs/expert_ruler/`, never in the repository; hashes in `docs/data_manifests/lumiere_masks_sha256.txt`) |
| Uneven brightness (`shading_protocol.md`) | `.venv/bin/python scripts/shading_effect.py stage=val`, then `stage=test` | `outputs/shading/{fields,scored}`, from the lines and notebooks below |

**Thresholds of the model trained with heavy augmentation** (question 5 of the uneven-brightness study), about 4 minutes from
its saved logits; the settings are those of the published thresholds:

```
.venv/bin/python scripts/conformal_v2.py analysis.conformal_v2.out_dir=outputs/conformal_v2_heavy_aug \
  '~analysis.conformal_v2.models.neurovision' '~analysis.conformal_v2.models.baseline_unet3d' \
  '~analysis.conformal_v2.models.nnunet_gatea' \
  '+analysis.conformal_v2.models.neurovision_heavy_aug={eval_dirs: {val: outputs/eval_val_neurovision_heavy_aug, test: outputs/eval_test_neurovision_heavy_aug, ssa: outputs/eval_ssa_neurovision_heavy_aug, ped: outputs/eval_ped_neurovision_heavy_aug}}' \
  analysis.conformal_v2.postprocess=false
```

**Brightness fields (uneven-brightness study).** Made on the Mac, about 1.7 h on three cores, so that one computer makes all of them.
For each cohort: `.venv/bin/python scripts/shading_fields.py --prep data/preprocessed/<cohort> --splits configs/data/<splits>.yaml
--split <val|test> --out outputs/shading/fields/<name> --workers 3 --conditions none:0` (BraTS validation adds `bias:4`, BraTS test
`bias:2 bias:3 bias:4`). `<name>` is `val`, `test`, `ssa`, `ped`, `lockbox_ssa35` or `ucsf`. The six folders go to Kaggle as the private
dataset `neurovision-shading-fields`, folder names kept. Repeating a run gives the same fields to the bit only with
`ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1`, which the script sets.

**Kaggle notebooks are generated, never edited by hand.** From `scripts/kaggle_kernels/`:
`../../.venv/bin/python build_<name>.py <full commit SHA> <kaggle user> ...` writes a private notebook under
`outputs/kaggle_kernels/<name>/`; push it with `kaggle kernels push -p <that folder>`. Each notebook checks out the
commit it was built for and checks the hash of every checkpoint it loads.

| Builder | What it does | Accelerator |
|---|---|---|
| `build_mu_prep.py` | downloads MU-Glioma-Post against its manifest, checks and prepares it | CPU |
| `build_mu_today.py` | today's three models on the after-treatment visits, after a bridge on ten BraTS cases | T4 |
| `build_prepost_session.py` | one training session of the before-and-after model; the next session resumes from it | T4 |
| `build_prepost_eval.py` | scores that model on every cohort it may see | T4 |
| `build_ss_register.py` | registers the 90 RSNA-MICCAI DICOM studies (no skull), from the competition's own copy | CPU |
| `build_skull_strip.py` | seven brain masks, then the deployed model on each | T4 |
| `build_warsaw_fetch.py` | downloads and checks the sealed cohort; no image intensity is read, no model runs | CPU |
| `build_warsaw_prep.py`, `build_warsaw_score.py` | prepare and score the sealed cohort; both refuse to be built without the DOI of the deposited protocol | CPU, T4 |
| `build_hospital.py` | whole-head examinations of UPenn-GBM through the tool's front end; `val` chooses, `test` is read once | CPU |
| `build_mets_prep.py`, `build_mets_score.py` | prepares the 200 patients with brain metastases, then three models on them | CPU, T4 |
| `build_shading.py` | uneven brightness: `val` (choice), then `test`, both with the brightness fields above; `trained` scores the model trained with heavy augmentation and needs no fields | T4 |
| `build_diameters.py` | the deployed model on the test scans with thick slices, noise and a bias field, keeping the masks (Part 2 of the diameter study) | T4 |

RSNA-MICCAI images are read inside Kaggle from the competition and never uploaded anywhere.
