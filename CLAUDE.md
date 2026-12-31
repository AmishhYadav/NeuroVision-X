# CLAUDE.md — NeuroVision-X

Project instructions for Claude Code. Read this before doing anything in this repo.

**The long-form records live where they belong**, not in this file:

| File | What it holds |
|---|---|
| `docs/research/MasterPlan.md` | **THE ACTIVE PLAN (from 2026-11-15).** Read it before planning any work. Starting cold? §B1–B3 are the goal and the binding rules, §B5 is the board. The Milestone 4–5 plan is in git history |
| `docs/research/phase2_measurement_plan.md` | **The phase in progress (from 2026-12-30): from a mask to a measurement, before and after treatment.** Its last section says where it stands and the exact next steps. Plain-language version: `phase2_explained.md`; the way to real use: `path_to_practice.md` |
| `docs/research_docs/project_review_2026-11-15.md` | Why the plan changed: the owner's review of the science, the process, the paper and the semester report |
| `docs/research_docs/` | **Everything the paper is written from** — results, claims, pre-registrations, protocols, reproducibility. Index: its `README.md` |
| `docs/research_docs/experiments.md` | Every run and every measured result, numbered notes |
| `docs/research_docs/claims_and_evidence.md` | The gate on what may be written. A claim not in that table does not go in the paper |
| `docs/research_docs/lessons.md` | The traps, with evidence. Each one already cost GPU hours, a wrong number, or a silent bug |
| *(removed 2026-11-24)* | `docs/archive/` (old plans, Milestone 1–3 build record): `git show c1f0ffd:docs/archive/<file>` |
| `docs/gpu_session_checklist.md` | Rules for a GPU session, each written against a loss already suffered |
| `docs/research_docs/reproducibility.md` | Which artifacts are caches, and the exact command to rebuild each |
| `docs/research_docs/gpu_ledger.md` | Every GPU session, in time order. Never in the board |
| `results/` | Tracked mirror of the small result files under `outputs/` (`scripts/sync_results.py`). Notes cite these paths |
| `docs/research_docs/project_history.md` | The whole journey in time order — every build, GPU run, result, dead claim and major decision. Add a line when a gate fires |

---

## What this project is

**NeuroVision-X** — 3D brain tumour segmentation on BraTS multi-modal MRI (T1, T1CE, T2, FLAIR),
wrapped in a clinical-imaging pipeline.

Model: dual encoder (3D CNN + Swin Transformer) → adaptive gated cross-attention fusion → U-Net
decoder → three heads (segmentation, confidence, boundary). Plus MC-dropout uncertainty, calibration,
explainability, an atlas-based anatomical report, and a demo viewer with live upload.

**The thesis (rewritten 2026-11-15, `MasterPlan.md` §B1; second clause corrected 2026-12-03):**

> A conformal bound and a refusal gate around a tumour segmentation model hold where the data are
> exchangeable with the calibration set. Under acquisition and population change the bound degrades
> for every model, and a stronger model changes the size of the violation cell by cell, not the
> count. Where the label definition changes it fails outright for every model and no threshold
> repairs it. The gate sees bad masks, not changed cohorts. We measure each failure, and what local
> data restores.

**Not** "a stronger model shrinks the damage" — retired 2026-12-03 (internal review M4): all three
models violate 7 of 12 shifted WT/TC cells; nnU-Net is lower in 6/6 PED cells but higher in 4/6 SSA cells.

**Not** "fails in proportion to the shift" — the 2026-09-26 wording. Three cohorts cannot order
shifts by size, and the largest failure (PED tumour core) is mostly a label-definition mismatch.
The severity ladder (`MasterPlan.md` W3.2, note 71, C36) found graded degradation only for some
synthetic corruptions; it does not order SSA and PED by shift size, so this wording stays retired.

**Not** "safe to deploy on data it was not trained on" — that was the Milestone 4 thesis and note 47
refuted it (paediatric silent-failure rate 49.5%; the gate is nearly inert on SSA).
**Not** "reliability, not raw accuracy" — that was the Milestone 1–3 framing and the data refuted it.
**Not** a SOTA architecture claim — the founding hypothesis returned a pre-registered null.

**What this is for:** a college course project (semester demo and report delivered 2026-11-24), then the
author's capstone (summer 2027), plus a journal paper (working target: IEEE JBHI).
Not a product, not deployed, not for clinical use.

The author is new to deep learning. Explain non-obvious choices in comments and in the chat response.
Prefer clear code over clever code.

---

## Orchestration model

**You (the main session) design, review and verify.** Subagents write whole modules; you make small
changes yourself, and you check everything a subagent returns.

| Do yourself | Delegate |
|---|---|
| Architecture and research decisions, trade-off analysis | `py-implementer` — a new module or a substantial refactor, with its tests |
| Writing the **spec** a subagent implements | `docs-writer` — docstrings, README, appending to `docs/research_docs/experiments.md` |
| **Review and verification** of whatever a subagent returns | |
| Reading and interpreting results, metrics, failure modes; the research claim, statistics, the paper | |
| **Explaining it back to me** — I am learning, this is not optional | |
| Small fixes, config, requirements files, docs, plan and status updates | |

**Delegate a `.py` change when it is a self-contained module or a substantial refactor**, so I can
read the module as one artifact with its own tests, built from a spec that survives regeneration.
Make small fixes directly and describe them in the response.

**Review and verification stay in the main session.** A subagent's report is a claim to check, not a
result. Before you show me the work: read the whole diff against the spec and the hard constraints
(checklist: `.claude/docs/REVIEW_CHECKLIST.md`), run the tests and lint yourself, spot-check numbers by
hand, and try the edge cases. Do not hand review or verification to any subagent.

Standard loop: decide the design → write a precise spec → `py-implementer` in the background, while
you keep talking to me → review and verify it yourself → explain in plain terms, iterate.

A subagent starts with no memory of our conversation, so **restate the relevant hard constraints in
every spec**. If the design or a constraint came back wrong, fix the spec and re-delegate; patch only
small defects yourself. **Never delegate more than one module per invocation** — I need to read and
understand each piece.

---

## Hard constraints — do not violate these

1. **Training code runs unmodified on any single CUDA card with ≥16 GB VRAM, and survives a session
   kill at any point.** 16 GB is the *portability floor*, not the target — a config may opt into more
   (college GPU access since 2026-08-19) but must still be runnable at 16 GB, if necessary with
   gradient checkpointing on. The card is never assumed present at import time. For any Kaggle
   fallback: request `machine_shape: NvidiaTeslaT4`; **the P100 is unusable** (stock PyTorch targets
   sm_70+, P100 is sm_60).
2. **No hardcoded paths, ever.** Every path comes from config. The same code runs on macOS and Linux.
3. **No CUDA-only assumptions.** Device resolved once from config via `get_device()`. Code runs on CPU
   for tests.
4. **Every training script supports full resume** — model, optimizer, scheduler, AMP scaler, epoch,
   global step, RNG states, W&B run ID. A shared cluster preempts jobs; resume is the foundation.
5. **AMP on by default** for CUDA, off for CPU/MPS.
6. **Default patch size is 96³.** Do not raise it without being asked. (The trained comparison family
   is at 64³ — see `docs/research_docs/experiments.md`.)
7. **No new dependency without asking first.** The stack below is fixed. Approved additions for
   Milestone 4 are isolated in `requirements-analysis.txt` and `requirements-clinical.txt`; the root
   `requirements.txt` stays unchanged.
8. **Every model component ships with a CPU shape test** on tiny tensors, running in under a second.

---

## Machine split

| Machine | Role |
|---|---|
| MacBook Pro M4 (local) | All code, preprocessing, tests, evaluation, explainability, figures, docs, paper |
| Dedicated GPU (college cluster) | Gradient descent only |
| Kaggle GPU (fallback) | Same role, rationed and session-capped; keep configs runnable there |

If it can run on a CPU, it does not belong in a GPU session. Deterministic evaluation measures **~1.4 min/case** on the M4 at `sw_batch_size=1` — all 189 test
cases in ~4.5 h (measured 2026-09-20, note 48). Only checkpoints and logs cross the wire
back from the GPU box; not `predictions/` or `uncertainty/`, which are caches and are cheaper to
rebuild locally. Pull `logits/` only when rebuilding them on the Mac would cost more than the transfer
(as for the D3 fine-tunes, `reproducibility.md` §12).

**Use `device="cpu"` for all local tests, never MPS.** MPS 3D convolution support is incomplete and
fails silently or obscurely. The Mac is a correctness harness, not a compute device.

**Only one heavy local job at a time.** Parallel shards exhausted application memory twice.

---

## Stack — fixed

Python 3.11 · PyTorch · **MONAI** (transforms, `CacheDataset`, SwinUNETR, sliding-window inference,
metrics — prefer MONAI over hand-rolling) · Nibabel, SimpleITK · NumPy, Pandas · **Hydra** for all
config · **Weights & Biases** as the only tracker · Captum · pytest, Ruff (with `I`), Black · scipy /
scikit-image.

**Not used:** Optuna, Docker (until release), Git LFS, mypy, isort, OpenCV, PyTorch Lightning, MONAI
bundles (until release), TensorBoard, MLflow.

---

## Repository layout

```
src/neurovision/    data/ models/{encoders,fusion,decoder,heads} losses/ metrics/
                    training/ inference/ uncertainty/ anatomy/ reporting/ analysis/
                    explainability/ visualization/ utils/
scripts/            CLI entry points, all Hydra-driven off configs/config.yaml
configs/            data/ model/ training/ inference/ calibration/ explainability/
                    anatomy/ analysis/ experiment/
app/                backend/ (FastAPI) + frontend/ (Vite + React + TS + Tailwind)
knowledge/          versioned knowledge base (eloquence map, lobes, involvement groups)
tests/ docs/ notebooks/ outputs/ (gitignored)
```

Three parallel registries — models, losses, fusion blocks — all `@register_*("name")` decorators over
a `build_*(cfg)` function, looked up by a string in config. A new one must be imported in its
package's `__init__.py` for the decorator to run.

---

## Coding conventions

- Type hints and short Google-style docstrings on all public functions.
- Config objects passed in; never read global state inside a module.
- Registry pattern for models and losses so experiments are selected by string in config.
- `logging` module, never bare `print` in library code.
- Tensor shapes documented as `(B, C, D, H, W)`.
- Randomness only through the seeded generator in `utils/seed.py`.

---

## Testing rules

- Every model component gets a shape test on tiny random tensors, CPU, under a second.
- Losses and metrics get tests against hand-computed values (perfect prediction → Dice 1.0).
- Data pipeline tests use synthetic volumes, never real BraTS data.
- The full suite runs on the Mac, on CPU, in about two minutes (115 s for 3,350 tests, 2026-12-22). Keep
  it there: each new test runs in under a second, and a test needing a GPU does not belong in the suite.
- Run **plain `pytest`**, as `.venv/bin/python -m pytest` (`python` and `ruff` are not on PATH; use
  `.venv/bin/`) — `pyproject.toml` already sets `addopts = "-q"`, so a second `-q` stacks to
  `-qq` and silently drops the pass count.
- **An analysis fix is not verified by its unit tests.** It is verified by re-running the real
  analysis and checking the output moved in the predicted direction. This project has already shipped
  a commit whose message, memory note and 1,000 green tests all claimed a circular-mask bug was fixed
  while every reported number stayed circular.

---

## How to work with me

- **One module at a time.** No large multi-file implementations in a single turn, even via subagents.
- After each module: what it does, how to run its test, what I should verify by eye.
- **Explain delegated code back to me.** A subagent wrote it; I still have to understand it.
- If a design decision has a real trade-off, pick the best option, act on it, and tell me what the
  trade-off was. Stop only for steps that only I can take, or that a constraint above says to ask about.
- If something I ask for conflicts with a constraint above, say so instead of doing it.
- Sanity-check anything touching memory (models, batch sizes, caching) against the VRAM budget first.

---

## Current status — 2026-12-31

**The live plan is `docs/research/MasterPlan.md`; its board is §B5. The work in progress is Phase 2**
(`docs/research/phase2_measurement_plan.md`, branch `measurement-phase`), which lifts the tool freeze and the ban on
model work for its own items only. Why the master plan replaced the Milestone 5
plan: `docs/research_docs/project_review_2026-11-15.md`. Short status: `docs/research_docs/status_2026-11-15.md`.
GPU sessions are logged in `docs/research_docs/gpu_ledger.md`, never in the board.

**Results are tracked.** `results/` mirrors the small files of `outputs/` (`scripts/sync_results.py`,
run it the day a result exists — MasterPlan §B3 rule 1). Cite `results/…` in notes, never a path that
exists only under `outputs/`. Checkpoint hashes: `docs/data_manifests/checkpoints.sha256`; the
checkpoints themselves are in the private Kaggle dataset `amishyadav123/neurovision-checkpoints`.

**Open right now** (all analyses of the master plan are run; both lockboxes are read, notes 78–79, C42/C43; W3.3 is
done, note 84): the Phase 2 items in its plan; **the author's deposit of the Warsaw protocol** (a third, sealed cohort: no model may see it before);
W7.4 release decisions, the author's facts in `paper/main.tex` (printed in bold; the paper is `main.tex` 8 pages + `supplement.tex` 6, JBHI limit 14 together; `extended.tex` is archived, not submitted), W5.6 round 2 and W5.7 outside
readers, W5.8 submission (2027-04-15), and W8 author explain-backs, last by the author's choice. **Binding rules:** `MasterPlan.md` §B3 — results backed up the day they exist, no new run
while one is unread, lockbox for new cohorts, tool feature freeze (`app/` changes only to fix a
measured defect or to label something honestly), no further `neurovision` training.

**Where the science stands** (authority: `docs/research_docs/claims_and_evidence.md`, read it before writing
anything). One clean positive: ET Dice **+0.0267** over a baseline U-Net (p_holm 1.4e-21, n=189; **+0.0165** on the 184 ET-present cases — quote both),
~79–80% of it not explained by parameter count (two draws, note 60). **The comparison arms did not share a loss (note 76,
2026-11-30): U-Nets used `dice_ce` without deep supervision, `neurovision` the multitask loss with it. Never write
"matched recipe" or attribute the margin to architecture.** Checked against a measured seed noise floor (D1, note 49:
+0.0021) — but **nnU-Net beats it**
(Gate A RETIRED 2026-10-12, note 61, C29: ET 0.8879 vs 0.8709, lesion-wise −0.0309), so the
architecture claim is withdrawn and C1 is quoted only against the U-Net trained on the same data and schedule. Conformal risk control holds in
distribution and is violated under shift in 7 of 12 cells, worst where the label definition differs (C13/C14);
it replicates on nnU-Net (note 62, C30; PED tumour core at every α, floor 0.486). Conformal v2 (note 69, C34): with α 0.20 binding, all three models violate 7 of 12 WT/TC shifted cells (nnU-Net's earlier 5/12 was a grid-ceiling artefact); RCPS added; in distribution the bound fails only where α sits below the model's ET miss floor. The pipeline returns a
usable mask for 85% / 78% / 24% of test / SSA / PED studies, with silent failure 4.2% / 18.3% /
49.5% (note 47). Gate C is MIXED (one cell of five). Severity ladder (note 71, C36): conformal miss rate GRADED with severity for bias, gamma (2 models), rician and motion, not thick slices (models over-segment; the miss-rate bound cannot see it); bias most damaging; stronger model flatter only for rician. Risk-targeted gate (note 72, C37, Learn-then-Test): holds on every BraTS test cell, VIOLATED on every PED cell, SSA inconclusive; the deployed gate stays (E3). Failure detection (note 70, C35): no signal wins everywhere — ensemble disagreement on test, entropy on SSA, SegQC on PED (beats entropy there, Holm); OOD score worse than entropy in 3 cells. D0 heavy augmentation and D1 seed 43 are both
12/12 inconclusive. Lockboxes: tumour core VIOLATED for all three models on 34 new BraTS-Africa cases (C42) and for
`neurovision` on 235 new UCSF patients (C43). **On UCSF patients with no tumour core nnU-Net draws one in 53 of 71,
`neurovision` in 24 (note 80, C44, exploratory; part may be label convention): the reason `neurovision` stays the
tool's model although nnU-Net is ahead in 13 of 15 cohort-region cells.** Resampling the calibration set too, 27 of 33
shifted WT/TC violations stand; UCSF tumour core turns inconclusive (note 81, C45, exploratory). A bound on both errors (missed and over-drawn) at 0.10 exists on BraTS for WT/TC under CRC, only 2 of 6 under RCPS, and tumour core violates it on every shifted cohort (note 83, C46, exploratory). The founding hypothesis is a pre-registered null.

**Phase 2 so far (all exploratory):** the paediatric core failure is one tissue, solid non-enhancing tumour (note 84, C47).
A 90% range on the tumour volume keeps its promise on BraTS, breaks in 7 of 27 cells elsewhere, never for whole tumour in
adults (note 85, C48/C49). The RSNA-MICCAI DICOM, long called "real", have NO SKULL (found 2026-12-31): the tool stripped 90
bare brains twice and cut tumour away in 24 (C49, note 88). Whole heads: UPenn-GBM, `protocols/hospital_studies_protocol.md`. The width of that range does not warn of bad masks; an entropy cut looks better than the deployed gate, post hoc,
and will be tested on Warsaw (note 86, C50). After surgery all three models call the resection cavity tumour, the
miss-rate bound breaks in 49 of 50 cells, and the gate lets 33% through unusable (note 87, C51): the tool now asks and
refuses treated patients. A nnU-Net for scans before and after treatment (`nnunet_prepost`) is in training on Kaggle.

**What is built.** Everything through Milestone 3 (`git show c1f0ffd:docs/archive/project_state.md`), plus lesion-wise
metrics, TTA (measured, note 59: ET +0.0007, inconclusive), conformal risk control, the QC model, the end-to-end error budget,
and the full clinical pipeline — DICOM zip in → ingest → input QC → co-registration / SRI24 /
HD-BET → input QC → segmentation (deployed `neurovision` seed 42) → QC-model + conformal signals →
PROCEED / CAUTION / REFUSE, at `/clinical`, with the 3D twin, atlas shells, report, entered-pathology
molecular panel, DICOM-SEG and zip export. A `"refused"` job is a successful outcome, never a failure.
3,350 tests passing, 56 skipped in `.venv` (verified 2026-12-22); run the `test_app_*`, DICOM and clinical files in
`.venv-clinical` too, where fewer skip. Serving command: **`app/start.sh`**, then
http://localhost:8000. Seven ready-made uploads with expected outcomes: `data/test_uploads/` (local only, RSNA terms;
rebuild with `scripts/make_test_uploads.py`).

**Closed author actions:** P0.7 twin eyeball done 2026-12-03 (OK). The Kaggle RSNA-MICCAI rules
are accepted (2026-09-26); T0.4 CLOSED 2026-12-07 as superseded — its question (clinical vs research
preprocessing on the same BraTS patient) was answered at scale by P1.2 (note 55, 40 studies) and W3.4
(note 75, 90 studies); its own pilot case 00000 was refused at input QC.

**Data on disk.** `data/preprocessed/{brats,brats_ssa,brats_ped}` — `brats` is backed only by the live
Kaggle dataset `amishyadav123/neurovision-brats-prep`, so **do not delete it**. Raw data was deleted
2026-08-19; SHA-256 manifests are committed to `docs/data_manifests/` for SSA/PED only —
**raw BraTS 2021 has no manifest**, so a re-download is verified by re-preprocessing it byte-identical
to `data/preprocessed/brats`. **Fifteen** checkpoints are kept (full list and hashes:
`docs/data_manifests/checkpoints.sha256`; copies in the private Kaggle dataset; the later ones are the
QC model, pooled, seed-43 baseline, capacity r2, four fine-tuned and nnU-Net). The five main arms: `neurovision_seed43`
(`outputs/neurovision_seed43/checkpoints/best.pt`, epoch 79, D1's arm — a noise-floor measurement,
not a deployment candidate), plus four others
— `neurovision`, `baseline_unet3d`, `ablation_content_only_gate`
(`outputs/ablation_content_only_gate/checkpoints/checkpoints/best.pt`, epoch 79, val dice_mean
0.8933, verified loadable 2026-08-23), and `neurovision_heavy_aug`
(`outputs/neurovision_heavy_aug/checkpoints/best.pt`, epoch 79, val dice_mean 0.89375, D0's arm —
note 48, verdict NULL, so it is a measurement and never a deployment candidate). The original `capacity_control` is
permanently lost: no predictions, logits or checkpoint, so its own numbers can never be re-scored under a new metric.
Its rerun can (`capacity_control_unet3d_r2`, note 60: checkpoint and test logits are on disk).

**Saved fp16 logits, the artifact every re-scoring plan runs on:** the table of what exists, per run and split, is in
`docs/research_docs/reproducibility.md` §11. All four splits exist for `neurovision`, `baseline_unet3d`,
`neurovision_heavy_aug`, `neurovision_seed43` and nnU-Net, so lesion-wise re-scoring and the whole conformal phase need
**zero inference**. Check free space with `df -h` before a large pull or run.

Two traps in that table. `outputs/eval_test` is **not** `neurovision` — it is the superseded
200-epoch/96³ U-Net (ET 0.8587), and it is the only directory holding `predictions/` rather than
`logits/`. And `outputs/neurovision/eval_test/summary.csv` is the real published row: ET 0.8708593.

---

## The ten traps that cost the most

One line each. **The evidence for every one is in `docs/research_docs/lessons.md` — read that file before touching
the subsystem it names.** Do not delete an entry there because it looks obvious; each already fooled
someone.

1. **A calibration reporting mask must never be defined using the ground-truth label.** Ours was, and
   it manufactured 41–57% of the reported ECE behind a fully green test suite.
2. **An `eps` clamp sized for fp32 is a no-op in fp16.** `1.0 - 1e-6` rounds to exactly 1.0, giving
   `log(0)` → NaN. Cost: 10.5 GPU-hours of training on NaN with nothing raising.
3. **Brain-mask Dice scores *higher* on a left–right mirrored atlas** (0.9416 vs 0.9394), so the
   widest-margin check in the alignment gate is blind to the worst error it exists to catch.
4. **Boundary-error shares must be weighted by voxel count, not rate** — this corrected our own
   headline figure from 92% to 74%.
5. **`sliding_window_predict` calls `model.eval()`, which recurses**, so the obvious MC-dropout
   implementation is silently deterministic and returns a meaningless uncertainty map.
6. **`sw_batch_size: 4` is a memory multiplier on CPU** — 12.39 GiB peak vs 5.42 at 1, *and* 57%
   slower. On the Mac, whole-volume jobs run at `sw_batch_size=1`, `data.num_workers=0`.
7. **Never use MONAI's `ConvertToMultiChannelBasedOnBratsClassesd` or `DiceCELoss` here.** The first
   tests for raw label 4 after we have already remapped; the second applies softmax CE to nested
   region channels. Both fail silently.
8. **Never pass CUDA tensors into MONAI's HD95** — it routes through CuPy, which fails to compile on
   the Kaggle image. Three separate CUDA-only faults have now shipped past a green CPU suite.
9. **A probe must be built to reach the failure condition, not merely to run.** Two GPU-hour losses
   share this shape. And verifying `origin/main` proves nothing about a pinned SHA.
10. **Volume-sized artifacts are caches, not results** — but a cache is only regenerable while its
    checkpoint exists, and this project has already lost two checkpoints.

Honourable mention, because it recurs in a new disguise every time: **any short token you match
against a path or prose is a substring of some longer word there.** `"_t1" in name` is true for
`_t1ce`; `"val" in basename` is true for `eval_test`; an "absent phrase" assertion fails against a
document that quotes the phrase for a correct reason. Three instances so far.
