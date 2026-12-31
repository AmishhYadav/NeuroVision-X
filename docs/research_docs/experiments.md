# Experiment Log

Every training run goes in this file. One row per run, appended when the run
**finishes** (or is abandoned), never before. If a run is not in this table it
did not happen and its numbers may not be used in the paper.

A "run" is one `experiment_name` + one seed. A run split across several Kaggle
sessions by resume is still ONE row — sum the GPU hours.

---

## How to fill a row

| Column | Where it comes from |
|---|---|
| **Run** | `experiment_name` from the config, plus `-s<seed>` if not 42 (e.g. `baseline_unet3d-s1`) |
| **Config** | The `+experiment=` file, plus any CLI override that changed the run. `-` if none |
| **Seed** | `cfg.seed` |
| **Model** | `cfg.model.name` and parameter count printed at startup |
| **Epochs** | `epochs_done / epochs_planned`. Not equal means the run was cut short — say why in Notes |
| **GPU h** | Sum of Kaggle session wall-clock across every resume. Kaggle shows this per session |
| **Dice ET/TC/WT** | `summary.csv` from `scripts/evaluate.py`, `mean` row. Test split |
| **HD95 ET/TC/WT** | Same file. **Millimetres** — `evaluate.py` passes spacing; the trainer's val HD95 is in voxels and does NOT go in this table |
| **ECE** | Calibration, once implemented. `-` until then |
| **W&B** | Run id / short URL |
| **Notes** | Anything that would change how the number is read: OOM, restarts, a config edit mid-run, a suspicious loss curve |

**Rules**

- Numbers come from `scripts/evaluate.py` on the **test** split, at
  `inference.sliding_window.overlap: 0.5`. The `val/dice_mean` in W&B is a
  monitoring signal at overlap 0.25 and is not comparable — do not paste it here.
- `ignore_empty=False` (BraTS convention) throughout. On BraTS 2021, 2.6% of
  cases have no enhancing tumor, so this moves ET Dice by well under a point,
  but it must still be stated in the paper.
- `et_min_volume` stays 0. If a row was ever produced with it on, say so in
  Notes — otherwise the number is not comparable to the others.
- If you change a config between two runs you intend to compare, that is a new
  experiment file, not an edit to an existing one.

---

## Runs

| Run | Config | Seed | Model | Epochs | GPU h | Dice ET | Dice TC | Dice WT | HD95 ET | HD95 TC | HD95 WT | ECE | W&B | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline_unet3d` (80ep/64³) | `+experiment=baseline_unet3d data.num_workers=2`, `GIT_REF=6ee28a7` | 42 | `unet3d`, 12.87M | 80 / 80 | ~3.2 | 0.8442 | 0.9058 | 0.9276 | 4.91 | 5.24 | 6.72 | — | `pzu8y5fo` (offline) | 6–10 below |
| `neurovision` | `+experiment=neurovision data.num_workers=2`, `GIT_REF=7caacfa` | 42 | `neurovision`, 34.91M | 80 / 80 | 23.1 | 0.8709 | 0.9161 | 0.9321 | 4.20 | 4.98 | 7.09 | 0.0446 → **0.0135** | `cc2l5j1c` (offline) | 11–16 below |
| `ablation_content_only_gate` | `+experiment=ablation_content_only_gate data.num_workers=2`, `GIT_REF=7caacfa` | 42 | `neurovision` with `use_ambiguity: false`, 34.90M | 80 / 80 | **24.16** (10.20 + 10.41 + 3.55 over 3 sessions) | 0.8686 | 0.9158 | 0.9333 | 4.53 | 5.45 | 6.12 | — | `ddkbitjp` (offline) | **P2 rung 2 — THE NULL. Inconclusive vs `neurovision` on every metric.** 38 below |
| `capacity_control_unet3d` | `+experiment=capacity_control_unet3d`, `GIT_REF=f363067` | 42 | `unet3d` widened, 34.83M | 80 / 80 | ~8 (see note 19) | 0.8497 | 0.9092 | 0.9295 | 4.84 | 5.67 | 7.09 | — | `k9j5uba2` (offline) | 19–21 below |
| `baseline_unet3d` | root config, **not** `+experiment=` — see note 1. Overrides: `model=unet3d training.epochs=200 training.val_interval=2 data.dataset_type=dataset data.num_workers=2` | 42 | `unet3d`, 12.87M | 200 / 200 | 16.5 | 0.8587 | 0.9157 | 0.9354 | 4.02 | 5.21 | 5.36 | — | `nz5y7li7` | 1–5 below |

**Notes for `baseline_unet3d` / `nz5y7li7`**

1. **The schedule is not the one `configs/experiment/baseline_unet3d.yaml`
   describes, so this row is not directly comparable to any future run made
   from that file.** `_baseline_common.yaml` was written 2026-08-02, the day
   *after* this run started. Measured differences: `epochs` 200 vs 100,
   `val_interval` 2 vs 5, `scheduler.warmup_epochs` 10 vs 5, and validation
   `sliding_window.overlap` 0.5 vs 0.25 (monitoring only — the reported
   numbers here come from `scripts/evaluate.py` at overlap 0.5 either way).
   The recommendation in `docs/research_docs/reproducibility.md` §8 is to re-run at 100
   epochs under the experiment file and retire this row, so that the baseline
   table is internally consistent with `baseline_swinunetr` and `neurovision`,
   which will both inherit `_baseline_common`. Until then: a 200-epoch
   baseline against a 100-epoch proposed model favours the baseline, so the
   direction of the bias is at least not self-serving — but it is not a
   controlled comparison and must not be presented as one.
2. **Two Kaggle sessions, one run**, resumed from `last.pt`: 10.93 h
   (2026-08-01, epochs 1–131) + 5.54 h (2026-08-02, epochs 132–200) = 16.47 h,
   rounded to 16.5 above. Tesla T4. Peak VRAM **1.17 GB** — the U-Net leaves
   almost the whole 16 GB card unused.
3. **HD95 ET is over n = 183, not 189.** Six cases are NaN because exactly one
   side of the ET region was empty; `hd95()` deliberately does not collapse
   that into a number. Dice/IoU are over all 189. `gt_empty_ET` on the test
   split is 0.0265 (5 of 189), so those five score ET Dice as empty-vs-empty
   under `ignore_empty=False` rather than by real overlap.
4. **No commit SHA was recorded.** `notebooks/kaggle_train.ipynb` cloned
   `GIT_REF = "main"` and W&B captured no git metadata, so the exact source
   revision is not recoverable — only that it was `main` between 2026-08-01
   16:30 and 2026-08-02 12:16 UTC (commits `3144175`..`9665c70`). Every future
   run pins `GIT_REF` to a SHA.
5. W&B ran in `offline` mode and was synced afterwards; the run id is the same
   across both sessions because it lives in the checkpoint. Full environment,
   seeds and runtimes: `docs/research_docs/reproducibility.md`.


**Notes for `baseline_unet3d` (80ep/64³) / `pzu8y5fo`**

6. **This is the row the fusion runs are compared against**, not the 200-epoch
   one above it. Same `_baseline_common.yaml` as `neurovision` and
   `ablation_content_only_gate`: 64³ patches, 80 epochs, `val_interval` 10,
   `grad_clip_norm` 5.0, seed 42. One Kaggle T4 session, no resume.
7. **Cost of the re-planned schedule, against the 200-epoch/96³ row.** Dice ET
   0.8587 → 0.8442 (−0.0145), TC 0.9157 → 0.9058 (−0.0099), WT 0.9354 →
   0.9276 (−0.0078). HD95 ET 4.02 → 4.91 mm, TC 5.21 → 5.24 mm, WT 5.36 →
   6.72 mm. So the 64³/80-epoch cut costs roughly **1 Dice point and
   0.9–1.4 mm of HD95**. That was the price of affording the P2 ablation, and
   it applies identically to every arm, so relative comparisons are unaffected
   — but the absolute numbers are not state-of-the-art and the paper must not
   present them as such. WT boundary suffers most, which is expected: whole
   tumour is the largest structure and so loses the most from a smaller
   context window.
8. **Peak VRAM 0.50 GiB of 14.56.** The U-Net leaves 96% of the card unused;
   it is `neurovision` that is memory-bound, not the baseline.
9. **`grad_clip_norm` 5.0 is doing its intended job**, confirmed on real data:
   median gradient norm 0.720, p90 2.373, **max 15.086**, and only **1.6% of
   875 steps clipped**. At the previous value of 1.0 most steps would have
   been rescaled, which is what probe v5 caught before any run started.
10. **HD95 ET is over n = 184**: 5 of 189 cases are NaN because exactly one
    side of the ET region was empty. `gt_empty_ET` on the test split is
    **0.0265** (5 of 189), matching the 2.6% measured over the full BraTS 2021
    training set — an independent check that split and label handling are
    intact. Evaluation ran on the **Mac CPU** in ~35 min for both splits
    (6.49 s/case), consuming zero GPU hours.

**Notes for `neurovision` / `cc2l5j1c`**

11. **Scored from `best.pt` at epoch 69, not `last.pt` at epoch 79.** The run
    peaked at epoch 69 (`val/dice_mean` 0.8938) and the two later validation
    points did not improve on it. `best.pt` therefore lives in **session 2's**
    Kaggle output, not the final session's — see the session-3 row below for
    why that is not where you would first look. Trained over three chained
    sessions, 10.34 + 10.5 + 2.3 = 23.1 GPU-h.
12. **Against `baseline_unet3d` (80ep/64³), paired over the same 189 test
    cases, bootstrap CI + Wilcoxon, Holm-corrected across all six metrics:**
    Dice ET **+0.0267** CI [+0.0143, +0.0432] p_holm 1.4e-21 → **better**;
    Dice TC **+0.0103** CI [+0.0033, +0.0180] p_holm 1.2e-10 → **better**;
    Dice WT +0.0045 CI [−0.0007, +0.0098] → **inconclusive**; HD95 ET −0.67 mm,
    TC −0.27 mm, WT **+0.37 mm (worse)**, all inconclusive. So the Dice half of
    the claim holds on ET and TC, and **no HD95 difference is claimable in any
    region.** `dice_WT` is the case where the CI and the p-value disagree
    (p_holm 5.6e-09 with a CI spanning 0): the sign is consistent across most
    cases while a few large regressions pull the mean CI across zero, and
    `compare_models` resolves that conservatively. 93 of 184 HD95 ET pairs are
    exact ties, so that test runs on a minority of cases.
13. **Boundary-stratified error does NOT show a boundary-specific improvement,
    and this is the note to read before writing the boundary section.** Total
    error voxels (per-band rate × band size, summed over cases — never the mean
    of the rates, see the correction recorded in `CLAUDE.md`) come to
    neurovision/baseline of **0.870 (ET), 0.908 (TC), 0.952 (WT)** — uniformly
    fewer errors. But the *share* falling in the 0–2 mm band is essentially
    unchanged (ET 77.6% vs 78.6%, TC 62.3% vs 63.1%, WT 72.3% vs 73.7%). The
    model is better roughly proportionally at every distance, so on this
    evidence the honest claim is "fewer errors overall", **not** "better
    specifically at the margin". The 10 mm+ band remains almost entirely false
    positives in both models (WT: 166,692 of 171,202 error voxels for
    neurovision), i.e. the confident-prediction-far-from-any-lesion failure
    mode is reduced but not solved.
14. **HD95 ET is over n = 186, not 189** (3 cases NaN from a one-sided-empty ET
    region), against the baseline's n = 184. `gt_empty_ET` is **0.0265** (5 of
    189), identical to the baseline — an independent check that both rows were
    scored on the same split with the same convention.
15. **Evaluation ran on a Kaggle T4 at 11.9 s/case (35:43 for 189 cases), not
    on the Mac.** Measured first on the Mac at **136 s/case**, i.e. ~21× the
    6.49 s/case that `baseline_unet3d` achieves there. The note elsewhere that
    deterministic evaluation is free on CPU was measured on the U-Net and
    **does not transfer to this architecture**; both splits locally would be
    ~14 h. Cost on GPU was ~0.6 h. `save_logits: true`, so temperature scaling
    does not require re-running the split.
16. **CALIBRATION: the headline claim does NOT hold. Mean ECE is within noise
    against the baseline, calibrated or not.** T fit on val, reported on test,
    `predicted` (label-free) mask, `T = [2.05, 1.99, 1.63]` against the
    baseline's `[1.92, 2.02, 1.93]` — i.e. **this architecture is not
    intrinsically less overconfident**; it needs about the same correction.
    Split-level ECE mean: neurovision **0.0446 uncalibrated / 0.0135 scaled**
    vs baseline **0.0395 / 0.0175**. So uncalibrated it is nominally WORSE and
    after scaling nominally better — but per-case paired statistics (bootstrap
    CI + Wilcoxon, Holm over 5 metrics) return **`ece_mean` INCONCLUSIVE in
    both variants** (uncalibrated CI [−0.0006, +0.0105]; scaled CI [+0.0005,
    +0.0089], p_holm 0.38). What IS claimable, in both variants: **`ece_TC`**
    (uncalibrated +0.0120 CI [+0.0047, +0.0199] p_holm 3.6e-10; scaled +0.0085
    CI [+0.0023, +0.0153] p_holm 7.1e-05) and **`brier_mean`** (+0.0062 and
    +0.0065, both p_holm < 1e-5).
    **Consequence for the paper, stated before anyone writes the abstract: of
    the three parts of the stated claim — competitive Dice, better calibration,
    better boundary accuracy — only the Dice part is supported, and it is
    supported more strongly than "competitive" (see note 12). Calibration and
    boundary accuracy are both unsupported (notes 12, 13). The result is a
    more ACCURATE model, not a more RELIABLE one, and the contribution has to
    be rewritten around that or the reliability claim has to be earned by
    something not yet measured (MC-dropout risk-coverage is the remaining
    candidate and has not been run).**
    Note also the earlier figure of **0.0158** recorded in `CLAUDE.md` as "the
    bar" is from the **96³ / epoch-130** baseline, not the 64³ / 80-epoch row
    this run is comparable to. The correct bar is **0.0175**. Comparing against
    the wrong baseline's calibration would have flattered this run.
17. **MC-DROPOUT RISK-COVERAGE: no advantage either. This closes the last route
    to a reliability claim.** N=10, `seed=42`, `predictions_from:
    deterministic` — verified additive: per-case Dice/HD95 are **bit-identical**
    (max diff 0.00000000) to the deterministic run for BOTH models, so the
    published rows are untouched. Cost: `neurovision` 4:12:07 on a T4
    (83 s/case); `baseline_unet3d` 2.5 h on the Mac's CPU (48 s/case), which is
    why the cheap arm belongs on CPU and the expensive one does not.
    Raw AURC is **not comparable across models** — a better model has a lower
    oracle and random curve too — so the comparison is the normalised fraction
    of the achievable gain over random. **neurovision 37.6% vs baseline 40.6%
    (diff −0.029, 95% CI [−0.176, +0.143]); Spearman(uncertainty, Dice)
    −0.392 vs −0.463 (diff +0.071, CI [−0.032, +0.173]). Both WITHIN NOISE**
    under a paired bootstrap resampling case indices. So `neurovision`'s
    epistemic uncertainty ranks its own failures neither better nor worse than
    a plain U-Net's.
    Note the baseline's uncertainty is genuinely informative on its own
    (Spearman −0.463, p 1.9e-11, capturing ~40% of the oracle gain), which is
    exactly why "our model can flag its own failures" is not a claim: MC-dropout
    on a U-Net already does it about as well. **All three reliability routes —
    calibration (note 16), boundary accuracy (notes 12–13), and risk-coverage —
    are now measured and none supports an advantage. The accuracy result
    (note 12) is the finding.**

18. **BURDEN PROFILE, first real run — and the first measurement of how much
    the segmentation actually changes the REPORT, which is the pivoted paper's
    claim.** Local, CPU, zero GPU hours. `scripts/burden.py` over the 189-case
    test split, four times: ground-truth labels and three models. 189/189
    succeeded every time.

    `neurovision` had saved **logits but no `predictions/`**, so they were
    reconstructed from the logits through the project's own `postprocess_logits`
    with that run's own recorded config (identical to the baseline's:
    `threshold 0.5`, `min_component_size 50`, `connectivity 1`,
    `enforce_nesting`). Verified the only way worth trusting — recomputing test
    Dice from the reconstruction and matching the already-published
    `summary.csv`: **ET 0.870859 vs 0.870859, delta 0.00e+00** (TC and WT match
    to 1e-16).

    The three models, and note two of them are U-Nets:

    | Run | test Dice ET | patch | epochs |
    |---|---|---|---|
    | `neurovision` | 0.8709 | 64³ | 80 |
    | `baseline_unet3d` (matched) | 0.8442 | 64³ | 80 |
    | `baseline_unet3d` (superseded) | 0.8587 | 96³ | 200 |

    Agreement of each model's profile with the ground-truth-derived profile,
    per case, over the same 189:

    | Quantity | `neurovision` | U-Net 64³/80ep | U-Net 96³/200ep |
    |---|---|---|---|
    | median rel. err., WT volume | 0.0394 | **0.0386** | 0.0443 |
    | median rel. err., ET volume | 0.0533 | 0.0615 | **0.0500** |
    | median rel. err., sphericity WT | **0.0504** | 0.0633 | 0.0610 |
    | `dominant_side_WT` agreement | **100.0%** | 99.5% | **100.0%** |
    | multifocality agreement | 73.0% | 70.4% | **78.3%** |
    | multifocal rate (GT = 22.8%) | 33.9% | 40.7% | **30.7%** |
    | empty-ET cases found (GT = 5) | **2** | 0 | 1 |

    **Against its matched baseline, `neurovision` wins where it should.** ET
    volume error 0.0533 vs 0.0615, sphericity error 0.0504 vs 0.0633,
    multifocality agreement 73.0% vs 70.4%, and it correctly reports no
    enhancing tumour in 2 of the 5 cases that have none where the baseline
    reports ET in all 189. The ET accuracy result of note 12 does propagate to
    the report. WT volume error is a tie (0.0394 vs 0.0386).

    **But report agreement is NOT monotonic in Dice, and that is the finding
    worth carrying.** The superseded 96³/200-epoch U-Net has *lower* ET Dice
    than `neurovision` (0.8587 vs 0.8709) and yet produces the better report on
    ET volume agreement (0.0500) and on multifocality agreement (78.3%). A
    plausible mechanism is patch size: 96³ gives more global context per
    forward pass, and the failure being measured is *fragmentation of a single
    lesion into several*, which is a context failure rather than a boundary
    one. That run differs in both patch size and epochs, so this is a flag, not
    a conclusion — but it is a flag that lands directly on the Phase 5
    experiment, which must therefore **control patch size** rather than
    treating Dice as the single explanatory variable. Discovering this after
    designing that experiment would have been expensive.

    **All three models over-report multifocality** — 30.7% to 40.7% against a
    true 22.8%. That is a systematic, model-independent property of thresholded
    segmentation output at this component floor, and it is the single least
    reliable field in the whole burden profile. It should be reported with that
    caveat rather than as a finding about any one model.

    **The 100% `dominant_side_WT` agreement is the end-to-end proof of the
    crop-geometry handling**, not a boring row. Ground truth is read cropped to
    the nonzero bbox; predictions are read in original 240×240×155 geometry; the
    midline index therefore differs between them by the crop offset. Mishandle
    it on either side and laterality disagrees on roughly half the cases. It
    disagrees on none. That is the "recompute a known quantity end to end"
    check the plan demanded in place of a unit test.

    Identities verified on all 189 real cases in every run: `vol_TC == vol_NCR +
    vol_ET`, `vol_WT ==` the three-class sum, `vol_right + vol_left == vol_WT`,
    ET ⊆ TC ⊆ WT, and sphericity within [0.232, 0.874] — never above the ~0.92
    ceiling of the marching-cubes estimator.

    **A trap that cost a wrong committed claim:** the first version of this note
    labelled `outputs/eval_test` as `neurovision`. It is the superseded 96³
    U-Net. Three eval directories differ only by suffix and two of them hold a
    U-Net. Read the resolved checkpoint path in `eval_config.yaml` before
    labelling a column; the directory name is not evidence.

    Caveat: this is a *descriptive* profile — no grade, no stage, no prognosis.
    Ventricular/deep-white-matter overlap, the tissue fractions and epicentre
    naming were Phase 3b and are absent from THIS note's tables; they landed
    2026-08-19 and their numbers are in note 25. Midline shift is declined
    outright, not pending; see the plan's Phase 3 note.


19. **CAPACITY CONTROL: the architectural claim SURVIVES. Capacity explains
    about a fifth of the ET gain; architecture explains the rest.** Completed
    2026-08-17, 80/80 epochs (`global_step` 70000 = 80 x 875, the arithmetic
    proof every epoch ran), `best.pt` at epoch 79, `val/dice_mean` 0.8916.
    Params **34,829,696** against `neurovision`'s 34,911,341 — matched to
    0.23%. Every controlled variable verified identical to `baseline_unet3d`
    from the checkpoint's own stored config: seed 42, 64³ patches, 4
    samples/volume, batch 1, 80 epochs, `val_interval` 10, AdamW 1e-4 / wd
    1e-5, warmup 5, `grad_clip_norm` 5.0, `dice_ce`, deep supervision off.
    Only `model.channels` differs.

    Evaluated on the **test** split on the Mac CPU, 189/189 cases, ~24 min at
    7.5 s/case, same postprocessing as every other arm (`threshold` 0.5,
    `min_component_size` 50, `connectivity` 1, `enforce_nesting`), so the row
    is directly comparable.

    Test Dice: **ET 0.8497, TC 0.9092, WT 0.9295.** Against the pre-registered
    outcomes written into `configs/experiment/capacity_control_unet3d.yaml`
    *before* the run — "near 0.844 = architecture", "~0.855 = decomposes",
    "near 0.871 = capacity" — this lands just above the first branch.

    Paired comparisons over the same 189 cases, bootstrap CI + Wilcoxon +
    Holm across the table:

    | Comparison | ET | TC | WT |
    |---|---|---|---|
    | `neurovision` vs `capacity_control` | **+0.0211**, p_holm 7.3e-19, better | **+0.0068**, p_holm 5.1e-07, better | +0.0026, inconclusive |
    | `capacity_control` vs `baseline_unet3d` | **+0.0055**, p_holm 1.6e-09, better | +0.0034, inconclusive | +0.0019, inconclusive |
    | `neurovision` vs `baseline_unet3d` | **+0.0267**, p_holm 7.2e-22, better | **+0.0103**, p_holm 4.6e-11, better | +0.0045, inconclusive |

    **Decomposition of the +0.0267 ET gain: capacity +0.0055 (20.6%),
    architecture +0.0211 (79.4%).** `neurovision` beats a
    parameter-matched U-Net by +0.0211 ET at p_holm 7.3e-19. This is the
    outcome that keeps the architectural contribution alive, and it is the
    single most important number this project has produced since note 12,
    because it is the one a reviewer asks for first.

    Two honest qualifications. Widening the U-Net **did** help ET on its own
    (+0.0055, p_holm 1.6e-09) — capacity is not zero and the paper must report
    the decomposition rather than claiming architecture alone. And TC/WT for
    the capacity control are both **inconclusive** against the baseline, so
    the capacity effect is an ET effect only; the ET-specific reading is that
    extra width helps the smallest, hardest region a little, and the fusion
    design helps it about four times as much.

    **Addendum (2026-11-30, see note 76).** "Only `model.channels` differs"
    holds between this control and `baseline_unet3d`. `neurovision` was trained
    with a different loss (multitask, deep supervision, auxiliary terms), so
    the +0.0211 called "architecture" above is architecture and loss together,
    and the sentence about the fusion design is not established.

20. **`dice_WT` is "inconclusive" in every single comparison despite p_holm
    values as low as 1.4e-09.** That is `compare_models` working as designed,
    not a bug: the verdict is conservative and returns `inconclusive` if
    EITHER the bootstrap CI contains 0 or Holm-adjusted p exceeds alpha. Every
    WT interval straddles zero (e.g. `neurovision` vs `capacity_control`:
    +0.0026, CI [-0.0018, +0.0069]). Whole tumour is nearly saturated at
    ~0.93 for all three models, so no WT claim may be made from any of these
    runs. Do not quote a WT difference from this table.

21. **GPU hours are approximate (~8) because the kernel log was not
    retained.** The checkpoint stores epoch, step, config and RNG state but no
    wall-clock, and the `kaggle kernels output` fetch that would have carried
    the log was cancelled to free bandwidth for the local evaluation. The run
    completed in a single session under `max_hours: 10.5`, so the true figure
    is bounded above by 10.5 and the 80-epoch schedule at the measured
    `baseline_unet3d` rate puts it near 8. **Fetch and keep the log next
    time** — this is the same provenance gap as note 4's missing commit SHA,
    in a different field.

22. **The interpretable pipeline is complete and runs end to end on CPU, for
    zero GPU hours.** Phases 0-5 all exist: atlas gate, localisation,
    eloquence (Tier C), burden, involvement (3b), report generation, the demo
    API route and panel, report agreement and population statistics. One
    command per stage; 189 cases localise in ~2.5 min and report in under a
    second on the M4. Five report sets were generated over the test split —
    ground truth plus `neurovision`, `baseline_unet3d`,
    `capacity_control_unet3d` and the superseded 96³ run — and the full
    1251-case cohort was localised for the population figure.

23. **THE PHASE 5 RESULT IS NEGATIVE: the +0.0267 ET Dice gain does NOT
    produce a measurably better structured report.** 16 report-agreement
    metrics, 189 paired cases, Holm-corrected within each comparison:

    | Comparison | conclusive metrics | which |
    |---|---|---|
    | `neurovision` vs `baseline_unet3d` | **1 of 25** | `relerr_vol_TC` +0.3843, p_holm 0.0215 |
    | `neurovision` vs `capacity_control_unet3d` | **1 of 25** | `relerr_vol_TC` +0.1057, p_holm 0.0081 |
    | `capacity_control_unet3d` vs `baseline_unet3d` | **0 of 25** | — |

    Everything else is inconclusive. The agreement metrics themselves are
    nearly identical across models — structure-list Jaccard 0.9074 /
    0.9122 / 0.9108 (`neurovision` / capacity control / baseline), structure
    precision 0.9430 / 0.9463 / 0.9460, recall 0.9497 / 0.9497 / 0.9487 —
    and **16 of the 25 metrics have the same median for all three models**,
    because for a typical case the three reports are identical.

    The Phase 3b involvement fields agree just as tightly and discriminate no
    better: ventricle-contact agreement 0.9841 / 0.9735 / 0.9788,
    deep white-matter contact 0.9630 / 0.9418 / 0.9577, epicentre-structure
    match 0.8571 / 0.8466 / **0.8783**, and epicentre SIDE agreement exactly
    1.0000 for all three models — no model ever puts the tumour's centre on
    the wrong side of the midline, so that field is saturated too.

    Provenance note on the family. An earlier run of this table had 16
    metrics, before the involvement fields were added to `compare_reports`;
    under that smaller Holm family `capacity_control` vs `baseline` also
    showed `relerr_vol_ET` as better (+0.0719, p_holm 0.0427), and it does not
    survive the 25-metric family. The 25-metric table is the one to report:
    the involvement metrics were always intended to be part of the
    report-agreement family and were absent only because Phase 3b landed
    later. Enlarging a Holm family is conservative — it cannot manufacture a
    significant result — which is the opposite of the hazard recorded against
    `compare_models`, where shrinking a family after seeing its p-values
    destroys the error-rate guarantee.

    The direction is not even consistently in `neurovision`'s favour:
    `match_top_structure` is 0.8571 for `neurovision` against **0.8783** for
    the baseline. Inconclusive, but it rules out the reading that the effect
    is real and merely underpowered in one direction.

    **Why this happens, and why it is a result rather than a disappointment.**
    The report is dominated by *which structures the tumour overlaps*, and
    that is robust to boundary-level segmentation differences: a few voxels
    at a margin rarely change whether a structure is involved at all. The
    only metrics that move are the volume ratios, whose tails are driven by a
    handful of small-region cases. So the interpretable layer is **stable**
    with respect to segmentation quality across this range — good for
    deployment, since the report does not swing with the model, and fatal to
    a "better model gives a better report" claim. The paper must state this,
    not bury it: it is the direct answer to the question Phase 5 was designed
    to ask.

    One qualification. `relerr_*` are ratios with a volume denominator and
    are heavy-tailed (measured max 128.6 for `relerr_vol_TC`), so their means
    are outlier-driven — mean `relerr_vol_ET` runs 0.4231 / 0.6103 / 0.6822
    against medians of 0.0533 / 0.0575 / 0.0615. The ordering matches Dice ET
    in both statistics, so the volume signal is real; it is simply too noisy
    for 15 of 16 metrics to survive Holm at n=189.

24. **The eloquence layer is DEGENERATE on BraTS 2021, and this is a finding
    about the layer, not a success rate.** Measured over the full 1251-case
    cohort: `near_eloquent` is `True` for **100%** of cases, the distance to
    the nearest Sawaya-listed structure is exactly **0.0 mm for 98.8%**, and
    98.5% of cases involve at least one eloquent structure. Essentially every
    glioma in this dataset directly touches a structure on that list.

    Consequences. `agree_near_eloquent` and `agree_eloquent_any` are
    constant at 1.0 in every model comparison with a confidence interval of
    exactly [0, 0] — they carry no per-case information and cannot
    discriminate between anything. Reporting "100% agreement on eloquence"
    would be true and completely misleading. `analysis/population.py`'s
    `eloquence_rates` therefore returns a `degenerate_fields` list and
    `scripts/population_stats.py` logs it at WARNING, so the saturation is
    surfaced rather than presented as a result. The 10 mm near-eloquent
    threshold is uninformative on this cohort and any future use of it needs
    a different threshold or a different cohort.

25. **Population anatomy over all 1,251 cases (ground truth).** Lobe shares
    of tumour volume: **unlabelled 34.5%**, frontal 20.3%, temporal 16.7%,
    parietal 8.2%, limbic 6.2%, deep 4.0%, insula 3.3%, occipital 3.3%,
    ventricle 2.7%, cerebellum 0.6%, callosum 0.1%, vermis 0.08%, brainstem
    0.05%. Most-involved structures at `frac_of_structure >= 0.05`:
    `LateralVentricle_R` 45.6% of cases, `LateralVentricle_L` 44.8%,
    `Insula_L`/`Insula_R` 34.3%, `Putamen_R` 31.7%, `CorpusCallosum` 31.3%.
    Median 24 structures involved per case, median unlabelled fraction 34.1%.
    Involvement layer (3b), test split: ventricle contact 81.0% of cases,
    deep white-matter contact 38.1%, median cortical fraction 0.361, epicentre
    resolved exactly on the centroid voxel in 47.6% of cases and via the 10 mm
    nearest-structure fallback otherwise.

    **A bug worth recording: the laterality table read `midline` 34.8% before
    it was fixed, against a true 0.27%.** `localize.py` gives the `unlabelled`
    pseudo-structure a `midline` placeholder laterality — it is not a real
    structure and has no side — and folding that placeholder into the midline
    bucket made it dominate. The table summed to exactly 1.0 and looked
    entirely reasonable, and a reader would have concluded that a third of the
    average glioma sits in midline structures, wrong by two orders of
    magnitude. Corrected: **L 34.7%, R 30.5%, midline 0.27%, unlabelled
    34.5%.** The near-symmetry of L and R is the population-scale check that
    would catch a left-right flipped atlas, which brain-mask Dice provably
    cannot (see the Phase 0 findings).

26. **EXTERNAL VALIDATION ON BraTS-Africa (SSA): the ET Dice advantage does
    NOT transfer.** ASNR-MICCAI BraTS2023-SSA Challenge TrainingData V2, 60
    cases, sub-Saharan African adult glioma, entirely held out —
    `configs/data/splits_ssa.yaml` puts all 60 in `test` with `train`/`val`
    deliberately empty, so nothing — no model, no temperature, no threshold —
    was ever fitted on it. Evaluated on the Mac CPU, `roi_size [64,64,64]`,
    `overlap 0.5`, identical to the published in-domain runs, zero GPU hours.
    Models: `neurovision` and `baseline_unet3d`. **The capacity control could
    NOT be included** — its checkpoint was never retrieved off Kaggle (it
    lived at `/tmp/capout/checkpoints/best.pt`), the same provenance gap as
    note 4's missing commit SHA, now costing an actual comparison.

    Two source-format differences had to be handled, and one of them was
    dangerous. SSA ships BraTS 2023 label values `{0,1,2,3}` (ET = 3), which
    `remap_labels` correctly refused. It also ships voxel axis codes
    `('R','A','S')` against BraTS 2021's `('L','P','S')` — anterior-posterior
    AND left-right reversed. Confirmed from CONTENT, not from headers:
    brain-mask Dice against SRI24 is **0.6772 as-is, 0.9082 A-P flipped**,
    versus **0.8795 as-is** for BraTS 2021. Fixed by deriving the transform
    from each file's own affine (`reorient_to_axcodes`), not by hardcoding a
    flip — which mattered immediately, because BraTS-PED ships LPS and needs
    no reorientation at all. Verified additive: three already-preprocessed
    BraTS 2021 cases re-preprocessed under the change are **bitwise
    identical** in image, label, bbox and affine, so the 1251 cached cases
    stay valid.

    Left-right could not be verified and rests on the affine. Brain-mask Dice
    is structurally blind to mirroring — measured 0.6772 as-is vs 0.6777 L-R
    flipped, and 0.9082 vs 0.9099 after the A-P fix. This is the same
    blindness recorded in the Phase 0 findings. The affine was independently
    confirmed correct on the other two axes. It was deliberately NOT settled
    by running the model both ways and keeping the better score, which would
    be selection on the outcome — the same error that manufactured 41-57% of
    the reported ECE. Bounded risk: training augmentation is `flip_prob: 0.5`
    applied independently on all three axes, so the model is approximately
    mirror-invariant by construction.

    Cohort differences. SSA tumours are ~1.7x larger than BraTS 2021: WT
    median 163,749 voxels vs 96,630 on the BraTS test split; ET median 28,427
    vs 17,337. **0.0%** of SSA cases have empty ground-truth ET, against 2.6%
    of BraTS 2021 — so the `ignore_empty=False` convention hands BraTS free
    Dice 1.0 on cases where SSA gets none, mildly flattering the in-domain ET
    number before any model behaviour is involved. 8.3% of SSA cases have no
    necrotic core, vs 3.4% in BraTS.

    **Result — the ET Dice advantage does not transfer.**

    | metric | in-domain BraTS test (n=189) | external SSA (n=60) |
    |---|---|---|
    | dice_ET | neurovision 0.8709 vs baseline 0.8442, **+0.0267, p_holm 1.4e-21, better** | 0.7784 vs 0.7792, **−0.0008, p_holm 0.3557, inconclusive** |
    | dice_TC | 0.9161 vs 0.9058, +0.0103, better | 0.7846 vs 0.7745, +0.0101, p_holm 1.0000, inconclusive |
    | dice_WT | 0.9321 vs 0.9276, +0.0045, inconclusive | 0.8959 vs 0.8975, −0.0016, inconclusive |
    | hd95_ET | 4.2410 vs 4.9088, +0.67 mm, inconclusive | 5.8353 vs 8.0536, +2.22 mm, inconclusive |
    | hd95_TC | 4.9764 vs 5.2430, +0.27 mm, inconclusive | 13.4473 vs 15.5019, +2.05 mm, inconclusive |
    | hd95_WT | 7.0868 vs 6.7210, **−0.37 mm (worse)**, inconclusive | 16.3541 vs 17.8657, +1.51 mm, inconclusive |

    Positive = `neurovision` better. **Zero of eight comparisons survive Holm
    on SSA. Every effect size is `negligible`.** Absolute drop for the
    baseline: ET −0.0650, TC −0.1313, WT −0.0301. For `neurovision`: ET
    −0.0925. `neurovision` therefore degrades MORE than the baseline —
    direction only, NOT statistically tested, because it compares two gaps
    measured on two different case sets and is unpaired.

    A correction trap worth recording. Uncorrected, `dice_ET` has
    p_wilcoxon = 0.0445 in the BASELINE's favour. Without Holm the conclusion
    would have been "neurovision is significantly worse out of distribution".
    Holm returns it to inconclusive. HD95 rows additionally discard 9-10
    exact ties each under `zero_method="wilcox"`, cutting effective sample
    further.

    Volume-matching makes the shift LARGER, not smaller. Restricting both
    cohorts to their overlapping WT-volume range (10th-90th percentile,
    37,045-175,728 voxels; BraTS n=138, SSA n=28), the BraTS→SSA ET gap
    widens from −0.0650 to **−0.0771** for the baseline and from −0.0925 to
    **−0.1087** for `neurovision`. So the 1.7x size difference was MASKING
    part of the shift rather than causing it. Note n=28 — a point estimate,
    not a tested difference.

    **Do not write the "it generalises" framing.** The headline +0.0267 ET
    gain, the project's single strongest and most rigorously controlled
    in-domain result, is worth nothing on an external cohort.

27. **WHERE THE IN-DOMAIN ET GAIN ACTUALLY COMES FROM.** Boundary-stratified
    error decomposition on the BraTS test split (n=189), summed over cases,
    from the `berr_`/`bfnr_`/`bfpr_`/`bn_` columns already emitted by
    `scripts/evaluate.py`. Reproduces the per-case figures recorded earlier
    exactly (WT 0-2 mm: 1,663,530/189 = 8,802 per case; WT 10 mm+ false
    positives 197,960/189 = 1,047).

    **ET, error voxels by distance to the true boundary:**

    | band | baseline | neurovision | change |
    |---|---|---|---|
    | 0-2 mm | 713,897 (78.6%) | 613,640 (77.6%) | −100,257 |
    | 2-5 mm | 96,295 | 93,826 | −2,469 |
    | 5-10 mm | 48,827 | 42,505 | −6,322 |
    | 10 mm+ | 49,650 | 41,012 | −8,638 |

    The 0-2 mm change is dominated by FALSE NEGATIVES falling 405,168 →
    313,531, a **23% cut**. Far-field (10 mm+) false positives fall 49,511 →
    40,990, a **17% cut**. So the ET gain is chiefly recovered enhancing
    tumour at the margin, plus fewer spurious distant predictions — which is
    what the architecture was designed to do, and is the strongest
    mechanistic support the in-domain claim has.

    **WT is mixed and does not support the same story.** Far-field false
    positives fall 197,960 → 166,692, but far-field false negatives RISE
    948 → 4,510. Net better, trading in both directions, consistent with WT
    being inconclusive in every comparison made in this project.

    Caveat: these are sums over 189 cases, so large tumours dominate. The
    per-case median of the 10 mm+ band is 0.0 — a minority of cases carry all
    of it.

28. **INFERENCE COST: 2.7x the parameters but 23.7x the FLOPs and latency.**
    Measured on CPU with `torch.utils.flop_counter.FlopCounterMode`, one 64³
    patch, batch 1, `torch 2.13.0`:

    | model | params | GFLOPs/patch | ms/patch (CPU) |
    |---|---|---|---|
    | `baseline_unet3d` | 12,870,489 | 11.3 | 45.8 |
    | `neurovision` | 34,911,341 | 267.4 | 1085.5 |

    The gap is far wider than parameter count suggests, because windowed
    cross-attention at stride 2 operates over 110,592 tokens on a 96³ patch.
    Set against an in-domain ET gain of +0.0267 that does not survive
    distribution shift (note 26), this is an unfavourable compute trade and
    the paper must state it plainly rather than leave a reviewer to compute
    it.

29. **TEMPERATURE SCALING DOES NOT TRANSFER UNDER DISTRIBUTION SHIFT, AND ON
    ET IT MAKES CALIBRATION WORSE.** `scripts/calibrate.py`, `mask=predicted`
    (the primary, label-free reporting mask). The temperature is fit on the
    BraTS 2021 **val** split in every column — the same fit, applied to two
    different apply-splits: the in-domain BraTS test split, and the external
    BraTS-Africa cohort. This required `calibration.fit_prep_dir`, added
    because the script previously resolved fit-split and apply-split labels
    from one preprocessed root and could not express a cross-cohort fit at
    all. Fitted temperatures, `baseline_unet3d`: ET 1.9155, TC 2.0250, WT
    1.9272; `neurovision`: ET 2.0531, TC 1.9864, WT 1.6265. Both converged.
    These sit in the normal 1.1-2.0 band for segmentation nets — unlike the
    3.08-4.75 range produced by the circular `union_foreground_mask`, whose
    magnitude was itself the tell that something was wrong.

    **ECE, mask=predicted:**

    | model | region | in-domain uncal | in-domain scaled | SSA uncal | SSA scaled |
    |---|---|---|---|---|---|
    | `baseline_unet3d` | ET | 0.0576 | 0.0218 | 0.0226 | **0.0890** |
    | `baseline_unet3d` | TC | 0.0316 | 0.0218 | 0.0900 | 0.0263 |
    | `baseline_unet3d` | WT | 0.0293 | 0.0090 | 0.0538 | 0.0137 |
    | `baseline_unet3d` | mean | 0.0395 | 0.0175 | 0.0555 | 0.0430 |
    | `neurovision` | ET | 0.0709 | 0.0121 | 0.0247 | **0.0685** |
    | `neurovision` | TC | 0.0327 | 0.0161 | 0.1021 | 0.0416 |
    | `neurovision` | WT | 0.0302 | 0.0122 | 0.0547 | 0.0189 |
    | `neurovision` | mean | 0.0446 | 0.0135 | 0.0605 | 0.0430 |

    **Three findings.**

    1. **In-domain, temperature scaling works: 2.3x better for the baseline
       (0.0395 -> 0.0175), 3.3x for `neurovision` (0.0446 -> 0.0135). Out of
       distribution it barely works: 1.3x and 1.4x, both landing on an
       identical 0.0430.**

    2. **On ET it is actively HARMFUL out of distribution — 0.0226 -> 0.0890
       for the baseline, a 4x degradation, and 0.0247 -> 0.0685 for
       `neurovision`.** The mechanism is coherent and worth stating: in-domain
       the model is overconfident on ET (0.0576), so `T ~ 1.9` helps; on the
       external cohort ET is ALREADY well calibrated before scaling (0.0226),
       because the model is less confident on unfamiliar data, so the same `T`
       pushes it into UNDER-confidence and ECE worsens. A temperature is one
       scalar fit to one distribution; nothing about it is guaranteed to hold
       on another.

    3. **`neurovision` is WORSE calibrated than the baseline before scaling,
       in both settings** — 0.0446 vs 0.0395 in-domain, 0.0605 vs 0.0555 on
       SSA — and after scaling both models land on exactly 0.0430 out of
       distribution. There is no calibration advantage for the proposed
       architecture anywhere in this table. This is the third independent
       measurement to reach that conclusion.

    **Consequence for the paper, and it cuts both ways.** The standing
    objection to any calibration claim in this project was "then
    temperature-scale the baseline too", and the recorded bar was the
    baseline's temperature-scaled in-domain ECE of 0.0158-0.0175. That
    objection is now answerable, but NOT in `neurovision`'s favour: temperature
    scaling is an **in-domain** fix that degrades under exactly the shift
    where calibration matters clinically, and it degrades worst on ET, the
    region a calibration claim would lean on. That is a reportable result
    about the METHOD, not about this architecture. Do not write it as evidence
    for `neurovision`.

    **Caveat.** Under the conservative `brain` mask, SSA ECE is 0.0064
    uncalibrated and 0.0055 scaled — both tiny, and the difference
    uninformative. That is the dilution effect already recorded: hundreds of
    millions of trivially-easy background voxels that were already calibrated
    swamp the statistic. `predicted` is the primary mask and `brain` the
    conservative check, exactly as recorded previously; the finding above
    rests on `predicted`.

30. **EXTERNAL VALIDATION, PART 2: BraTS-PED COMPLETES, AND THE POOLED SHIFT
    RESULT IS NEGATIVE IN THE OTHER DIRECTION — `neurovision` is conclusively
    WORSE than the baseline on tumour core off-distribution.** Measured
    2026-08-19. `outputs/eval_ped_neurovision` finished (99/99 cases; it had
    been interrupted at 19). Paired against `outputs/eval_ped_baseline_unet3d`
    via `compare_models`, Holm across an 8-metric family, saved to
    `outputs/compare_shift/`.

    **PED alone, n=99.** `dice_TC` **-0.0595, p_holm 0.0002, verdict `worse`**;
    `dice_mean` -0.0305, p_holm 0.0036, `worse`. `dice_ET` -0.0099 and
    `dice_WT` -0.0220 are inconclusive. Every HD95 metric is inconclusive.
    Absolute numbers are dire for both models — baseline ET Dice 0.5733
    (std 0.3564), `neurovision` 0.5634 — i.e. bimodal, catastrophic failure on
    a paediatric cohort for a model trained on adult glioma.

    **Pooled SSA + PED, n=159.** `dice_TC` **-0.0333, p_holm 0.0132, `worse`**.
    Everything else inconclusive, including all four HD95 metrics.

    **This kills the boundary-robustness-under-shift hypothesis.** Note 26
    recorded that on SSA alone (n=60) HD95 favoured `neurovision` in all three
    regions (-2.22 / -2.05 / -1.51 mm) with consistent effect size, and flagged
    it as underpowered rather than absent. At n=159 it is absent: `hd95_ET`
    improvement +1.459 mm with CI [-0.700, 3.942] (as a difference, neurovision −
    baseline = −1.459, CI [-3.942, 0.700]; n=136 cases with non-empty ET), `hd95_mean`
    improvement +1.003 with CI [-0.633, 2.699] (difference −1.003, CI [-2.699, 0.633]).
    Both straddle zero. [Corrected 2026-10-03: the original line paired the improvement's
    sign with the difference's CI, putting the point outside its own interval; source
    `outputs/compare_shift/neurovision_vs_baseline_pooled_ssa_ped.csv`.] The n=60 pattern was noise. **Do not
    write the "better boundaries under shift" framing** — this is the second
    time a promising direction in this project survived only until the sample
    grew, and the first (note 23) has the same shape.

    **Watch the HD95 denominators.** `hd95_ET` pairs only 78 of 99 PED cases
    (21 dropped as one-sided-empty NaN) against 88 for TC and 98 for WT. The
    per-model `summary.csv` means are therefore over DIFFERENT case subsets and
    must not be differenced by hand — doing so on ET reads as a 3.74 mm
    improvement where the paired estimate is 0.895 mm and inconclusive.

    **What this does and does not change.** It removes a claim the project did
    not yet have. It does NOT touch the in-domain results (notes 11-21), which
    are unaffected. And it strengthens the motivation for the failure-detection
    direction in `docs/archive/improvement_plan.md`: a model that degrades
    off-distribution *and gives no signal that it has* is exactly what a
    per-case trust score exists for. That hypothesis remains untested.

31. **GATE 1, TEST A -- THE AMBIGUITY MAP IS NOT FLAT, AND IT IS NOT A
    RE-ENCODING OF ENTROPY.** Measured 2026-08-20 on the 10-case probe
    extraction (`outputs/ambiguity_probe10`, `neurovision` best.pt, level 0,
    whole-volume sliding window, logits reused from
    `outputs/neurovision/eval_test/logits`).

    **Not flat.** Mean in-predicted-foreground disagreement varies roughly 2x
    across cases: `amb_dis_mean_fg_mean` spans **0.1405 to 0.2632** over ten
    in-distribution cases, with per-case maxima of 0.48-0.85. The mechanical
    worry stated in advance in `docs/research_docs/preregistrations/preregistration_ambiguity.md` --
    that the branch-supervision term (weight 0.1), which trains both probes
    toward the same label, may have driven the branches to agree everywhere --
    did not happen.

    **The two branch probes are not equally confident, and the asymmetry is
    systematic.** `amb_hswin_mean_fg` (0.58-0.94) is higher than
    `amb_hcnn_mean_fg` (0.31-0.67) in **every region of every one of the ten
    cases**. The Swin probe is markedly less certain than the CNN probe at the
    same voxels. This is consistent with the parameter split -- the Swin branch
    is only 2.0M parameters against the CNN branch's 18.9M -- and it means
    disagreement is driven mostly by the transformer branch being unsure rather
    than by the two branches confidently contradicting each other. Worth saying
    in the paper; it changes how the signal should be described.

    **Redundancy diagnostic (NOT a pre-registered endpoint).** Voxel-wise
    Spearman between mean disagreement and mean single-pass predictive entropy,
    sampled at 20,000 voxels per case inside a label-free 10 mm band around the
    predicted whole tumour, on 5 probe cases: **0.080, 0.168, 0.266, 0.276,
    0.345**. Disagreement and entropy are largely independent quantities, not
    two views of one. That does not by itself say disagreement predicts ERROR
    -- which is what Gate 1's endpoints measure -- but it rules out the
    specific H0 branch ("a redundant re-encoding of predictive entropy") that
    would have killed the pivot outright.

    **No endpoint was computed here, deliberately.** The pre-registration fixes
    the primary endpoints and forbids re-running the family on a subset. These
    are the descriptive checks Test A is specified to be, and no threshold was
    adjusted after seeing them.

32. **P1 IS ANSWERED, AND THE ANSWER IS YES -- BUT NOT IN THE DIRECTION P1
    PREDICTED. The fusion gate is strongly, monotonically and conclusively
    organised by anatomy, and adjacent scales have OPPOSITE polarity.**
    Measured 2026-08-20 over the **full 189-case test split**
    (`scripts/gate_boundary_profile.py`, gate maps from
    `scripts/extract_gates.py` on `neurovision` best.pt, one 64^3
    tumour-centred patch per case). The gate is the transformer weight: the
    merge is `cnn + layer_scale * gate * attn`, so gate near 1 means "admit
    Swin context here", gate near 0 means "this voxel is the CNN branch
    alone". Bands are signed distance in mm to the GROUND-TRUTH whole-tumour
    surface; negative is inside the tumour.

    | level | <-10 | -10..-5 | -5..-2 | -2..0 | 0..2 | 2..5 | 5..10 | >10 |
    |---|---|---|---|---|---|---|---|---|
    | 0 (stride 2)  | 0.8778 | 0.8858 | 0.8546 | 0.8603 | 0.8857 | 0.8971 | 0.8799 | 0.8621 |
    | 1 (stride 4)  | **0.9814** | 0.9645 | 0.8798 | 0.7568 | 0.6479 | 0.4652 | 0.3178 | **0.3252** |
    | 2 (stride 8)  | **0.0089** | 0.0148 | 0.0346 | 0.0685 | 0.1033 | 0.1980 | 0.4699 | **0.7992** |
    | 3 (stride 16) | 0.0023 | 0.0061 | 0.0134 | 0.0185 | 0.0217 | 0.0284 | 0.0447 | 0.1160 |

    Paired per-case contrasts, inner margin `[-2, 0)` mm minus elsewhere,
    percentile bootstrap over case indices, 10,000 replicates:

    | level | vs tumour interior | vs healthy tissue |
    |---|---|---|
    | 0 | -0.0237 [-0.0425, -0.0040] | -0.0018 [-0.0148, 0.0118] (inconclusive) |
    | 1 | **-0.2361 [-0.2526, -0.2188]** | **+0.4316 [0.4144, 0.4491]** |
    | 2 | +0.0550 [0.0411, 0.0698] | **-0.7307 [-0.7456, -0.7154]** |
    | 3 | +0.0152 [0.0118, 0.0188] | -0.0975 [-0.1064, -0.0892] |

    **What this settles.** `docs/research_docs/contribution.md` recorded P1
    ("the mechanism fires") as **undecided** -- the producer and the reducer
    both existed and no number had ever been written down. The gate is not
    decoration: at stride 4 it runs from 0.98 deep inside the tumour to 0.33
    in surrounding tissue, a spread of 0.65 on a [0, 1] scale, monotone
    across all eight bands, with a CI 25 standard errors from zero.

    **What this refutes.** P1 as written predicted the gate would open toward
    *ambiguous zones* -- the tumour MARGIN specifically. It does not. At every
    level the margin is an intermediate value on a monotone tumour-to-healthy
    ramp, not a peak. The inner margin is significantly LOWER than the tumour
    interior at level 1 and only marginally different at level 0. Do not write
    "the gate opens at the boundary".

    **What it appears to be instead: a scale-dependent tissue decomposition,
    with opposite polarity at adjacent scales.** Level 1 admits transformer
    context INSIDE the lesion and shuts it off outside; level 2 does exactly
    the reverse, and level 3 weakly follows level 2. Level 0 (stride 2, the
    finest fused level) is essentially flat at ~0.87 -- fine-scale context is
    admitted everywhere. A reading consistent with the design: mid-scale
    global context is what distinguishes lesion tissue, coarse-scale context
    is what establishes normal brain, and fine-scale context is useful
    everywhere. This is a mechanistic finding the project did not predict and
    could not have got from a single-encoder model.

    **Caveats to keep with the number.** (i) The crop is one 64^3
    tumour-centred patch per case, so "healthy tissue" means peritumoral
    tissue inside that crop, not distant brain. (ii) 172 of 189 cases
    contribute to the interior contrast; 17 tumours have no voxel deeper than
    10 mm inside the surface. (iii) The gate is CONDITIONED on the inter-branch
    ambiguity signal, so this says the gate is organised, not yet that the
    ambiguity conditioning is what organises it -- that is P2, and
    `scripts/ambiguity_intervention.py` tests an inference-time version of it.

33. **FORENSICS: `remove_small_components` does NOT filter the region channels
    independently, and the pinned scikit-image `min_size` is already
    inclusive.** Both measured 2026-08-20, both were documented the other way.

    **Channel merging.** `neurovision.inference.postprocess.remove_small_components`
    calls MONAI's `remove_small_objects` once on the whole `(3, D, H, W)`
    tensor. MONAI's `independent_channels=True` default only decides whether
    the channels are first collapsed to one foreground mask; on that path a
    binary input is cast to `bool` and handed to
    `skimage.morphology.remove_small_objects`, which labels a boolean array
    with `scipy.ndimage.label` **over every axis it has**. The channel axis is
    an adjacency axis. Verified directly: a 27-voxel blob at `min_size=50` is
    removed when it sits in one channel and KEPT (81 voxels) when the same
    blob sits in all three -- which is the common case, since ET, TC and WT
    are nested.

    **Measured impact: negligible, and the "fix" is nominally worse.**
    Replaying `neurovision`'s saved test logits over 10 cases both ways:
    Dice moves by at most 3e-5 in any region (ET -0.00002, TC +0.00003,
    WT -0.00000), and HD95 gets WORSE under true per-channel filtering
    (ET +0.076 mm, TC +0.189 mm) because the extra removals sometimes delete
    a small component nearer the tumour than the ones that survive.
    Per-case voxel differences ranged 0-170 voxels out of 26k-363k.

    **Decision: document, do not change.** Changing the post-processing chain
    would invalidate comparability with `capacity_control_unet3d`, whose
    logits can no longer be regenerated (its checkpoint went to `/tmp/` and is
    gone), for an effect two orders of magnitude below the smallest difference
    this project reports. The docstring now records the real behaviour.

    **`min_size` is inclusive, not strict.** CLAUDE.md recorded the
    scikit-image `min_size` -> `max_size` migration as "dormant because deps
    are pinned". It is not dormant: at the pinned `scikit-image==0.26.0` the
    deprecation shim already applies the new semantics even when called with
    the old positional argument. A component of exactly 50 voxels is REMOVED
    today. Verified directly. This does not change any published number --
    every number this project has ever reported was produced under these
    semantics -- but the note was wrong and would have mispredicted the effect
    of a future dependency bump.

34. **EXPLORATORY: A LABEL-FREE READ-OUT OF THE FUSION GATE PREDICTS A CASE'S
    OWN DICE ON PED -- THE ONE COHORT WHERE THE FREE ENTROPY BASELINE
    COLLAPSES.** Measured 2026-08-20 by `scripts/gate_failure_detection.py`
    over all three cohorts (`outputs/gate_detection/`), from the gate maps
    `scripts/extract_gates.py` wrote in `center_on: prediction` mode. **Not
    pre-registered.** The pre-registered Gate 1 test
    (`docs/research_docs/preregistrations/preregistration_ambiguity.md`) is about the whole-volume
    inter-branch DISAGREEMENT map and is a different quantity; read everything
    here as a hypothesis for that run to confirm or refute.

    Every feature is computed from the model's own output and never from the
    label, and the crop is centred on the PREDICTION, so the label leaks into
    neither the features nor the case selection. Partial Spearman against
    `dice_mean`, rank-residualised on three controls: predictive entropy in the
    predicted foreground, log predicted tumour volume, and mean predicted WT
    probability. Holm is applied across the **whole 51-row table**, entropy
    baseline rows included.

    | cohort | n | entropy baseline | best gate feature | p_holm |
    |---|---|---|---|---|
    | brats_test | 187 | **-0.3479** [-0.4804, -0.1995] | `gate2_bg` **-0.4611** [-0.5734, -0.3226] | 0.0128 |
    | ssa | 58 | **-0.6479** [-0.7865, -0.4167] | `gate1_fg` +0.3828 [0.0542, 0.5995] | 0.528 (n.s.) |
    | ped | 95 | 0.1357 [-0.0589, 0.3641] (**CI contains zero**) | `gate1_fg` **+0.5837** [0.3800, 0.7245] | 0.0128 |

    **The pattern is the interesting part, and it is not "the gate is a better
    detector".** In-distribution, entropy already works and seven gate features
    add signal on top of it (`gate2_mean` -0.4544, `gate2_fg` -0.3867,
    `gate0_agree` +0.3128, `gate1_fg` +0.2727, `gate3_mean` -0.2893,
    `gate3_bg` -0.2818, plus `gate2_bg` above). On SSA, entropy is the single
    strongest predictor anywhere in the table and **no gate feature survives
    Holm at all**. On PED -- the cohort where the model is measurably,
    catastrophically worse (note 30, `dice_TC` -0.0595, p_holm 0.0002) --
    entropy carries **no usable signal**, its CI straddling zero, while
    `gate1_fg` reaches +0.5837 with a CI 0.38 clear of zero, and `gate2_fg`
    reaches -0.4894 (p_holm 0.0128).

    So on one of the two external cohorts, the free baseline that any
    single-encoder model can compute stops working exactly where it is most
    needed, and a dual-encoder-only quantity keeps working. That is the shape
    of result the pivot requires. **It is one cohort out of two, from an
    exploratory family, on a patch rather than a volume -- it is not the
    result.**

    **Direction, which must be stated or the sign inverts the story.**
    `gate1_fg` is POSITIVE against Dice: more mid-scale transformer context
    admitted inside the predicted foreground goes with a BETTER case. Read with
    note 32 -- level 1's gate runs 0.98 deep inside the tumour down to 0.33 in
    surrounding tissue -- the reading is that on PED cases the model segments
    badly, the mid-scale context mechanism did not engage over the lesion. That
    is a post-hoc mechanistic story, not a tested one.

    **Caveats to carry.** (i) One 64^3 tumour-centred patch per case, so this
    says nothing about gate behaviour in distant healthy tissue. (ii) The
    feature set was chosen by the analyst even though Holm covers the family.
    (iii) n = 187 / 58 / 95 after dropping cases with a non-finite feature or
    target; at n=58 and n=95 the CIs are wide, and no claim rests on a point
    estimate. (iv) Nothing here substitutes for the pre-registered endpoint,
    which is scored on mean disagreement over the whole volume and had not been
    computed when this note was written.

35. **GATE 1 IS DECIDED, AND THE VERDICT IS PARTIAL: DISAGREEMENT LOCALISES
    ERROR OUT OF DISTRIBUTION, BUT DOES NOT RANK CASES.** Run 2026-08-23 by
    `scripts/detection_stats.py` over all 348 cases (BraTS test 189, SSA 60,
    PED 99) against `docs/research_docs/preregistrations/preregistration_ambiguity.md`. Every
    threshold, mask, column and the 6-test Holm family were fixed before any
    number existed, and the family was run **once**, on complete data. Full
    tables live in that file's Result section and in
    `outputs/detection/detection_{case_level,voxel_level,family}.csv`.

    **Endpoint A, case level (partial Spearman vs Dice, controlling for
    entropy).** BraTS test **-0.393** (CI -0.512 to -0.265, p_holm 0.0006);
    SSA **-0.173** (CI -0.432 to +0.090); PED **+0.000** (CI -0.223 to
    +0.211). Strong in distribution, **null on both external cohorts.**

    **Endpoint B, voxel level (residualised AUROC for per-voxel error).** ANY
    region: test **0.578** (CI 0.560-0.596), SSA **0.569** (0.545-0.590), PED
    **0.677** (0.655-0.698) -- all three p_holm 0.0025, all three CIs
    excluding 0.5. Per region, ET is the strongest everywhere: **0.733 /
    0.689 / 0.784**.

    **Why PARTIAL.** PASS needed both conjuncts on one EXTERNAL cohort. PED
    clears the voxel threshold decisively and has a case-level correlation of
    exactly nil; SSA clears neither threshold. Not FAIL, because the voxel
    endpoint clears both its CI and its threshold on PED and the map is not
    flat (note 31).

    **The finding, stated so it cannot be inflated later.** Disagreement says
    WHERE a prediction is wrong, beyond entropy, and keeps saying it under
    distribution shift. It does NOT say WHICH CASE will be bad. The case-level
    columns show the mechanism: on SSA and PED the raw disagreement-vs-Dice
    correlation is +0.006 and +0.015, while ENTROPY ALONE is already a strong
    case-quality predictor there (-0.782 and -0.554). There is no case-level
    headroom left for disagreement to occupy, and it occupies none. Do not
    write "better than entropy at flagging bad cases" -- this data refutes it
    externally.

    **Two cases leave the case-level analysis and stay in the voxel one.**
    `BraTS-SSA-00215-000` and `BraTS-PED-00051-000` have an empty predicted WT
    mask, so the predicted-foreground-masked scalar is NaN (n = 59 and 98);
    at voxel level they fall back to whole-volume sampling (n_cases 60 and
    99). Correct per endpoint, but two different denominators -- never report
    them as one.

    **Consequence for Phase 2, decided from these numbers rather than the
    plan's assumption.** Gate 2 as written tests referral, which is a
    CASE-LEVEL operation, on SSA/PED -- exactly the endpoint that came back
    null. It is predicted to fail as specified and must be respecified around
    voxel- and region-level localisation, ET first, BEFORE it is run.

    **Cost: zero GPU hours.** Extraction of all 348 cases ran on the M4 CPU at
    ~94 s/case, one process at a time via `scripts/extract_ambiguity_serial.py`
    (~7 h wall, 5.3 GiB peak RSS, no swap), and the analysis loads only saved
    caches.

36. **PHASE 2.4 IS ANSWERED AND THE INFERENCE-ROI HYPOTHESIS IS REFUTED: A
    BIGGER INFERENCE WINDOW DOES NOT FIX MULTIFOCALITY, AND IT COSTS WT DICE.**
    Run 2026-08-23 on the M4 CPU, zero GPU hours: `neurovision`'s own
    `best.pt` re-evaluated over the same 189 test cases at **ROI 96³** instead
    of the trained 64³ (`outputs/roi_sweep/neurovision_roi96/`), then profiled
    with `scripts/burden.py` and compared paired against the existing 64³ run.

    **Segmentation quality, paired over 189 cases, Holm-corrected.** Every
    region is inconclusive except one, and that one goes the wrong way:
    **`dice_WT` -0.0045, CI (-0.0079, -0.0016), p_holm 0.0090 -- WORSE at
    96³.** `dice_ET` +0.0029 (CI -0.0051 to +0.0154), `dice_TC` -0.0019, all
    three HD95 rows inconclusive with CIs straddling zero.

    **Multifocality, which is the reason 2.4 existed at all.** Ground truth
    22.8% of cases multifocal; `neurovision` at 64³ reports **33.9%**
    (+0.111); at 96³ it reports **41.3%** (+0.185). Mean WT component count
    1.39 (GT) -> 1.65 (64³) -> 1.76 (96³). Per-case agreement with the ground
    truth's multifocal flag falls 0.7302 -> 0.6878, but **that fall is NOT
    established**: paired bootstrap delta -0.0423, CI (-0.1005, +0.0107),
    McNemar exact p = 0.20 on 30 discordant cases. So the honest statement is
    that a larger inference ROI **does not improve** multifocality agreement --
    the point estimate moves the wrong way and no interval supports an
    improvement -- rather than that it significantly harms it.

    **What this closes.** CLAUDE.md recorded patch size as "the candidate
    mechanism" for the superseded 96³/200-epoch U-Net producing a BETTER
    structured report than a higher-Dice model. This experiment separates the
    two things that were confounded in that observation: **inference ROI is not
    the mechanism.** If patch size explains it at all, it must act through the
    TRAINING patch size, which cannot be tested without a GPU run and is not
    currently funded.

    **ROI 128³ was planned and is DECLINED, for a measured reason.** Peak RSS
    at ROI 96³ was **13.7 GiB** on a 16 GiB machine (measured with
    `/usr/bin/time -l`; the 64³ jobs peak at ~5.3 GiB). A 128³ window is
    ~2.4x the voxels of 96³, so the run would page heavily, and the 64->96
    trend already points away from any benefit. Running it would cost ~5 h of
    CPU to make a refuted hypothesis slightly more refuted.

    **Filing note, second instance in one day.** `scripts/burden.py` wrote to
    `cfg.output_dir`, which interpolates `experiment_name` (default
    `baseline_unet3d`), so this profile initially landed in the BASELINE's
    directory. Fixed by `analysis.burden.out_dir` (commit `570d3a2`), the same
    fix `analysis.detection.out_dir` needed hours earlier.

37. **GATE 2 IS DECIDED: PARTIAL BY THE RULE, NEGATIVE IN SUBSTANCE. ADDING
    DISAGREEMENT TO ENTROPY DOES NOT LOCALISE ERROR BETTER.** Run 2026-08-23,
    zero GPU hours. Combiner fitted once on the 187-case val split (3,740,000
    voxels) and applied FROZEN to all three cohorts, per
    `docs/research_docs/preregistrations/preregistration_gate2.md`. Fitted weights:
    `[-8.700, 7.351, 0.952]` -- disagreement does get a positive weight, ~13%
    of entropy's, so the combiner genuinely uses it.

    | Cohort | AUROC: entropy -> +disagreement | recall@5%: entropy -> +disagreement |
    |---|---|---|
    | BraTS test | 0.9162 -> 0.9150 (**-0.0013**, p_holm 0.042) | 0.5113 -> 0.4720 (**-0.0394**, p_holm 0.0006) |
    | SSA | 0.8874 -> 0.8888 (+0.0013, ns) | 0.3432 -> 0.3304 (**-0.0128**, p_holm 0.0006) |
    | PED | 0.8307 -> **0.8428** (+0.0121, p_holm 0.0006) | 0.1826 -> 0.1812 (-0.0014, ns) |

    4 of 6 rejected under Holm, **but two of the four rejections are losses**
    and `passed_cohorts` is empty. The operational endpoint -- how much of a
    case's error you catch by flagging 5% of predicted foreground -- is worse
    or unchanged EVERYWHERE.

    **The finding is the gap against Gate 1, not the table alone.** Gate 1
    asked whether disagreement carries error information entropy lacks
    (residualise, then test): yes, everywhere. Gate 2 asks whether that
    information improves a FITTED OPERATING DETECTOR: no. Both are true.
    **Incremental information is not incremental utility** -- entropy's own
    per-case AUROC is already 0.916 in distribution, and there is no room left
    that this feature can fill.

    **A limitation of the gate's own design, recorded not hidden.** The
    combiner is fitted by pooled logistic likelihood while the endpoints are
    per-case rank metrics; a likelihood-optimal weighting can lose on a rank
    metric, which is the leading explanation for the in-distribution losses.
    That mismatch was baked into the pre-registration, so swapping in a
    rank-optimised combiner now would be post-hoc -- exactly what the
    pre-registration exists to prevent. It is the one defensible follow-up,
    pre-registered in advance, on fresh data.

38. **P2 IS ANSWERED AND IT IS THE PRE-REGISTERED NULL: THE AMBIGUITY
    CONDITIONING BUYS NOTHING MEASURABLE. THE GAIN IS THE GATED FUSION
    ITSELF.** `ablation_content_only_gate` trained 80/80 epochs over three
    Kaggle sessions (24.16 GPU-h, `GIT_REF=7caacfa`, W&B `ddkbitjp`) and was
    evaluated on the test split ON THE GPU -- deliberately the same device as
    `neurovision`'s own evaluation, because the expected effect is tiny and
    CPU-vs-GPU float differences land in the decimals that matter.

    **Test Dice: ET 0.8686 / TC 0.9158 / WT 0.9333.** Paired over the same 189
    cases, `neurovision` vs `ablation_content_only_gate`: **ET +0.0022 (CI
    -0.0067 to +0.0152, p_holm 0.17), TC +0.0003, WT -0.0012 -- every metric
    INCONCLUSIVE**, all three HD95 rows likewise.

    **The decomposition, now complete, in ET Dice against `baseline_unet3d`:**

    | Contribution | ET Dice | Verdict |
    |---|---|---|
    | Total (`neurovision` - baseline) | +0.0267 | better, p_holm 1.4e-21 |
    | Width alone (`capacity_control` - baseline) | +0.0055 | better, p_holm 1.6e-09 |
    | Content-only gated fusion (`ablation` - `capacity_control`) | **+0.0189** | better, p_holm 4.4e-20 |
    | Ambiguity conditioning (`neurovision` - `ablation`) | **+0.0022** | **INCONCLUSIVE** |

    The ablation on its own beats the baseline by **+0.0244** (p_holm 3.9e-22)
    -- i.e. it recovers essentially all of `neurovision`'s advantage without
    ever seeing inter-branch disagreement. **So ~92% of the architectural gain
    is the dual-encoder gated fusion, and the ambiguity conditioning -- the
    part this project claimed as its novelty -- contributes an amount
    indistinguishable from zero.** `docs/research_docs/contribution.md` P2 declared
    this outcome in advance and requires it be reported: the contribution is
    the gate's per-voxel spatial resolution, not the signal it is conditioned
    on. That is a smaller and much more ordinary claim, and gated cross-
    attention fusion for dual-branch medical segmentation is already published.

    **Three caveats that must travel with it.** (i) The CI upper bound is
    +0.0152, so an effect up to ~1.5 Dice points is NOT excluded -- this is
    "no detectable difference at n=189", never "proven identical"; a real
    equivalence claim needs a TOST with a pre-set margin. (ii) Single seed, so
    there is no seed-to-seed noise floor to compare +0.0022 against. (iii) The
    ablation's `best.pt` is its FINAL epoch (79) while `neurovision` peaked at
    69, so the ablation was still improving when the budget ran out -- if
    anything that handicaps the ablation and makes the null more robust, not
    less.

    **This agrees with Gate 2 (note 37), independently.** One line of evidence
    says the disagreement feature adds no utility to an uncertainty detector;
    the other says removing it from the gate costs no accuracy. Two different
    experiments, same conclusion.

    **Addendum (2026-11-30, see note 76).** The null for disagreement
    conditioning stands. The heading "the gain is the gated fusion itself" and
    the "~92%" attribution do not: the content-only arm differs from the
    capacity control in encoders, fusion, decoder implementation and training
    loss, so the +0.0189 cannot be assigned to the gated fusion. The
    content-only arm also trains without the `branch` probe term.

39. **THE "1/10 THE COST" CLAIM IS REFUTED FOR DISAGREEMENT AND ESTABLISHED FOR
    ENTROPY. MC-DROPOUT'S 10x COST BUYS NOTHING OVER A SINGLE-PASS ENTROPY
    MAP.** Run 2026-08-23 after generating per-voxel MC mutual-information maps
    for both external cohorts on the T4 (N=10; SSA 1.25 h, PED 2.07 h). All
    three signals scored at the SAME label-free sampled voxels, per case, as
    AUROC for per-voxel error. Secondary analysis, outside the pre-registered
    families; the TOST margin of 0.03 AUROC was fixed in
    `docs/archive/execution_plan.md` Phase 2 before any external MC map
    existed.

    | Cohort | entropy | disagreement | MC-dropout (N=10) |
    |---|---|---|---|
    | SSA (n=60) | **0.8874** | 0.7095 | 0.8661 |
    | PED (n=99) | 0.8307 | 0.7879 | **0.8437** |

    **Disagreement vs MC, paired TOST @ 0.03:** SSA **-0.1566** (CI -0.1801 to
    -0.1325), **NOT equivalent**, p 1.0. PED **-0.0558** (CI -0.0750 to
    -0.0367), **NOT equivalent**, p 0.995. These are not underpowered nulls --
    the intervals sit entirely OUTSIDE the margin on the wrong side.
    Disagreement beats MC in only **30 of 159** cases.

    **Entropy vs MC, same test:** SSA **+0.0214** (CI +0.0132 to +0.0300),
    **EQUIVALENT**, p 0.0238. PED **-0.0129** (CI -0.0208 to -0.0048),
    **EQUIVALENT**, p 3.7e-05. Note both are simultaneously *significantly
    different* from MC and *practically equivalent* to it within the
    pre-registered margin -- that is not a contradiction, it is precisely what
    a margin is for, and both facts get reported.

    **What this settles.** The project's cost argument was "inter-branch
    disagreement matches MC-dropout at one tenth the inference cost". It does
    not: it is clearly and consistently worse on both external cohorts. What
    IS true is the more boring and more useful statement -- **single-pass
    predictive entropy, which every segmentation model emits for free, is
    equivalent to 10-sample MC-dropout for voxel-level error localisation on
    both external cohorts.** MC-dropout's tenfold cost buys nothing here. That
    is a real finding, it is just not a finding about this architecture.

    **Consequence for the paper.** Delete the efficiency framing that Gate 1's
    *Partial* row licensed. Combined with notes 37 and 38, three independent
    experiments now agree that the disagreement signal does not carry
    practical value: it does not improve a fitted detector (Gate 2), removing
    it costs no accuracy (P2), and it is worse than both free entropy and
    MC-dropout as a localiser (here).


40. **BraTS 2026 Challenge 3 (generalizability) -- deadline UNRESOLVED from
    public sources; must be checked from a logged-in Synapse session.** Checked
    2026-08-23 while drafting `docs/research/master_plan.md`. The 2026 cluster
    is real and Challenge 3 is *"Generalizability of brain tumor sub-region
    segmentation across tumor entities in MRI scans"* -- an unusually exact fit
    for this project's one conclusively measured weakness (pooled external
    `dice_TC` -0.0333, p_holm 0.0132, note 30). What could NOT be established:
    the validation-phase window or the submission deadline. The challenge portal
    (`syn74274097`, `challenges.synapse.org/brats2026`) is a JavaScript
    application that serves no dates to a plain fetch, the Zenodo record
    (19714728) lists the five challenges but no timeline, and the per-challenge
    GitHub repos defer to Synapse.

    What IS known and bounds the answer: MICCAI 2026 runs **27 Sep - 1 Oct 2026
    in Strasbourg**, with the challenge sessions on 4 and 8 October; historical
    BraTS validation phases run roughly July-August with a containerised
    (MLCube/Docker) submission at the end. Today is 23 Aug 2026. So the 2026
    window is **probably closed or closing**, and the plan assumes BraTS 2027 as
    the realistic target while treating a 2026 entry as an upside to be checked,
    not a dependency. Recorded rather than left implicit because "we could have
    entered the one challenge that matches our result" is exactly the kind of
    thing that gets discovered too late.

    **Action, unchanged by this null result:** log in to Synapse, read the
    Challenge 3 timeline, and replace this note's uncertainty with a date. The
    released data is worth pulling either way -- it is the closest public
    benchmark to the claim this project is now defending.

    ---

    **RESOLVED 2026-08-23, without a Synapse login. The 2026 window is CLOSED --
    it shut on 31 July 2026, 23 days ago.** The dates were never behind the
    login. They are in the challenge's own structured design document, attached
    as a PDF to the same Zenodo record (19714728) whose *landing page* carries
    no timeline -- `284-BraTS_2026_Cluster_of_Challenges_2026-04-22T16-36-39.pdf`,
    100 pages, published 23 April 2026. The earlier check read the HTML and
    stopped. Recording the method as well as the answer, because this is the
    third instance of the same shape of miss in this project: **the artifact
    that answers the question was one link below the page that did not.**

    Official timeline, quoted from p. 13 of that document:

    | Date | Milestone |
    |---|---|
    | 16 March 2026 (or earlier) | Registration opens -- release of training and validation data |
    | **31 July 2026** | **Submission deadline for paper and containerized method** |
    | 7 August 2026 | Initial invitations sent |
    | 14 August 2026 | Paper reviews available |
    | 19 August 2026 | Release of summary testing results to each participant |
    | 21 August 2026 | Camera-ready paper and copyright form deadline |
    | 24 August 2026 | Top-performing methods contacted for oral presentation slides |
    | 4-8 October 2026 | Challenge at MICCAI |

    Registration itself ran "from website opening ... until the short paper
    submission deadline (July 31, 2026)", so registration is closed too.

    One correction to the note above: the challenge sessions are **4-8 October
    2026**, and the "27 Sep - 1 Oct" figure quoted earlier for MICCAI 2026 does
    not match this document. Trust the challenge document for challenge dates.

    Challenge 3's exact title, from p. 3: *"Generalizability of brain tumor
    sub-region segmentation algorithms across tumor entities and appearances in
    pre-operative brain multi-parametric structural MRI scans."*

    **Consequences, and they are all mild.** BraTS 2026 was never a dependency
    of the master plan -- it was flagged as an upside to check in week 1, which
    is what just happened. The plan is unchanged: **target BraTS 2027.** Two
    things are worth doing now rather than in a year:

    1. The 2026 training and validation data was released publicly from 16 March
       2026 and is the closest public benchmark to the claim this project is now
       defending. Pull it when a phase needs it; it does not expire with the
       deadline.
    2. The 2026 cluster added **non-annotated training data for semi-supervised
       learning** (p. 2), which is new this year and is a standing invitation
       for the 2027 iteration.

    Nothing in Phase A-H moves. This note is now closed.


41. **LESION-WISE RE-SCORING OF EVERY SAVED RUN. Voxel Dice was overstating
    this project's performance by 0.10-0.32 Dice, and the architecture gain is
    ~1.9x LARGER under the metric BraTS has actually used since 2023 -- but it
    still does not transfer out of distribution.** Run 2026-08-24, master plan
    item A3. Zero GPU: re-scored from the saved fp16 logits of both surviving
    models on all four splits, 1,070 cases, ~30 min on the M4.

    **Provenance guard passed first.** Every one of the eight replays
    self-consistency-checked against that run's committed `per_case_metrics.csv`
    before anything else was computed. Mean absolute Dice deltas were **1e-17
    to 5e-17** on `dice_ET/TC/WT` across all eight -- i.e. the logits on disk
    reproduce the published numbers to floating-point noise, so these
    lesion-wise numbers are scored on exactly the predictions the paper
    already reports.

    **Finding 1 -- voxel Dice flatters every model, and worst where the paper
    was most confident.** Lesion-wise minus voxel-wise Dice:

    | Run | ET | TC | WT |
    |---|---|---|---|
    | `neurovision` test | -0.116 | -0.101 | **-0.214** |
    | `baseline_unet3d` test | -0.140 | -0.128 | **-0.239** |
    | `neurovision` SSA | -0.233 | -0.225 | **-0.282** |
    | `baseline_unet3d` SSA | -0.266 | -0.230 | **-0.321** |
    | `neurovision` PED | -0.098 | -0.206 | -0.190 |
    | `baseline_unet3d` PED | -0.136 | -0.265 | -0.228 |

    WT is the worst case everywhere. `neurovision`'s WT on test reads **0.9321
    voxel-wise and 0.7183 lesion-wise**. The project's standing instruction
    "make no claim on WT, it is saturated at ~0.93" was correct not to claim it,
    but for the wrong reason: WT is not saturated, it is *mis-measured*. A
    region defined as the union of everything tumour-related is exactly where a
    single large component dominates the voxel count and hides the satellites.

    **Finding 2 -- the mechanism is spurious lesions, and it is now visible.**
    Mean false-positive lesions per case, test split: ET **0.32** for
    `neurovision` vs **0.47** for the baseline (32% fewer), WT 0.56 vs 0.61. On
    SSA, ET 0.98 vs 1.38 (29% fewer). False *negatives* are near-identical
    between the two models on every split (e.g. test ET 0.28 vs 0.30). So the
    architecture's advantage is almost entirely **fewer invented lesions**, not
    better recall -- which is the same over-reporting of multifocality already
    measured from the report side (30.7-41.3% predicted against a true 22.8%,
    notes 22-25), now seen in the segmentation metric itself and attributed to
    the right model.

    **Finding 3 -- in distribution, the gain is bigger lesion-wise than
    voxel-wise.** Paired, Holm-corrected within each cohort's three regions,
    10,000-sample bootstrap CIs, seed 42, via `analysis.statistics.compare_models`:

    | test (n=189) | lesion-wise delta | 95% CI | p_holm | verdict |
    |---|---|---|---|---|
    | `lwdice_ET` | **+0.0508** | +0.0225 to +0.0798 | 1.9e-15 | **better** |
    | `lwdice_TC` | **+0.0371** | +0.0097 to +0.0653 | 2.7e-10 | **better** |
    | `lwdice_WT` | +0.0300 | **-0.0021** to +0.0620 | 9.6e-06 | inconclusive |

    ET lesion-wise **+0.0508 against the voxel-wise +0.0267** -- 1.9x the
    effect. TC is newly separable: voxel-wise TC was +0.0103 and never claimed;
    lesion-wise it is +0.0371 with a CI excluding zero. WT stays inconclusive
    because its CI crosses zero, so the "no claim on WT" rule survives intact
    under the new metric as well.

    Effect sizes stay honest: Cohen's dz is 0.25 (ET), 0.19 (TC), 0.13 (WT) --
    `compare_models` labels these "small" and "negligible". A large p with a
    small dz is what a consistent, modest, per-case advantage looks like at
    n=189, and it should be reported that way rather than as a big win.

    **Finding 4 -- and this is the one that did NOT go the way it looked.
    Nothing transfers out of distribution, lesion-wise either.** Every external
    point estimate favours `neurovision`, and **every single one is
    inconclusive** -- all six confidence intervals straddle zero:

    | Cohort | region | delta | 95% CI | p_holm | verdict |
    |---|---|---|---|---|---|
    | SSA (n=60) | ET | +0.0319 | -0.0184 to +0.0825 | 0.0367 | inconclusive |
    | SSA | TC | +0.0149 | -0.0537 to +0.0797 | 0.3673 | inconclusive |
    | SSA | WT | +0.0368 | -0.0214 to +0.0949 | 0.0718 | inconclusive |
    | PED (n=99) | ET | +0.0282 | -0.0271 to +0.0863 | 0.0315 | inconclusive |
    | PED | TC | -0.0006 | -0.0495 to +0.0486 | 0.6232 | inconclusive |
    | PED | WT | +0.0156 | -0.0382 to +0.0672 | 0.5341 | inconclusive |

    Worth stating plainly, because the table of point estimates invites the
    opposite reading and I nearly took it: **six positive-looking numbers with
    six CIs crossing zero is not evidence of transfer.** It is an underpowered
    null at n=60 and n=99, consistent with note 30's voxel-wise finding rather
    than a correction to it. Three of the six also have p_holm below 0.05 while
    their CIs include zero -- the Wilcoxon is a rank test and the bootstrap CI
    is on the mean, and they disagree here precisely because the per-case
    differences are small, consistent in sign, and heavily tied. The CI is the
    reported quantity, per this project's convention.

    **Finding 5 -- pediatric tumour core is a floor, not a gradient.** PED TC
    lesion-wise Dice is **0.2339** (`neurovision`) and **0.2345** (baseline),
    with lwNSD ~0.15 and **64 of 99 cases exact ties between the two models**.
    Both networks essentially fail to detect pediatric tumour-core lesions at
    all, and they fail identically. No architecture claim of any kind can be
    made on that cell, and the tie count is why.

    **Status of these numbers: EXPLORATORY, not pre-registered.** The
    lesion-wise family was not named in any pre-registration before it was
    computed; only the strong-baseline gate (`preregistration_strong_baseline.md`)
    names lesion-wise ET as a co-primary endpoint, and that gate has not run.
    Holm correction was applied within each cohort's three regions but NOT
    across the four cohorts. These rows enter
    `docs/research_docs/claims_and_evidence.md` as secondary/exploratory and must be
    labelled as such wherever they appear.

    **Two cells that can never be filled.** `capacity_control` has no
    checkpoint, no logits and no predictions, so the 79% architecture / 21%
    capacity decomposition stays voxel-wise permanently.
    `ablation_content_only_gate` has no saved volumes but its checkpoint
    survives, so it costs one ~15 min CPU inference pass per split to add.

    Artifacts: `outputs/replay_lesionwise/<eval_dir_basename>/per_case_default.csv`,
    eight directories. Rebuild with `scripts/replay_logits.py
    analysis.replay.lesionwise.enabled=true` from `.venv-analysis`.


42. **CONFORMAL RISK CONTROL: THE GUARANTEE HOLDS IN DISTRIBUTION AND BREAKS
    UNDER SHIFT BY AN AMOUNT THAT TRACKS HOW FAR THE SHIFT IS. Both models,
    same pattern, so it is a property of the setting rather than of an
    architecture.** Run 2026-08-24, Phase B, pre-registered in
    `docs/research_docs/preregistrations/preregistration_conformal.md` (result section filled there;
    nothing above its Result line was edited). Zero GPU: calibrated on val
    (n=187), applied **frozen** to test (n=189), BraTS-Africa (n=60) and
    BraTS-PEDs (n=99), for `neurovision` and again for `baseline_unet3d`.

    **Guards first, per the pre-registration.** Replay self-consistency against
    every committed `per_case_metrics.csv`: **1e-17** mean absolute Dice.
    Degenerate-endpoint falsifier: α=1.0 selects the largest grid threshold for
    both regions. Monotonicity held on every fitted risk curve. No α was
    infeasible.

    **B1 -- in distribution the bound holds, 6/6, for both models.** Realised
    risk sits at 0.64x-0.96x of nominal α on the test split. The theorem does
    what it says, and it does it for a model whose calibration claim is dead --
    which is the point: the guarantee is a property of the *procedure*.

    **B2 -- under shift, 7 of 12 cells violated for EACH model, none holds.**
    Ratio of realised risk to nominal α:

    | cohort | region | `neurovision` | `baseline_unet3d` |
    |---|---|---|---|
    | SSA (n=60) | WT | 1.07-1.10x (inconclusive) | 0.85-0.95x (inconclusive) |
    | SSA | TC | 1.42-1.71x (**violated** at α=0.10, 0.20) | 1.48-1.81x (**violated** at all three) |
    | PED (n=99) | WT | 1.39-1.94x (**violated** at α=0.05, 0.10) | 1.18-1.38x (**violated** at α=0.05) |
    | PED | TC | **3.50x-11.47x** (violated at all three) | **3.44x-10.66x** (violated at all three) |

    *[Retired reading, 2026-11-15 (MasterPlan §B1, C14): three cohorts cannot
    order shifts by size, and PED · TC is mostly a label-definition mismatch
    (note 58). The numbers above stand; the "ordered by the shift" reading
    below does not.]*
    **The structure of the failure is the finding.** Excess risk is ordered by
    how far the shift is -- BraTS-Africa is a scanner and population shift
    within the same disease and barely dents WT coverage; BraTS-PEDs is a
    different disease entity and breaks WT and destroys TC -- and ordered by
    region difficulty, matching exactly where the segmentation itself fails
    (note 41: PED TC lesion-wise Dice 0.234, both models failing identically).
    A conformal guarantee does not survive a disease-entity shift, and it fails
    *gradedly* rather than collapsing uniformly. That graded excess is the
    quantity the Phase E refusal gate needs, and it says the gate must key on
    **how far out of distribution the input is**, not on whether the mask looks
    uncertain.

    **Replication across models is the robustness check that matters here, and
    it passed.** Both models violate 7 of 12, in substantially the same cells,
    with PED TC at ~10.7x-11.5x for both. Nothing about this is architectural.

    **A mildly counterintuitive detail worth keeping.** The *more accurate*
    model does not have better coverage under shift. On SSA WT the baseline is
    comfortably under nominal (0.85-0.95x) while `neurovision` sits slightly
    over (1.07-1.10x); on PED WT at α=0.10 the baseline is inconclusive at
    1.18x while `neurovision` is violated at 1.39x. Better Dice does not buy
    better conformal coverage, which is exactly what the theory predicts and
    is easy to assume otherwise.

    **Mandatory secondary -- what the guarantee costs in mask volume.**
    Registered as mandatory precisely so it could not be quietly dropped. It
    came back surprising, in the useful direction. In distribution at α=0.05
    the conservative mask grows only **1.10x (WT) / 1.18x (TC)** -- the
    guarantee is cheap. At α=0.10 and 0.20 the inflation is **below 1.0**
    (0.88x-0.96x): the bound is satisfied by a mask *smaller* than the default
    0.5-threshold prediction. That is not a bug. It says the deployed operating
    point is already more conservative than a 10%-miss-rate guarantee requires,
    so at those α the conformal layer licenses being *less* cautious. Both
    directions are legitimate outputs and both must be reported; quoting only
    the α=0.05 row would misrepresent the method. PED TC at α=0.05 is the one
    heavy tail: 2.29x mean against a 1.27x median, with 10 cases skipped for an
    empty reference mask.

    **Caveat that must travel with every α=0.20 row.** λ̂ = 0.95 is the largest
    value in the threshold grid, so those are **boundary solutions**: the true
    λ̂ is "≥ 0.95", censored by the grid rather than measured at it.

    **The registered threat did not materialise, and that was a real test.**
    The pre-registration predicted in advance that because every checkpoint in
    this project was selected on val by `val/dice_mean`, λ̂ fitted on val might
    be too permissive and test risk might exceed α -- *upward*, if at all. It
    did not exceed α anywhere in distribution. The
    exchangeable-halves-of-test arm was registered specifically to diagnose
    such a violation; with no violation to diagnose it **was not run**, and
    that is recorded rather than dropped.

    **What this does not license.** No calibration claim and no risk-coverage
    claim -- both are dead, and conformal risk control does not revive them,
    because the bound holds for an arbitrarily bad model. Also, per
    `configs/data/splits_ssa.yaml`'s standing rule that nothing may ever be
    fitted on the external cohorts, the Mondrian per-cohort recalibration arm
    remains a **counterfactual**, not an external-validation number.

    Artifacts: `outputs/conformal/{neurovision,baseline_unet3d}/` --
    `fit.json`, `realised_risk.csv`, `inflation.csv`, per-split `curves.npz`
    (the sufficient statistic; recalibration at any α is arithmetic on it).

    **Correction (2026-12-01):** the v1 inflation range "0.88x-0.96x" above
    is 0.88x-0.99x (`results/conformal/neurovision/inflation.csv`, test TC
    α 0.10 = 0.986). C15 now quotes the v2 figures (note 69).


43. **COST NOTE: flip TTA is "free" in GPU-hours and emphatically NOT free in
    Mac wall-clock. A4's measurement is deferred to the GPU track, and this is
    the arithmetic.** Recorded 2026-08-24 while A5 was running.

    The master plan lists A4 (wire flip TTA) as free filler -- "expected
    +0.003-0.008 Dice for zero GPU hours". The wiring genuinely was free and is
    committed. The **measurement** is not, and the plan's cost line was written
    without a measured per-case inference figure for `neurovision` on this
    machine.

    **Measured 2026-08-24**: one deterministic sliding-window pass of
    `neurovision` over a test case, on the M4 at `sw_batch_size=1`,
    `overlap=0.5`, `roi=64`, costs **80.6 s/case** (from
    `scripts/score_confidence.py`'s own progress bar, which does exactly one
    such pass per case). Full test split: **~4 h 12 min**.

    Flip TTA at `axes: [0, 1, 2]` is **8x** that by construction -- 8 flip
    combinations, each a full sliding-window pass. So:

    | Run | Cost on the M4 |
    |---|---|
    | one pass, 189 test cases | ~4.2 h |
    | flip TTA (8x), 189 test cases | **~34 h** |
    | flip TTA on val first, then test, as the plan requires | **~67 h** |

    That is not a CPU job. It is roughly a weekend of wall-clock for a result
    the literature prices at +0.003-0.008 Dice, and this project's own machine
    split says "if it can run on a CPU, it does not belong in a GPU session" --
    but the converse also applies: **an inference job that costs 67 h on the
    Mac and minutes on a modern card belongs on the card.**

    **Decision, and it is a change to the master plan's Track 1/Track 2
    boundary:** A4 is wired and tested on CPU (that part is done and
    committed); its measurement moves to the GPU track, to be run alongside the
    Gate A work when the cluster appears. It is a pure-inference job, so it does
    not violate "GPU for gradient descent only" in spirit -- the rule exists to
    stop CPU-able work eating rationed GPU hours, and this is the opposite case.

    **The general lesson, which is the reason this note exists at all:**
    "expected gain per GPU-hour" and "expected gain per hour of my life" are
    different quantities, and a plan that prices work only in the first will
    schedule a weekend of Mac time as filler. `neurovision` is 10.7x the U-Net
    per training epoch (note: probe v3/v4) and that multiplier does not vanish
    at inference time. **Any future "free, just run it locally" line in a plan
    needs a measured per-case number for the ACTUAL model behind it, not for
    `baseline_unet3d`.**



44. **THE CONFIDENCE HEAD, SCORED FOR THE FIRST TIME: IT LEARNED SOMETHING ON
    ET AND TC, NOTHING AT ALL ON WT, AND IT IS BEATEN BY FREE SINGLE-PASS
    ENTROPY ON ALL THREE.** Run 2026-08-24, master plan item A5. 189 test cases,
    one sliding-window pass each on the M4 (~83 s/case, 4.4 h total),
    `scripts/score_confidence.py`.

    The `neurovision` model has carried an auxiliary confidence head since
    Milestone 2, trained at loss weight 0.05 to predict per voxel and per region
    whether the segmentation head got that voxel right. It had **never been
    scored**. This is that number.

    Per-case voxel AUROC for detecting segmentation error, on a seeded
    label-free sample (predicted foreground dilated 5 mm, ≤20,000 voxels/case):

    | region | confidence head | free entropy | paired Δ | 95% CI | Cohen's dz | verdict |
    |---|---|---|---|---|---|---|
    | ET | 0.8552 | **0.9119** | **-0.0567** | -0.0628 to -0.0508 | -1.35 (large) | **worse** |
    | TC | 0.8710 | **0.9077** | **-0.0367** | -0.0436 to -0.0295 | -0.73 (medium) | **worse** |
    | WT | **0.4766** | **0.9036** | **-0.4271** | -0.4433 to -0.4111 | -3.83 (large) | **worse** |

    Paired, Holm-corrected, 10,000-sample bootstrap, seed 42. All three
    p_holm = 0.0, all three CIs entirely below zero.

    **Three separate findings, and they should not be collapsed into one.**

    1. **The head is not dead on ET and TC.** 0.855 and 0.871 are far above the
       0.5 chance line, so a head trained at weight 0.05 as an afterthought did
       learn a real error signal. That is worth stating plainly before the
       negative, because "the auxiliary head learned nothing" would be the
       lazy summary and it is false for two of three regions.
    2. **On WT it is at chance. 0.4766, and the rank-biserial correlation
       against entropy is exactly -1.00 -- entropy wins on every single one of
       the 189 cases.** Hypothesis, offered as a hypothesis and not a claim:
       WT is the easiest region (voxel Dice ~0.93), so "the segmentation head
       was correct here" is true for the overwhelming majority of voxels, the
       BCE target is extremely imbalanced, and at weight 0.05 the head collapses
       to predicting "correct" everywhere. Testing that would need a training
       run and is not scheduled.
    3. **It never beats free entropy anywhere.** Entropy costs nothing -- it is
       computed from the same single forward pass -- while the confidence head
       costs parameters, a loss term and a training objective.

    **The one place it carries orthogonal information: TC.** Residualised AUROC,
    i.e. what the confidence head adds *over and above* entropy, is **0.6621 on
    TC** against 0.4904 on ET and 0.4305 on WT. Only the TC figure is
    meaningfully above the 0.5 no-information line. So the head is not merely a
    noisy copy of entropy on TC -- it sees something entropy does not -- it is
    simply worse on its own.

    **What this joins.** This is now the fourth uncertainty signal measured
    against the same free baseline, and the pattern is consistent:

    | signal | vs single-pass entropy |
    |---|---|
    | MC-dropout, N=10 | statistically EQUIVALENT (note 39, paired TOST @ 0.03) |
    | inter-branch disagreement | WORSE (note 39) |
    | confidence head | **WORSE (here)** |
    | deep ensemble | not yet measured -- needs the Phase D seeds |

    **Single-pass predictive entropy remains undefeated, and it is free.** Three
    of this project's uncertainty mechanisms have now been measured against it
    and none has beaten it. That is a genuinely useful finding for the paper --
    it is a statement about the strength of the free baseline, not a defect of
    any one mechanism -- and it is why the master plan moved the reliability
    claim from "a property of our architecture" to "a component that ships"
    (the QC model of Phase C, the conformal layer of Phase B).

    **Caveats.** Two ET cases were skipped for a single-class voxel sample (the
    known 2.6% of BraTS cases with no enhancing tumour) and are reported as
    `n_missing`, never as 0.5. The scoring sample is drawn from the predicted
    foreground and **never touches the label** -- a structural property of
    `label_free_sample_mask`, which takes no label argument, with a test that
    asserts identical draws for an all-zero and an all-one label. Not
    pre-registered; exploratory.

    Artifacts: `outputs/confidence/neurovision_test/` --
    `per_case_confidence.csv`, `summary.csv`, `confidence_vs_entropy.csv`.

45. **FIRST REAL DICOM STUDIES THROUGH THE CLINICAL PIPELINE: ONE `done`/PROCEED
    IN 361 s ON THE M4, ONE `refused` REPRODUCIBLY ON `predicted_dice`, AND
    SEVEN THINGS THE GREEN SUITE COULD NOT HAVE CAUGHT.** Run 2026-09-18,
    tool-completion plan T0 (`docs/archive/tool_completion_plan.md`).
    Fixtures: TCIA **UPENN-GBM-00001/00002/00003** (public REST API, CC BY 4.0;
    manifests `docs/data_manifests/fixture_dicom_upenn_gbm_0000{1,2,3}_sha256.txt`).
    The Kaggle RSNA-MICCAI `train/00000` fixture the plan named returned 403
    (competition rules not accepted), so **T0.4 -- the clinical-vs-research
    comparison on the same BraTS patient -- is not run and this note carries no
    "preprocessing sensitivity" number.** Nothing here is a performance claim:
    n=2 done-or-refused studies with no ground truth.

    Definitive run, committed script, no venv activation:
    `.venv-clinical/bin/python scripts/run_clinical_study.py +clinical.study_dir=data/fixtures/dicom/UPENN-GBM-00002 +clinical.out_dir=outputs/clinical_jobs`
    -> job `9c2cc294`, **`done` / PROCEED, wall 361 s**. Stage times from
    `summary.json`: ingest 1 s · pre-E2 input QC 1 s · **clinical preprocessing
    (ANTs rigid co-reg + SRI24 + HD-BET fast, no TTA) 279 s** · post-E2 QC 1 s ·
    research preprocessing 2 s · inference **65 s** · gatekeeper 1 s · Grad-CAM
    6 s · DICOM-SEG 2 s · report 0.1 s. Every artifact landed: report JSON
    (burden, anatomy, involvement, geometry, molecular, eloquence, provenance),
    DICOM-SEG (opens in pydicom), Grad-CAM WT+TC, logits, `job.json`.

    | study | pre-E2 QC | post-E2 QC | predicted Dice WT / TC | conformal band WT / TC | decision |
    |---|---|---|---|---|---|
    | UPENN-GBM-00002 (`9c2cc294`) | warn (geometry, anisotropy 3.2 on FLAIR, shape, skull) | ok | **0.901 / 0.895** (cuts 0.707/0.789 · 0.465/0.660) | 0.974 / 0.992 | **PROCEED** |
    | UPENN-GBM-00001 (`f4a4a754`; also `29bb17`) | warn (same four) | ok | **0.656 / 0.685** | 0.957 / 0.981 | **REFUSE** on `predicted_dice` WT |

    Job `9c2cc294` report, for the record (no truth to compare against): WT
    176.0 mL, TC 44.2 mL, ET 28.8 mL; dominant side right for all three
    regions (frac_left_WT 0.046); top overlapped structures `Amygdala_R`,
    `Pallidum_R`, `Putamen_R` (each ~100% of the structure inside WT);
    eloquence: near eloquent, distance 0.0 mm; ET rim thickness median 3.9 mm,
    max 15.7 mm.

    **Findings, in the order they were hit (F1-F7 in
    `docs/archive/tool_completion_log.md`, each with its fix commit):**

    1. **Pre-E2 input QC refused every real study on `geometry_consistency`.**
       Before co-registration the four series legitimately sit on different
       grids (192x256x192 axial, 192x256x320 sagittal, 192x256x60), so the
       affine-agreement check fired REFUSE by construction -- exactly the
       "resample-then-QC vs relax" risk the plan named. Resolution was **not a
       threshold change**: the pre-E2 pass now runs with
       `stage="pre_registration"`, under which only that one check is reported
       at WARN with a message saying E2 will co-register; the post-E2 pass keeps
       REFUSE; the default stage is unchanged so no existing caller moved.
    2. **HD-BET's defaults are unusable on the 16 GB CPU floor.** brainles never
       forwards mode/TTA, so the default is accurate (5 folds) x TTA (8 mirrors)
       = 40 passes: 2 h 10 min, 16 GB resident, swapping, killed. Now
       `clinical.preprocess.hd_bet_mode: fast`, `hd_bet_tta: false` -- HD-BET's
       own documented CPU setting; a GPU deployment opts back in. 250 s on the
       M4. Weights live inside `.venv-clinical`'s `brainles_hd_bet/model_weights/`
       (5 x 65 MB), see `docs/research_docs/reproducibility.md`.
    3. **The shipped 3D twin was geometrically wrong twice over** and nobody had
       seen it: the worker passed `[D,H,W]` dims to an x-fastest surface-nets
       over a w-fastest buffer (wrong strides on every real case with D != W),
       and the scene frame was left-handed -- a mirrored brain (trap 3 in 3D).
       Fixed in `lib/twinGeometry.ts` with tests; scene is now (Left, Superior,
       Anterior), right-handed, outward normals. Numerical L/R check on
       `9c2cc294` (2026-09-18 22:40): `Precentral_L` / `Hippocampus_L` atlas
       centroids land at scene +X, the `_R` pair at -X, the WT centroid at -X,
       and the report says `dominant_side: right` -- atlas, mask and report
       agree in one frame.
    4. **DICOM-SEG export refused on the first real study, and would have
       mis-registered had it not.** It compared source spacing (1.0, 0.977,
       0.977) against a hard-coded (1,1,1) atlas spacing, and reshaped the
       NIfTI (x,y,z) array straight into DICOM (slice,row,col) frames. New
       `reporting/dicom_frames.py` samples the native-frame mask onto each
       DICOM pixel's own world position (IPP/IOP/PixelSpacing, LPS->RAS via the
       mask affine) and sorts slices along the normal. Verified on job
       `a37fcaad`: 183,353/183,353 voxels sampled; ET frames land on T1CE mean
       691 vs brain 318, with slice-/row-flipped controls at 435/461.
    5. Conformal band mask needed the restrictively fitted threshold (0f234c8).
    6. **A script's faked test cannot reach a real-run failure (trap 9 again).**
       `run_clinical_study.py` was green on a fully faked pipeline and failed
       twice on the fixture: `@hydra.main` left `GlobalHydra` initialised so the
       backend's own `initialize_config_dir` raised, and `dcm2niix` was
       invisible without the venv on `PATH`. Both fixed in the script.
    7. **UPENN-GBM-00001 is refused reproducibly, and it is not registration
       nondeterminism.** ANTs rigid registration to SRI24 lands in the same
       basin across four probe runs (translations within 0.2 mm). 00001's
       FLAIR is 3 mm-slice (61 slices) -- the most out-of-distribution input of
       the three fixtures -- and the QC model puts its WT at 0.656 against a
       refuse cut of 0.707. Under the Gate C caveat (the QC model is
       optimistic under shift — C5/C19 in `docs/research_docs/claims_and_evidence.md`), a refusal here is the conservative
       outcome, and it is the demo's "refused job is the pipeline working"
       beat.

    **What this does and does not say.** The plumbing works end to end on
    scanner DICOM that was never skull-stripped or co-registered, and the
    refusal gate fires on the worst-quality input of the three. It says nothing
    about accuracy on this data -- there is no truth, and T0.4 is still owed.
    The one design decision flagged, not silently taken: F1's
    `pre_registration` stage. The one config change: F2's HD-BET mode, which is
    a compute setting, not a QC threshold.

    Artifacts: `outputs/clinical_jobs/{9c2cc294…,f4a4a754…,a37fcaad…,29bb17d1…}/`
    (`summary.json` on the two script runs, `job.json` on all four);
    `data/fixtures/dicom/UPENN-GBM-0000{1,2,3}{,.zip}` (gitignored, manifests
    committed).

46. **G0 -- nnU-Net v2 TIMING PROBE, NUMBER FINALLY RECORDED: 1.087 s/iteration
    ON A KAGGLE T4, SO THE DEFAULT 1000-EPOCH `3d_fullres` FOLD COSTS ~75.5 GPU-h
    AND GATE A CANNOT RUN ON KAGGLE UNDER ITS OWN PRE-REGISTRATION.** Probe ran
    2026-09-02 on Kaggle (`amishyadav123/neurovision-nnunet-probe`, COMPLETE);
    the number sat unread in the kernel log until 2026-09-18 because the local
    pull broke on a `BrokenPipeError` mid-download. Retrieved with
    `kaggle kernels logs <slug>` (log only, no 10 GB `nnUNet_preprocessed`) into
    `outputs/kaggle_kernels/nnunet-probe/log_only/neurovision-nnunet-probe.log`.

    Setup: `nnUNetTrainer_5epochs`, `3d_fullres`, fold 0, on an **80/875-case
    subset** of `Dataset901_NeuroVisionXBraTS21` (disk-bounded; the per-iteration
    cost does not depend on the case count, only the per-epoch iteration count,
    which nnU-Net fixes at 250). Plans: patch `[128, 160, 112]`, batch 2,
    `PlainConvUNet` 6 stages `[32, 64, 128, 256, 320, 320]`, InstanceNorm3d.
    `NVX_NNUNET_PROBE_HEALTH: OK`; mean validation Dice after 5 epochs 0.851
    (nnU-Net's own metric on its own fold -- not comparable to anything else
    here, recorded only to show the probe trained rather than idled).

    | quantity | measured |
    |---|---|
    | 5-epoch (1250-iteration) wall | 1359.3 s |
    | per iteration | **1.087 s** |
    | per epoch (250 it) | 271.9 s (first epoch 306.6 s, cudnn warm-up) |
    | peak VRAM | 9.47 GiB allocated / 10.17 GiB reserved of 14.56 |
    | `nnUNetTrainer_250epochs`, fold 0 | ~18.9 GPU-h (1.8 sessions at `max_hours` 10.5) |
    | `nnUNetTrainer_500epochs`, fold 0 | ~37.8 GPU-h (3.6 sessions) |
    | **`nnUNetTrainer` default 1000 epochs, fold 0** | **~75.5 GPU-h (7.2 sessions)** |

    **Consequence, read against `docs/research_docs/preregistrations/preregistration_strong_baseline.md`
    as written.** The pre-registration's abort condition is "more than 60 GPU-h
    for the pair" and its invalidity list forbids "any tuning of nnU-Net
    *downward* (fewer epochs, ...) to fit the compute budget -- if the full
    recipe cannot be afforded, the run does not happen and the gate stays open."
    The nnU-Net arm alone is 75.5 GPU-h before the Auto3DSeg arm is counted, on a
    30 GPU-h/week quota: **2.5 weeks of the entire quota for one arm.** So on
    Kaggle, Gate A is unaffordable by the rule the project set for itself, and
    is **not launched**. The gate stays open; the paper reports the +0.0267 as
    measured against the matched-recipe baseline only, with this cost note
    beside it. Two ways to close it later, both the author's call: (a) the
    college card, if it is materially faster than a T4 (a modern card at ~3-4x
    T4 throughput brings the fold to ~20-25 GPU-h, inside the abort bound); (b)
    an *explicit amendment* recorded below the pre-registration's Result line --
    e.g. registering `nnUNetTrainer_250epochs` as a *reduced-schedule* arm that
    can only ever produce PARITY or RETIRED, never SURVIVES -- which would have
    to be written before the run and named as an amendment in the paper.
    Neither is done here.

    Artifacts: `outputs/kaggle_kernels/nnunet-probe/log_only/` (the log);
    `outputs/kaggle_kernels/nnunet-probe/nnunet_probe.ipynb` (the driver).
    `nnUNet_preprocessed` was deleted 2026-09-15 as a cache.

47. **PHASE G, THE END-TO-END ERROR BUDGET: THE PIPELINE HANDS BACK A USABLE
    MASK FOR 85% OF IN-DISTRIBUTION STUDIES, 78% OF SSA AND 24% OF PED -- AND
    THE REFUSAL GATE, AS DEPLOYED, IS NEARLY INERT ON SSA AND CATCHES ONE THIRD
    OF PED'S UNUSABLE OUTPUTS. SILENT-FAILURE RATE 4.2% / 18.3% / 49.5%.**
    Run 2026-09-19, `python scripts/error_budget.py model=segqc`, 6 min on the
    M4. Protocol fixed first in `docs/research_docs/protocols/error_budget_protocol.md`
    (commit `8a28783`): usable = `dice_WT >= 0.7 AND dice_TC >= 0.7` (Gate C's
    own bar, reused not tuned); gate = the deployed `neurovision` refusal gate
    with the FROZEN val-fitted `outputs/gatekeeper/thresholds.json`
    (`predicted_dice` + `conformal_band` at alpha 0.10; input QC passes by
    construction on curated challenge NIfTI); nothing refitted. Percentile
    bootstrap CIs, 10,000 resamples, seed 42.

    **G2 -- the central table.** `P(accepted)` is what the gate lets through;
    `P(usable)` is the no-gate rate; `P(usable | accepted)` is what the gate is
    supposed to raise; `P(accepted AND usable)` is end-to-end success.

    | cohort | n | P(accepted) | P(usable), no gate | P(usable \| accepted) | **P(accepted AND usable)** |
    |---|---|---|---|---|---|
    | BraTS test | 189 | 0.894 [0.847, 0.937] | 0.937 [0.900, 0.968] | 0.953 [0.917, 0.982] | **0.852 [0.799, 0.900]** |
    | SSA | 60 | 0.967 [0.917, 1.000] | 0.800 [0.700, 0.900] | 0.810 [0.707, 0.897] | **0.783 [0.667, 0.883]** |
    | PED | 99 | 0.737 [0.647, 0.818] | 0.273 [0.192, 0.364] | 0.329 [0.219, 0.438] | **0.242 [0.162, 0.333]** |

    **G5 -- the four cells (silent failure = accepted but not usable).**

    | cohort | correct accept | **silent failure** | over-refusal | correct refusal | refusals by signal |
    |---|---|---|---|---|---|
    | test | 161 | **8 (4.2%)** | 16 (8.5%) | 4 | 12 `conformal_band` (all over-refusals), 8 `predicted_dice` (4 right, 4 wrong) |
    | SSA | 47 | **11 (18.3%)** | 1 | 1 | 2 refusals total, one of each kind |
    | PED | 24 | **49 (49.5%)** | 3 | 23 | 10 both signals, 9 `predicted_dice`, 4 `conformal_band`; over-refusals 3 |

    Read plainly: in distribution the gate refuses **four usable studies for
    every unusable one it catches** (16 vs 4) and lifts the usable rate among
    accepted studies by 1.6 points (0.937 to 0.953). On SSA it is a no-op --
    two refusals in sixty, one right, one wrong -- while 11 of 12 unusable
    masks are handed back as PROCEED. On PED it discriminates (23 of 26
    refusals are correct, precision 0.88) but its recall on the 72 unusable
    cases is 0.32, so **half the paediatric cohort receives a confidently
    accepted mask with `dice_TC` below 0.7** (mean accepted `dice_TC` 0.544,
    against 0.922 on test). Every `conformal_band` refusal in distribution
    was an over-refusal; that signal contributes nothing correct on test and
    only 4 of 26 refusals on PED.

    **Conformal guarantee at the deployed alpha 0.10 (realised mean miss rate at
    the val-fitted threshold; the guarantee is a cohort expectation, not a
    per-case bound).** Acceptance by the gate does NOT restore the guarantee
    where it breaks:

    | cohort | WT all | WT accepted | TC all | TC accepted |
    |---|---|---|---|---|
    | test | 0.083 [0.072, 0.095] | 0.081 | 0.091 [0.072, 0.113] | 0.086 |
    | SSA | 0.107 [0.080, 0.146] | 0.092 | **0.171** [0.129, 0.222] | **0.159** |
    | PED | **0.139** [0.107, 0.176] | 0.104 | **0.651** [0.590, 0.711] | **0.573** |

    In distribution, 4/4 cells hold (consistent with note 42). Under shift the
    accepted subset is a little better than the whole cohort (PED WT drops to
    0.104, on the boundary) but PED TC stays at 5.7x nominal *after* gating.
    The gate filters some of the worst cases; it does not turn a broken
    guarantee into a valid one.

    **G3 -- pipeline-level coverage/accuracy curve** (gate re-fitted on the
    frozen val table at each refuse quantile; description, not calibration):

    | refuse q | test coverage / P(usable\|acc) | SSA | PED |
    |---|---|---|---|
    | 0.01 | 0.937 / 0.944 | 0.983 / 0.814 | 0.798 / 0.304 |
    | **0.02 (deployed)** | **0.894 / 0.953** | **0.967 / 0.810** | **0.737 / 0.329** |
    | 0.05 | 0.804 / 0.947 | 0.917 / 0.818 | 0.646 / 0.344 |
    | 0.10 | 0.677 / 0.945 | 0.800 / 0.812 | 0.505 / 0.420 |
    | 0.20 | 0.450 / 0.976 | 0.600 / 0.833 | 0.253 / 0.440 |
    | 0.30 | 0.259 / 0.980 | 0.333 / 0.900 | 0.081 / 0.375 |

    On test the curve is flat until the gate is throwing away half the cohort.
    On PED it never reaches 0.5: **refusing three quarters of paediatric
    studies still leaves 56% of the accepted ones unusable.** No operating
    point of this gate makes PED deployable; the gate has no signal that the
    *cohort* is wrong, only that individual masks look poor, and the QC
    model's optimism under shift (C19) is exactly the reason.

    **Bar sensitivity** (`summary.csv`, bars 0.5-0.9): the ordering test > SSA
    > PED and the "gate is nearly inert on SSA" reading hold at every bar.
    At bar 0.5, silent failure is 3 / 6 / 31 cases; at 0.9 it is 51 / 33 / 68.
    P(accepted) is bar-independent by construction (0.894 / 0.967 / 0.737).

    **What this changes.** The thesis sentence "refuses inputs it cannot
    handle" is now quantified and it is only partly true: the gate catches
    individually bad masks with decent precision but low recall, and it is
    blind to cohort-level shift. That is a finding, and it is the honest
    version of the central number. The three cohorts' end-to-end rates
    (0.852 / 0.783 / 0.242) go in the paper as the deliverable Phase G
    promised, with the silent-failure column beside them. Two direct
    consequences: (i) an OOD / cohort-shift signal is the missing gate input,
    not a better QC regressor -- `ood_score` is still a structural placeholder;
    (ii) `conformal_band` should not be an enabled refusal signal at this
    operating point -- in distribution it only over-refuses. Neither change is
    made here; both are deployment decisions for the author.

    **Not measured here.** Input QC on real DICOM (n=3 fixtures, note 45:
    1 PROCEED, 1 REFUSE, 1 unrun -- an anecdote); UCSF-PDGM as a fourth
    cohort (Phase F not started); lesion-wise usability (voxel bar only, by
    protocol).

    Artifacts: `outputs/error_budget/` -- `per_case_{test,ssa,ped}.csv`,
    `summary.csv` (cohort x bar), `taxonomy.csv`, `coverage_curve.csv`,
    `stage_reliability.csv`, `error_budget_config.yaml`. Code:
    `src/neurovision/analysis/error_budget.py` (+22 tests), `scripts/error_budget.py`.

48. **D0 -- HEAVY AUGMENTATION DOES NOT CLOSE THE SHIFT GAP: 12 OF 12
    COMPARISONS INCONCLUSIVE, VERDICT NULL, RECIPE UNCHANGED.** Pre-registered
    2026-08-27 in `docs/research_docs/preregistrations/preregistration_augmentation.md`; that file's
    `## Result` section carries the full 12-row family and is the authoritative
    record. Summary here.

    **The run.** `neurovision_heavy_aug` -- `configs/experiment/neurovision.yaml`
    with only the `data.augment` block changed (small-angle rotation, gamma,
    simulated bias field, elastic deformation), seed 42, 64^3, 80 epochs.
    Three chained Kaggle T4 sessions (`neurovision-d0-s1/-s2/-s3`), **23.7
    GPU-h** (10.27 + 10.40 + 3.04), 80/80 epochs, `NVX_HEALTH: OK` at every
    exit, peak VRAM 6.17 GiB. Final `val/dice_mean` **0.89375** against the
    seed-42 `neurovision` checkpoint's **0.89380** -- the two recipes are
    indistinguishable on the selection metric itself, before any test set is
    touched. The checkpoint's embedded `config_yaml` was read back and checked
    against the pre-registration before it was evaluated: right experiment
    name, right seed, right patch size, right epoch count, only the four
    declared transforms added.

    **The result.** Primary endpoint, paired `dice_TC` on pooled SSA+PED
    (n=159): **+0.0117, CI [-0.0006, +0.0245], p_holm 0.936 -> INCONCLUSIVE**.
    The CI clears zero by 0.0006 and that is a near miss, recorded as a near
    miss rather than rounded into a result. Every one of the 12 pre-registered
    comparisons is inconclusive under the family-wide Holm correction
    (`scripts/compare_family.py`, m=12, one correction across both tables and
    both metric conventions -- not per table). In distribution nothing moved:
    largest |delta| on BraTS test is 0.0007 voxel-wise, so the augmentation
    buys nothing and costs nothing in domain.

    **Verdict NULL by the pre-registered rule, so the recipe is unchanged.**
    `_baseline_common.yaml` keeps its current augmentation; D1 trains seed 43
    on it; D2/D3 proceed on it; the deployed clinical checkpoint stays
    `neurovision` seed 42.

    **The one thing worth following up, stated as description and not as a
    claim.** The pooled null averages two cohorts moving in opposite
    directions: PED (n=99) **+0.0329 ET / +0.0284 TC / +0.0057 WT**, SSA (n=60)
    **-0.0032 ET / -0.0159 TC / +0.0027 WT**. Simulated contrast, bias-field
    and anatomy variation plausibly resembles the paediatric shift more than
    the sub-Saharan one. This split was not pre-registered, the family is fixed
    and pooled, and per-cohort n is smaller still -- so it may not be asserted.
    It is recorded because it is the most useful thing this run produced for
    choosing what D2/D3 test.

    **Cost note for the next session.** Evaluation of the three cohorts was
    ~348 cases on the Mac CPU at `sw_batch_size=1`, measured **~1.4 min/case**
    (not the "~15 cases/min" `CLAUDE.md` still claims -- that figure is wrong
    by two orders of magnitude and it is why a healthy PED run looked stalled).
    Lesion-wise columns came off the saved fp16 logits via
    `scripts/replay_logits.py` in **under 3 minutes per cohort**, zero
    inference -- the saved-logits policy paying for itself again.

    Artifacts: `outputs/eval_{test,ssa,ped}_neurovision_heavy_aug/`,
    `outputs/replay_lesionwise/eval_*_neurovision_heavy_aug/`,
    `outputs/compare_family/d0_heavy_aug/family.csv`, checkpoint at
    `outputs/neurovision_heavy_aug/checkpoints/best.pt` (epoch 79).

49. **D1 -- THE SEED NOISE FLOOR IS MEASURED: 12 OF 12 COMPARISONS
    INCONCLUSIVE, AND BOTH MARGINS IT WAS BUILT TO CHECK SURVIVE.**
    Pre-registered 2026-09-18 in `docs/research_docs/preregistrations/preregistration_multiseed.md`;
    that file's `## Result` section carries the full 12-row family and is the
    authoritative record. Summary here.

    **The run.** `neurovision_seed43` -- `configs/experiment/neurovision.yaml`
    recipe exactly, seed 43, 64^3, 80 epochs, current `_baseline_common.yaml`
    augmentation (D0's NULL verdict prescribes no change to the shared
    recipe). Three chained Kaggle T4 sessions
    (`neurovision-d1-seed43-s1/-s2/-s3`, epoch 0->33->70->79), one W&B run
    throughout (`iriee13d`), `GIT_REF=9c770ce6a83213931475c05f4850da253a3009de`
    pinned for all three sessions, `NVX_HEALTH: OK` and `nonfinite=[]` at
    every session exit. Final train loss 0.4545, peak VRAM 7.66 GiB reserved.
    Checkpoint: `outputs/neurovision_seed43/checkpoints/best.pt` (epoch 79,
    val/dice_mean 0.8947, against seed 42's 0.89380 -- close but not
    identical, as expected of a second seed).

    **The result.** `scripts/evaluate.py` on BraTS test (n=189), SSA (n=60),
    PED (n=99), Mac CPU, `sw_batch_size=1`, `save_logits=true` -- the same
    code path as every other published number. `dice_mean`: test 0.9070, SSA
    0.8212, PED 0.6246 (full ET/TC/WT breakdown in the pre-registration).
    `scripts/replay_logits.py` (`.venv-analysis`) then added lesion-wise
    columns off the saved logits with zero further inference; a
    self-consistency check against `evaluate.py`'s own output matched exactly
    (mean absolute delta ~1e-17) on all three splits. `scripts/compare_family.py`
    ran the pre-registered fixed family -- {dice_ET, dice_TC, dice_WT,
    lwdice_ET} x {test, SSA, PED}, m=12, one Holm correction across all of it
    -- comparing `neurovision_seed43` against the deployed seed-42
    `neurovision` checkpoint. **12 of 12 comparisons are INCONCLUSIVE.** The
    largest paired difference is PED `lwdice_ET`, +0.0393, CI [-0.0040,
    +0.0857], still inconclusive under the family correction (p_holm 1).

    **The verdict.** This was a measurement, not a hypothesis test, and it
    resolves the two questions it was pre-registered to answer. (1) Against
    the headline +0.0267 ET Dice architecture claim (C1, over
    `baseline_unet3d`, test): the seed-to-seed noise floor on the same metric
    and cohort is +0.0021, CI [-0.0018, +0.0068] -- about 13x smaller than
    the published margin, so per the pre-registration's own decision rule the
    headline **stands**, with this noise floor now printed beside it. (2)
    Against D0's pooled SSA+PED `dice_TC` result (C23, +0.0117, CI [-0.0006,
    +0.0245], already inconclusive on its own): a matching descriptive-only
    pooled comparison (not part of the 12-item Holm family, no further
    correction) gives seed43-seed42 pooled `dice_TC` = +0.0111, CI [-0.0056,
    +0.0276], n=159 -- essentially the same magnitude as D0's own effect.
    D0's heavy-augmentation result is therefore **not distinguishable from
    seed noise**, which independently reinforces D0's NULL verdict rather
    than contradicting it. Per the pre-registration's "Deployment
    consequence": none -- the deployed clinical checkpoint stays
    `neurovision` seed 42 regardless; D1 was a measurement, not a model
    candidate.

    Artifacts: `outputs/eval_{test,ssa,ped}_neurovision_seed43/logits`,
    `outputs/replay_lesionwise/eval_{test,ssa,ped}_neurovision_seed43/`,
    `outputs/compare_family/d1_seed_noise_floor/family.csv`, checkpoint at
    `outputs/neurovision_seed43/checkpoints/best.pt` (epoch 79).

50. **PROVENANCE (Milestone 5, P0.3): BOTH REAL-DICOM DEMO STUDIES ARE
    BraTS 2021 *TRAINING* PATIENTS. UPENN-GBM-00002 (the PROCEED demo) IS
    `BraTS2021_01202`; UPENN-GBM-00001 (the REFUSE demo) IS PROBABLY
    `BraTS2021_01034`. BOTH ARE IN OUR TRAIN SPLIT.** Run 2026-09-26 on the M4,
    a few minutes of CPU, no inference.

    *Why it was checked.* About 400 UPenn patients are part of BraTS 2021, and
    this project's split is drawn from the BraTS 2021 training set. The
    official BraTS 2021 ID mapping covers TCGA-GBM, TCGA-LGG, IvyGAP and
    CPTAC-GBM only, **not** UPENN-GBM, so there is no lookup table. The check
    had to be done from the images.

    *Method.* All volumes are on the same 240x240x155 SRI24 grid. The
    clinical job's `prep/<job>/meta.json` affine equals every BraTS
    `meta.json` affine, and the probe asserted this for all 1,251 cases.

    - **Test 1: tumour overlap.** Uncrop the job's predicted whole-tumour mask
      (`cache/neurovision/<job>.npy`) and every BraTS ground-truth WT mask,
      then rank the 1,251 cases by WT Dice.
    - **Test 2: whole-brain image correlation.** Anatomy is patient-specific,
      so the same patient registered twice to one atlas correlates far above
      any other patient.
      - Metric: mean over the 4 z-scored channels of the Pearson r, over
        voxels nonzero in both.
      - Candidates: the top-20 cases by tumour Dice.
      - Baseline: 60 random cases (seed 42), as the "different patient"
        reference.

    | study (job) | best match | r | runner-up r | random baseline r, mean (max) | WT Dice best / runner-up | split |
    |---|---|---|---|---|---|---|
    | UPENN-GBM-00002 (`9c2cc294`, PROCEED) | `BraTS2021_01202` | **0.700** | 0.421 | 0.104 (0.303) | 0.833 / 0.748 | **train** |
    | UPENN-GBM-00001 (`f4a4a754`, REFUSE) | `BraTS2021_01034` | **0.471** | 0.317 | 0.156 (0.320) | 0.732 / 0.670 | **train** |

    00002 is unambiguous: r is 2.3x the best other patient, and the same case
    also has the best tumour overlap. 00001 separates less. Its FLAIR has
    3 mm slices (note 45), which degrades both the registration and the
    correlation. But its best match is still the top case on both tests and
    sits clear of the 60-case baseline maximum, so it is recorded as
    "probable".

    *What this changes.*

    - **The PROCEED demo is a patient the model trained on** (in its curated
      BraTS form). It demonstrates that the pipeline *runs* on raw scanner
      DICOM. It is **no evidence of generalisation**, and the demo and the
      report must say so.
    - **The REFUSE demo is more interesting than it looked.** The model saw
      this patient's curated volumes in training, yet the raw clinical
      acquisition (3 mm FLAIR, our own registration) degrades the prediction
      enough that the QC model predicts WT Dice 0.656 and the gate refuses. That
      is an acquisition/preprocessing shift on a *known* patient. Keep it as
      an illustration, and never as a detection claim (n=1).
    - **Fixture choice for P1.2.** Real-DICOM validation must use cases
      whose BraTS ID is known to be in the **test** split. The RSNA-MICCAI
      IDs match BraTS directly, so that route has no provenance ambiguity.
      The UPenn range (IDs above ~01010) is not in the RSNA training set, so
      UPENN fixtures cannot be cross-checked that way anyway.
    - **UCSF-PDGM (P0.3b).** Recorded, not resolved. TCIA states its
      segmentations were produced as part of BraTS 2021, so some of its cases
      may sit in the BraTS 2021 data this model trained on. This matters only
      if IDH gets a "go" on 2027-01-15. The same two-test probe answers it
      with no ID mapping.

    Artifacts: none kept. The probe was a throwaway scratch script and the
    method above is complete enough to rerun. If this check ever has to be
    re-run as part of a result, it becomes a real script through the
    normal `py-implementer` loop.

51. **POST-HOC DEPLOYMENT CHANGE (Milestone 5, P0.4): `conformal_band` IS NO
    LONGER A REFUSAL SIGNAL -- END-TO-END USABLE RATE IN DISTRIBUTION RISES
    0.852 -> 0.915, BUT PED LOSES 4 CORRECT REFUSALS (SILENT FAILURE 49 -> 53
    OF 99).** Run 2026-09-26: `python scripts/error_budget.py model=segqc
    analysis.error_budget.out_dir=outputs/error_budget_p04_band_display_only`.
    The only change is `configs/clinical/default.yaml`
    `gatekeeper.enabled_signals: [input_qc, predicted_dice]`, where before it
    also included `conformal_band`. The frozen thresholds and everything else
    are identical to note 47.

    **This is post-hoc.** The decision was taken *after* reading note 47,
    which showed every one of `conformal_band`'s 12 in-distribution
    refusals was an over-refusal. So **note 47's numbers remain the
    pre-registered Phase G result**, and this note is a deployment change
    measured afterwards. It must be labelled that way anywhere it is quoted.
    The band is still computed and displayed on every clinical job (the
    overlay and its route). It simply cannot refuse a study any more.

    | cohort | P(accepted) | P(usable \| accepted) | **P(accepted AND usable)** | correct accept / silent failure / over-refusal / correct refusal |
    |---|---|---|---|---|
    | test, note 47 | 0.894 | 0.953 | 0.852 [0.799, 0.899] | 161 / 8 / 16 / 4 |
    | test, band display-only | 0.958 | 0.956 | **0.915 [0.873, 0.952]** | 173 / 8 / 4 / 4 |
    | SSA, note 47 | 0.967 | 0.810 | 0.783 | 47 / 11 / 1 / 1 |
    | SSA, band display-only | 0.967 | 0.810 | 0.783 | 47 / 11 / 1 / 1 (identical) |
    | PED, note 47 | 0.737 | 0.329 | 0.242 [0.162, 0.333] | 24 / 49 / 3 / 23 |
    | PED, band display-only | 0.798 | 0.329 | 0.263 [0.182, 0.354] | 26 / **53** / 1 / 19 |

    It moved in the predicted direction (the plan predicted "test
    over-refusals fall; PED recall does not rise"). In distribution, 12 usable
    studies are no longer refused, and silent failure is unchanged at 8. On SSA
    nothing moved. On PED, 4 of the band's refusals were correct catches,
    and those four unusable masks are now accepted, so silent failure goes
    from 49.5% to 53.5%.

    **Why the author accepted the PED cost (2026-09-26).** P1.3 adds an
    intended-use rule ("adult glioma only", from DICOM `PatientAge`) that
    refuses paediatric studies wholesale. Under that scoping, PED's gate
    behaviour stops being the deployed behaviour. That rule is itself
    reported as scoping, never as detection (a rule that refuses every child
    scores 100% on PED by construction). Until P1.3 lands, the PED row above
    is the honest cost of this change.

    Artifacts: `outputs/error_budget_p04_band_display_only/` (same layout as
    `outputs/error_budget/`, which is left untouched).

52. **COUNTERFACTUAL (Milestone 5, P1.1): A NEW SITE CAN RESTORE THE
    CONFORMAL BOUND WITH ITS OWN LABELLED CASES -- EXCEPT PAEDIATRIC TUMOUR
    CORE, WHICH NO NUMBER OF LOCAL CASES FIXES.** Run 2026-09-26:
    `python scripts/local_recalibration.py` (`ff5b7dd`), config
    `analysis.local_recalibration`, registered first as
    `preregistration_conformal.md` Amendment 1 (`f978022`). Reads the saved
    `curves.npz` only; no inference; 81 s on the Mac.

    **What it asks, and what it is not.** Frozen at the BraTS-val threshold,
    the bound breaks on SSA and PED (C14). Here each cohort is split at random
    1000 times: k of its own cases refit tau-hat with the unchanged
    `conformal.fit_threshold`, and the realised miss rate is read on the other
    n - k. It answers "what would a site need to restore the bound". It is
    **never** external validation and never "this cohort's coverage".

    **The control held.** BraTS test at k = half (94): RESTORED at every
    (region, alpha), for both models; `control_failed: false`.

    **`neurovision` (primary), mean realised held-out risk over feasible
    splits, verdict per the registered rule:**

    | cohort . region | alpha 0.05 | alpha 0.10 | alpha 0.20 |
    |---|---|---|---|
    | SSA . WT (n=60) | feasible from k=20 (47%), k=30: 0.025 RESTORED | from k=10 (83%): 0.026; k=30: 0.071 RESTORED | from k=5 (90%): 0.059; k=30: 0.161 RESTORED |
    | SSA . TC | k=20: 3% feasible; **k=30: 39% feasible, 0.054 NOT RESTORED** | from k=10 (59%): 0.041; k=30: 0.071 RESTORED | from k=5 (85%): 0.076; k=30: 0.172 RESTORED |
    | PED . WT (n=99) | from k=20 (22%); k=49: 0.034 RESTORED | from k=10 (60%); k=49: 0.082 RESTORED | from k=5 (94%); k=49: 0.173 RESTORED |
    | **PED . TC** | **infeasible at every k** | **infeasible at every k** | feasible in 0.2-0.9% of splits at k 5-15; those few miss at 0.38-0.41: **NOT RESTORED**; k >= 20: 0% feasible |

    For scale, the frozen BraTS-val threshold gives SSA TC 0.171 and PED TC
    0.651 at alpha 0.10 (note 42).

    **All four registered predictions held.** (1) Control RESTORED. (2) SSA WT,
    SSA TC and PED WT RESTORED at or above the disclosed floors (SSA WT
    22/10/5, SSA TC 39/13/5, PED WT 26/11/5), with the feasible rate climbing
    to 1 as k grows. (3) PED TC infeasible -- and where a handful of lucky
    splits are feasible at alpha 0.20 they still miss at ~0.4. (4) Cost:
    restoring the bound under shift costs more mask than in distribution
    (e.g. alpha 0.10, k=10: mean mask inflation 1.84x SSA WT, 3.17x SSA TC,
    3.61x PED WT, vs 2.07x / 2.42x on test; at alpha 0.05 near the floor,
    3-6x).

    **The one NOT RESTORED outside PED TC is informative, not a bug.** SSA TC at
    alpha 0.05 with k = 30 sits *below* its disclosed floor (39). Only 39% of
    splits are feasible, and feasibility selects the calibration draws that
    happened to look easy -- so the held-out risk of those splits is biased
    upwards (0.054, MCSE 0.0008). Below the floor, "feasible" is not
    "safe". A site needs *at least* the floor, not merely a draw that fits.

    **Per-split violation is normal and reported.** The guarantee is an
    average over calibration draws. At k = half, P(a single split's held-out
    risk > alpha) is up to 30% on test itself (0 at alpha 0.20), and similar
    on SSA/PED WT (up to 30%). This
    is what a marginal guarantee looks like; it is not a failure.

    **Robustness (`baseline_unet3d`).** Same shape: everything RESTORED where
    feasible except PED TC (infeasible at 0.05/0.10; at 0.20 feasible in
    0.2-4.2% of splits and missing at 0.29-0.33). Its floors are a little
    lower (SSA TC 28/11/5, PED WT 22/10/5).

    **What this means for the thesis.** A new site can restore the bound for
    whole tumour and (adult-glioma) tumour core by labelling roughly 10-40 of
    its own cases, depending on alpha -- a concrete recipe. Paediatric tumour
    core cannot be rescued by recalibration at all: the model's own miss rate
    there is 0.356 even at the most permissive threshold. That is the case
    for the D3 fine-tune (`preregistration_finetune.md`), registered before
    this number existed.

    Artifacts: `outputs/local_recalibration/{floors.csv, splits.csv.gz,
    summary.csv, run_meta.json}` (re-run after the review fixes: byte-identical
    verdicts and risks).

---

## Planned

Written before the runs start so the plan is on record and cannot be
retrofitted to whatever came out.

### The budget this plan is cut to

**60 GPU-h, two weeks, Kaggle free tier (~30 h/week), single seed.** Fixed
2026-08-06. Every cut below follows from that number and from one ranking
decision: **the contribution ablation outranks baseline breadth.**

The reasoning. `docs/research_docs/contribution.md` says the claim is not "we gated
the fusion" — it is that the gate conditions on inter-branch *disagreement*.
Rung 2 of its P2 ladder, the content-only gate, is the only run that can
distinguish those two claims. Without it the paper reduces to "we built a fusion
model", which is not publishable. `baseline_swinunetr` at ~25 h is 42% of the
entire budget for a row that strengthens the results table but proves nothing
about the mechanism. So it is cut, and the hours go to the ablation.

What that costs the paper, stated plainly so it is not discovered in review:
there is no transformer baseline trained under our schedule on our splits.
Published SwinUNETR BraTS-2021 numbers are **not** a substitute — they are on
the official validation set, ours is a random split of the training set, and the
two are not comparable. The paper must say the transformer baseline is absent
for compute reasons rather than quietly implying comparability.

**Cut and not run:** `baseline_swinunetr`; the 6-row architecture ablation grid;
P2 rung 1 (fixed scalar blend); every second and third seed. Single-seed means
no seed-to-seed std, so **no claim may rest on a margin smaller than the
between-run noise we cannot measure.** State it as a limitation.

### Runs

| Run | Config | Purpose | Est. GPU h |
|---|---|---|---|
| _timing probe_ | `+experiment=neurovision data.overfit_n=50` | **DONE — and it fired the abort trigger.** See the four `probe_neurovision` rows under *Abandoned / failed runs*; v3 is the one that produced the number. Measured at the original 96³: **3.6 s/step = 0.875 h/epoch**, i.e. ~91 h for 100 epochs, needed twice. That is >3x the whole budget, so the schedule below is the re-planned one. | ~0.15 spent |
| `baseline_unet3d` | `+experiment=baseline_unet3d` | Milestone-1 baseline. The number the fusion model must be competitive with. Re-run at the shared 80-epoch / 64³ schedule; the existing 200-epoch row cannot serve, both for the reason in note 1 and because it was trained at 96³. | ~3 |
| `neurovision` | `+experiment=neurovision` | The proposed model, same `_baseline_common` schedule as the baseline. Also serves as P2 rung 3, so the ladder's top rung costs nothing extra. **TRAINING DONE 2026-08-16 — 80/80 epochs over THREE sessions (not the two estimated), 23.1 GPU-h, `GIT_REF=7caacfa`, W&B `cc2l5j1c` (offline, three dirs to sync). `best.pt` epoch 69 at `val/dice_mean` 0.8938 in session 2's output; `last.pt` epoch 79 in session 3's. No row in the Runs table yet — that needs `scripts/evaluate.py` on val and test.** | ~23 est / **23.1 actual** |
| `ablation_content_only_gate` | `+experiment=ablation_content_only_gate` | **P2 rung 2 — the load-bearing experiment.** `model.fusion.use_ambiguity: false`, a one-key diff against `neurovision`, parameter-matched to within 0.018% (6,360 of 34,911,341). Isolates the ambiguity conditioning from the gate's mere existence. If it ties `neurovision` on ECE and HD95, the declared null result fires and the contribution must be rewritten as the smaller claim. Its gradient-checkpointing flags must match `neurovision`'s exactly. | ~23 |

**Re-planned 2026-08-08, against measurement rather than arithmetic.** The
original plan (96³, 100 epochs) priced out at ~197 h against 60. The trigger
written into the probe row above — *"if it lands above ~0.20 h/epoch, cut all
three runs together"* — fired at 0.875, more than 4x the threshold.

The cut is **64³ patches and 80 epochs**, set in `_baseline_common.yaml` so
every arm inherits it. Patch volume falls 3.4x and step time falls with it.
It lives in the shared file deliberately: patch size changes what the network
sees, so an architecture comparison in which one arm saw 96³ and another 64³
would be measuring two things at once.

What was **not** cut, and why. The natural instinct was to cut the fusion —
the novel, expensive-looking part. A per-submodule profile says that would
have been exactly wrong: windowed cross-attention across all four levels is
**1.5% of the forward pass**, while the decoder is **69%** and the stride-1
CNN stem another 15.6%. The cost is ordinary full-resolution 3D convolution,
not the contribution. Cutting fusion would have bought ~1% and damaged the
paper. So the architecture, fusion, ambiguity gate, auxiliary heads and the P2
ablation are all untouched; only data and schedule moved.

Cost to state in the paper: less spatial context per training patch, which may
cost a little whole-tumor Dice, and a schedule at ~56% of nnU-Net's reference
budget rather than ~70%. Both apply identically to every arm.

One intended side effect: at 64³ the two coarsest fusion levels (8³ = 512 and
4³ = 64 tokens) fall under `full_attention_max_tokens: 512` and take the
full-attention path instead of the windowed one. That is the documented rule
working as designed, and at 512² score entries it is free.

Evaluation is priced separately at **~7 h total**: `scripts/evaluate.py` on val
**and** test for all three models with `inference.evaluation.save_logits=true`
(~1 h each — `calibrate.py` refuses to fit and report on the same split, and
temperature cannot be fit from fp16 probabilities), plus MC-dropout on **test
only** at N=10 for `neurovision` and `baseline_unet3d` (~2 h each; MC on val as
well would cost ~4 h and buy nothing, since risk-coverage is a test-split
result).

Everything else — calibration, temperature scaling, boundary stratification,
gate extraction, explainability, figures, tables — is CPU and runs on the Mac
for zero GPU hours. None of it belongs in a Kaggle session.

Total: 0.3 (probes, spent) + 3 + 23.7 + 23.7 + 7 = **~58 h**, leaving ~2 h
against 60 for failed sessions, queue time and resumes. Thinner than the
original plan's ~14 h, which is the price of having discovered the real cost
rather than assumed it. Spend it on failures only; the `ablation_fusion_concat`
row the original plan held in reserve is no longer affordable and is cut.

These are no longer projections. `neurovision` is priced from probe v4's
measured 1.12 s/step at 64³ with checkpointing off: 0.272 h/epoch x 80 =
21.8 h of training, plus 8 validation passes at 0.234 h = 1.9 h. The
`ablation_content_only_gate` row is the same architecture to within 0.018% of
its parameters, so it carries the same cost. `baseline_unet3d` is scaled from
its own measured 0.082 h/epoch at 96³ by the 0.296 volume ratio.

Calendar, which is the real constraint rather than the hour count: the two
fusion runs are ~24 h each against a 12 h session cap, so each needs two
chained sessions. Five long sessions total, at a free tier of ~30 h/week, is
roughly two weeks.

The U-Net estimate is **re-planned against measurement**, not against the
original paper-FLOP calculation. Measured: 16.47 GPU-h for 200 U-Net epochs =
**0.082 h/epoch**, so 100 epochs is ~8 h — the original `~12` was high by about
50%. The `neurovision` and `ablation_content_only_gate` rows are still pure
estimates: 34,911,341 parameters sits between `unet3d` (12.87M) and
SwinUNETR-B (62.19M), but parameter count is a poor predictor of step time for
an architecture with windowed cross-attention at four scales. That is exactly
what the timing probe exists to settle, and it is why the probe is the first
thing that runs.

`python scripts/run_ablation_grid.py` and the 6-row architecture grid it prices
are **not part of this budget** — see the cut list above. The script stays for a
future milestone with more hours.

---

## Abandoned / failed runs

Record these too. A run that OOM'd at epoch 3 or was killed for a config bug is
evidence about the setup, and forgetting it means repeating it.

| Run | Config | GPU h burned | What happened |
|---|---|---|---|
| `probe_neurovision` v1 | `+experiment=neurovision training.epochs=2` | ~0.03 (~2 min) | **CUDA OOM on the first training step**, in a `GroupNorm` forward before any optimizer step ran — `Tried to allocate 432.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 346.81 MiB is free`. Everything upstream was correct (875/187 data dicts mounted, model built at 34,911,341 params, multitask loss, `FRESH:` line, W&B offline), so this is purely a memory result. Two corrections follow. A T4's *usable* capacity is **14.56 GiB, not 16** — ~1.4 GiB goes to context and reserve. And the un-checkpointed model does not fit at the default 4-patch step: it reached 14.22 GiB partway through a single forward, so the true peak is well above 14.56 GiB, against a pre-run estimate of 10–12 GB. The AMP conversion factor for this architecture is therefore ~0.75+ of fp32, not the ~0.55 assumed. Fix: `model.encoder.cnn.use_checkpoint=true`. |
| `probe_neurovision` v2 | v1 + `model.encoder.cnn.use_checkpoint=true` | ~0.03 (~2 min) | Checkpointing cleared the forward; **OOM moved to `backward`**, at step 4. `Tried to allocate 216.00 MiB ... 154.81 MiB is free`, with **888 MiB "reserved by PyTorch but unallocated"** — i.e. ~0.9 GB lost to allocator fragmentation against a 216 MiB shortfall, which is what motivated `expandable_segments:True` in v3 rather than paying decoder recompute for the same memory. It ran far enough to read the bar — `3/875 [00:27<1:45:01, 7.23s/it]` — the first sign the ~15 h estimate was badly wrong. Not trusted on its own: a process allocating at the ceiling thrashes, which inflates step time by an unknown amount. |
| `probe_neurovision` v3 | v2 + `expandable_segments`, `data.overfit_n=50`, 3 epochs | ~0.12 (~7 min) | **COMPLETED — the run that re-planned the project.** Steady state `3.69` then `3.59 s/it` over 50-step epochs; loss fell 1.36 → 1.05 and val Dice reached ~0.65 ET, so the architecture trains correctly and this is purely a cost result. (Those metrics are memorization — `overfit_n` sets val = train — and must never be reported.) Scaled up: **0.875 h/epoch** over 875 steps, validation **3.76 s/case → 0.195 h** over 187 cases, so 100 epochs = **~91 h**, versus `baseline_unet3d`'s measured 0.082 h/epoch. `neurovision` is **10.7x the U-Net per epoch**. Peak VRAM **13.59 GiB allocated / 14.39 reserved of 14.56** — 93% of the card, *with* checkpointing on. This is what forced 64³ / 80 epochs. It also calibrated the AMP factor properly: 12.44 GB of fp32 saved tensors predicted vs 13.59 GiB observed, so the right conversion is **~1.0x plus ~1.6 GB** of weights, Adam and workspace — not 0.5–0.6, and not the 0.75 guessed from v1. |
| `probe_neurovision` v4 | 64³ (from the config), **no** gradient checkpointing, `data.overfit_n=50`, 3 epochs | ~0.10 (~6 min) | **COMPLETED — the run the final plan is priced from, and the first estimate today that landed on target.** Steady state `1.12 s/it`; peak VRAM **6.17 GiB allocated / 7.31 GiB reserved of 14.56**, no OOM. Projection beforehand was 1.0 s/step and ~7.4 GiB, so the recalibrated memory model (≈1.0× the fp32 saved-tensor figure, plus ~1.6 GB for weights, Adam and workspace) is confirmed. **Gradient checkpointing is therefore off permanently** — there is ~7 GiB of headroom at 64³ and the ~20-30% recompute is given back. Scaled up: **0.272 h/epoch** over 875 steps = 21.8 h for 80 epochs. Validation measured **4.5 s/case**, i.e. 0.234 h over 187 cases — MORE per case than the 3.76 s at 96³, because smaller windows means more of them to tile the same volume. That overage is what prompted `val_interval` 5 → 10. |
| `probe_neurovision` v5 | v4's config, re-run against the commit that logs gradient norms | ~0.10 (~6 min) | **COMPLETED — settled `grad_clip_norm`.** Per-epoch, stable across all three: `median 1.067 / 1.164 / 1.151`, `p90 ~2.0`, `max 3.894`, and **clipped on 66-70% of steps** at `grad_clip_norm: 1.0`. So the model was training most of the time with the whole gradient rescaled, at an effective LR the config did not describe. Raised to **5.0** for all three runs, above the measured maximum, so clipping returns to guarding against rare spikes. This mattered twice over: `neurovision` and `ablation_content_only_gate` differ in the ambiguity probes and so in gradient magnitude, and would have clipped at *different* rates — confounding the P2 result with an LR difference — and clipping also silently defeated the deliberate choice not to normalize the multi-task loss weights. Step time 1.05-1.10 s and peak VRAM 6.17 / 7.43 GiB reproduced v4, confirming the cost model is stable. |
| `baseline_unet3d` attempt 1 | `+experiment=baseline_unet3d`, `GIT_REF` pinned to `6ee28a7` | ~0.02 (~1 min) | **Died in the clone cell, before any training.** `FileNotFoundError: /kaggle/working/repo/requirements.txt` — but that was the *symptom*. The cause is that `git clone -b` accepts a **branch or tag name only**; given a commit SHA it fails with `fatal: Remote branch <sha> not found in upstream origin`. This run was the first to use the newly-adopted SHA pinning, and the notebook's clone line had never been exercised with one. Compounding it: `!git clone` is a shell magic whose failure does **not** stop a notebook cell, so execution continued for four more lines and reported a missing file rather than a failed clone. Fixed both — clone and checkout are now separate `subprocess.run(..., check=True)` calls (so a failure raises where it happens), `--depth 1` is dropped (a shallow clone fetches only the branch tip, so a pinned earlier SHA cannot be checked out from it), and the resolved HEAD is printed into the run log. Lesson: the pre-flight verified Hydra composition thoroughly but never *executed* the shell command that had changed. The fix was verified by running the clone and checkout against the real remote. |
| `neurovision` session 1 (attempt 1) | `+experiment=neurovision data.num_workers=2`, `GIT_REF=92f404b` | **10.5 (WASTED)** | **Trained on NaN from ~epoch 10-19 onward.** The session itself behaved perfectly — stopped cleanly on its own `max_hours` prediction at epoch 38 (`elapsed 10.4554h plus a predicted 0.2676h ... would exceed 10.5000h`), wrote `last.pt`, peak VRAM 6.17 GiB of 14.56, ~1.05 s/step as measured. But `train/loss_epoch` was `nan`, every `grad_norm` summary from epoch 20 on was `nan`, and `best.pt` was frozen at **epoch 9** — validation never improved again. Cause: `BranchAmbiguity` computed Bernoulli entropy from probabilities as `-(p*log p + (1-p)*log(1-p))`, guarded by `p.clamp(1e-6, 1 - 1e-6)`. That guard is exactly right in fp32 and a **no-op in fp16**, whose epsilon is ~9.8e-4: `1.0 - 1e-6` rounds to exactly 1.0. Under AMP the probes run in fp16, so once a probe passed p≈0.9995 — which real training reaches in ~10 epochs — `(1-p)` was 0, `log(0)` was -inf, and `0 * -inf` was NaN, which flowed through the gate into every fused feature and the loss with nothing raising. Fixed by computing entropy from LOGITS via softplus (`H = p*softplus(-z) + (1-p)*softplus(z)`), which is finite everywhere: a saturated branch gives `0 * finite = 0`, the correct entropy of a certain prediction. Pinned by `test_branch_ambiguity_entropy_is_finite_under_fp16_saturation`, verified to FAIL against the old implementation. **Why no probe caught it:** v4/v5 ran 3 epochs on 50 cases and never let a probe saturate. Note the ablation (`use_ambiguity: false`) has no `BranchAmbiguity` and would NOT have diverged — so had this shipped, the P2 comparison would have been a NaN run against a healthy one. |
| `probe_saturation` | `+experiment=neurovision data.overfit_n=50 training.epochs=20 training.optimizer.lr=1e-3` | ~0.35 (~20 min) | **Proved the entropy fix at the condition that broke run 1.** 20 epochs over 50 cases at 10x production LR — a harsher regime than real training — with **no NaN in any loss**, grad-norm median flat at ~0.58 throughout (a diverging run's median blows up or goes NaN). The one `max inf` at epoch 19 is a single AMP gradient overflow, which `GradScaler` detects and skips by design, and is expected at 10x LR. Its in-notebook check cell crashed on `KeyError: 'model'` (the payload key is `model_state_dict`) — my error, but it cost nothing: saturation lives in the weights, so the check re-ran locally on the downloaded `last.pt`. Result: **max branch-probe p = 0.999790**, which rounds to exactly 1.0 in fp16 (the representable value below 1.0 is 0.99951) — precisely the state that produced `0 * log(0) = NaN` — with **ambiguity finite at all four fused levels**. This is the probe v4/v5 should have been: built to reach the FAILURE CONDITION, not merely to run. |
| `neurovision` run 2, session 1 | `+experiment=neurovision data.num_workers=2`, `GIT_REF=7caacfa` | 10.34 | **HEALTHY — the entropy fix holds on the real run.** Epochs 0–35, clean `max_hours` stop before epoch 36 (`elapsed 10.3360h plus a predicted 0.2865h ... would exceed 10.5000h`). `train/loss_epoch` **0.5372** (finite), grad-norm median **0.714** and stable across every epoch, **no `loss=nan` anywhere**. `best.pt` at **epoch 29** — the latest validation was the best, where attempt 1 was frozen at epoch 9. Peak VRAM 6.16 GiB of 14.56, no OOM. Grad-norm max spikes 17–57 with ~1.4% of steps clipped: exactly the intended behaviour of `grad_clip_norm: 5.0`, and the justification for having raised it from 1.0 — the median is 0.71, so clipping catches genuine spikes rather than rescaling routine steps. 44 epochs remain, ~12.8 h, so two further sessions. NOT a finished run: no numbers from it may be reported until all 80 epochs complete. |
| `neurovision` run 2, session 2 | `+experiment=neurovision data.num_workers=2`, `GIT_REF=7caacfa` | 10.5 | **HEALTHY.** Epochs 36–72, clean `max_hours` stop before epoch 73 (`elapsed 10.4363h plus a predicted 0.2815h ... would exceed 10.5000h`). `train/loss_epoch` **0.4549** (down from 0.5372), grad-norm median **0.689** stable across every epoch, ~1% of steps clipped, `nonfinite=[]`. `best.pt` advanced to **epoch 69** at `val/dice_mean` **0.8938**; epoch 59 also improved, so validation was still climbing at the end of the session. Peak VRAM 6.17 GiB of 14.56. Two log observations worth recording so they are not re-investigated later: the `RESUME:` line is **absent from the saved log** because Kaggle truncates the head of a long log (it begins mid-epoch-56) — the resume is instead proved by the epoch numbering and by `best_metric` carrying forward; and the 8 `nan` mentions are all MONAI HD95 warnings of the form *"the ground truth of class 0 is all 0, this may result in nan/inf distance"*, i.e. the empty-ET cases `hd95()` deliberately returns NaN for, not divergence. |
| `neurovision` run 2, session 3 | `+experiment=neurovision data.num_workers=2`, `GIT_REF=7caacfa` | 2.3 | **TRAINING COMPLETE — 80/80 epochs — but the kernel is marked ERROR, and the error is in the verification cell, not the run.** Epochs 73–79 trained normally (`train/loss_epoch` **0.4591**, grad-norm median **0.680**, ~1% clipped, peak VRAM 6.17 GiB), `last.pt` written at **epoch 79** with `global_step` **70000** = 80 x 875, which is the arithmetic proof every epoch ran. The final cell then raised `FileNotFoundError: /kaggle/working/checkpoints/best.pt missing`. Cause: the resume cell copied only `last.pt` out of the read-only mount, and `save_checkpoint` writes `best.pt` **only when validation improves**. This session resumed at epoch 72 with the run's best already at epoch 69, validated once at epoch 79, did not beat it, and therefore never created a `best.pt` in its own working directory. Nothing was lost — Kaggle **does** persist a failed version's output, verified by downloading `last.pt` (epoch 79) afterwards, and the run's `best.pt` (epoch 69) is intact in session 2's output. Fixed in `8045f49`: the resume cell now carries `best.pt` forward so a final session's output is self-sufficient, and the verification cell requires only `last.pt`. Lesson, and it is the same shape as the `git clone -b` failure: **a guard written for the common case will eventually meet the legitimate uncommon one, and failing a session whose work is already complete is worse than not checking at all.** |

53. **SCOPING, NOT DETECTION (Milestone 5, P1.3): THE `intended_use` SIGNAL
    REFUSES EVERY PAEDIATRIC STUDY -- BY CONSTRUCTION -- AND MOVES NOTHING
    ELSE.** Run 2026-09-27:
    `.venv/bin/python scripts/error_budget.py model=segqc
    'clinical.gatekeeper.enabled_signals=[input_qc,predicted_dice,intended_use]'
    analysis.error_budget.out_dir=outputs/error_budget_intended_use`
    (`f6b3cbf`; gate signal `395a247`, live wiring `P1.3c`). Saved signals
    only; no inference; ~4 min.

    **What was built.** Ingest reads DICOM `PatientAge` into
    `IngestResult.patient_age_years` (P1.3a). The gate's new `intended_use`
    signal REFUSEs an age below `clinical.gatekeeper.intended_use.min_age_years`
    (18) and CAUTIONs a missing age -- the documented exception (author,
    2026-09-26) to "an enabled signal that arrives empty is a REFUSE", because
    de-identification routinely strips age. The signal is implemented and
    wired into the live pipeline but **not yet in `enabled_signals`**: it is
    switched on only after the P1.2 real-DICOM run, which was frozen against
    the current gate.

    **How the re-score was done.** No cohort on disk carries ages, so each
    cohort gets a stand-in age from its population (`stand_in_age_years`:
    BraTS 2021 40, BraTS-Africa 40, BraTS-PEDs 10). This is a cohort label,
    not a measurement.

    **Result, bar 0.7, against note 51's run (`error_budget_p04_band_display_only`,
    the same gate minus `intended_use`):**

    | cohort | accepted before -> after | silent failure before -> after |
    |---|---|---|
    | test (189) | 0.958 -> 0.958 (identical) | 8 -> 8 |
    | SSA (60) | 0.967 -> 0.967 (identical) | 11 -> 11 |
    | PED (99) | 0.798 -> **0.000** | 53 -> **0** |

    Test and SSA are bit-for-bit identical. Every PED study is refused with
    `intended_use: outside intended use: adult glioma only (age 10 y < 18 y)`:
    72 correct refusals and **27 over-refusals** (PED masks that were usable,
    refused for being paediatric).

    **How to read it -- and how not to.** This is **scoping**: the tool now
    declines a population it was never validated on. It is **not** a detector
    and its 100% PED refusal is **not** evidence that the gate works -- a rule
    that refuses every child scores 100% on a paediatric cohort by
    construction. It says nothing about SSA, where the shift is real, the
    population is adult, and this signal never fires (silent failure stays
    11/60). The finding the thesis cares about is unchanged: the learned gate
    cannot see cohort-level shift (C22); a labelling rule can only exclude a
    cohort it can name. And the rule is only as good as the header: an
    anonymised child study arrives with no age and is CAUTIONed, not refused.

54. **THE HEADLINE REPLICATES ACROSS TWO SEED PAIRS (Milestone 5, P2.5 /
    multiseed Amendment 1).** Run 2026-09-27. `baseline_unet3d_seed43`
    (Kaggle, 80/80 epochs, `best.pt` epoch 79) evaluated on the Mac on test /
    SSA / PED at ~5.4 s/case, then lesion-wise replay; families via
    `scripts/compare_family.py` (config `analysis.compare_family`,
    `multiseed_a1_*`). Full tables: `preregistration_multiseed.md`,
    "Amendment 1 — Result".

    | reading | test `dice_ET` |
    |---|---|
    | seed-42 pair (published, C1) | +0.0267 [+0.0143, +0.0432] (CI corrected 2026-11-24, note 64) |
    | **seed-43 pair** | **+0.0247 [+0.0116, +0.0420]**, p 1.8e-18 |
    | seed-averaged (descriptive) | +0.0257 [+0.0133, +0.0423] |
    | `neurovision` seed noise (note 49) | +0.0021 [−0.0018, +0.0068] |
    | **baseline seed noise** | **+0.0041 [+0.0016, +0.0072]**, resolves |

    **Baseline noise floor: 2 of 12 cells resolve** (test ET +0.0041, PED TC
    +0.0140); 10 inconclusive. So a second seed of the U-Net is measurably
    different on some cells -- the paired test at n = 189 is sensitive
    enough to see seed-to-seed shifts of ~0.004. Any future margin of that
    size is not claimable from one seed pair.

    **Verdict (pre-registered rule): C1 replicated across two seed pairs.**
    The architecture margin is ~6x the largest test-ET seed shift of either
    model. Still not tested against nnU-Net (Gate A, running).

55. **REAL DICOM, SAME PATIENTS (Milestone 5, P1.2): THE CLINICAL FRONT END
    REFUSES 40% OF RSNA STUDIES FOR THICK SLICES, AND ON THE REST COSTS A
    MEDIAN 0.23 WT DICE -- MOSTLY REGISTRATION DISAGREEMENT WITH BRATS, WHICH
    THE PROTOCOL COUNTS AGAINST US.** Run 2026-09-27 (driver `b3f9edf`,
    protocol `docs/research_docs/protocols/real_dicom_validation_protocol.md`, frozen sample
    `44bffa9`). 40 BraTS 2021 **test-split** patients, their original
    RSNA-MICCAI DICOM through the real clinical path (ingest → input QC →
    ANTs rigid co-registration to SRI24 → HD-BET → deployed `neurovision`
    → deployed gate), scored against BraTS ground truth on the SRI24 grid.
    **Not external validation**: same patients, same distribution; it
    isolates the front end. Pilot (`BraTS2021_00000`, a training case) is
    excluded from every statistic; it was refused at input QC.

    **Correction (2026-12-31, note 88): these files are not what a scanner writes.** The challenge
    took its finished 1 mm volumes, skull already removed, resampled them to the slices of each
    scan and wrote them back as DICOM (Baid et al. 2021, section 2.1.1). Spacing and slice count
    are the hospital's, the head and the raw intensities are not. So this note measures
    the front end on studies that arrive already stripped: a bare brain registered to an atlas
    with a skull, then stripped a second time.
    The numbers stand as measured.

    **Completion (n = 40).** 22 accepted (all PROCEED), **16 refused at input
    QC** (15 for voxel spacing > 3 mm *and* anisotropy ≥ 6, 1 for anisotropy
    alone -- thick-slice acquisitions; BraTS resampled these to 1 mm
    isotropic, our front end declines them), 2 refused by the gate on
    predicted Dice. 0 failed, 0 scoring failures. Lateralisation check: 22/22
    ok, none mirrored.

    **Endpoints as registered:**

    | | value [95% CI] |
    |---|---|
    | P(accepted AND usable) | **0.20** [0.075, 0.325] |
    | P(usable \| accepted) | **0.36** [0.18, 0.55] |
    | silent failure (accepted AND unusable) | **0.35** [0.20, 0.50] |
    | front-end cost, WT (clinical − research), median | **−0.232** [−0.379, −0.182] |
    | front-end cost, TC, median | −0.367 [−0.500, −0.222] |
    | front-end cost, ET, median | −0.456 [−0.563, −0.350] |

    Wilcoxon p = 4.8e-07 for every region (22/22 cases lose Dice). Usable
    bar is note 47's (WT and TC ≥ 0.7). In-distribution comparison (note 47,
    research path): usable 0.852, silent failure 0.042.

    **Predictions.** (a) median WT loss ≤ 0.05 -- **FAILED**, by ~5x.
    (b) some thick-slice refusals -- **held**, and far more than expected
    (40%). (c) usable rate below 0.852 -- **held**.

    **Why the loss is so large -- post-hoc, descriptive, not registered.**
    For each accepted study, the translation that best aligns the clinical
    WT mask with the BraTS WT label (FFT cross-correlation on the SRI24
    grid; `outputs/real_dicom_validation/posthoc_shift_diagnostic.csv`) is
    case-specific, median **5.9 mm** (up to ~15 voxels, mostly along A-P).
    Undoing that translation alone moves the medians WT 0.66 → **0.83**,
    TC 0.58 → **0.86**, ET 0.43 → **0.75**, and usable 8/22 → **14/22**.
    So most of the registered "front-end cost" is **our SRI24 registration
    disagreeing with BraTS's own** for the same patient -- both place the
    tumour in the patient's anatomy, but not in the same atlas voxels. The
    protocol fixed in advance that this counts against us, because the
    report's anatomy (lobes, eloquence) is read in that atlas space; the
    diagnostic only says where the loss comes from. The residual gap to the
    research path (~0.93 WT) is rotation / non-rigid disagreement plus real
    front-end differences (skull stripping, intensity handling), which this
    diagnostic cannot separate.

    **What this means.** (1) The research numbers (C1, note 47) describe the
    model on BraTS-preprocessed input; on real DICOM of the same patients,
    the pipeline accepts a much smaller, less reliable set, and **its gate
    does not notice**: 22 of 24 studies that reached the gate were accepted,
    and 14 of those are unusable against BraTS's ground truth. This is the
    front-end analogue of C21. (2) Thick-slice refusal is the pipeline
    working as designed, but at 40% it is the dominant outcome on real
    RSNA DICOM. (3) Any anatomical statement in the report inherits a ~6 mm
    registration disagreement with BraTS's alignment; it should be stated
    as registration-dependent.

    **Error-budget stage row (note 47 G-table layout):** `RSNA DICOM, n = 40,
    test-split cases` -- refused at input 16 (0.40), refused at gate 2
    (0.05), accepted 22 (0.55); usable | accepted 0.36; silent failure 0.35.

56. **PRE-REGISTERED NEGATIVE (Milestone 5, P1.4): AN INPUT-STATISTICS OOD
    SCORE SEES THE SSA SHIFT (60% FLAGGED vs 9.5% OF TEST) BUT CANNOT PICK
    THE FAILED MASKS, SO IT MISSES THE SWITCH-ON RULE (3 OF 11 SSA SILENT
    FAILURES REMOVED, 4 REQUIRED) AND STAYS DISPLAY-ONLY.** Run 2026-09-27
    (driver `d5150a6`, pre-registration
    `preregistrations/preregistration_ood.md`, committed `c4e0b43` before any
    feature existed). 46 label-free features per preprocessed volume
    (percentiles, skew/kurtosis, inter-modality correlations, brain size and
    extents), shrinkage Gaussian (λ 0.1) fitted on **train** (875),
    Mahalanobis distance as the score, CAUTION/REFUSE cuts at the val 90th /
    98th percentiles (7.557 / 9.935). 1,410 volumes, 0 skipped, 5 min CPU.

    | Cohort | n | CAUTION-or-worse | REFUSE | AUROC for unusable |
    |---|---|---|---|---|
    | test | 189 | 0.095 [0.058, 0.138] | 0.037 [0.011, 0.064] | 0.565 [0.367, 0.763] |
    | SSA | 60 | **0.600** [0.483, 0.717] | 0.150 [0.067, 0.250] | 0.589 [0.422, 0.748] |
    | PED | 99 | **0.505** [0.404, 0.606] | 0.101 [0.040, 0.162] | 0.600 [0.461, 0.734] |

    **Primary endpoint (error budget, bar 0.7),** live signals
    `[input_qc, predicted_dice, intended_use]` vs the same plus `ood_score`:
    test P(accepted AND usable) 0.915 → 0.884 (6 newly refused, **all
    usable**); SSA silent failure **11 → 8** (9 newly refused: 3 unusable, 6
    usable), SSA over-refusal 1 → 7; PED unchanged (`intended_use` already
    refuses all 99). The baseline arm reproduces note 53's
    `outputs/error_budget_intended_use` exactly.

    **Predictions** (a) control ~10%/2%, (b) PED ≥ 50%, (c) SSA above test
    with separated CIs, (d) AUROC ≤ 0.65 — **all four held** ((b) barely at
    0.505; (d) on point estimates, upper CIs reach 0.75). **Decision rule:**
    SSA silent failure −3 < the required −4 → **fails**; test cost 0.032 ≤
    0.05 passes. Both needed, so `ood_score` is **not** added to
    `enabled_signals`. Nothing was tuned after the numbers.

    **What this means.** The input score sees exactly what C21 says the
    output-side gate cannot: SSA is flagged at ~6× the in-distribution rate.
    But the shift it sees is a property of the *cohort*, not of which
    masks fail (AUROC ~0.59), so as a per-study REFUSE it discards two good
    SSA studies per failure caught, and in distribution it catches nothing
    (0 of 8 test silent failures). The honest use is a **site-level
    alarm** — the fraction of a site's studies flagged, compared with the
    ~10% expected — which is the signal that should trigger C24's local
    recalibration, not a per-patient refusal. That use is a post-hoc
    reading and is not pre-registered.

    Artifacts: `outputs/ood/{features_*.csv, *_ood_score.csv, model.json,
    thresholds.json, flag_rates.csv, auroc.csv, skipped.csv, run_meta.json}`,
    `outputs/error_budget_ood{,_baseline}/`.

57. **POST-REVIEW CHECKS R3 AND R8 (2026-10-03, exploratory, not pre-registered).
    THE REAL-DICOM OFFSET IS NOT A CONVENTION BUG; IT MIRRORS BRATS'S OWN
    BRAIN-TO-ATLAS OFFSET. THE CONFIDENCE HEAD'S WT CHANNEL IS FLAT, NOT
    MIS-WIRED.** Both run by hand from saved artifacts in a review session (no
    committed script yet; the diagnostic code is saved beside the outputs).

    **Correction (2026-12-31, note 88): these files are not what a scanner writes.** The challenge
    took its finished 1 mm volumes, skull already removed, resampled them to the slices of each
    scan and wrote them back as DICOM (Baid et al. 2021, section 2.1.1). Spacing and slice count
    are the hospital's, the head and the raw intensities are not. The offsets below come
    from bare brains registered to an atlas with a skull; the hospital studies of
    `protocols/hospital_studies_protocol.md` measure them on whole heads.
    The numbers stand as measured.

    **R3, signed registration offsets (22 accepted studies of note 55).**
    (i) *Grid:* the front end registers to brainles' `brats_sri24.nii`. Its
    affine is identical to the BraTS 2021 grid in `meta.json`
    (diag(−1, −1, 1), origin (0, 239, 0)), so no axis or origin convention
    differs. (Note: this project's own `data/atlas/sri24/*.nii` is LAS, with
    origin 0. It is used only for anatomy reporting, never by the front end.)
    (ii) *Signs:* the per-case tumour offsets do not share a sign (A-P: 7
    positive, 12 negative, 3 zero; medians 0.5 / −1.5 / −2.0 voxels), so this
    is not a constant offset.
    (iii) *Mechanism:* BraTS's own skull-stripped brains sit off the SRI24
    template. The best whole-brain shift onto `brats_sri24_skullstripped.nii`
    has a median length of 3.3 mm over all 189 test cases, and 36% are
    ≥ 5 mm (max 20). Our tumour offset is the **mirror image** of that brain
    offset, case by case: Pearson r = −0.86 along A-P (p 2.5e-7), −0.47 L-R,
    −0.52 S-I. Our tumour offset is about twice the brain offset, consistent
    with local (tumour-level) displacement exceeding the whole-brain average.
    Shifting our mask by the brain-only offset (no tumour information)
    raises median WT from 0.658 to 0.708 (16/22 improve, Wilcoxon p 0.017),
    TC from 0.579 to 0.665, and usable from 8/22 to 9/22. The tumour-fitted
    shift of note 55 (WT 0.83, usable 14/22) is the optimistic upper bound.
    **Reading:** two rigid registrations of the same patient disagree (ours
    is brainles' default ANTs `Rigid`), and the reference is itself up to
    several mm off the atlas. Table XV is therefore a measurement of
    disagreement with BraTS's alignment, as the protocol defined it. It is
    not evidence that our registration is worse than BraTS's, and there is
    no defect to fix. H9 stays "refuted as measured".
    Artifacts: `outputs/real_dicom_validation/r3/` (`r3_offsets.csv`,
    `r3_dice.csv`, `brats_brain_vs_atlas.csv`,
    `brats_test189_brain_vs_atlas.csv`, `job_map.json`).
    **Scripted 2026-10-04:** `python scripts/real_dicom_offsets.py` (config
    `analysis.real_dicom_offsets`) regenerates all of the above into
    `outputs/real_dicom_validation/r3/` (`offsets_per_case.csv`,
    `brain_vs_atlas_test.csv`, `summary.json`), with identical per-case offsets.
    It refuses to run unless all 22 cases resolve and each rescored WT Dice
    matches its logged value.

    **R6, SSA TC at α = 0.05 at or above its floor (2026-10-04, exploratory,
    post-review).** `python scripts/local_recalibration.py
    'analysis.local_recalibration.ks=[39,45]'
    analysis.local_recalibration.out_dir=outputs/local_recalibration_r6`
    (37 s CPU; same 1,000 seeded splits per cell as Amendment 1).
    `neurovision`: at k = 39, feasible in 43.5% of splits, with held-out risk
    0.0578 (CI 0.024–0.114, P(violation) 0.58), NOT RESTORED. At k = 45
    (15 held out), feasible in 45.6%, risk 0.0653, NOT RESTORED.
    `baseline_unet3d`: RESTORED at both (0.0269 and 0.0300; feasible in 100%).
    **Reading:** the floor from (12) uses the *cohort's* R_min, so it is a
    guide for a typical draw, not a guarantee (corrected 2026-10-04 from
    "necessary, not sufficient": draws below a floor can be feasible too, e.g.
    PED TC at alpha 0.20, which has no floor). Individual 39-case draws often have a higher
    R_min, and when such a draw is feasible its threshold is too permissive
    for the held-out cases. For the proposed model, SSA TC at α = 0.05 cannot
    be restored from a 60-case site; for the baseline it can. The other
    SSA/PED rows at k = 39/45 agree with Table XI.

    **R8, confidence head WT AUROC 0.477 (C16).** Per-case WT AUROC is
    centred at chance (median 0.484, IQR 0.40–0.56, range 0.16–0.85; 57% of
    cases below 0.5). A sign error would cluster far below 0.5, and ET/TC
    share the same code path and score 0.855/0.871. Re-running the model on
    3 test cases (01092, 00098, 00194):
    - The WT confidence channel is nearly constant: σ(conf) mean ≈ 0.79,
      std 0.02–0.03, identical inside and outside the predicted WT.
    - No channel predicts WT errors: AUROC with channels 0/1/2 ≈ 0.10–0.66,
      so this is not a channel permutation.
    - The ET and TC channels do localise their own region's errors (up to
      0.98).

    The training target (`losses/multitask.py`) and the scoring split
    (`scripts/score_confidence.py`) both keep the (ET, TC, WT) order.
    **Reading:** the WT confidence channel learned an uninformative,
    near-constant output. It is a genuine negative, not a bug, so the WT
    value may be quoted with that explanation.
    Artifacts: `outputs/confidence/r8/r8_diag.py` (the scratch diagnostic).
    **Scripted 2026-10-04:** `python scripts/confidence_diag.py +experiment=neurovision
    inference.sliding_window.sw_batch_size=1 data.num_workers=0` (config
    `analysis.confidence_diag`, ~4 min CPU) regenerates both parts into
    `outputs/confidence/r8/`. It uses the scorer's 5 mm dilation, where the hand
    run used 10 mm. WT channel std is 0.016–0.018 (mean 0.785), and the
    inside/outside predicted-WT means differ by ≤ 0.014. The WT channel's
    AUROC on WT errors is 0.43–0.58. ET/TC channels score 0.92–0.98 on
    their own errors in 01092 and 00194, and 0.75–0.76 in 00098. Nuance: on
    01092 the ET and TC channels are *anti*-informative for WT errors
    (0.13, 0.19). This is not a swap (a swap would be high), and it does not
    change the reading.

    **Ref-ET column now scripted (2026-10-04).** `python scripts/ref_et_comparison.py`
    (config `analysis.ref_et`) regenerates the paper's Table IV ref-ET column and
    the empty-ET breakdown from the saved per-case CSVs into `outputs/ref_et/`. It
    reproduces all 8 values and CIs to 4 decimals. Its "all"-case CIs use a
    fresh per-row generator, so they differ from the headline CIs of the original
    registered comparison ([0.0143, 0.0432] — the [0.0166, 0.0393] once written here was untraceable, note 64); the paper keeps the registered ones.

    **Silent failures by region (2026-10-04, exploratory, post-review; paper
    review rev4 item M2).** `python scripts/silent_failure_by_region.py`
    (config `analysis.silent_failure_by_region`, seconds on CPU) reads the
    note 47 error-budget per-case CSVs and asks which region makes each
    silent failure (accepted by the registered gate, but unusable) unusable.
    It first recomputes `usable` and the silent-failure cell from the Dice
    values and raises on any disagreement with the saved columns.
    Output: `outputs/error_budget/silent_failure_by_region/`.

    | Cohort | Silent | TC only | WT only | Both | Silent if usable = WT alone |
    |---|---|---|---|---|---|
    | test | 8 | 8 | 0 | 0 | 0 / 189 (0%) |
    | SSA | 11 | 9 | 0 | 2 | 2 / 60 (3.3%) |
    | PED | 49 | 44 | 1 | 4 | 5 / 99 (5.1%) |

    **Reading:** the registered silent-failure rates (4.2 / 18.3 / 49.5%) are
    almost entirely tumour-core failures. On SSA the TC definition is the
    adult one, so these are genuine TC failures. On PED the TC label means
    something different (paper Section IV-A), so the 49.5% largely measures
    the changed label, not a model that fails on whole tumour. Quote the
    registered rate with this split beside it, never the WT-only rate alone.

58. **D3 -- CROSS-FITTED FINE-TUNING RECOVERS BOTH COHORTS BY THE REGISTERED
    RULE (SSA TC +0.0433, PED TC +0.3676), BUT MOST OF THE PED TC GAIN IS THE
    MODEL LEARNING THE PAEDIATRIC LABEL DEFINITION. CROSS-FITTED, NOT
    EXTERNAL VALIDATION.** Run 2026-10-03/04 on Kaggle T4, `GIT_REF fb8b1b4`,
    pre-registration `preregistrations/preregistration_finetune.md`
    (`391ab8c`, before any split file or run). "Cross-fitted" means each
    cohort was cut into two halves, one model was fine-tuned on each half, and
    each model was scored only on the half it never saw. Every case is scored
    once, but each model did see half of its own cohort, so this is not a test
    on a new site. Deployment consequence: none; the deployed model stays
    `neurovision` seed 42.

    **Runs.** Init from the deployed `neurovision` seed-42 `best.pt` (epoch 69,
    wandb `cc2l5j1c`, val dice_mean 0.8938), weights only. lr 2e-5, ~3,000
    steps per fold, `last.pt` scored.

    | Fold | Epochs | Held-out cases |
    |---|---|---|
    | ssa-cf0 | 120 | 30 |
    | ssa-cf1 | 120 | 30 |
    | ped-cf0 | 67 | 49 |
    | ped-cf1 | 68 | 50 |

    Every fold: `NVX_HEALTH: OK`, `NVX_EVAL: OK`, peak VRAM 6.16 GiB
    allocated. ssa-cf0 ran ~31 s/epoch, ~1.2 GPU-h including eval; all four
    ~5 GPU-h, inside the registered ~5-6. Pooled held-out: SSA 60/60, PED
    99/99, each case once; held-out and training sets are disjoint per fold
    (by split file). Evaluation ran on Kaggle (`save_logits=true`); logits
    were pulled to `outputs/eval_ft_{ssa,ped}_cf{0,1}/`, lesion-wise columns
    from `scripts/replay_logits.py` in `.venv-analysis`.

    **Primary family** (`outputs/compare_family/d3_finetune_crossfit/family.csv`;
    8 comparisons, one Holm correction, paired bootstrap n_boot 10000 plus
    Wilcoxon). Fine-tuned minus frozen:

    | Cohort | Metric | n | Δ | 95% CI | p_holm | Verdict |
    |---|---|---|---|---|---|---|
    | SSA | dice_ET | 60 | +0.0497 | [0.0311, 0.0709] | <1e-4 | better |
    | SSA | **dice_TC (primary)** | 60 | **+0.0433** | [0.0094, 0.0785] | 0.0007 | better |
    | SSA | dice_WT | 60 | +0.0193 | [0.0087, 0.0313] | <1e-4 | better |
    | SSA | lwdice_ET | 60 | +0.0727 | [0.0102, 0.1356] | 0.0008 | better |
    | PED | dice_ET | 99 | +0.0223 | [−0.0216, 0.0651] | 0.0883 | inconclusive |
    | PED | **dice_TC (primary)** | 99 | **+0.3676** | [0.2952, 0.4375] | <1e-4 (Wilcoxon raw 1.8e-13) | better |
    | PED | dice_WT | 99 | +0.0032 | [−0.0250, 0.0269] | 0.0883 | inconclusive |
    | PED | lwdice_ET | 99 | −0.0259 | [−0.0769, 0.0229] | 0.6230 | inconclusive |

    Mean `dice_TC`, frozen to fine-tuned: SSA 0.7846 to 0.8279; PED 0.4394
    to 0.8070. **Verdict by the registered rule: RECOVERS on both cohorts.**

    **Secondary 1, registered prediction: PED TC becomes recalibratable --
    HELD.** R(τ_min) for PED · TC went from 0.3564 (frozen) to **0.0476**
    (fine-tuned) at τ_min = 1e-4; the prediction was "below 0.20".
    Source: `outputs/conformal/neurovision_ft_ped` (`scripts/conformal.py` on
    `outputs/eval_ft_ped_pooled`, a pooled directory of symlinked logits plus
    concatenated `per_case_metrics`; the fit is on frozen BraTS val
    `outputs/neurovision/eval_val`, only the PED curves are used downstream).
    Local recalibration (`outputs/local_recalibration_ft_ped`, same k grid,
    1000 splits, seed 42, counterfactual), PED · TC:

    | α | Min feasible k | Structural floor | Note |
    |---|---|---|---|
    | 0.20 | 6 | 4 | |
    | 0.10 | 18 | 9 | mean realised risk at k = 49: 0.0829, feasible 98.1%, RESTORED |
    | 0.05 | never | -- | feasible at most 15.9% at any k, NOT_RESTORED |

    PED · WT min feasible k: 62 / 14 / 5 at α 0.05 / 0.10 / 0.20. With the
    frozen BraTS-val thresholds (no recalibration), the fine-tuned PED · TC
    realised risk at nominal α 0.10 is 0.1849, CI [0.1470, 0.2287]; the
    frozen model gave 0.651 (C22). Still violated, much less. So PED · TC
    moves from "never restorable" (note 52, C24) to "restorable at α 0.10 and
    0.20 after a cross-fitted fine-tune, not at 0.05".

    **Secondary 2, per fold** (held-out mean dice):

    | Fold | ET | TC | WT |
    |---|---|---|---|
    | ssa-cf0 | 0.8349 | 0.8441 | 0.9342 |
    | ssa-cf1 | 0.8212 | 0.8117 | 0.8963 |
    | ped-cf0 | 0.6343 | 0.8419 | 0.8911 |
    | ped-cf1 | 0.5380 | 0.7728 | 0.8141 |

    SSA cf0 frozen on the same 30 cases: 0.7673 / 0.8138 / 0.9217.
    **Secondary 3 (monitoring-val curves) was not done: the curves were not
    pulled.** Only the `NVX_HEALTH: OK` line per fold is on record.

    **Post-hoc mechanism (exploratory, NOT pre-registered): what the PED TC
    gain is.** Median share of whole-tumour voxels in the ground truth, from
    `meta.json` `label_voxel_counts`:

    | Cohort | n | NCR/NET | ED | ET | TC/WT | Cases with ED < 5% |
    |---|---|---|---|---|---|---|
    | BraTS 2021 | 1251 | 0.09 | 0.65 | 0.22 | 0.35 | 0% |
    | SSA | 60 | 0.05 | 0.66 | 0.23 | 0.34 | 0% |
    | PED | 99 | 0.84 | 0.00 | 0.11 | 1.00 | 75% |

    Predicted TC/WT voxel ratio (logit > 0), median, with the share of cases
    below 0.5: PED frozen 0.27 (74%), PED fine-tuned 0.95 (4%); SSA frozen 0.35
    (76%), SSA fine-tuned 0.31 (78%). The paediatric reference counts the
    non-enhancing, T2-bright tumour as core; the adult convention labels that
    region oedema. The frozen adult model draws an adult-shaped core, and
    fine-tuning teaches it the paediatric definition. **So the PED TC
    "recovery" is mostly the model adopting the cohort's label definition, not
    better imaging generalisation.** This agrees with note 57's remark that on
    PED the TC label means something different (paper Section IV-A), and it
    qualifies the PED · TC numbers of C14, C22 and C24. SSA is the control: its
    label definition matches adult BraTS and its composition did not move, so
    SSA TC +0.043 has no such explanation and is the cleaner evidence of local
    adaptation.

    **Data finding.** BraTS-PED-00121-000 and BraTS-PED-00137-000 are an exact
    duplicate in the upstream BraTS 2023 PED training release (identical raw
    SHA-256 for all five NIfTIs in `docs/data_manifests/external_sha256.txt`;
    byte-identical preprocessed `image.npy` and `label.npy`). The cross-fit
    split put them in opposite folds (cf0: 00121 test / 00137 train; cf1: the
    reverse), so each PED fine-tune trained on the twin of one held-out case.
    Sensitivity family without both cases
    (`outputs/compare_family/d3_finetune_crossfit_sens_nodup`, n = 97): PED
    `dice_TC` +0.3668 [0.2945, 0.4395], p_holm <1e-4. No verdict changed; PED
    `dice_WT` p_holm 0.0481, still inconclusive because its CI contains 0. The
    duplicate also means every earlier PED analysis has n = 99 with one
    patient counted twice. Minor, but real.

    **Not done / limits.** Forgetting on BraTS test not measured (registered
    as such). The four fine-tuned `last.pt` checkpoints are still only in the
    Kaggle kernel outputs (`amishyadav123/neurovision-d3-{ssa,ped}-cf{0,1}`)
    and have not been copied off; the logits and per-case tables are local.
    Single seed (42) per fold.

    Artifacts: `outputs/eval_ft_{ssa,ped}_cf{0,1}/`, `outputs/eval_ft_ped_pooled`,
    `outputs/compare_family/d3_finetune_crossfit{,_sens_nodup}/`,
    `outputs/conformal/neurovision_ft_ped`, `outputs/local_recalibration_ft_ped`.
    Commands: `reproducibility.md` §12.

59. **FLIP TTA -- PRE-REGISTERED PRIMARY (ET) INCONCLUSIVE: +0.0007
    [-0.0004, +0.0017], BELOW THE SEED NOISE FLOOR; WT +0.0017 IS
    HOLM-SIGNIFICANT BUT TINY.** Run 2026-10-11 on Kaggle T4
    (`amishyadav123/neurovision-tta`, `GIT_REF fb8b1b4`; inference code
    unchanged since), pre-registration `preregistrations/preregistration_tta.md`
    (`3def985`, before any number). Arm: the deployed `neurovision` seed-42
    `best.pt` (epoch 69, wandb `cc2l5j1c`), `inference.tta.axes=[0,1,2]` (all 8
    flip combinations), everything else as the published test row. Deployment
    consequence: none, as registered (TTA stays off; 8x CPU inference).

    **Run checks.** Identity check passed (epoch 69, `cc2l5j1c`, 358 finite
    tensors). The 5-case TTA-off probe reproduced the published row within 0.01
    Dice on every case (trap 9: reached the wrong-checkpoint/config failure
    condition before spending hours). Projected 2.91 GPU-h, under the 5 GPU-h
    abort bound; actual ~3.0 GPU-h. `NVX_TTA: OK`, 189/189 cases, case-id set
    equal to the test split.

    **Family (m = 3, `outputs/compare_family/tta_flip/family.csv`):**

    | Metric | TTA | no TTA | Diff | 95% CI | p_holm | Verdict |
    |---|---|---|---|---|---|---|
    | `dice_ET` (primary) | 0.8716 | 0.8709 | +0.0007 | [-0.0004, +0.0017] | 1.0e-07 | inconclusive |
    | `dice_TC` | 0.9167 | 0.9161 | +0.0006 | [-0.0014, +0.0025] | 1.0e-07 | inconclusive |
    | `dice_WT` | 0.9338 | 0.9321 | +0.0017 | [+0.0003, +0.0033] | 7.5e-10 | better |

    **Reading (registered wording).** "Flip TTA gain on ET not resolvable at
    n = 189." The Wilcoxon p is tiny while the bootstrap CI on the mean crosses
    0: TTA nudges most cases up by a hair (ET: 132 up, 49 down, 8 equal; median
    +0.0009) but a few cases drop by up to 0.065, so the *mean* gain is not
    resolved -- the project's verdict rule requires both. Beside the yardsticks:
    +0.0007 ET is a third of the `neurovision` seed noise floor (+0.0021, note
    49) and ~1/38 of the C1 margin (+0.0267). The literature's +0.003-0.008 is
    not reproduced for this model. Relevance to Gate A: nnU-Net's primary arm
    predicts with mirroring on; this row shows that giving `neurovision` the
    same mirroring would change its ET by less than seed noise, so Gate A's
    registered TTA asymmetry cannot move its verdict by more than ~0.001 ET.

    Artifacts: `outputs/eval_test_neurovision_tta/` (per-case, summary,
    eval_config), `outputs/compare_family/tta_flip/`, kernel log in
    `outputs/kaggle_kernels/tta/out/`. Regenerate the family:
    `.venv/bin/python scripts/compare_family.py analysis.compare_family.name=tta_flip analysis.compare_family.name_a=neurovision_tta analysis.compare_family.name_b=neurovision 'analysis.compare_family.comparisons=[{cohort:test,a:outputs/eval_test_neurovision_tta/per_case_metrics.csv,b:outputs/neurovision/eval_test/per_case_metrics.csv,metrics:[dice_ET,dice_TC,dice_WT]}]'`.

60. **CAPACITY CONTROL, SECOND DRAW -- C2 STANDS ON TWO DRAWS: ARCHITECTURE
    SHARE 0.80 (r2) vs 0.79 (ORIGINAL) ON VOXEL ET; 0.64 LESION-WISE.** Run
    2026-10-11 on Kaggle T4 (`amishyadav123/neurovision-capacity-r2-s1`,
    `GIT_REF 01ebcdb`, W&B `c92aj3ga` offline), pre-registration
    `preregistrations/preregistration_capacity_rerun.md` (`01ebcdb`, before the
    run). Arm `capacity_control_unet3d_r2`: `+experiment=capacity_control_unet3d`,
    seed 42, recipe unchanged since `f363067` -- a new draw, never a
    restoration of the lost original.

    **Run checks.** 80/80 epochs in one session, ~5.8 GPU-h (abort bound 16),
    `NVX_HEALTH: OK`, losses finite, 0.7% of steps clipped. `best.pt` = epoch 79,
    val `dice_mean` 0.8910. 34,829,696 parameters (original 34.83 M). Test
    evaluation on the Mac CPU at ~7.8 s/case (U-Net, not the ~1.4 min/case of
    `neurovision`), settings identical to the original's `eval_config.yaml`
    (roi 64, overlap 0.5, gaussian, same postprocess); 189/189 cases.

    **Family (m = 12, `outputs/compare_family/capacity_r2/family.csv`):**
    primary `neurovision` − r2 `dice_ET` +0.0213 [+0.0092, +0.0381], p_holm
    5.9e-16, better; `lwdice_ET` +0.0323 [+0.0050, +0.0597], better. Also
    better: `dice_TC` +0.0084, `lwdice_TC` +0.0305. WT inconclusive under both
    metrics. r2 − `baseline_unet3d`: `dice_ET` +0.0053 [+0.0029, +0.0080],
    better (the capacity share is real, not noise); the other five
    inconclusive. Full table in the pre-registration's Result.

    **Reading.** Architecture share on voxel ET = (0.8709 − 0.8495) /
    (0.8709 − 0.8442) = 0.80, against 0.79 for the original: C2 **stands**, now
    quoted as a range over two draws, 0.79–0.80. Lesion-wise (new; the
    original was never scorable): 0.0323 / 0.0508 = 0.64 -- under lesion-wise
    scoring width alone buys relatively more (+0.0185, inconclusive), so the
    lesion-wise statement is "most of the gain", not "~80%".

    **Secondary.** r2 − original, paired on test: `dice_ET` −0.0002
    [−0.0015, +0.0011], `dice_TC` −0.0016 [−0.0041, +0.0009], `dice_WT`
    −0.0014 [−0.0032, +0.0000] -- below the U-Net seed shift (+0.0041) and the
    `neurovision` floor (+0.0021). The recipe reproduces within noise.

    Artifacts: checkpoint `outputs/capacity_control_unet3d_r2/checkpoints/best.pt`
    (epoch 79), `outputs/eval_test_capacity_control_r2/` (logits, per-case,
    summary), `outputs/replay_lesionwise/eval_test_capacity_control_r2/`,
    `outputs/compare_family/capacity_r2/`, kernel log
    `outputs/kaggle_kernels/capacity-r2-s1/out/`. Regenerate the family:
    `.venv-analysis/bin/python scripts/compare_family.py analysis.compare_family.name=capacity_r2 analysis.compare_family.name_a=A analysis.compare_family.name_b=B 'analysis.compare_family.comparisons=[{cohort:test_nv_minus_r2,a:outputs/replay_lesionwise/eval_test/per_case_default.csv,b:outputs/replay_lesionwise/eval_test_capacity_control_r2/per_case_default.csv,metrics:[dice_ET,dice_TC,dice_WT,lwdice_ET,lwdice_TC,lwdice_WT]},{cohort:test_r2_minus_baseline,a:outputs/replay_lesionwise/eval_test_capacity_control_r2/per_case_default.csv,b:outputs/replay_lesionwise/eval_test_baseline_unet3d/per_case_default.csv,metrics:[dice_ET,dice_TC,dice_WT,lwdice_ET,lwdice_TC,lwdice_WT]}]'`.
    Note: `scripts/replay_logits.py` writes under `${output_dir}/replay/` unless
    `analysis.replay.out_dir` is set; the r2 replay was moved to the path above.

    **Addendum (2026-11-30, see note 76).** "Architecture share" in this note
    (and in the pre-registration) means the share not explained by parameter
    count. Both capacity controls used `dice_ce` without deep supervision and
    `neurovision` used the multitask loss, so the share covers architecture and
    loss together. The numbers are unchanged.

61. **GATE A -- RETIRED: nnU-NET BEATS `neurovision` ON BOTH CO-PRIMARY
    ENDPOINTS. THE ARCHITECTURE CLAIM IS WITHDRAWN FROM THE PAPER.** Run
    2026-09-26 → 2026-10-12 on Kaggle T4, pre-registration
    `preregistrations/preregistration_strong_baseline.md` + Amendment 1 (both
    before any nnU-Net number). Arm `nnunet_v2_3dfullres`: nnU-Net v2 (2.8.1
    at predict), default `nnUNetPlans`, `3d_fullres`, `fold all` = exactly our
    875 train cases (fingerprint and `dataset.json`: `numTraining` 875; train ∩
    test = 0), the full unreduced 1000-epoch recipe chained over 7 sessions
    (`neurovision-gatea-s1..s7`), `checkpoint_final.pth` (epoch 1000, EMA
    pseudo-Dice 0.956 on training cases -- a health signal only). Prediction
    `neurovision-gatea-predict` v2 (`GIT_REF e093910`): `health OK`, 189/189
    test cases per arm, mirroring on 7.1 s/case, `--disable_tta` 1.3 s/case.

    **Cost.** ~59.0 GPU-h training + ~0.5 h prediction, inside the 95 GPU-h
    bound of Amendment 1 item 1. Plus ~7 GPU-h lost to a held s7 container
    (billed; see `master_plan.md` ledger). `neurovision` trained 80 epochs in
    ~22 GPU-h, so nnU-Net had ~2.7x the GPU time.

    **Scoring.** `scripts/score_nnunet.py` (`.venv-analysis`, lesion-wise on):
    ground-truth round-trip self-test passed on `BraTS2021_00000` before any
    prediction was scored; then each prediction mapped to our label
    convention, reoriented and cropped to `meta.json` geometry, turned into
    pseudo-logits, and scored by `replay_case` with the project default
    post-processing -- the identical chain every other arm runs through.
    nnU-Net mean test Dice (mirroring on): ET 0.8879, TC 0.9247, WT 0.9424;
    lesion-wise ET 0.7859. Without mirroring: ET 0.8822, TC 0.9258, WT 0.9406.

    **Family (m = 18, `outputs/compare_family/gatea/family.csv`),** paired
    bootstrap (10,000) + Wilcoxon, Holm over all 18:

    | Pair | Metric | Improvement (A − B, sign = A better) | 95% CI | p_holm | Verdict |
    |---|---|---|---|---|---|
    | nv − nnU-Net | **dice_ET (E1)** | **−0.0170** | [−0.0309, −0.0069] | 1.0e-07 | **worse** |
    | nv − nnU-Net | **lwdice_ET (E2)** | **−0.0309** | [−0.0605, −0.0020] | 4.2e-05 | **worse** |
    | nv − nnU-Net | dice_TC | −0.0086 | [−0.0152, −0.0030] | 1.0e-07 | worse |
    | nv − nnU-Net | dice_WT | −0.0104 | [−0.0153, −0.0061] | 6.2e-09 | worse |
    | nv − nnU-Net | lwdice_TC | −0.0288 | [−0.0580, −0.0003] | 5.5e-05 | worse |
    | nv − nnU-Net | lwdice_WT | −0.0737 | [−0.1080, −0.0406] | 2.6e-09 | worse |
    | nv − nnU-Net | hd95_ET (n 186) | −0.45 mm | [−1.70, +0.84] | 0.04 | inconclusive |
    | nv − nnU-Net | hd95_TC | −0.92 mm | [−2.70, +0.69] | 0.49 | inconclusive |
    | nv − nnU-Net | hd95_WT | −2.97 mm | [−4.89, −1.24] | 3.4e-04 | worse |
    | nnU-Net − baseline | dice_ET | +0.0437 | [+0.0264, +0.0650] | 3.8e-23 | better |
    | nnU-Net − baseline | lwdice_ET | +0.0817 | [+0.0488, +0.1158] | 7.3e-16 | better |
    | nnU-Net − baseline | dice_TC | +0.0189 | [+0.0107, +0.0285] | 3.4e-17 | better |
    | nnU-Net − baseline | dice_WT | +0.0148 | [+0.0095, +0.0215] | 7.9e-17 | better |
    | nnU-Net − baseline | lwdice_TC | +0.0658 | [+0.0353, +0.0983] | 6.6e-13 | better |
    | nnU-Net − baseline | lwdice_WT | +0.1036 | [+0.0700, +0.1379] | 1.5e-13 | better |
    | nnU-Net − baseline | hd95_ET (n 184) | +1.13 mm | [−0.44, +2.80] | 2.8e-05 | inconclusive |
    | nnU-Net − baseline | hd95_TC | +1.18 mm | [−0.39, +2.80] | 0.33 | inconclusive |
    | nnU-Net − baseline | hd95_WT | +2.60 mm | [+0.91, +4.45] | 1.1e-04 | better |

    **Verdict (registered rule, both E1 and E2): nnU-Net better, CI excluding
    zero, Holm-significant → RETIRED.** Per the pre-registration: the
    architecture claim is withdrawn from the paper; the +0.0267 over the
    matched U-Net (C1) is reported as measured against a matched-recipe
    baseline only, with this nnU-Net result printed beside it; the pipeline,
    guarantee and refusal work is the contribution.

    **Reading.** nnU-Net is better on every Dice row, voxel-wise and
    lesion-wise, and on WT boundary distance. It beats the matched U-Net by
    +0.0437 ET -- 1.6x what `neurovision` gains over the same U-Net -- so the
    matched recipe (80 epochs, 64³, our augmentation) is the weaker part, not
    the U-Net topology. Per-case ET: `neurovision` wins 53, ties 4, loses 132.

    **Descriptive, not in the family.** (1) Mirroring is not the gap: nnU-Net
    without TTA still leads ET by 0.0113 (its own TTA is worth +0.0057; ours,
    note 59, +0.0007). (2) Empty-ET caveat (as C1's): the 5 test cases with no
    reference ET split identically except one (nv 0, nnU-Net 1); on the 184
    cases with reference ET the gap is −0.0120 [−0.0194, −0.0058], so the
    verdict does not rest on empty cases. (3) Lesion counts: false-positive
    ET lesions per case 0.317 (nv) vs 0.243 (nnU-Net), false negatives 0.275
    vs 0.238 -- nnU-Net is better at both detection errors, so C11's "fewer
    spurious lesions" mechanism is relative to the matched U-Net only.

    Artifacts: predictions `outputs/nnunet_predictions/gatea/nnunet_predictions/{tta_on,tta_off}/`
    (378 label maps, ~9 MB), scores `outputs/score_nnunet/gatea_tta_{on,off}/`,
    family `outputs/compare_family/gatea/`, kernel logs
    `outputs/kaggle_kernels/gatea-s{1..7}/out/`, predict summary in the
    `neurovision-gatea-predict` output. Regenerate:
    `.venv-analysis/bin/python scripts/score_nnunet.py analysis.score_nnunet.pred_dir=outputs/nnunet_predictions/gatea/nnunet_predictions/tta_on analysis.score_nnunet.out_dir=outputs/score_nnunet/gatea_tta_on analysis.score_nnunet.lesionwise.enabled=true`
    (same with `tta_off`), then
    `.venv-analysis/bin/python scripts/compare_family.py analysis.compare_family.name=gatea analysis.compare_family.name_a=A analysis.compare_family.name_b=B "analysis.compare_family.comparisons=[{cohort:test_nv_minus_nnunet,a:outputs/replay_lesionwise/eval_test/per_case_default.csv,b:outputs/score_nnunet/gatea_tta_on/per_case_metrics.csv,metrics:[dice_ET,lwdice_ET,dice_TC,dice_WT,lwdice_TC,lwdice_WT,hd95_ET,hd95_TC,hd95_WT]},{cohort:test_nnunet_minus_baseline,a:outputs/score_nnunet/gatea_tta_on/per_case_metrics.csv,b:outputs/replay_lesionwise/eval_test_baseline_unet3d/per_case_default.csv,metrics:[dice_ET,lwdice_ET,dice_TC,dice_WT,lwdice_TC,lwdice_WT,hd95_ET,hd95_TC,hd95_WT]}]"`.
    Note: the Kaggle CLI's `kernels files` listing reported ~931 B per
    prediction; the real files are ~25 KB full-grid label maps -- the listing
    size is wrong, not the files.

    **Addendum (2026-11-30, see note 76).** The "matched U-Net" and "matched
    recipe" above share data, augmentation, optimiser, schedule, epochs, patch
    size and seed with `neurovision`, not the training loss. `neurovision`'s
    measured training cost is 23.1 GPU-h (not ~22), which makes nnU-Net's
    ~59.0 about 2.6x (not ~2.7x). The nnU-Net comparisons are unchanged.

62. **nnU-NET CONFORMAL -- REPLICATES: THE BOUND HOLDS IN DISTRIBUTION AND
    BREAKS UNDER SHIFT FOR THE STANDARD MODEL TOO; PAEDIATRIC TUMOUR CORE FAILS
    AT A HIGHER FLOOR THAN FOR `neurovision`.** Run 2026-10-21 on Kaggle T4
    (`neurovision-gatea-conformal` v2, `GIT_REF 539534b`, 2.20 GPU-h),
    interpreted 2026-11-23 strictly against
    `preregistrations/preregistration_conformal_nnunet.md` (written 2026-10-13,
    before any nnU-Net probability existed). Gate A's model unchanged
    (`checkpoint_final.pth`, epoch 1000, mirroring on); `scripts/conformal.py`
    unchanged; τ̂ fitted on BraTS val (n = 187), applied frozen to test (189),
    SSA (60), PED (99). Bridge check PASS before any shifted number was read
    (ΔDice ET +0.0002, TC −0.0001, WT +0.00002; bound 0.003).

    **In distribution: holds 6/6** (realised/α 0.44×–0.94×; e.g. TC α 0.10:
    0.0944 [0.0759, 0.1154]).

    **Under shift: 5 of 12 cells VIOLATED** (`neurovision`: 7 of 12).

    | Cohort · region | α 0.05 | α 0.10 | α 0.20 |
    |---|---|---|---|
    | SSA · WT | 0.052 inc. | 0.121 inc. | 0.139 holds |
    | SSA · TC | 0.087 inc. | **0.182 VIOL.** | 0.195 inc. |
    | PED · WT | **0.068 VIOL.** | 0.113 inc. | 0.123 holds |
    | PED · TC | **0.555 VIOL.** | **0.624 VIOL.** | **0.630 VIOL.** |

    **Verdict: REPLICATES** (PED · TC violated at all α; PED worse than SSA on
    both regions). Under the 2026-11-15 thesis this is quoted as "the failure is
    a property of the method under these changes, not of our recipe", never as
    an ordering by shift size.

    **Descriptive beside it (not registered).** nnU-Net's realised risk is lower
    than `neurovision`'s in 9 of 12 shifted cells, all six PED cells among them
    (PED WT α 0.10: 0.113 vs 0.139; PED TC α 0.20: 0.630 vs 0.700). The
    exception is PED · TC's floor: at τ_min = 1e-4 nnU-Net still misses
    **0.486** of the reference tumour core (`neurovision` 0.356), so local
    recalibration is infeasible at every k and α -- for both models, and for
    nnU-Net with less room. SSA · TC at α 0.05 also becomes infeasible for
    nnU-Net (floor 0.0525). Segmentation under shift (Holm family of 6):
    nnU-Net better on SSA WT (+0.024), PED WT (+0.042) and PED TC (+0.047);
    ET inconclusive on both cohorts; SSA TC inconclusive (+0.024, p_holm 0.20).

    **Grid caveat.** At α 0.20, τ̂ = 0.95 is the ceiling of the registered grid
    (val risk there 0.10), so α 0.20 measures risk at the ceiling, not at a
    binding threshold. Same for `neurovision`. MasterPlan W2.1(b) fixes it.

    **What it means.** "A stronger model shrinks the damage" holds where the
    label definition is the same (adult SSA, PED whole tumour); where the label
    definition changes (PED tumour core) it fails for both models, and the
    sharper model fails at a higher floor. That is the thesis of
    `MasterPlan.md` §B1, now measured on the field's standard model. Claim C30.

    Artifacts (tracked): `results/conformal/nnunet_gatea/` (bridge,
    `fit.json`, `realised_risk.csv`, `inflation.csv`, per-cohort curves and
    per-case tables), `results/local_recalibration_nnunet/`,
    `results/compare_family/nnunet_conformal_shift_dice/`. Regenerate the
    secondaries: `.venv-analysis/bin/python scripts/local_recalibration.py
    analysis.local_recalibration.out_dir=outputs/local_recalibration_nnunet
    "~analysis.local_recalibration.models"
    "+analysis.local_recalibration.models={nnunet_gatea:{conformal_dir:outputs/conformal/nnunet_gatea/conformal_nnunet,cohorts:{test:eval_test,ssa:eval_ssa,ped:eval_ped}}}"`
    and `scripts/compare_family.py` with `name=nnunet_conformal_shift_dice`,
    `name_a=nnunet_gatea`, `name_b=neurovision`, items SSA and PED on
    {dice_ET, dice_TC, dice_WT}.

    **Correction (2026-12-01):** "infeasible at every k and α -- for both
    models" holds for nnU-Net (0 feasible splits). For the two in-house models
    PED TC is not restorable at any α or k, but a feasible threshold existed
    in at most 4.2% (matched U-Net) and 0.9% (dual encoder) of splits at α 0.20
    (`results/local_recalibration/summary.csv`).

63. **D2 POOLED TRAINING -- PED TUMOUR CORE RECOVERS, SSA DOES NOT, NO
    IN-DISTRIBUTION COST (MasterPlan W0.2b; `preregistration_pooled.md`
    Result).** `neurovision_pooled` (seed 42, deployed recipe, trained from
    scratch on 875 BraTS + 25 SSA + 45 PED, ≈ 25 T4-h, `best.pt` epoch 79)
    against the frozen deployed model on the held-out cases. CROSS-FITTED ON
    ONE FOLD, NOT EXTERNAL VALIDATION. Registered family of 11, Holm:

    | Cohort | primary `dice_TC` Δ [95% CI] | verdict |
    |---|---|---|
    | SSA (n 30) | −0.0046 [−0.0360, +0.0206] | NO MEASURABLE RECOVERY |
    | PED (n 49) | **+0.2231 [+0.1471, +0.3045]**, p_holm 3.0e-10 | **RECOVERS** |
    | BraTS test (n 189) | ET +0.0009, TC −0.0042, WT −0.0002, all CIs span 0 | no measurable cost |

    SSA `dice_ET` +0.0560 [+0.0228, +0.0980] is also Holm-significant (not the
    registered primary). All three registered predictions held. Against D3
    fold 0 on the same cases the fine-tune is the larger fix (TC: SSA −0.035,
    PED −0.130 for D2 − D3). Mechanism: the predicted PED TC/WT ratio moves
    0.31 → 0.64 (D3 0.93), i.e. pooling half-teaches the paediatric core
    convention (note 58). PED · TC R(τ_min): frozen 0.311 → D2 0.053 → D3
    0.010 (same 49 cases), so recalibration becomes feasible; but at the
    frozen BraTS-val thresholds the PED · TC miss rate is still 0.25 / 0.39 /
    0.51 at α 0.05 / 0.10 / 0.20. Duplicate-pair sensitivity (n 48): no verdict
    changes. Full table: protocol Result section. Claim C31.

    Artifacts (tracked): `results/eval_pooled_test_neurovision_pooled/`,
    `results/replay_lesionwise/eval_pooled_test_neurovision_pooled/`,
    `results/compare_family/d2_pooled{,_sens_nodup}/`,
    `results/conformal/neurovision_pooled_d2/`,
    `results/label_composition_d2/`. Commands:
    `.venv-analysis/bin/python scripts/replay_logits.py
    +analysis.replay.eval_dir=outputs/eval_pooled_test_neurovision_pooled
    analysis.replay.prep_dir=data/preprocessed/pooled
    analysis.replay.out_dir=outputs/replay_lesionwise
    analysis.replay.lesionwise.enabled=true data.num_workers=0`;
    `.venv/bin/python scripts/compare_family.py analysis=d2_pooled` (and with
    `exclude_case_ids=[BraTS-PED-00121-000,BraTS-PED-00137-000]
    name=d2_pooled_sens_nodup`); conformal curves on per-cohort views of the
    pooled eval (`outputs/eval_d2_heldout_{ped,ssa}`: symlinked logits +
    filtered `per_case_metrics.csv`) with `scripts/conformal.py
    calibration.conformal.calib_dir=outputs/neurovision/eval_val ...
    out_dir=outputs/conformal/neurovision_pooled_d2`; TC/WT ratios with
    `scripts/label_composition.py
    analysis.label_composition.out_dir=outputs/label_composition_d2`.

    **Correction (2026-12-01):** the pooled PED · TC floor R(τ_min) quoted
    above as "D2 0.053" is 0.052 (lowest-threshold value 0.05245 in
    `results/conformal/neurovision_pooled_d2/eval_d2_heldout_ped/curves.npz`).

64. **THE C1 HEADLINE CI WAS UNTRACEABLE; THE REGISTERED ONE IS
    [+0.0143, +0.0432] (correction, 2026-11-24, MasterPlan W1.2).** From the
    claims table's first commit (`e23ad53`, 2026-08-23) the C1 headline was
    quoted as +0.0267, CI **[0.0166, 0.0393]** — in the claims ledger, the model
    card, the demo guide, the semester report and its figure, the model
    submission builders, and two protocol texts. No result file holds that
    interval and no method reproduces it: re-running the registered comparison
    (`compare_models`, paired percentile bootstrap, n_boot 10,000, seed 42, the
    six-metric Holm family of note 12) gives **ET +0.0267 [+0.0143, +0.0432],
    p_holm 1.44e-21; TC +0.0103 [+0.0033, +0.0180], p_holm 1.16e-10; WT +0.0045
    [−0.0007, +0.0098] inconclusive; all three HD95 inconclusive** — every value
    identical to note 12 to four decimals, and to
    `results/ref_et/ref_et_comparisons.csv`. A BCa bootstrap gives
    [0.0165, 0.0512], also not the quoted interval. So note 12 was right all
    along; the transcription into the claims table was wrong, and every later
    document copied the claims table.

    **What changes.** Only the interval. The mean, p_holm, verdict, and C1's
    strength are unchanged; the corrected CI is wider on the upper side, which
    makes the claim no stronger. Corrected in one commit: claims C1, model card,
    demo guide, report master (2 places), `results.md`, `corrections.md`,
    `fig_m3_noise.png` (regenerated from `diagrams2.py`), `model2.js`,
    `model3.js`, `build.js`, note 54's table and the note-50s ref-ET remark, and
    the multiseed Amendment 1 result text (marked). Left as written, because they
    sit above a protocol's locked line: `preregistration_strong_baseline.md` line
    15 and `preregistration_multiseed.md` Amendment 1 design text — both quote
    the old interval as background, not as a result.

    **The lesson** (rule 10, `lessons.md`): a number copied from a prose note
    into a ledger needs a file behind it the day it is copied. The C1 family is
    now a tracked file: `results/compare_family/c1_headline/family.csv`
    (`scripts/compare_family.py analysis=c1_headline`), and the report's number
    audit registers both CI ends against it (118 entries, 0 mismatches).

65. **W2.5 VOLUME ENDPOINT -- A SECOND "USABLE" DEFINITION IS STRICTER IN
    DISTRIBUTION, LOOSER ON PED, AND MOSTLY AN ENHANCING-TUMOUR ENDPOINT
    (2026-11-24, MasterPlan W2.5).** Descriptive, no protocol, no hypothesis
    test. `scripts/volume_endpoint.py` (library `c4f43c5`) replayed the saved
    fp16 logits of `neurovision` and `baseline_unet3d` on val/test/SSA/PED with
    deployed post-processing (~17 CPU-min, one job). A case is **volume-usable**
    iff relative volume error ≤ 25% on WT and on ET (empty reference ET: any
    predicted ET voxel fails). The replayed Dice equals each eval's
    `per_case_metrics.csv` (max |Δ| ≈ 1e-16), so the Dice column is the
    published one. Results: `results/volume_endpoint/summary.csv`,
    per case `results/volume_endpoint/<model>_<cohort>/per_case_volumes.csv`;
    95% CIs are case-bootstrap percentiles.

    | `neurovision` | n | usable (Dice) | usable (volume) | both | agree |
    |---|---|---|---|---|---|
    | val | 187 | 0.904 [0.861, 0.947] | 0.813 [0.754, 0.866] | 0.786 | 0.856 |
    | test | 189 | 0.937 [0.899, 0.968] | 0.804 [0.746, 0.862] | 0.788 | 0.836 |
    | SSA | 60 | 0.800 [0.700, 0.900] | 0.533 [0.400, 0.667] | 0.467 | 0.600 |
    | PED | 99 | 0.273 [0.182, 0.364] | 0.414 [0.323, 0.515] | 0.162 | 0.636 |

    `baseline_unet3d` is indistinguishable everywhere (test 0.926 / 0.783;
    SSA 0.800 / 0.583; PED 0.293 / 0.465): the model choice does not move
    either rate at these n.

    **What the second definition sees.** (i) It is **mostly an ET endpoint**:
    of the volume failures, ET alone fails in 23 of 27 on test and 21 of 26 on
    SSA; median relative ET volume error is 0.053 on test but **0.218 on SSA**
    and 0.397 on PED, against 0.04 / 0.04 / 0.11 for WT. (ii) It disagrees
    with Dice in both directions: 28 test cases are Dice-usable but
    volume-unusable (mostly small-ET volume errors a Dice ≥ 0.7 on WT and TC
    never looks at), 3 the reverse. (iii) On **PED it is looser than Dice**
    (0.41 vs 0.27) because it does not look at TC, where the PED
    label-definition failure lives (note 58): 25 PED cases are volume-usable
    but Dice-unusable. Half of PED's ET volume failures (24 of 51) are cases
    with reference ET < 1 ml or empty, where a relative-volume rule is
    unstable. So the 25%-on-WT-and-ET rule is not a stricter version of the
    Dice rule; it measures something different, and under shift it measures
    ET volume.

    **How it is used.** Every usable table now carries both columns (MasterPlan
    W2.5). W2.3's second target (T-Vol) is this definition, unchanged; the PED
    T-Vol cell must be read as "ET and WT volume", not as the TC failure. No
    threshold was tuned on these numbers. **Author to verify the anchor before
    the paper cites it:** 25% is the RANO 2D (bidimensional product) progression
    threshold; volumetric RANO equivalents are larger (≈ +40% progression), so
    the paper must call 25% a strict, RANO-motivated choice, not a RANO rule.
    The 0.7 Dice bar's inter-rater anchor from the BraTS literature is still to
    be quoted with its source.

    **End to end, same frozen gate decisions** (`results/volume_endpoint/end_to_end_gate.csv`,
    joined inline from the two tracked per-case tables, case bootstrap seed 42, 10,000 draws; the
    Dice columns reproduce C20 exactly): usable **72.0% [65.6, 78.3]** / **51.7% [38.3, 63.3]** /
    **35.4% [26.3, 44.4]** on test / SSA / PED (Dice rule 85.2 / 78.3 / 24.2); silent failure
    **17.5% [12.2, 23.3]** / **45.0% [31.7, 58.3]** / **38.4% [29.3, 48.5]** (Dice rule 4.2 / 18.3 /
    49.5). Under the volume rule the gate's in-distribution silent-failure rate is four times
    higher — the gate's signals (predicted WT/TC Dice, conformal bands) do not look at ET volume.
    Added to report §6.9 (registry `w25_*`, audit 127 / 0 mismatches).

    **Correction (2026-12-01):** "ET alone fails in 23 of 27 on test and 21 of
    26 on SSA" is not "of the volume failures". The denominators are the
    studies failing on ET volume (27 test, 26 SSA); of those, 23 and 21 fail
    on ET alone. Volume failures in all are 37 (test) and 28 (SSA).

66. **W2.7 LEAKAGE CHECK -- BraTS AND SSA CLEAN; ONE NEW PROBABLE
    SAME-PATIENT PAIR IN PED, NO VERDICT MOVES (2026-11-24, MasterPlan
    W2.7).** `scripts/leakage_check.py` (`c266da5`): SHA-256 of every
    preprocessed image and label, plus a coarse atlas-frame correlation of
    every cross-split pair (image and tumour footprint), flag at image r ≥ 0.99
    or tumour r ≥ 0.9 with image r high. CPU, seconds per cohort. Results:
    `results/leakage/{brats,ssa,ped}/`.

    **Positive control first (PED, `splits_ped_cf0.yaml`).** The known
    byte-identical pair BraTS-PED-00121-000 / -00137-000 (note 58) is found as
    an exact image and label duplicate, crossing train/test. The detector works.

    | cohort | cases | cross-split pairs | exact dup groups | flagged | max cross-split image r |
    |---|---|---|---|---|---|
    | BraTS 2021 (`splits.yaml`) | 1,251 | 364,343 | 0 | 0 | 0.775 |
    | SSA (`splits_ssa_cf0.yaml`) | 60 | — | 0 | 0 | 0.684 |
    | PED (`splits_ped_cf0.yaml`) | 99 | 2,675 | 1 (the known pair) | 2 | 0.99999 |

    **The new PED pair: BraTS-PED-00057-000 (train in cf0) / -00143-000 (test
    in cf0; the halves swap in cf1).** Coarse image r 0.991, tumour r 0.993. At
    full resolution in the atlas frame: not identical — whole-tumour Dice 0.92,
    sub-label Dice 0.75 / 0.66 / 0.56, per-channel intensity r 0.88–0.94, crop
    boxes offset by 1–2 voxels. That is the pattern of the same child scanned
    twice (or re-annotated), not of two patients; BraTS 2021 pairs never exceed
    0.775. **Author eyeball pending** (open the two FLAIRs side by
    side). Treated as a leak until ruled out.
    **2026-11-24, author eyeball done:** FLAIR and T1ce in three planes at identical
    slice coordinates, beside an unrelated PED control — "very similar with very minor
    differences". Recorded as the same patient: a confirmed train/test leak in both PED folds.
    The sensitivity rows above (both pairs out) are the ones to quote; no verdict moves.

    **Sensitivity (both PED pairs out of every table they touch).** D2 family
    (`analysis=d2_pooled`, 00121 and 00143 out of the held-out half): PED TC
    +0.2231 → **+0.2274**, n 49 → 47; no verdict changes in 11. D3 family (all
    four ids out, both folds exposed): PED TC +0.3676 → **+0.3706**, n 99 → 95;
    no verdict changes in 8. Files `results/compare_family/d2_pooled_sens_leak/`,
    `results/compare_family/d3_sens_leak/`. Frozen-model PED results are not
    affected (the frozen model never saw PED). BraTS 2021 has no name-mapping file
    on disk (raw data deleted 2026-08-19; the FeTS mapping is login-gated, W2.2),
    so for BraTS the image scan is the whole evidence: zero cases cross splits at
    anything near duplicate similarity.

67. **W2.6 LOCAL RECALIBRATION, THREE MODELS SIDE BY SIDE -- PED TUMOUR
    CORE IS UNRESTORABLE FOR ALL THREE; nnU-Net NEEDS LARGER LOCAL SETS AT
    α 0.05 (2026-11-24, MasterPlan W2.6).** COUNTERFACTUAL, never external
    validation. The nnU-Net sweep was first run with note 62
    (`results/local_recalibration_nnunet/`, 2026-11-23) but only its floor
    was quoted. Re-run today with note 62's command at `b1f5873`:
    `summary.csv`, `floors.csv` and `splits.csv.gz` reproduce byte-identically
    (only `run_meta.json`'s SHA and timestamp move). Protocol unchanged
    (`preregistration_conformal.md` Amendment 1: WT/TC, α {0.05, 0.10,
    0.20}, k {5, 10, 15, 20, 30, half}, 1,000 splits, seed 42). This note
    adds the cross-model comparison against the in-house sweep
    (`results/local_recalibration/`). It is a replication on a third model,
    not a new registered test. Split sequences pair across models (fresh
    generator per (model, cohort), same seed).

    **Smallest local calibration set that can work (`min_feasible_k`):**

    | cohort · region · α | baseline_unet3d | neurovision | nnU-Net |
    |---|---|---|---|
    | test · TC · 0.05 | 23 | 27 | 38 |
    | SSA · WT · 0.05 | 20 | 22 | 30 |
    | SSA · TC · 0.05 | 28 | 39 | never |
    | SSA · TC · 0.10 | 11 | 13 | 19 |
    | PED · TC · every α | never | never | never |

    (all other cells: within one case across models.)

    **Verdicts at k = half the cohort:** nnU-Net is RESTORED in 14 of 18
    cells, NOT_RESTORED in 2 (SSA WT α 0.05: P(violation) 0.54; SSA TC α 0.05:
    feasible in 10% of splits, P(violation) 1.00) and INFEASIBLE in 3 (PED TC,
    every α). `neurovision`: 14 RESTORED, 1 NOT_RESTORED (SSA TC α 0.05), 3
    INFEASIBLE. Baseline: 16 RESTORED, 1 NOT_RESTORED, 2 INFEASIBLE (it alone
    is feasible at PED TC α 0.20, not restored).

    **Reading.** (i) The PED tumour-core failure is a property of the label
    definition, not the model: three different architectures, none has a
    threshold that brings its own PED TC risk under even α 0.20 (nnU-Net
    floor R̂(τ_min) 0.486, note 62). This turns C30's floor argument into a
    measured result. (ii) The stronger model is *harder* to recalibrate
    locally at α 0.05 (more local cases needed in 4 cells, never fewer). Why
    is not measured here; the feasibility floor depends on the cohort's
    smallest achievable risk and on how many cases sit at it, not on mean
    Dice.
    A stronger model shrinks the shifted damage (C30) but does not make local
    repair cheaper. Exploratory reading of a descriptive table; no test.

68. **W2.6 nnU-Net PROBABILITY EXPORT AND END-TO-END ERROR BUDGET -- THE
    nnU-Net PIPELINE DELIVERS MORE USABLE MASKS AND FAILS SILENTLY LESS, BUT
    PED STAYS BROKEN (2026-11-24, MasterPlan W2.6).** Descriptive, not
    registered.

    **Export.** Kaggle `neurovision-w26-nnunet-probs` (`ca6c9db`, 2.06 T4-h,
    gpu_ledger): Gate A nnU-Net, `checkpoint_final.pth`, mirroring TTA on,
    `--save_probabilities`, converted to fp16 region logits in the standard
    eval-dir format for val / test / SSA / PED (187 / 189 / 60 / 99 files,
    9.7 GiB, now at `outputs/nnunet_gatea_probs/eval_{val,test,ssa,ped}/`
    (moved from the kernel download dir after the error-budget run, whose
    config records the old path; small files mirrored under
    `results/nnunet_gatea_probs/`). Label check:
    thresholding the stored logits reproduces nnU-Net's own labels (max
    mismatch 7e-7). Bridge: per-case Dice identical to note 62's tables on all
    four splits (mean |Δ| 0.00000 on ET, TC, WT). Prediction-call rate 9.1
    s/case; whole evaluation 14.3 s/case (feeds severity-ladder Amendment 3).

    **Error budget** (`scripts/error_budget.py`, protocol unchanged; command
    and config in `results/error_budget_nnunet/error_budget_config.yaml`).
    The nnU-Net pipeline is: nnU-Net mask (deployed post-processing, same as
    note 62) → gate with **nnU-Net's own conformal fit** (note 62, α 0.10) and
    **SegQC and its predicted-Dice thresholds transferred unchanged** from the
    deployed `neurovision` pipeline (the QC model was trained on
    `neurovision` val masks only; it has never seen an nnU-Net mask). Signals
    `[input_qc, predicted_dice]`, as in note 47 (the `intended_use` variant
    refuses every PED case by construction:
    `results/error_budget_nnunet_intended_use/`). Usable = WT and TC Dice ≥ 0.7.

    | cohort | model | accepted | usable | delivered usable [95% CI] | silent failure |
    |---|---|---|---|---|---|
    | test (189) | neurovision | 0.894 | 0.937 | 0.852 [0.799, 0.899] | 0.042 (8) |
    | | nnU-Net | 0.915 | 0.963 | **0.889** [0.841, 0.931] | **0.026** (5) |
    | SSA (60) | neurovision | 0.967 | 0.800 | 0.783 [0.667, 0.883] | 0.183 (11) |
    | | nnU-Net | 0.983 | 0.867 | **0.867** [0.783, 0.950] | **0.117** (7) |
    | PED (99) | neurovision | 0.737 | 0.273 | 0.242 [0.162, 0.333] | 0.495 (49) |
    | | nnU-Net | 0.697 | 0.323 | **0.293** [0.202, 0.384] | **0.404** (40) |

    Paired case bootstrap (10,000, seed 42), nnU-Net − neurovision, no
    multiplicity correction: silent failure test −0.016 [−0.048, +0.016], SSA
    **−0.067 [−0.133, −0.017]**, PED −0.091 [−0.202, +0.030]; correct accept
    test +0.037 [−0.016, +0.090], SSA **+0.083 [+0.017, +0.167]**, PED +0.051
    [−0.010, +0.121].

    **Reading.** Same direction as C30: the stronger model shrinks the damage
    where the label definition is shared (SSA is the one cohort where the
    paired CI excludes 0). On PED four in ten studies still pass the gate with
    an unusable mask under nnU-Net -- the gate (transferred SegQC) does not
    rescue the label-definition failure for either model. Caveats: SegQC is
    transferred, not retrained on nnU-Net masks, so the gate is weaker for
    nnU-Net than it could be (over-refusal 14 on test); descriptive,
    exploratory, one seed of each model.

    **Volume endpoint row (W2.5 on nnU-Net).** `scripts/volume_endpoint.py`
    with the four nnU-Net eval dirs appended to
    `analysis.volume_endpoint.eval_dirs` (existing rows reproduce; replayed
    Dice matched `per_case_metrics.csv` within 1e-3 on every case).
    Volume-usable (WT and ET within 25%) test / SSA / PED: nnU-Net **0.815 /
    0.550 / 0.455** vs `neurovision` 0.804 / 0.533 / 0.414 vs baseline 0.783 /
    0.583 / 0.465; both-usable 0.804 / 0.500 / 0.162. Under the volume
    definition the three models are nearly indistinguishable: the volume
    endpoint is ET-driven and limited by the task, not by the model.
    `results/volume_endpoint/nnunet_gatea_*`.

69. **W2.1 CONFORMAL v2 -- CRC AND RCPS, THREE MODELS, THREE REGIONS, WITH
    THE MASK COST. THE BOUND HOLDS IN DISTRIBUTION EXCEPT WHERE THE MODEL'S
    MISS FLOOR SITS ABOVE α; UNDER SHIFT ALL THREE MODELS VIOLATE THE SAME
    7 OF 12 WT/TC CELLS ONCE α 0.20 BINDS -- nnU-Net's "5 OF 12" (NOTE 62)
    WAS A GRID-CEILING ARTEFACT (2026-11-24, MasterPlan W2.1).** Registered:
    `preregistrations/preregistration_conformal_v2.md` (Zenodo DOI
    10.5281/zenodo.24491280), analysis family 1 of 6.

    **Runs.** (1) `scripts/conformal_v2.py device=cpu` at `1e73428`, exit 0,
    2.8 CPU-h: `neurovision`, `baseline_unet3d` from saved logits (extended
    grid, 73 points), nnU-Net from note 62's saved curves (v1 grid, WT/TC,
    raw mask). `results/conformal_v2/`. (2) The protocol's "reported when
    W2.6 exists" step: same script, nnU-Net only, from the W2.6 fp16 region
    logits (note 68), 1.2 CPU-h, CLI overrides
    `~analysis.conformal_v2.models '+analysis.conformal_v2.models={nnunet_gatea:{eval_dirs:{val:outputs/nnunet_gatea_probs/eval_val,...}}}' analysis.conformal_v2.out_dir=outputs/conformal_v2_nnunet`.
    `results/conformal_v2_nnunet/`. **The nnU-Net rows below come from run
    (2); run (1)'s nnU-Net rows are superseded.**

    **Checks.** Additivity (registered): v2 curves restricted to the v1 grid
    reproduce v1's fits and realised risks, 48/48 comparisons exact
    (`additivity.json`). nnU-Net bridge (not registered, added): W2.6 curves
    restricted to the v1 grid vs note 62's curves, all four splits, WT and TC:
    mean-curve max |Δ| ≤ 1.8e-5 (per-case max 2.2e-3, fp16 rounding); every
    v1-grid τ̂ and every WT/TC α 0.05/0.10 re-split summary is identical
    between runs (1) and (2).

    **V1 -- in distribution, 1,000 re-splits of the pooled 376 cases (54
    cells).** 50 hold, **4 FAIL**:

    | model | cell | rule | value | limit | feasible draws |
    |---|---|---|---|---|---|
    | neurovision | ET α 0.05 CRC | mean realised | 0.0538 | 0.0508 | 616 |
    | neurovision | ET α 0.05 RCPS | P(realised > α) | 0.679 | 0.179 | 140 |
    | nnU-Net | ET α 0.05 RCPS | P(realised > α) | 0.301 | 0.153 | 302 |
    | baseline_unet3d | TC α 0.10 RCPS | P(realised > α) | 0.124 | 0.121 | 1000 |

    Investigation (exploratory, after the run; script in the session
    scratchpad, numbers reproducible from `results/conformal_v2/curves/`):
    - *ET α 0.05 (3 FAILS).* The ET miss rate at the lowest grid τ (1e-4)
      is 0.058 on val for `neurovision` (0.051 nnU-Net): enhancing-tumour
      voxels the model gives p < 1e-4. α 0.05 is at or below the floor, so
      many halvings are infeasible, and the feasible ones are selected for an
      easy calibration half (floor 0.038 vs 0.050 in infeasible draws), which
      in a fixed pool leaves a hard evaluation half (0.047 vs 0.036).
      Counting every draw, with infeasible draws falling back to the lowest
      τ, mean realised risk is 0.047 (CRC) / 0.043 (RCPS) ≤ 0.05. The CRC
      theorem assumes the most conservative setting has loss ≤ α; here it
      does not. Read: an assumption alarm at the floor, not an
      implementation fault. `baseline_unet3d`, whose ET floor is 0.029, holds
      all six ET cells.
    - *baseline TC α 0.10 RCPS (0.124 vs 0.121).* The re-split endpoint is the
      empirical risk of the other half of a fixed pool, which is negatively
      tied to the calibration half and noisier than the population risk the
      RCPS theorem bounds. Same thresholds, evaluation half replaced by an
      independent bootstrap draw from the pool: P(exceed) 0.097; pooled
      (population) risk at the fitted τ̂ > α: 0.055. RCPS's α 0.10 cells sit
      at 0.107–0.124 on all three models, so this is the endpoint's
      tightness, not one bad cell. The registered verdict stays FAILS.

    **V2 -- frozen val τ̂ on test (189), SSA (60), PED (99).** Test: realised
    risk 0.59–1.00× α (CRC) and 0.32–0.87× α (RCPS), 25 feasible cells each;
    one CRC point estimate above α (`baseline_unet3d` TC α 0.20: 0.2007, CI
    0.174–0.229, inconclusive by the CI rule). Shifted cells VIOLATED
    (CI lower bound > α):

    | | CRC WT+TC (of 12) | CRC all regions | RCPS WT+TC | RCPS all regions |
    |---|---|---|---|---|
    | neurovision | 7 | 11 / 16 | 5 | 8 / 16 |
    | baseline_unet3d | 7 | 13 / 18 | 4 | 9 / 18 |
    | nnU-Net | **7** | 11 / 16 | 5 | 9 / 16 |

    (ET α 0.05 infeasible for `neurovision` and nnU-Net, so 16 cells.)
    Mean excess of realised risk over α in shifted WT/TC cells, CRC:
    neurovision 0.162, nnU-Net 0.146, baseline 0.147.
    **nnU-Net's v1 "5 of 12" (C30) was a grid artefact:** at α 0.20 v1's τ̂
    sat on the 0.95 ceiling; on the extended grid it binds at 0.995 and SSA
    TC (0.283) and SSA WT (0.238) α 0.20 become VIOLATED. Once α 0.20 binds,
    all three models violate the same count. What still separates them is
    magnitude, cell by cell (nnU-Net lower on PED WT and PED TC α 0.20,
    higher on SSA WT), not the count.

    **Predictions (registered, directional):**
    1. V1 holds everywhere -- **not met** (4/54 FAIL, above).
    2. τ̂_RCPS ≤ τ̂_CRC in every cell, larger mask cost -- **met**: 25/25
       fits; where τ̂ differs (66 applied cells) the RCPS mask is larger and
       less precise in 66/66; its Dice is lower in only 35/66 (the CRC mask at
       α 0.20 under-segments, so the larger RCPS mask can score higher).
    3. α 0.20 binds below the new ceiling for WT and TC, all models --
       **met** (0.96–0.995; none at 0.9999).
    4. PED TC VIOLATED at every α, every model, both guarantees; RCPS no
       more shifted violations than CRC -- **met** (18/18; RCPS fewer on every
       model).
    5. Post-processing moves in-distribution risk by < 0.01 -- **not met in
       1 of 50 test cells**: `neurovision` TC α 0.20 CRC −0.011 (RCPS
       −0.009); every other |Δ| ≤ 0.005. Direction: post-processing *lowers*
       the miss rate (nesting enforcement adds ET voxels to TC).
    6. ET feasible in distribution at α ≥ 0.10, all models -- **met**.

    **Mask cost (test, all models).** Median volume ratio |M|/|G|: CRC 1.08–1.38
    at α 0.05, 0.97–1.09 at α 0.10, 0.88–0.92 at α 0.20; RCPS 1.16–1.50 /
    1.00–1.30 / 0.88–0.93. Mean Dice of the guaranteed mask 0.70–0.94. C15's
    reading stands and extends to RCPS at α 0.20; at α 0.10 RCPS costs
    volume (up to 1.30×).

    **Reading.** The guarantee is a theorem and behaves like one in
    distribution, with two honest limits: it cannot promise a miss rate below
    the model's own miss floor (ET α 0.05), and the high-probability version
    is tight against a fixed-pool re-split. Under shift, the stronger model
    does **not** violate fewer cells; earlier wording that it did rests on
    the v1 ceiling. C14 and C30 are amended.

70. **W2.3 CASE-LEVEL FAILURE DETECTION -- NO SIGNAL WINS EVERYWHERE: THE
    BEST DETECTOR CHANGES WITH THE COHORT. ON PED, SegQC AND ENSEMBLE
    DISAGREEMENT BEAT ENTROPY (HOLM-SIGNIFICANT); THE OOD SCORE IS WORSE
    THAN ENTROPY IN THREE CELLS; EVERYTHING ELSE IS UNRESOLVED (2026-11-24,
    MasterPlan W2.3).** Registered: `preregistrations/preregistration_failure_detection.md`
    (Zenodo DOI 10.5281/zenodo.24491280), analysis family 3 of 6.

    **Run.** `scripts/failure_detection.py device=cpu` at `0ff76eb`, exit 0,
    16 min (replays of the three `neurovision` members on 348 cases).
    `results/failure_detection/`. All 6 (cohort, target) cells estimable.
    Empty-foreground cases ranked +∞ for ENT / ENS-ENT: 0 test, 1 SSA, 1 PED.
    Hand check: test AUROCs (ENT 0.9058, ENS-PD 0.9567, ENS-ENT 0.9350) and
    PED ENS-PD (0.7876) recomputed from `signals_*.csv` and
    `results/error_budget/per_case_*.csv` with scipy, identical.

    **AUROC per signal** (higher = better detector of the unusable mask):

    | cohort (n, unusable T-Dice / T-Vol) | target | ENT | QC | ENS-PD | ENS-ENT | OOD |
    |---|---|---|---|---|---|---|
    | test (189, 12 / 37) | T-Dice | 0.906 | 0.917 | **0.957** | 0.935 | 0.565 |
    | | T-Vol | 0.748 | 0.735 | **0.798** | 0.782 | 0.659 |
    | SSA (60, 12 / 28) | T-Dice | **0.922** | 0.722 | 0.721 | 0.880 | 0.589 |
    | | T-Vol | **0.762** | 0.578 | 0.642 | 0.758 | 0.553 |
    | PED (99, 72 / 58) | T-Dice | 0.589 | **0.833** | 0.788 | 0.678 | 0.600 |
    | | T-Vol | 0.801 | 0.703 | 0.797 | **0.831** | 0.566 |

    AURC beside oracle and random: `results/failure_detection/metrics.csv`.

    **Family (24 contrasts vs ENT, one Holm, α 0.05):** **BETTER 3** -- PED
    T-Dice: QC +0.244 [0.125, 0.371], ENS-PD +0.199 [0.099, 0.306], ENS-ENT
    +0.090 [0.035, 0.149] (p_holm 0.034). **WORSE 3** -- OOD on test T-Dice
    −0.341, SSA T-Dice −0.333, PED T-Vol −0.235. **INCONCLUSIVE 18.** Two
    of these are large and unresolved, not "equal": SSA T-Dice QC −0.200
    (p_holm 0.12) and ENS-PD −0.201 (p_holm 0.11).

    **Does the ensemble add information?** ENS-ENT re-expresses entropy
    (Spearman with ENT 0.96 / 0.94 / 0.85 on test / SSA / PED). ENS-PD is a
    different signal (0.63 / 0.51 / 0.66).

    **Predictions (registered, directional):**
    1. Test T-Dice, ENS-PD ≥ ENT -- **met in direction** (+0.051), **not
       resolved** (CI −0.004 to 0.108).
    2. OOD worst in distribution, not better than ENT on SSA -- **met**
       (lowest AUROC on both test targets; WORSE on SSA T-Dice).
    3. Every signal lower on PED than on test (T-Dice) -- **not met**: 4 of
       5; OOD is 0.600 on PED vs 0.565 on test (both near chance).

    **Reading.** The ranking does not survive the shift: best on test is
    ensemble disagreement, on SSA plain entropy, on PED the trained QC model.
    Where the label definition changes (PED), entropy is near chance (0.59)
    -- the model is confidently wrong -- and the signals that look at the
    mask's shape (QC's predicted Dice, member disagreement) see it. On SSA
    the opposite tendency (QC and ENS-PD −0.20 vs entropy) is not resolved at
    n = 60. The OOD score is a cohort detector, not a mask detector (as
    note 56 said; now Holm-significant in three cells). For the gate (W2.4):
    no single signal can be recommended for every cohort; Gate C (note 52)
    is not re-tested here, its per-region result stands beside this.
    Caveats: one model (`neurovision`); the three members share a recipe, so
    ENS-PD is a narrow ensemble; SegQC was trained on val masks of this same
    model; descriptive AURC is outside the family.

    **Correction (2026-12-01):** PED plain-entropy T-Dice AUROC is 0.588
    (file value 0.588477), not 0.589 as printed in the table above.

71. **W3.2 SEVERITY LADDER -- REALISED RISK RISES WITH SEVERITY FOR BIAS,
    GAMMA, RICIAN AND MOTION (GRADED), NOT FOR THICK SLICES: THERE THE MODELS
    OVER-SEGMENT AND THE MISS-RATE BOUND SEES NOTHING. BIAS DOES THE MOST
    DAMAGE; THE GATE REFUSES LITTLE MORE WHILE SILENT FAILURE CLIMBS
    (2026-11-24, MasterPlan W3.2).** Registered:
    `preregistrations/preregistration_severity_ladder.md` (Zenodo DOI
    10.5281/zenodo.24491280; Amendments 1–3 before any corrupted number),
    analysis family 5 of 6.

    **Run.** GPU: `neurovision-w32-main-inhouse` (7.31 GPU-h) +
    `neurovision-w32-main-nnunet-s1` (9.26 GPU-h) at `1e73428`, 42/42 shards,
    189 cases each, all three bridges PASS (gpu_ledger.md). Design after cuts
    1+2: levels 0, 2, 3, 4; `baseline_unet3d` not run on `bias` / `gamma`.
    Analysis: `scripts/severity_ladder_analysis.py` at `037e95e`, CPU, 13 s,
    nothing fitted (v1 CRC τ̂ frozen from each model's `fit.json`; deployed
    gate thresholds; P1.4 OOD model and cuts). Outputs
    `results/severity_ladder_analysis/` (`primary.csv`, `kind_verdicts.csv`,
    `secondary.csv`, `descriptive.csv`, `run_meta.json` with input hashes).
    **Bridge (prediction 6): met.** Level-0 realised risk reproduces the
    published clean test values for all three models, 6 cells each, to ≤ 3e-5
    (e.g. `neurovision` WT α 0.10: 0.082886 vs 0.082887).

    **Primary family (26 cells, one Holm, α 0.10 τ̂):** 18 GRADED, 8 NOT
    GRADED. Mean per-case miss rate, level 0 → level 4, with the 95% CI of
    the difference:

    | kind | `neurovision` WT / TC | nnU-Net WT / TC | `baseline_unet3d` WT / TC | kind verdict |
    |---|---|---|---|---|
    | bias | +0.148 [0.117, 0.179] / +0.149 [0.115, 0.184] | +0.131 / +0.115 | not run | GRADED on 2 measured models |
    | gamma | +0.028 [0.021, 0.035] / +0.021 [0.011, 0.031] | +0.018 / +0.015 | not run | GRADED on 2 measured models |
    | rician | +0.057 / +0.019 | +0.009 / +0.003 (NOT GRADED) | +0.039 / +0.017 | GRADED (WT) |
    | motion | +0.005 [0.001, 0.010] / +0.007 (NOT GRADED) | +0.017 / +0.019 | +0.005 / +0.009 | GRADED (WT) |
    | thick_slice | −0.018 / −0.002 | −0.008 / +0.003 | −0.019 / −0.006 | NOT GRADED (falls) |

    **Thick slices -- checked, not a bug.** WT Dice falls with slab thickness
    (`neurovision` 0.932 → 0.870, nnU-Net 0.942 → 0.899, baseline 0.928 →
    0.852) while the median predicted/true WT volume rises to 1.09–1.14 at
    7 mm: the blurred input is over-segmented. The conformal loss counts only
    missed tumour voxels, so a bloated mask lowers it. The bound is blind to
    over-segmentation by construction.

    **Secondary family (16 pairs, one Holm): FLATTER 3.** nnU-Net flatter
    than `neurovision` on rician WT (−0.011 per level [−0.013, −0.009]) and
    TC (−0.004), and gamma WT (−0.002). nnU-Net is significantly **steeper**
    on motion (WT +0.003, TC +0.003) and thick-slice WT (+0.003, where
    "steeper" means falling less). `neurovision` is never flatter than the
    matched U-Net; on rician WT it is steeper (+0.004 [0.003, 0.005]).

    **Descriptive (gate transferred, not refitted, for the two non-deployed
    models).** At level 4 of `bias`: refusal 4.2% → 11.6% and silent failure
    4.2% → **37.6%** (`neurovision`); nnU-Net refusal 8.5% → 19.0%, silent
    2.6% → 29.6%. Elsewhere refusal moves ≤ 4 points while silent failure
    rises to 6–11% (thick-slice, rician, motion). The OOD flag rate (input
    statistics, identical across models) reaches 93% (bias) and 78% (gamma)
    at level 4 but stays at or below its clean 9.5% for rician and motion
    and reaches only 10% for thick slices.

    **Predictions (registered, directional):**
    1. Risk rises for thick_slice, rician, motion, every model -- **not
       met**: rician and motion GRADED on WT for all three; thick-slice
       falls.
    2. Bias and gamma move risk least -- **not met, reversed**: bias moves
       it most (+0.12 to +0.15).
    3. nnU-Net flattest, baseline steepest -- **not met**: mixed (3 of 16
       FLATTER, 3 significantly steeper); `neurovision` never flatter than
       the baseline.
    4. Refusal rises but silent failure rises too -- **met**, strongly under
       bias.
    5. OOD flag rate rises more for rician/thick-slice than bias/gamma --
       **not met, reversed**.
    6. Level 0 reproduces clean -- **met**.

    **Reading.** "Graded" is earned per kind for bias, gamma, rician and
    motion, with bias and gamma on two models only; it is not earned for
    thick slices, where the failure is over-segmentation the miss-rate bound
    cannot see. The z-score did not absorb a smooth bias field: it is the
    most damaging corruption here, and the only one the OOD score sees well.
    "A stronger model shrinks the damage" holds for rician noise and gamma
    WT only; under motion nnU-Net degrades faster. The gate's pattern from
    note 47 / C21 reproduces on a controlled axis: it sees some bad masks,
    and lets most of the new ones through. Caveats: four levels (level 1 cut);
    synthetic corruptions on preprocessed volumes, not real acquisitions;
    thick-slice inputs are resampled back to 1 mm, so the real front end's
    anisotropy check never fires here (curated input-QC stand-in); the gate
    and SegQC are transferred, not refitted, for nnU-Net and the baseline;
    the miss rate is a false-negative loss only.

72. **W2.4 RISK-TARGETED GATE (LEARN-THEN-TEST) -- HOLDS ON EVERY TEST CELL,
    VIOLATED ON EVERY PED CELL, UNRESOLVED ON SSA; THE DEPLOYED GATE STAYS
    (E3: NEITHER NEW GATE MATCHES ITS TEST SELECTIVE RISK) (2026-11-25,
    MasterPlan W2.4).** Registered: `preregistrations/preregistration_risk_gate.md`
    (Zenodo DOI 10.5281/zenodo.24498229, release `w2.4-prereg` at `af35bf8`,
    written before any validation ENT / ENS-PD value existed), analysis
    family 4 of 6.

    **Run.** Inputs: validation logits for `neurovision` seed 43 and
    heavy-aug generated for this run (`results/eval_val_neurovision_{seed43,heavy_aug}/`,
    both EXIT 0, 187/187; heavy-aug val dice_mean 0.8945 vs its training
    best 0.8938). `scripts/risk_gate.py` at `5635add`, CPU, 9 min 44 s,
    EXIT 0. Outputs `results/risk_gate/` (`fits.csv`, `ltt_steps.csv`,
    `cells.csv`, `deployed.csv`, `run_summary.json`, signal tables). Base
    rates on validation match the protocol (18 / 187 unusable for
    `neurovision`, 16 / 187 for nnU-Net). Three test-time ENT scores were
    NaN (no predicted foreground: `neurovision` SSA 1, PED 1; nnU-Net SSA 1)
    and became +∞ (always refused) as registered. Hand check: NV-ENT β 0.05
    at c 0.60, n 113, k 2: P(Bin(113, 0.05) ≤ 2) = 0.0744, as logged.

    **E1 -- calibration (fixed-sequence LTT, δ 0.1):**

    | pipeline | β 0.05: target coverage, λ̂, calib risk | β 0.10 |
    |---|---|---|
    | NV-ENT | 0.60, 0.1001, 2/113 | 0.95, 0.2477, 12/178 |
    | NV-ENSPD | 0.85, 0.0858, 3/159 | 0.95, 0.2430, 10/178 |
    | NN-ENT | **infeasible** (3 unusable among the 94 lowest-entropy cases, p 0.30) | 0.95, 0.0976, 11/178 |

    At β 0.10 every pipeline stops at c 0.95; c 1.00 (accept everything,
    base rate 18/187 = 0.096) is not rejected (p 0.49).

    **E2 -- frozen application (15 cells; 3 NN-ENT β 0.05 cells infeasible).**
    Selective risk = unusable among accepted, 95% Clopper–Pearson:

    | pipeline, β | test: cov, risk [CI] | SSA | PED |
    |---|---|---|---|
    | NV-ENT 0.05 | 0.58, 0/109 [0, 0.033] **holds** | 0.10, 0/6 [0, 0.46] inconclusive | 0.29, 18/29 = 0.62 [0.42, 0.79] **VIOLATED** |
    | NV-ENT 0.10 | 0.97, 10/183 = 0.055 [0.027, 0.098] **holds** | 0.88, 6/53 = 0.113 [0.043, 0.230] inconclusive | 0.81, 55/80 = 0.69 **VIOLATED** |
    | NV-ENSPD 0.05 | 0.85, 2/160 = 0.013 [0.002, 0.044] **holds** | 0.55, 3/33 = 0.091 [0.019, 0.243] inconclusive | 0.49, 27/49 = 0.55 **VIOLATED** |
    | NV-ENSPD 0.10 | 0.98, 9/185 = 0.049 [0.022, 0.090] **holds** | 0.93, 9/56 = 0.161 [0.076, 0.283] inconclusive | 0.74, 46/73 = 0.63 **VIOLATED** |
    | NN-ENT 0.10 | 0.95, 4/180 = 0.022 [0.006, 0.056] **holds** | 0.75, 2/45 = 0.044 [0.005, 0.151] inconclusive | 0.76, 51/75 = 0.68 **VIOLATED** |

    5 hold (all test), 5 inconclusive (all SSA), 5 VIOLATED (all PED).

    **Deployed gate, scored the same way (descriptive).** `neurovision`:
    test coverage 0.894, risk 8/169 = 0.047 [0.021, 0.091]; SSA 0.967,
    11/58 = 0.190 [0.099, 0.314]; PED 0.737, 49/73 = 0.67. nnU-Net (gate
    transferred): test 0.915, 5/173 = 0.029; SSA 0.983, 7/59 = 0.119; PED
    0.697, 40/69 = 0.58.

    **E3 -- deployment rule (β 0.10, BraTS test): the deployed gate stays.**
    Both new gates have higher coverage (NV-ENT 0.968, NV-ENSPD 0.979 vs
    0.894), but neither has selective risk ≤ the deployed gate's 0.0473
    (NV-ENT 0.0546, NV-ENSPD 0.0486, one more unusable mask among 16 more
    accepted cases). The rule is registered as written and applied once; no
    `app/` change.

    **Predictions (registered, directional):**
    1. No test cell VIOLATED -- **met** (5/5 hold).
    2. Every feasible PED cell VIOLATED -- **met** (5/5).
    3. SSA point estimate > β in every feasible cell -- **not met** (3 of 5;
       NV-ENT β 0.05 accepts 6 cases, 0 unusable; NN-ENT β 0.10 is 0.044).
    4. NV-ENSPD has higher calibration target coverage than NV-ENT at equal
       β -- **partly met**: β 0.05 0.85 vs 0.60; β 0.10 tied at 0.95 (both
       one grid step below accept-all).
    5. β 0.10 feasible for all three; β 0.05 feasible for NV-ENSPD --
       **met** (β 0.05 also feasible for NV-ENT, infeasible for NN-ENT).

    **Reading.** The LTT bound behaves as the conformal bound did (C14,
    C34): it holds in distribution and fails where the label definition
    changes. PED risk sits at 0.55–0.69 whatever the threshold, because
    paediatric masks are judged against a target the models were not trained
    to; tightening β to 0.05 cuts how many PED masks are accepted (29–49 of
    99) but not the fraction of them that are unusable. On SSA no cell
    resolves (60 cases; violation is resolvable only above ≈ 0.2), though
    the deployed gate's SSA risk at β 0.05 is VIOLATED (CI lower 0.099) and
    every LTT gate's SSA point estimate is lower than the deployed 0.190.
    In distribution the guarantee costs coverage: at β 0.05 NV-ENT refuses
    42% of test cases (over-refusal 36%), NV-ENSPD 15%. nnU-Net's entropy
    cannot certify β 0.05 because 3 of its 16 unusable validation masks are
    among its most confident half. Caveats: the guarantee is over the
    calibration score sample (validity note in the protocol); selective risk
    uses T-Dice only; the deployed gate's numbers are descriptive and include
    input QC and the conformal band, which the LTT gates do not use.

73. **W2.6 nnU-NET FAILURE-DETECTION ROW (EXPLORATORY, NOT REGISTERED) --
    SAME PATTERN AS `neurovision`: ENTROPY WINS ON SSA, TRANSFERRED SegQC
    WINS ON PED, TEST UNRESOLVED (2026-11-25, MasterPlan W2.6).** W2.3
    (note 70) registered `neurovision` only and said nnU-Net enters through
    W2.6 with entropy and SegQC *transferred, stated as such*. This row is
    computed after note 70's results were known, so it is exploratory: no
    Holm, no verdicts.

    **Method.** T-Dice target (unusable ⇔ `dice_WT` or `dice_TC` < 0.7;
    asserted equal to the error-budget `usable` column). ENT = nnU-Net mean
    foreground entropy (`results/risk_gate/signals_nn_*.csv`, NaN → +∞ as in
    W2.3). QC = −min(`predicted_dice_WT`, `predicted_dice_TC`) of the
    `neurovision`-trained SegQC applied to nnU-Net masks
    (`results/error_budget_nnunet/per_case_*.csv`). Rank AUROC (ties ½);
    paired case bootstrap of AUROC(QC) − AUROC(ENT), 10 000 draws, seed 42.
    Ad-hoc computation, script and table in
    `results/failure_detection_nnunet_exploratory/` (`compute_script.txt`,
    `auroc.csv`). **Bridge:** the same code on `neurovision` reproduces
    note 70's six T-Dice AUROCs to 4 decimals (test 0.9058 / 0.9171, SSA
    0.9219 / 0.7222, PED 0.5885 / 0.8328).

    | cohort | n (unusable) | AUROC ENT | AUROC QC (transferred) | QC − ENT [95% CI] |
    |---|---|---|---|---|
    | test | 189 (7) | 0.866 | 0.768 | −0.098 [−0.372, 0.177] |
    | SSA | 60 (8) | 0.894 | 0.514 | −0.380 [−0.669, −0.099] |
    | PED | 99 (67) | 0.522 | 0.789 | +0.267 [+0.103, +0.424] |

    **Reading.** The ordering found for `neurovision` reproduces on nnU-Net:
    entropy ranks bad masks well on SSA and at chance on PED, where the bad
    masks come from a label-definition change the model is confident about;
    SegQC, which learnt what a bad mask looks like, does the reverse. The
    transferred SegQC is at chance on nnU-Net's SSA masks (0.51), worse than
    on `neurovision`'s (0.72), as expected of a model trained on another
    model's errors. Test is unresolved with 7 unusable cases. Exploratory,
    one model, transferred QC; not a registered result.

74. **W3.5 THE COST OF LOCAL RECALIBRATION (DESCRIPTIVE / EXPLORATORY) --
    A SITE NEEDS ~5 / 15 / 25–50 LABELLED CASES FOR α 0.20 / 0.10 / 0.05
    UNDER CRC AND ABOUT TWICE THAT UNDER RCPS; THE LOW-α MASKS IT BUYS ARE
    HEAVILY INFLATED; PED TUMOUR CORE AND ET CANNOT BE RESTORED AT ANY k
    (2026-11-25, MasterPlan W3.5).** Protocol
    `protocols/recalibration_cost_protocol.md` (`6e73782`, written before
    any RCPS number; labelled descriptive, not a confirmatory family).
    Counterfactual: what a new site would need, never external validation.

    **Run.** `scripts/recalibration_cost.py` at `c763243` on the tracked
    conformal v2 curves (no inference), 3 models × {test, SSA, PED} ×
    {WT, TC, ET} × α {0.05, 0.10, 0.20} × {CRC, RCPS (WSR, δ 0.1)} × k grid
    {5…50, half}, 1,000 seeded splits per (cell, k), the same splits for
    both methods; 1,404,000 fits, ~10 min CPU, EXIT 0. Outputs
    `results/recalibration_cost/` (`k_needed.csv`, `splits_summary.csv`,
    `cost_table.md`, `run_meta.json`). **A first run was discarded:** my
    config put nnU-Net on the v1 threshold grid, but its W2.6 curves are on
    the 73-point extended grid, and the frozen-row join did not key on grid
    (duplicate nnU-Net rows). Config fixed (`6823918`), join fixed and
    tested (`c763243`), full re-run; the `neurovision` and baseline rows
    did not change. **Control:** CRC at k = half RESTORED on BraTS test for
    WT and TC at every α, all three models. **Bridge to C24:** `neurovision`
    SSA WT α 0.10 CRC k = 10: feasible in 85.1% of splits, held-out risk
    0.0267 (v1, C24: 82.7%, 0.0261).

    **k needed** (smallest grid k with RESTORED and ≥ 90% of splits
    feasible), SSA / PED:

    | region, α | CRC: `neurovision` / baseline / nnU-Net | RCPS: same order |
    |---|---|---|
    | WT 0.20 | SSA 5 / 5 / 5 · PED 5 / 5 / 5 | SSA 15 / 15 / 20 · PED 20 / 15 / 15 |
    | WT 0.10 | SSA 15 / 15 / 20 · PED 15 / 15 / 15 | SSA 30 / 30 / 50 · PED 40 / 30 / 40 |
    | WT 0.05 | SSA 30 / 25 / 40 · PED 40 / 25 / 40 | not restorable on the grid (all) |
    | TC 0.20 | SSA 10 / 5 / 15 | SSA 20 / 20 / 30 |
    | TC 0.10 | SSA 25 / 20 / 40 | SSA 50 / 40 / — |
    | TC 0.05 | SSA 50 / 40 / — | — |
    | ET (SSA) | α 0.20: 25 / 10 / 20; α 0.10 baseline 30 only | α 0.20 baseline 25 only |
    | PED TC, PED ET | not restorable, any model, any method, any α | |

    **Annotator time** (1 h per case for manual BraTS sub-region
    segmentation, Lotan et al., AJNR 2022, verified verbatim): the table's k
    in hours — 5–50 h per site; with a model pre-annotation corrected
    instead of drawn (2.21× faster, Shirokikh et al. 2019, a different task,
    sensitivity only) 2–23 h. Literature rate × k, not measured.

    **Mask cost** (median over restorable SSA/PED cells, held-out, at k
    needed; frozen v2 threshold beside it):

    | | Dice recal / frozen | volume ratio recal |
    |---|---|---|
    | CRC α 0.05 | 0.63 / 0.89 | 2.20 |
    | CRC α 0.10 | 0.83 / 0.91 | 1.35 |
    | CRC α 0.20 | 0.86 / 0.86 | 1.10 |
    | RCPS α 0.10 | 0.67 / 0.91 | 1.99 |
    | RCPS α 0.20 | 0.85 / 0.88 | 1.22 |

    **Reading.** Restoring the bound is cheap in labels at α 0.20 (five
    cases, a working day of annotation) and costs nothing in mask quality
    there. At α 0.10 it costs 15–25 cases and the mask grows by a third; at
    α 0.05 it costs 25–50 cases and the restored mask is about twice the
    tumour's size (Dice 0.63): the guarantee is bought by over-segmenting.
    RCPS's high-probability version needs about twice CRC's cases at every
    α and is not reachable at α 0.05 within 50 cases. The stronger model
    does not need fewer cases: nnU-Net needs as many or more than the
    in-house models (its SSA TC at α 0.05 is not restorable), because its
    shifted-cohort miss floor is not lower. PED tumour core and ET stay
    unrestorable, as C24 found for TC: no number of local labels repairs a
    label-definition change. Caveats: counterfactual Monte Carlo over
    within-cohort splits; SSA has 60 and PED 99 cases, so the k grid stops
    at 50; annotation hours are a literature rate.

    **Correction (2026-12-01):** for shifted whole tumour under CRC
    (`results/recalibration_cost/k_needed.csv`) the k needed is 5 at α 0.20,
    15 at α 0.10 (nnU-Net SSA 20) and 25–40 at α 0.05; the 50 is SSA TC
    (up to 25 / 40 / 50). RCPS needs ×2–2.7 the CRC cases at α 0.10 and ×3–4
    at α 0.20 for whole tumour, not "about twice". "nnU-Net needs as many or
    more than the in-house models" is wrong as a blanket: against the dual
    encoder nnU-Net needs more in 7 cells, equal in 5, fewer in 2 (PED WT RCPS
    α 0.20, 15 vs 20; SSA ET CRC α 0.20, 20 vs 25); against the matched U-Net
    more in 10, equal in 4, fewer in 0. Correct wording: as many or more in 12
    of 14 comparable cells against the dual encoder and in all 14 against the
    matched U-Net. Per-split violation at the k needed reaches 0.337 (a third,
    not 30%).

75. **W3.4 REAL-DICOM v2 (REGISTERED AMENDMENT, NOT EXTERNAL VALIDATION) --
    AGAINST A REFERENCE CARRIED INTO OUR OWN ATLAS SPACE THE FRONT END COSTS
    A MEDIAN 0.034 WT DICE (E1 INCONCLUSIVE AGAINST THE 0.05 MARGIN); THE
    THICK-SLICE REFUSAL TURNS AWAY USABLE STUDIES (E2: 18/20); AND THE
    DEPLOYED FRONT END WAS NOT RUN-TO-RUN REPRODUCIBLE (run 2026-11-25/26,
    written up 2026-11-30, MasterPlan W3.4).** Protocol
    `protocols/real_dicom_validation_protocol.md` Amendment 1 (registered:
    release `w3.4-prereg`, Zenodo 10.5281/zenodo.24519277) + erratum +
    implementation note, all before any valid carried-reference Dice existed.
    BraTS 2021 test-split patients through their original RSNA-MICCAI DICOM:
    a front-end measurement, never external validation.

    **Correction (2026-12-31, note 88): these files are not what a scanner writes.** The challenge
    took its finished 1 mm volumes, skull already removed, resampled them to the slices of each
    scan and wrote them back as DICOM (Baid et al. 2021, section 2.1.1). Spacing and slice count
    are the hospital's, the head and the raw intensities are not. E1 and E2 therefore
    describe studies that arrive already stripped. The thick-slice refusals (E2) rest on the
    slice geometry, which is real.
    The numbers stand as measured.

    **Run.** `scripts/real_dicom_v2.py` at `aa5fd0a`, then `e3e1ccf` after
    the carry fix, 90 studies (40 P1.2 re-run + 50 new), the 35 thick-slice
    refusals re-run with only the two thick-slice rules disabled. About 7 h
    wall clock on the Mac in two segments (2026-11-25 08:05 to about 09:22
    IST; 2026-11-26 00:23 to 06:07 IST, `results/real_dicom_v2.run.log`; the
    protocol had estimated ~12.6 CPU-h). 0 failed studies. Before the
    retained run, two result files for `BraTS2021_00032` (override) were
    removed and re-run (a brainles atlas-fetch crash and the diverged carry,
    `results/real_dicom_v2/crash_reruns.log`); the process was also restarted
    once after a memory reap (run log). Outputs `results/real_dicom_v2/`
    (`per_case.csv`, `e1.json`, `e2.json`, `e3_table.csv`, `e4.json`,
    `bridge.json`, `summary.md`). Committed `57ec39a`. Outcomes: 52 done, 35
    refused at input QC (all thick slices: anisotropy >= 6 in all 35, spacing
    > 3 mm in 32 of them), 3 refused by the gate after a mask existed
    (predicted Dice, WT). No scored deployed mask read mirrored; one
    (`BraTS2021_00715`, excluded by carry QC) read lateralisation
    "ambiguous".

    **E1 (primary) -- INCONCLUSIVE.** n = 37 (55 studies with a mask, 18
    excluded by carry QC < 0.90). Median paired WT Dice *carried - research*
    -0.034 [-0.056, -0.025]; TC -0.028 [-0.047, -0.022]; ET -0.058 [-0.074,
    -0.046] (TC, ET descriptive). The lower bound crosses the -0.05 margin, so
    not SMALL; the upper bound is above it, so not LARGE. Means are larger in
    magnitude (WT -0.065, TC -0.078, ET -0.108). In atlas space the median WT
    difference over all 55 masked studies is -0.239 (E3; a wider population,
    so not a paired comparison). This is consistent with note 57's reading
    that much of note 55's loss was disagreement between two rigid
    registrations.

    **E2 (primary) -- REFUSES USABLE STUDIES.** Of 35 thick-slice refusals, 20
    were scored on the carried reference after the override (15 excluded by
    carry QC); 18/20 usable (WT and TC >= 0.7), 0.90, Clopper-Pearson [0.683,
    0.988], lower bound > 0.5. The two unusable studies are `BraTS2021_00063`
    (WT 0.39, TC 0.05) and `_00456` (WT 0.73, TC 0.06); the gate refused both
    on the overridden run, and also refused two usable ones (`_00009`,
    `_00668`). In atlas space, descriptive: 11/35.

    **E2 sensitivity -- POST-HOC, not registered.** 15 of the 35 thick-slice
    studies were excluded by carry QC. If all 15 were counted unusable, 18/35
    = 0.51, Clopper-Pearson 95% [0.34, 0.69], which would read INCONCLUSIVE.
    So the registered verdict depends on the registered exclusion rule. From
    `per_case.csv`: in atlas space the excluded studies do not stand out
    (overridden median WT 0.67 excluded vs 0.65 scored, TC 0.68 vs 0.59;
    usable 5/15 vs 6/20). Their carried-reference Dice is lower (median WT
    0.74 vs 0.89), but that is the score the carry QC declares untrustworthy.
    The registered verdict stands; this caveat travels with it.

    **Range covered.** The 20 scored studies had slice spacing up to 6.5 mm
    and anisotropy ratio up to 19.2. Among all 35 refusals spacing went up to
    7.5 mm (that study was excluded by carry QC) and anisotropy up to 19.2
    (`results/real_dicom_v2/diagnostics/spacing_extremes.json`). Nothing is
    known beyond that range.

    **E3 (Table XV v2), descriptive.** P(accepted and usable) / P(usable |
    accepted) / silent failure: atlas 0.23 / 0.40 / 0.34 (n 90, 52 accepted);
    carried 0.40 / 0.83 / 0.08 (n 72, 35 accepted); overridden 0.79 / 0.88 /
    0.11 (n 57, 51 accepted). The denominators differ because carry QC drops
    18 and 33 studies, so the columns are not paired contrasts.

    **E4, post-hoc variant (registered rule, fired on E2):** thick slices to
    CAUTION instead of REFUSE -- 31 of 35 accepted when overridden; on the
    carried reference (n 57) P(accepted and usable) 0.79 [0.68, 0.89], silent
    failure 0.11 [0.04, 0.19]. The silent-failure count is 6 in both the
    carried and the overridden column (all 16 additionally accepted, scored
    thick studies were usable), so 0.08 to 0.11 is the smaller denominator.
    15 of the 31 accepted thick studies have no carried score.

    **Predictions** (directional): (1) E1 SMALL -- NOT met (inconclusive,
    point estimate inside the margin); (2) P(usable | accepted) >= 0.75 on the
    carried reference -- met, 0.83 (note 55: 0.36); (3) E2 REFUSES USABLE
    STUDIES -- met; (4) ~40% thick-slice refusals -- met, 35/90 = 39%.

    **Power, as run.** Carry QC excluded far more than the power line
    assumed: E1 ran at n 37 (planned ~54), E2 at 20 (planned ~36). Carry-QC
    Dice on the 55 deployed masked studies ranged 0.80-0.96; the 18 failures
    lie between 0.80 and 0.90. No study tripped the divergence guard. Why
    they fail (for example HD-BET against BraTS's own skull strip) was not
    investigated: the bar was fixed before data.

    **Deviation 1 -- the carry registration was unseeded (found 2026-11-30).**
    The protocol says the carry uses ANTs Rigid "with a fixed seed"; the code
    passed `random_seed=` to `ants.registration`, which antspyx 0.6.3
    silently ignores (the only seed route is `ants.config._random_seed`), and
    set the ITK thread variable after `ants` was imported, which ITK ignores.
    The front-end registration was unseeded too (below). Measured effect on
    the carry: all 90 carries (55 deployed + 35 overridden) were repeated
    twice after the run, unseeded, as run
    (`results/real_dicom_v2/diagnostics/carry_repeat.jsonl`). Between the two
    repeats: carry-to-carry WT Dice >= 0.9949, change in carried WT Dice <=
    0.00062 (median 0.00008). Against the reported value in `per_case.csv`:
    <= 0.0010. That is at least 50 times below the 0.05 E1 margin, so it does
    not move the E1 interval across the margin. The repeats did not record
    carry-QC Dice, and two studies sit within 0.001 of the 0.90 bar
    (`_00638` deployed 0.9006, `_00019` override 0.8991), so their inclusion
    was not tested. Fixed in `3077ab2` (shared
    `neurovision.utils.ants_determinism`).

    **Deviation 2 / finding -- the bridge FAILS: the deployed front end was
    not reproducible.** The re-run masks agreed with the 22 stored P1.2 masks
    at WT Dice median 0.962, range 0.742-0.984; none reached the 0.99 bar. By
    the protocol the re-run masks are used and the discrepancy reported.
    Cause: the clinical front end's atlas registration (brainles
    `ANTsRegistrator()`) was unseeded and multithreaded, so the same DICOM
    could register differently on every run. After the fix (commits
    `a5e41f5`, `a2908b3`, `3077ab2`) the three studies with the largest
    bridge drift (`BraTS2021_00638`, `_00694`, `_00185`) were each run twice
    at `02a14ed` on 2026-11-30; atlas-space mask, atlas-space T1CE and brain
    mask were voxel-identical between the two runs
    (`results/real_dicom_v2/diagnostics/determinism.json`). Diagnostic, not
    registered, one machine only; reproducibility across machines is
    untested. This also qualifies note 55 / C25: any single run of the
    deployed tool on a study was one draw from a registration distribution.
    How far E1 and E2 would move across such draws was not measured.

    **Reading.** On the original DICOM of in-distribution patients the median
    WT front-end cost against a carried reference is 0.034, 95% interval
    0.025 to 0.056: not resolved against the 0.05 margin. The thick-slice
    refusal turned away a usable mask in 18 of the 20 studies that could be
    scored. E2's verdict triggers the registered change to CAUTION (W6.3, a
    separate commit; the deployed rule is unchanged as of this note). For the
    tool the larger defect is that, until the fix above, it could give a
    different mask for the same study on different runs. Caveats: n 37 / 20
    after carry QC; test-split patients from the training distribution; one
    front end (brainles + HD-BET).

    **Addendum (2026-11-30, W6.3): the deployed rule changed.** Default
    `clinical.input_qc.thick_slice_policy: caution` with a 6.6 mm ceiling
    (the scored maximum, 6.5 mm, plus float tolerance; the one 7.5 mm study
    was never scored and stays refused). Above the ceiling or below 0.3 mm
    still refuses. A wiring defect was found while building it: the live
    pipeline gave the gate only the post-registration QC report, on which
    slice thickness is invisible, so a thick study would have shown PROCEED;
    the caution is now carried to the gate. **With and without, same studies,
    post-hoc** (carried reference, the 57 studies with a scored mask under
    either rule): old rule, P(accepted and usable) 29/57 = 0.51,
    P(usable given accepted) 29/35 = 0.83, silent failure 6/57; caution rule,
    45/57 = 0.79, 45/51 = 0.88, 6/57. From
    `results/real_dicom_v2/per_case.csv`; equals E4 on this set, because
    every scored study is within the ceiling. The caveats of E2 apply (15
    excluded studies). Not re-run through the pipeline.

76. **THE "MATCHED-RECIPE" COMPARISON DID NOT MATCH THE TRAINING LOSS
    (2026-11-30).** Found by reading the `config_yaml` stored inside each
    surviving checkpoint of the architecture study. No new run and no
    re-scoring. Evidence: `results/recipe_audit/loss_configs.json`
    (transcribed by hand from text matches on the checkpoint files, not
    script-generated; checkpoint hashes from
    `docs/data_manifests/checkpoints.sha256`).

    | Arm | `training.loss.name` | Deep supervision | Auxiliary terms |
    |---|---|---|---|
    | `baseline_unet3d` seeds 42, 43 | `dice_ce` | off | none |
    | `capacity_control_unet3d_r2` | `dice_ce` | off | none |
    | `capacity_control_unet3d` (checkpoint lost; note 19) | `dice_ce` | off | none recorded |
    | `neurovision` seeds 42, 43 | `multitask` | on | boundary 0.3, confidence 0.05, branch 0.1 |
    | `ablation_content_only_gate` | `multitask` | on | boundary 0.3, confidence 0.05 |

    A `dice_ce` checkpoint also stores a `multitask` sub-block; it is inert
    under that loss name. Cause in the configs:
    `configs/experiment/_baseline_common.yaml` sets the shared recipe,
    including `dice_ce`, and the `neurovision` and content-only experiment
    files override the loss after it.

    **Matched.** Data split, augmentation, optimiser, learning rate, schedule,
    80 epochs, patch size, samples per volume, batch size, gradient clipping
    and seed (compared field by field in the stored configs of
    `baseline_unet3d` and `neurovision` seed 42; for the other arms seed,
    epochs, clipping and loss were read, and the rest follows from the shared
    config file). **Not matched.** The loss, deep supervision and the
    auxiliary heads' training terms.

    **Content-only against the full model** is also more than the gate's
    inputs. The `branch` term supervises the two per-branch region probes
    inside the disagreement module. It exists only with that module (the model
    builder rejects the term when `use_ambiguity` is false), and the probes
    read detached features, so the term trains the probes and not the
    encoders. The two arms therefore differ by the whole disagreement
    mechanism: gate inputs, probes and probe supervision (6,360 parameters,
    0.018%). Boundary, confidence and deep supervision are on in both.

    **What changes** (ledger rewritten first,
    `claims_and_evidence.md`). C1: the margin over the matched U-Net is
    architecture plus training objective, against a U-Net with the same data
    and schedule; not an architecture-only effect. C2: the 0.79-0.80 voxel
    share (0.64 lesion-wise) is the share not explained by parameter count,
    covering architecture and loss together, because both capacity controls
    used `dice_ce`. C3: the null for disagreement conditioning stands; the
    attribution of the remaining margin to gated cross-attention fusion is not
    established (the content-only arm differs from the capacity control in
    encoders, fusion, decoder implementation and loss; no concatenation or
    CNN-only ablation ran, and the multitask and deep-supervision effect was
    never isolated). A row was added to the ledger's unsupported table, and a
    limitation to its list. Notes 19, 38, 60 and 61 carry pointer addenda.

    **What does not change.** Every measured number, CI and p-value. The
    U-Net against nnU-Net and dual encoder against nnU-Net comparisons (note
    61, C29), which are between whole recipes. The P2 null. How much of any
    margin the loss accounts for, and in which direction, was never measured
    and is not estimated here.

    **Where the error already travelled.** The submitted semester report
    (`docs/research_docs/semester_report/report.md`) states in section 4.3
    "All project models share one recipe", describes the matched U-Net in
    Table 4 as "Same recipe, same data, same seed", and attributes the gain to
    gated cross-attention fusion. It is a submitted document and was not
    edited; this note is the correction of record.

    **Two smaller record corrections made in the same pass.** Note 61 and the
    old C29 text give about 22 GPU-h for `neurovision` and about 2.7x for
    nnU-Net's cost ratio; the run log's measured figure is 23.1 GPU-h, and
    59.0 / 23.1 is about 2.6. C34's description of its four in-distribution
    re-split failures is now exact: three are ET at alpha 0.05, the fourth is
    `baseline_unet3d` tumour core at alpha 0.10 under RCPS (0.124 against
    0.121; note 69, `results/conformal_v2/resplits.csv`).

    **Verification (2026-12-01).** The byte-level transcription in
    `results/recipe_audit/loss_configs.json` was confirmed by loading two
    checkpoints in Python (`torch.load`, stored `config_yaml` parsed):
    `outputs/checkpoints/baseline_unet3d/best.pt` (epoch 79) has
    `training.loss.name = dice_ce`, deep supervision disabled;
    `outputs/neurovision/checkpoints/best.pt` (epoch 69) has
    `training.loss.name = multitask`, deep supervision enabled. Note 76 stands.

77. **HALF-TEST CALIBRATION CHECK (EXPLORATORY) -- NO OPTIMISM FROM VAL-SELECTED
    CHECKPOINTS (2026-12-01).** Protocol `protocols/halftest_calibration_protocol.md`
    (`faa3a91`, written before the run; raised by internal review M7). 1,000 halvings of
    the 189 test cases (94 fit / 95 evaluate), CRC and RCPS (δ 0.1), three models, WT/TC/ET,
    α 0.05/0.10/0.20, v2 fitters reused, saved extended-grid curves, no inference (53 s CPU).
    **53 of 54 consistent**; the one that differs is `neurovision` ET RCPS α 0.05 (p_exceed
    0.204 vs limit 0.18; 93/1,000 halvings feasible — the ET miss floor, as in C34). Mean
    realised below α everywhere, typically 0.003–0.012 below the val+test re-splits; three
    re-split FAILS (dual ET 0.05 CRC, U-Net TC 0.10 RCPS, nnU-Net ET 0.05 RCPS) read
    consistent here. Independent hand re-implementation of one cell: 0.0894 vs 0.0883.
    Files: `results/conformal_halftest/summary.csv`, `summary.json`. Claim C41.

78. **W3.1 LOCKBOX, ONE FROZEN PASS ON 34 UNTOUCHED BraTS-AFRICA CASES -- THE
    TUMOUR-CORE VIOLATION REPLICATES FOR ALL THREE MODELS; PRIMARY CELLS 4 OF 6
    VIOLATED; PREDICTION 1 PARTLY NOT MET (2026-12-11, MasterPlan W3.1).**
    Registered: `preregistrations/preregistration_lockbox.md` (Zenodo DOI
    10.5281/zenodo.25076626, release `w3.1-prereg` at `0a8929f`), analysis
    family 6 of 6. Logits: four local models on a Kaggle T4 (0.41 GPU-h,
    `w31_lockbox_logits_2026-12-11.md`), nnU-Net on a Kaggle T4 (0.14 GPU-h,
    `w31_lockbox_nnunet_signals_2026-12-11.md`). QC and OOD signals and the pass
    on the Mac; OOD passed the registered acceptance rule there (precision
    1.7e-11 relative). `scripts/lockbox_apply.py` ran once, exit 0, 2 min 17 s;
    results `results/lockbox_apply/lockbox_ssa35/`, commit `3ab5458`.

    **L1 (confirmatory for TC and ET).** α 0.10, CRC: TC VIOLATED for all three
    models (0.173–0.195); ET VIOLATED for `neurovision` (0.195) and nnU-Net
    (0.186), inconclusive for `baseline_unet3d` (0.135 [0.098, 0.183]); WT
    inconclusive for `neurovision` and `baseline_unet3d`, VIOLATED for nnU-Net
    (0.123 [0.106, 0.142]). Primary cells (TC, WT): 4 of 6 VIOLATED. All 54
    cells: CRC 15 VIOLATED / 1 holds / 9 inconclusive / 2 infeasible, RCPS 7 /
    4 / 14 / 2; infeasible = ET α 0.05 for `neurovision` and nnU-Net (miss
    floor). Verdicts re-derived from the CIs: 0 mismatches.

    **L2, L3 (descriptive).** Gate: all 5 feasible cells inconclusive
    (Clopper–Pearson upper bounds 0.18–0.41 at n 34); nnU-Net entropy β 0.05 has
    no frozen gate (C37). Detection: 5 unusable of 34 (the floor); AUROC ENT
    0.869, QC 0.862, ENS-PD 0.952, ENS-ENT 0.848, OOD 0.510. No Holm family on
    the lockbox (the driver's `detection_family.csv` is not quoted).

    **Predictions.** 1 partly not met (7 of 9 cells; misses: baseline ET
    inconclusive, nnU-Net WT VIOLATED); 2 met (RCPS 7 vs CRC 15 VIOLATED);
    3 met for every gate that exists; 4 met. The power line's "WT can only read
    inconclusive or holds" was wrong for nnU-Net: its lockbox WT CI is 0.035
    wide, not ≈ 0.12. Claim C42.

79. **W3.1b UCSF-PDGM, ONE FROZEN PASS ON 235 UNTOUCHED PATIENTS FROM A TRAINING
    SITE -- `neurovision` TC STILL VIOLATED; PRIMARY CELLS 1 OF 6 VIOLATED;
    PREDICTION 1 NOT MET (2026-12-14, MasterPlan W3.1b).**
    Registered: `preregistrations/preregistration_lockbox_amendment1_ucsf.md`
    (Zenodo DOI 10.5281/zenodo.25112686, release `w3.1b-prereg` at `6da5b7c`).
    Logits: five models on Kaggle T4s (3.35 GPU-h,
    `w31b_ucsf_logits_2026-12-12.md`). QC, OOD and the pass on the Mac; OOD
    passed the registered acceptance rule (precision 1.7e-11 relative).
    `scripts/lockbox_apply.py` ran once, exit 0, 81 min; results
    `results/lockbox_apply/lockbox_ucsf/`, commit `ac9595a`.

    **L1 (confirmatory for TC and WT).** α 0.10, CRC: TC VIOLATED for
    `neurovision` (0.139 [0.103, 0.179]), inconclusive for `baseline_unet3d`
    (0.126) and nnU-Net (0.109); WT inconclusive for `neurovision` (0.095) and
    `baseline_unet3d` (0.086), holds for nnU-Net (0.075 [0.062, 0.089]); ET
    inconclusive, inconclusive, holds. Primary cells: 1 of 6 VIOLATED. All 54
    cells: CRC 2 VIOLATED / 10 holds / 13 inconclusive / 2 infeasible, RCPS 0 /
    17 / 8 / 2. 71 of 235 cases have an empty TC reference (TC n = 164).
    Verdicts re-derived from the CIs: 0 mismatches.

    **L2, L3 (descriptive).** Gate: all 5 feasible cells inconclusive; NV-ENT
    β 0.10 accepts 210 with selective risk 0.133 [0.090, 0.187]. Detection: 52
    unusable of 235; AUROC ENT 0.938, QC 0.800, ENS-PD 0.854, ENS-ENT 0.923,
    OOD 0.545. No Holm family on the lockbox.

    **Predictions.** 1 not met (`neurovision` TC VIOLATED); 2 met (RCPS 0 vs
    CRC 2); 3 met for every gate that exists; 4 met. Same-site patients lower
    the deployed model's TC miss rate (0.139 vs 0.191 on BraTS-Africa, note 78)
    but do not bring it under α. Claim C43.

    **Grade split (exploratory, 2026-12-17, `1a7e958`).** At α 0.10 CRC the TC
    misses come from the 28 grade 2–3 cases with a TC reference: 0.475 / 0.393
    / 0.321 (`neurovision` / baseline / nnU-Net), against 0.070 / 0.070 / 0.065
    on 136 grade-4 cases, all of whose intervals lie below α. All 71 empty TC
    references are grade 2–3. Descriptive, no test; a lead, not a claim.

80. **WHICH MODEL SHOULD THE TOOL RUN? `neurovision` STAYS. nnU-Net MARKS A TUMOUR
    CORE IN 53 OF 71 UCSF PATIENTS WHOSE REFERENCE HAS NONE (2026-12-22,
    EXPLORATORY, no registration).**
    Rule written before any ensemble was scored:
    `protocols/model_choice_protocol.md` (`2d18de6`). Saved logits only, no
    inference. Results `results/model_choice/`.

    **Head to head, mean Dice WT / TC / ET** (`neurovision` then nnU-Net, both
    from saved logits through the project's post-processing, so nnU-Net's test
    ET reads 0.8881 here and 0.8879 in note 61):

        BraTS test  (189)  0.9321 / 0.9161 / 0.8709   0.9424 / 0.9246 / 0.8881
        UCSF-PDGM   (235)  0.9154 / 0.7911 / 0.8193   0.9274 / 0.6802 / 0.6849
        SSA          (60)  0.8959 / 0.7846 / 0.7784   0.9198 / 0.8091 / 0.7622
        SSA lockbox  (34)  0.9062 / 0.8340 / 0.8028   0.9333 / 0.8714 / 0.8347
        PED          (99)  0.8490 / 0.4394 / 0.5634   0.8913 / 0.4866 / 0.5781

    nnU-Net is ahead in 13 of 15 cells. The exceptions are SSA ET (inconclusive)
    and the two large ones, UCSF TC (-0.111 [-0.157, -0.067]) and ET (-0.134
    [-0.185, -0.086]).

    **Why UCSF reverses.** 71 of 235 patients have no tumour core in the
    reference and 75 have no enhancing tumour (all 71 are grade 2-3, note 79).
    Dice for such a case is 1 if the model also draws nothing and 0 otherwise.

        model             core drawn    over 1 cm3   median volume
        neurovision        24 of 71          7         0.21 cm3
        baseline_unet3d    60 of 71         39         1.93 cm3
        nnU-Net            53 of 71         36         4.69 cm3

    Every patient with a false core from `neurovision` also has one from
    nnU-Net (29 have one from nnU-Net only). False enhancing tumour: 17 of 75
    against 51 of 75. On patients who do have a core nnU-Net is still ahead (TC
    0.8650 against 0.8469).

    **Two readings, not separated.** (a) Training contained almost no such
    patients: 6 of 875 training cases have no core and 26 no ET; val has 0 and
    2, test 0 and 5. In-distribution testing could not have shown this. (b)
    Label convention: over 98% of each model's false-core volume lies inside
    the reference tumour, and most of nnU-Net's is non-enhancing (its false ET
    has a median of only 0.23 cm3). BraTS counts solid non-enhancing tumour as
    core, so part of this may be UCSF annotators calling the same tissue
    oedema. It is not all convention, because an enhancing label on a patient
    with no enhancement is wrong under either one.

    **Why the paper should care.** The registered miss-rate bound cannot see
    this. nnU-Net has the best UCSF TC miss rate of the three (0.109,
    inconclusive) and `neurovision` the worst (0.139, VIOLATED), while on
    patients with no core the order is reversed. Those 71 patients are excluded
    from the bound by the registered convention, because a miss rate is
    undefined without a reference. It is the first example in this project of
    the one-sidedness on real patients rather than on synthetic thick slices.

    **Decision.** `neurovision` is the only eligible candidate and stays
    deployed. VETO (nnU-Net's mask, core and ET removed when `neurovision` sees
    no core) scores best, 0.8674 against 0.8539, and misses the floor by 0.007
    on UCSF ET. Not adopted; it needs a cohort nobody has read. Claim C44.

81. **CALIBRATION-DRAW CHECK (EXPLORATORY) -- 27 OF THE 33 PUBLISHED WT/TC
    VIOLATIONS SURVIVE A DIFFERENT CALIBRATION SET; THE UCSF TUMOUR-CORE ONE
    BECOMES INCONCLUSIVE, BY 0.0004 (2026-12-22).** Protocol (committed `92b7522`,
    before the script): `protocols/calibration_draw_protocol.md`. Script
    `scripts/conformal_calibration_draw.py` at `aa32cc9`, 0.4 s, saved curves
    only. Results: `results/conformal_calibration_draw/`. Raised by the mock
    referee (2026-12-11, point 3).

    **Method.** 2,000 bootstrap resamples of the 187 validation cases, CRC
    refitted on each, paired with 2,000 resamples of the cohort. The script
    first reproduces every published threshold and miss rate to 1e-9, else it
    stops. Verdict rule unchanged, percentile interval.

    **Result, WT and TC on the four shifted cohorts (72 cells).** Of 33
    published VIOLATED cells, 27 stay VIOLATED and 6 become inconclusive. The
    27 include tumour core on PED at every α and on both BraTS-Africa sets at α
    0.10 and 0.20, for all three models. Development cohorts only (the "7 of 12
    per model" of C34): 21 become 18 (`neurovision` 7, baseline 5, nnU-Net 6).
    ET: 18 of 19 stay. 5 of the 8 "holds" cells also become inconclusive. No
    cell was unreadable (feasible in at least 99.7% of resamples).

    **The six that turn:** `neurovision` UCSF TC α 0.10 (joint lower limit
    0.0996); baseline SSA TC, PED WT and lockbox SSA TC, all α 0.05; nnU-Net PED
    WT α 0.05 and lockbox SSA WT α 0.10. The baseline PED WT cell already turns
    from the change of interval type (BCa to percentile), without touching the
    calibration set.

    **Reading.** With the cohort fixed, at least 97.4% of the refitted
    thresholds still break α in every one of the 33 cells, and 100% in the UCSF
    cell. So no violation is an artefact of an unlucky calibration set; the six
    turn because two sources of spread add up and their margin was small. The
    registered verdicts stand as readings of the one deployed threshold. What
    changes is what may be said about UCSF: C43's "still VIOLATED" holds for that
    threshold and not for the procedure.

    **Checked by hand.** An independent implementation (own loop, own loader, 5
    seeds x 4,000 resamples) gave 0.098 to 0.0998 for the UCSF cell and matched
    four other cells within 0.002. Claim C45.

82. **ONBOARDING KIT ON THE BraTS-AFRICA LOCKBOX (STEP 3e, EXPLORATORY) -- IT RUNS
    END TO END AND FINDS THE CORE VIOLATION, BUT RECOMMENDS TWO THRESHOLDS THAT
    GIVE POOR MASKS (2026-12-22).** One run, 35 s, `scripts/onboard_site.py` at
    `374c90d`; kit code and config unchanged since tag `w3.1-prereg` (empty diff).
    `neurovision`, 34 cases. Results: `results/onboarding/lockbox_ssa35/`. Adds
    nothing to the W3.1 confirmatory result and is not quoted in the paper.

    **What it told the "site".** The scans look unlike BraTS (CAUTION or worse on
    0.500 [0.324, 0.676] of cases against 0.100). The shipped bound is violated in
    8 of the 16 cells that exist, tumour core at 0.10 among them (0.191, the W3.1
    number). RCPS thresholds to install: 5 of 9. Refusal gate: keep the shipped one.

    **Weakness 1, real.** Two of the five "install" cells buy the bound with a
    ruined mask: WT at 0.10 (threshold 0.0016, median Dice 0.607 against 0.943 at
    0.5, volume 2.3 times the reference) and TC at 0.10 (0.0002, 0.584 against
    0.915, 2.2 times). The report marks both as borderline, for a different reason
    (they fail when refitted on half the cases), and its summary quotes a median
    Dice of 0.90 over all feasible cells. It is the one-sided bound again (C36, C44).

    **Weakness 2, presentation.** The shipped-bound table prints a MEAN volume
    ratio, 97 for tumour core. One patient with an 11-voxel reference core causes
    it (ratio 3,274); without that patient the mean is 0.84, and the median is 0.93.

    **Both go to the capstone list, not fixed here:** never say "install" when
    median Dice falls well below its value at 0.5, and print medians. Dice and
    ratios above were recomputed by hand from the saved curves and match.

83. **A BOUND ON BOTH ERRORS (EXPLORATORY) -- ONE THRESHOLD CAN PROMISE 0.10 ON MISSED
    AND ON WRONGLY DRAWN TUMOUR IN DISTRIBUTION, ONLY ON AVERAGE, AND TUMOUR CORE
    BREAKS IT ON ALL FOUR SHIFTED COHORTS (2026-12-22).** Protocol
    `protocols/two_sided_bound_protocol.md` (`fd81d5b`, before the script), script
    `scripts/conformal_two_sided.py` (`fa4a267`), results `results/conformal_two_sided/`.
    Saved curves only, no inference. Over-draw rate = share of the drawn mask that lies
    outside the reference (1 minus precision; 0 for an empty mask; no case excluded).
    Raised by the mock referee's m3.

    **In distribution.** At level 0.10 CRC finds a window of thresholds that keeps both
    errors for WT and TC in all three models (6 of 6); RCPS, the main guarantee, in 2 of
    6 (WT for `neurovision` and nnU-Net). At 0.05 no cell has one. ET has none below
    0.20. Every readable re-split cell holds (24 of 24). So 187 calibration cases are
    enough for the average promise and not for the high-probability one.

    **Under shift, CRC at 0.10, WT and TC, 24 cells.** VIOLATED 14, inconclusive 6, holds
    4. All 12 tumour-core cells are VIOLATED, and the failing side differs by cohort:

    | tumour core | miss side | over-draw side |
    |---|---|---|
    | SSA | VIOLATED, all 3 models | VIOLATED for `neurovision` and baseline |
    | PED | VIOLATED, all 3 (0.607 to 0.646) | not violated |
    | BraTS-Africa lockbox | VIOLATED, all 3 | inconclusive |
    | UCSF-PDGM lockbox | inconclusive, all 3 | VIOLATED, all 3 |

    UCSF over-draw: baseline 0.346 [0.292, 0.402], nnU-Net 0.304 [0.251, 0.359],
    `neurovision` 0.173 [0.131, 0.217]. The one-sided bound counted 12 of the same 24
    cells VIOLATED; the two sets are not nested, because the thresholds differ.

    **What the published threshold hides.** At the one-sided CRC threshold for alpha 0.10,
    mean TC over-draw goes from 0.046-0.072 on BraTS test to 0.166 (`neurovision`), 0.286
    (nnU-Net) and 0.341 (baseline) on UCSF, where two of the three miss-rate cells do not
    read VIOLATED. A core is drawn in 23, 52 and 59 of the 71 patients without one.

    **Could any threshold repair it?** On its own cohort, chosen with the answers known,
    the best threshold still leaves the larger error above 0.10 (lower limit) in 9 of 12
    TC cells (SSA, PED, UCSF for every model) and in 2 of 12 WT cells (PED, `neurovision`
    and baseline). At 0.20: PED TC for every model, and baseline UCSF TC (0.267 [0.221,
    0.301]). The BraTS-Africa lockbox is undecided at n 34.

    **Ladder.** Thick slices: WT over-draw climbs 0.051 to 0.162 (`neurovision`), 0.060 to
    0.192 (baseline), 0.038 to 0.117 (nnU-Net) at level 4 while the WT miss rate falls
    below clean. Bias raises both (WT over-draw 0.339 and miss 0.231 at level 4,
    `neurovision`). Rician noise lowers over-draw while it raises the miss rate.

    **Sensitivity** (false masks under 100 voxels on an empty reference score 0): 7 cells of the
    270 change, all UCSF. The one that matters: `neurovision` UCSF TC at 0.10 goes from
    VIOLATED to inconclusive (`frozen.csv`). nnU-Net and baseline stay VIOLATED.

    **Registered expectations.** 4 of 6 met, 1 failed for the main guarantee (RCPS window
    at 0.10), 1 partly (thick slices, TC). Table in the protocol's Result section.

    **Limits.** Not a new method: two published bounds and a union bound. Validation has
    no patient without a tumour core, so the over-draw side never saw one; the UCSF
    result may partly be a label-convention difference (note 80). Rates average over
    cases, not volumes. Read after the lockbox pass. Claim C46.

84. **THE PAEDIATRIC CORE FAILURE IS ONE TISSUE: SOLID NON-ENHANCING TUMOUR, SEEN AS
    TUMOUR AND NOT CALLED CORE (EXPLORATORY; PREDICTION PARTLY SUPPORTED, 2026-12-30).**
    Protocol `preregistrations/preregistration_ped_decomposition.md`, fixed by a public
    commit before the script existed (`2e88de2`; not deposited, so never write
    "registered"), script `scripts/ped_decomposition.py` (`a7c3184`), one run, results
    `results/ped_decomposition/`. The TCIA release of BraTS-PEDs splits the old
    non-enhancing class into non-enhancing tumour (NET) and cyst (CC). 90 of our 99
    patients matched by shape. Bridge: all 1,584 published integers reproduced (99
    patients, four models, three thresholds). Independent recount, own loader: the same to
    four decimals.

    **Who holds the missed voxels.** `neurovision` at the lowest threshold (0.0001), where
    the published floor is read; pooled voxels, patient bootstrap:

    | tissue | share of the core | miss rate | share of all missed |
    |---|---|---|---|
    | enhancing (ET) | 0.197 | 0.017 [0.008, 0.031] | 0.013 |
    | non-enhancing (NET) | 0.706 | **0.366 [0.288, 0.450]** | **0.980** |
    | cyst (CC) | 0.097 | 0.018 [0.008, 0.035] | 0.007 |

    **The three written conditions.** (1) NET and CC together are missed more than ET: held,
    +0.306 [0.236, 0.384]. (2) Cyst is missed more than ET: **failed**, 0.018 against 0.017.
    (3) More than half of the missed core lies inside the model's own whole-tumour mask: held,
    0.761 [0.702, 0.808]. By the protocol: partly supported.

    **Reading.** The model saw tumour in three quarters of the voxels it would not call core.
    That is what a different definition looks like: in the adult labels solid non-enhancing
    tumour counts as oedema, and dark fluid counts as necrotic core. So the cyst is found and
    the solid part is not. The failed condition corrects our own picture: the mismatch is
    about one tissue, not about "everything that does not enhance".

    **Same pattern in every adult-trained model.** NET miss rate at the lowest threshold:
    0.250 baseline U-Net, 0.366 `neurovision`, 0.598 nnU-Net; ET and CC at most 0.038. At 0.5:
    0.756, 0.807, 0.765. The stronger model is the most certain that this tissue is not core,
    which is why its floor is the highest (0.486, C30).

    **After fine-tuning on paediatric cases** (cross-fitted, note 58) NET at 0.5 falls from
    0.807 to 0.201 [0.155, 0.253], and at the lowest threshold to 0.026. The share of misses
    inside the whole-tumour mask drops from 0.843 to 0.345: the renaming is gone, ordinary
    misses are left.

    **Limits.** The new masks come from a public copy, not TCIA itself: the merged labels match
    ours (91 of 99 at Dice 0.95 or better), but the split between NET and CC could not be checked
    against the source. Nine patients are not covered. Voxels, not patients, are pooled: large
    tumours weigh more; averaged over patients NET is missed at 0.442, ET 0.074, CC 0.069.
    "Seen but named differently" rests on the 0.5 whole-tumour mask. Claim C47.

85. **A TUMOUR VOLUME WITH AN INTERVAL (EXPLORATORY) -- IT KEEPS ITS PROMISE WHERE IT WAS
    FITTED, BREAKS FOR CORE AND ENHANCING TUMOUR ELSEWHERE, AND ON ORIGINAL DICOM IT EXPOSED
    THAT THE TOOL WAS LOSING TUMOUR (2026-12-30).** Protocol
    `protocols/volume_interval_protocol.md` (`998b8f9`, before the script), script
    `scripts/volume_interval.py` (`6a09665`), one run, results `results/volume_interval/`.
    Three models; the volume the tool reports against the reference volume; nobody
    excluded, a missing region counts as 0. Every F1 and F2 cell at 0.90 (180) was
    recomputed by a second implementation without project code: no difference.

    **In distribution.** 54 of 54 re-split cells reach their level. At 0.90 the interval
    built from the model's own probabilities ("band") is narrower than one percentage for
    everyone and was chosen on validation, as written: median top-to-bottom factor 1.38 for
    WT, 1.59 for TC, 1.76 for ET (`neurovision`).

    **Fitted on BraTS, read elsewhere, 0.90, band.** Adult cohorts (SSA, both lockboxes;
    27 model-region cells): VIOLATED 7, no WT, 3 TC, 4 ET, the rest inconclusive. PED: 9 of 9
    VIOLATED. `neurovision` on PED tumour core covers 0.23, all 76 misses above the interval:
    the tissue of note 84. UCSF tumour core for nnU-Net and the baseline misses BELOW (52 of
    61, 63 of 70): drawn cores that are not there, which a miss-rate bound cannot see
    (C44). SSA enhancing tumour misses ABOVE for all three (19 of 19, 23 of 24, 12 of 13).

    **Fitted on several hospitals, one left out.** VIOLATED drops from 7 to 3 of the 27
    adult cells. The price is width: TC factor 3 to 6 for `neurovision` and about 50 to 200
    for the other two models when Africa is in the fit; WT stays usable at 1.4 to 1.7. The
    widest fit over all three sources (the tool's candidate) gives 1.65 / 5.3 / 3.3 for WT /
    TC / ET. So whole tumour can carry an honest interval at a hospital the tool has not seen,
    and tumour core cannot carry a useful one.

    **Original DICOM, 90 BraTS test patients, `neurovision`, one percentage for everyone.**
    Coverage 0.59 [0.48, 0.69] for WT, 0.81 for TC, 0.67 for ET, all VIOLATED, 79 of 84
    misses with the reference ABOVE: the tool measures too little. The same model covers
    0.90 / 0.93 / 0.93 on the benchmark version of BraTS test. Looking for the reason (post
    hoc): in 24 of the 90 studies the whole tumour shrank by 30% or more, and there a median
    41% of the reference tumour lies outside the tool's brain mask, against 5% in the
    others (Spearman -0.84). The skull-stripping step removed tumour. Followed up under
    `protocols/skull_strip_protocol.md`. These runs were made through the live path at
    window overlap 0.25; the cohort evaluations used 0.5.

    **Correction (2026-12-31, note 88): these files are not what a scanner writes.** The challenge
    took its finished 1 mm volumes, skull already removed, resampled them to the slices of each
    scan and wrote them back as DICOM (Baid et al. 2021, section 2.1.1). Spacing and slice count
    are the hospital's, the head and the raw intensities are not. "Original DICOM" in this
    note means the challenge's stripped DICOM, and "the skull-stripping step removed tumour" means
    that it did so on brains without a skull. Whether it does so on heads is measured under
    `protocols/hospital_studies_protocol.md`.
    The numbers stand as measured.

    **One patient, two images, nothing else changed.** Share of patients whose ET volume
    would cross RANO 2.0's +40%, `neurovision` / nnU-Net: 7 mm slices 20% / 13%, strongest
    bias field 9% / 24%, strongest motion 11% / 6%, noise 0% / 0%, contrast change 1% / 0%. For
    WT the strongest bias field moves 34% / 27% across it. At the mildest level measured the
    95% limit of the change is x1.01 to x1.19 for every kind except bias (x1.35 to x1.72).
    Smooth shading is the change that fakes growth.

    **Written expectations.** 1 (in distribution passes) met. 2 (PED TC all three; UCSF TC
    for nnU-Net and baseline VIOLATED) met. 3 (leave-one-out VIOLATED less often; PED TC
    still) first half met, second half met for one percentage and for `neurovision`'s band;
    for the other two models the band became so wide (x47, x186) that it covers. 4 (band
    narrower) met. 5 (WT factor under 1.6, ET over 1.4) met. 6 (over 5% cross +40% in ET at
    level 4) met.

    **Limits.** Not a new method. Coverage is against one set of outlines. The ladder and the
    two routes are not repeat scans. RANO's cut-offs are a yardstick here: they are written
    for target lesions after treatment. Lockbox cohorts were opened before. Claims C48, C49.

86. **THE WIDTH OF THE VOLUME BAND IS NOT A WARNING (EXPLORATORY, NEGATIVE), AND THE ENTROPY GATE
    BEATS THE TOOL'S OWN RULE ON OUTSIDE ADULTS (POST HOC) (2026-12-31).** Protocol
    `protocols/band_width_gate_protocol.md` (`12345b7`, before the script), script
    `scripts/band_width_gate.py` (`a8b4b98`), one run on tracked files, no inference, results
    `results/band_width_gate/`. `neurovision` only.

    **Question.** Every volume interval starts from a strict and a generous mask. Is a patient
    whose two volumes lie far apart (BW) a patient whose mask is unusable?

    **Answer: no better than what we have.** 20 comparisons (five cohorts, two definitions of
    unusable, against entropy and against predicted Dice): BETTER 0, WORSE 3, inconclusive 17.
    Worse than entropy on UCSF-PDGM for both definitions (AUROC 0.767 against 0.938; 0.735 against
    0.875), worse than predicted Dice on PED (0.603 against 0.833). A cut at the worst 2% of BraTS
    validation, added to the deployed rule, catches 36 instead of 31 of the 69 unusable adult masks
    from outside BraTS. The written rule asked for 25 points more and got 7. **Nothing changes in
    the gate.**

    **Written expectations.** 1 (for volume errors BW beats entropy in at least 3 of 5 cohorts)
    NOT met: 2 of 5. 2 (not better than predicted Dice on PED) met. 3 (rule not met) met.

    **Seen on the way, post hoc.** On the same 329 adults (SSA, BraTS-Africa held out, UCSF-PDGM)
    the deployed predicted-Dice rule catches 31 of 69 unusable masks and refuses 48 of 260 usable
    ones, 45 of them at UCSF. The entropy cut that note 72 certified on BraTS validation (beta
    0.10) catches 33 and refuses 2. On BraTS test it catches 2 of 12 where the deployed rule
    catches 4 (4 of 177 usable refused by either). Note 72 kept the deployed gate by its registered
    rule, which looks at BraTS test only, so this is no reason to switch now: it is the question
    to put to a hospital nobody has read (Warsaw protocol).

    **Limits.** Every cohort had been read before. PED is the one place where predicted Dice is the
    better signal, and the tool refuses children by age. Claim C50.

87. **AFTER SURGERY THE TOOL DRAWS THE RESECTION CAVITY AS TUMOUR, AND NOTHING IN IT NOTICES (EXPLORATORY)
    (2026-12-31).** Part 1 of `protocols/after_treatment_protocol.md` (`db51a48`, details `033c0fc`,
    both before any model saw a scan). MU-Glioma-Post, the 80 calibration and test patients
    (237 visits after treatment); three frozen models; Kaggle run `mu-today` (1.5 GPU-h, ten BraTS scans
    reproduced to 0.00003); script `scripts/after_treatment.py`; results `results/after_treatment/`.
    Every rate counts a patient once. The headline numbers were recounted without project code: equal.

    | | `neurovision` | baseline | nnU-Net |
    |---|---|---|---|
    | Dice WT / TC / ET | 0.800 / 0.666 / 0.758 | 0.789 / 0.659 / 0.729 | 0.835 / 0.654 / 0.759 |
    | Share of the cavity called tumour core | 0.48 [0.40, 0.56] | 0.45 | 0.46 |
    | Share of the cavity called whole tumour | 0.60 [0.51, 0.68] | 0.63 | 0.60 |
    | Unusable masks | 0.47 | 0.49 | 0.45 |
    | Refused by the deployed gate | 0.18 [0.11, 0.25] | 0.23 | 0.18 |
    | Unusable and let through | **0.33 [0.25, 0.41]** | 0.29 | 0.31 |

    **The published miss-rate bound does not survive treatment.** 54 cells (three models, three
    regions, three levels, two guarantees): 4 infeasible, 49 VIOLATED, 1 inconclusive (nnU-Net, whole
    tumour, 0.05, RCPS). At alpha 0.10 (CRC) the miss rate is 0.20 for WT, 0.22 to 0.25 for TC and 0.17 to
    0.20 for ET. In no earlier adult cohort was whole tumour VIOLATED for all three (nnU-Net alone, on the African
    ones).

    **What goes wrong.** The cavity is dark on T1 and T1CE and bright on T2, as necrosis is, and no
    training case had one. Of all voxels wrongly drawn as core, 61% to 70% lie in the cavity (post hoc). A
    typical patient's core volume is off by 52% to 66%. Enhancing tumour, the tissue that matters most
    after treatment, holds up better: Dice 0.73 to 0.76, 5% to 6% of the cavity called enhancing.

    **Which tumour is missed (post hoc, added the same day; `by_size.csv`).** Drawing the cavity cannot
    raise a miss rate, so something else breaks the bound: small remnants. Deployed model, threshold for
    0.10, share missed after treatment against BraTS test in the same size group:

    | Size of the reference | Core | Enhancing |
    |---|---|---|
    | under 1 cm3 | 0.60 vs 0.50 (5 BraTS cases) | **0.63 [0.45, 0.80]** vs 0.45 (7 cases) |
    | 1 to 5 cm3 | **0.34 [0.26, 0.44]** vs 0.16 | 0.38 vs 0.13 |
    | 5 to 20 cm3 | 0.14 vs 0.07 | 0.14 vs 0.06 |
    | 20 cm3 and more | 0.073 vs 0.076 | 0.064 vs 0.048 |

    So both things happen: there are more small tumours, and a tumour of the same size is missed two to
    three times as often, except the large ones. The other two models show the same order. In 49% of the
    enhancing remnants under 1 cm3 nothing is found at all. That is the size up to which surgeons
    call a resection maximal (RANO resect group, doi:10.1093/neuonc/noac193): the tool cannot be used
    to judge a resection.

    **Half the level is not enough here (post hoc, added the same day before it was read; `margin.csv`).** The margin of
    note 89 lowers the miss rate in every whole-tumour and core cell, from 1.5 to 3.1 times the promise to 1.0 to 2.1 times (median
    1.25). By the rule of note 89 (mean miss rate at most the level) it repairs 2 of 18, whole tumour at 0.20 for the baseline
    and nnU-Net. With 80 patients only two of the others are still VIOLATED; that is wide intervals, not a kept promise.

    **Written expectations.** 1 (TC at 0.10 VIOLATED for all three) met. 2 (gate refuses under 20%, silent
    failure above 0.30) met for the deployed model.

    **What follows.** Asking at upload whether the patient has been treated, and refusing if so (built
    2026-12-30), was the right answer for today's model. Whether one model can serve both situations is
    Part 2.

    **Limits.** One hospital; masks drafted by an nnU-Net and corrected by neuroradiologists, which favours
    nnU-Net-like models. Predicted Dice comes from a model trained on `neurovision` only. In two visits 1 and
    5 reference voxels lie outside the image and cannot be scored. Claim C51.

88. **THE "REAL DICOM" HAD NO SKULL, AND REMOVING IT A SECOND TIME CUTS THE TUMOUR (EXPLORATORY) (2026-12-31).** Protocol
    `protocols/skull_strip_protocol.md` (three versions, see below) and the last question of `protocols/hospital_studies_protocol.md`,
    scripts `scripts/skull_strip_study.py` and `scripts/skull_strip_score.py`, results `results/skull_strip/`. 90 BraTS test patients from
    their RSNA-MICCAI DICOM, the same registered volumes for every mask, all of it through the deployed model.

    **What the files are.** The challenge registered the scans, removed the skull and only then wrote them as DICOM, on the
    original grid (Baid et al. 2021, arXiv 2107.02314, section 2.1.1). Outside the brain they hold a median 8 mL of signal and at
    most 99 mL; a whole head from UPenn-GBM holds 1,548 to 2,613 mL. This project called them "real DICOM" from note 55 on and
    did not notice until 2026-12-31. The tool, built for heads, ran its skull removal on bare brains.

    **What that did.** A study is *bitten* if more than 10% of the reference whole tumour lies outside the brain mask.

    | Brain mask | Bitten, half B | Bitten, all 90 | Whole tumour 30% too small, all | Mean Dice WT / TC / ET |
    |---|---|---|---|---|
    | B1, T1CE, one network: the tool until now | 18 of 45 | 41 | 24 | 0.827 / 0.813 / 0.744 |
    | B2, T1 | 7 | 13 | 3 | 0.909 / 0.911 / 0.854 |
    | B3, FLAIR | 5 | 5 | 1 | 0.918 / 0.911 / 0.856 |
    | B4, B1 or B2 | 7 | 12 | 2 | 0.912 / 0.912 / 0.856 |
    | B5, B1 or B3 | 1 | 1 | 1 | 0.923 / 0.915 / 0.861 |
    | B6, any of the four sequences | 0 | 0 | 0 | 0.926 / 0.918 / 0.865 |
    | B7, T1CE, five networks ("accurate") | 22 | 51 | 29 | 0.807 / 0.758 / 0.688 |
    | S0, no second removal | 0 | 0 | 0 | 0.921 / 0.917 / 0.862 |

    The same patients on the benchmark images: 0.939 / 0.935 / 0.904. Today's mask loses 0.112 / 0.123 / 0.160 on average, S0 0.018 / 0.018 /
    0.042. **Not removing the skull twice is as good as the best of seven masks and costs nothing.** The network that HD-BET calls accurate
    is the worst here (our reading, not tested: without a skull it takes the brain's edge for one).

    **Did the tool notice?** No. With today's mask 24 masks were unusable (Dice of WT or TC under 0.7; 18 of these are among the 24 with a tumour at least 30% too small) and the gate let 21 of them through. With S0 6
    are unusable and all 6 pass. The volume range (F3, 90%) held the reference whole tumour in 55 of 90 with today's mask, in 83 with S0.

    **Position in the atlas.** The tool's registration ends a median 5.7 mm and 5.8 degrees away from the challenge's (at most 24.7 mm and
    20.3 degrees). That costs nothing measurable: with S0 the further half loses no more than the nearer one (WT -0.018 against -0.019, TC -0.013 against
    -0.024, ET -0.035 against -0.048), and no correlation points the harmful way (p at least 0.21 for the rotation).

    **Expectations of the protocol.** Met: today's mask bites at least 20% (40% of half B); the union of four at most 5% (0%); with the
    chosen mask fewer than 5% lose 30% (1 of 45). Partly: a two-pass union comes close (B5, 1 of 45), but the rule took a one-pass mask.
    Failed: the alarm (inner brain left out) caught 3 of 18 bitten studies, not 80%. Of the hospital protocol: at most 2 of the 90 lose more than
    30% without a second removal: met, none.

    **How the plan changed on the way, in order.** (1) The first rule judged a mask by the tumour alone and chose FLAIR alone (B3), which leaves out a
    median 26% of the inner brain. (2) Amendment 1 put the overlap with the brain into the rule (it would choose B6) and added turned volumes.
    (3) An hour later the missing skull was found: Amendment 2 voids both choices, because a mask for heads must be chosen on heads
    (note 91). The turned candidates and HD-BET's full setting were stopped unscored.

    **What follows.** The tool now measures the signal outside the brain mask and can recognise a study that arrives without a skull.
    Everything reported earlier for "clinical DICOM" (notes 55, 75, 85) is about stripped images stripped again. How the front end does on whole
    heads is note 91.

    **Limits.** BraTS patients; the reference is carried into the tool's frame by a rigid registration; HD-BET was not made for bare
    brains, so nothing here speaks against it. Claim C52.

89. **A HOSPITAL'S UNLABELLED SCANS DO NOT REPLACE OUTLINED ONES; ASKING FOR HALF THE LEVEL DOES MORE (EXPLORATORY)
    (2026-12-31; note 88 is kept for the brain-mask study, still running).** Protocol
    `protocols/unlabelled_site_protocol.md` (`5c0dc3d`, before the script), script `scripts/unlabelled_site.py` (`d582141`,
    before its run), results `results/unlabelled_site/`. No inference: saved curves of the three models and saved image
    statistics. All 135 published cells returned with equal weights; a second program written from the protocol agrees in
    all 270 cells.

    **The idea.** If only the images or the patients changed, theory offers a repair without outlines: count each
    calibration patient by how much they resemble the hospital's own scans. A small classifier learns that resemblance,
    from 46 image statistics (IMG) or from the volumes the model itself predicts (OUT).

    | | IMG | OUT |
    |---|---|---|
    | Violated cells repaired, whole tumour and adult core (of 24) | 11 | 12 |
    | at the levels 0.05 / 0.10 / 0.20 (of 7 / 9 / 8) | 0 / 3 / 8 | 2 / 5 / 5 |
    | Paediatric core repaired (of 9) | 0 | 0 |
    | Cells broken that were not | 2 | 10 |
    | Median mask volume of repaired cells, before and after | 0.79 to 0.96 | 0.92 to 1.59 |

    The written rule asked for 80% repaired and none broken: **no**.

    **Why it fails.** The weights fall on a handful of patients. On SSA the 187 calibration patients count as 1.4 (IMG)
    and 1.05 (OUT, deployed model). A threshold resting on one patient is luck. And in paediatric core the meaning of the
    label changed, which no weight on images can see, as expected.

    **Post hoc 1, is the method only badly tuned?** 27 usual settings. Capping the ratio at 10 helps: the best repairs 19
    of 24 and breaks none. None reaches 80%. The same weights handed to random patients repair none (15 runs), so
    resemblance does carry information.

    **Post hoc 2, is it worth the effort?** No. Fitting the threshold at HALF the promised level, with no scan from the
    hospital, repairs 20 of 24 (4 of 7, 8 of 9, 8 of 8) with masks 10% too large and a Dice change of -0.011 (medians).
    At home the price is small at 0.10 (masks 8% to 12% too large, Dice -0.015 to -0.033), negative at 0.20 (Dice +0.017 to
    +0.035) and high at 0.05 (masks 35% to 52% too large).

    **Beside outlined local cases (note 74).** In 26 cells of SSA and PED 5 to 50 outlined cases restored the promise. Half the level
    keeps it in 25 of them, and its masks have the higher median Dice in 22 (0.894 against 0.831 over the 25). A threshold fitted on 15
    cases must be very cautious; one fitted on 187 at a stricter level need not be.

    **How wrong the promise can get (published numbers, read again).** Measured over promised miss rate, CRC, all three models:
    untreated adults elsewhere, whole tumour and core: at most 2.2. Children, whole tumour: at most 1.9; children, core: 3.3 to
    11.5. After treatment (note 87), whole tumour and core: 1.5 to 3.1. Enhancing tumour in adults elsewhere: up to 2.6. At twice its level none
    of the 42 cells outside paediatric core is VIOLATED (levels 0.05 and 0.10; 41 of 42 means are below).

    **On images made worse on purpose** (added 2026-12-31, 15:32 IST; `scripts/ladder_margin.py`, committed before it ran;
    `results/ladder_margin/`; the 346 published cells of the ladder came out again). Whole tumour and core, all levels promised,
    strongest fault: half the level repairs the 4 cells that noise had broken and none of the 12 under uneven brightness. There the
    miss rate at half the level is still 1.03 to 2.28 times the promise although the masks grow to 1.0 to 2.6 times the tumour; one
    cell has no threshold. One step weaker it repairs 6 of 8. No cell is newly broken by it. So a margin covers faults of
    moderate size and not strong shading; that fault has to be noticed or removed (`shading_protocol.md`, plan item P13).

    **What follows.** A margin, as an engineer would add: fit at half the level one wants to promise, then outline a few local
    cases to CHECK it, above all whether the labels mean the same. It is no guarantee and was found by looking, so the sealed
    Warsaw cohort is asked about it in advance (question A5).

    **Limits.** Read on cohorts seen before. One simple classifier; a learned description of the images was not tried. The
    margin cannot help where labels differ (0 of 9) and is too small after treatment (2 of 18 cells, note 87). For enhancing tumour at 0.20 it is
    too small in children (0.30 to 0.35, all three models) and on SSA for two models (0.225, 0.262). And it cannot always be
    fitted: a model that misses more than half the level at its lowest threshold has none to offer. That happens on BraTS in 4
    cells that had a threshold before (enhancing tumour at 0.10 for `neurovision` and nnU-Net, at 0.05 for the baseline;
    nnU-Net tumour core at 0.05). Claim C53.

90. **TEN OUTLINED CASES ARE BETTER SPENT ON CHECKING THE LABEL THAN ON REFITTING THE THRESHOLD (EXPLORATORY)
    (2026-12-31).** Protocol `protocols/margin_check_protocol.md` (`a19c008`, `c5abea9`, before the script), script
    `scripts/margin_check.py` (`e048d92`, before its run), results `results/margin_check/`. Saved curves only.

    **The question.** Note 89: the BraTS threshold fitted at half the promised level ("the margin") mostly keeps the promise
    elsewhere, except where the label means something else. A new hospital outlines k cases. Should it use them to refit a
    threshold (note 74), or to check the margin? 1,000 random choices of the k cases per hospital, read on all other cases.

    **The check** is a bet: with stake 1, bet on each outlined case that more than alpha is missed. If the promise is true the
    money does not grow on average, so reaching 10 has a chance of at most 10%. No assumption about the distribution.

    | Outlined cases | 3 | 5 | 10 | 15 | 20 |
    |---|---|---|---|---|---|
    | Alarm in paediatric core (8 cells) | 48 to 82% | 80 to 96% | 99 to 100% | 100% | 100% |
    | False alarm where the margin holds (56 cells), highest | 0.7% | 0.4% | 0.4% | 0.4% | 0.1% |
    | Promise kept, of 60 other cells: margin with check | 56 | 56 | 56 | 56 | 56 |
    | the same: refit by CRC | 0 | 13 | 23 | 32 | 39 |

    **Reading.** Ten outlined cases expose the changed label practically always and hardly ever raise a false alarm. The same ten
    cases, used to refit, give a working threshold in 23 of 60 cells. Even with 20, where both ways work, the margin's masks
    have the higher median Dice in 29 of 38 cells. Reason: a threshold fitted on few cases must be very cautious, and at 5
    percent no threshold can be fitted below 19 cases at all.

    **What a few cases cannot do.** They cannot CONFIRM the promise. Even if nothing is missed, 90% confidence takes at least 45,
    22 and 11 cases for 0.05, 0.10 and 0.20. And the four small failures of the margin (miss rate 1.06 to 1.23 times the promise)
    raised the alarm in at most 1% of draws.

    **Expectations.** Four of five met. The first failed: 5 cases gave 90% in 5 of 8 cells, so the advice says 10.

    **Limits.** All cohorts were read before, and the margin was found on them, so "56 of 60" flatters it. PED is the only
    changed label here. The sealed Warsaw cohort tests the margin (A5), not this check. Independent recount: 176 cells agree
    within Monte Carlo error. Claim C54.

92. **A VERY SMALL TUMOUR CORE DRAWN BY THE MODEL IS OFTEN NOT THERE; A LARGER ONE ALMOST ALWAYS IS (EXPLORATORY, POST HOC)
    (2026-12-31; note 91 is kept for the whole heads).** Asked while filling the risk file: note 80 showed that `neurovision` draws a core
    in 24 of 71 UCSF patients who have none. What can a reader do with that? Saved tables only, no model ran; the numbers were
    seen before the script was written. `scripts/small_core.py`, `results/small_core/`. The limit of 1 cm3 is note 80's.

    **705 adults before treatment** (BraTS validation and test, SSA, its lockbox, UCSF), `neurovision` as the tool runs it:

        drawn                 patients   none in the reference      Dice under 0.5
        core, up to 1 cm3        35        17  (49% [31%, 66%])          24
        core, more              615         7  (1.1%)                    32
        no core                  55        47  (8 had one)
        enhancing, up to 1       48        18  (38% [24%, 53%])          28
        enhancing, more         585         2  (0.3%)                    17
        no enhancing             72        62  (10 had some)

    **It depends on who is scanned.** All 17 are from UCSF, the one cohort where many patients have no core (17 of 26 small cores there,
    65% [44%, 83%]). In the other four nobody lacks a core, and none of their 9 small ones is false.

    **The gate already objects, but not in useful words.** It cautioned or refused in 20 of the 24 false cores, saying only that the predicted
    Dice is low. So no new signal was added. The report and the page now carry a note under the volumes when the core or the enhancing
    part is missing or at most 1 cm3, with these counts, and ask the reader to check it on the scan after contrast.

    **nnU-Net cannot be helped this way:** 36 of its 53 false cores are larger than 1 cm3. Another reason why it is not the tool's model.

    **Limits.** Post hoc, on cohorts read before; one hospital supplies every false core; part of it may be label convention (note 80).
    Claim C56.

94. **THE TWO DIAMETERS OF RANO FROM THE TOOL'S OUTLINE ARE WITHIN 2 MM OF THE REFERENCE OUTLINE'S; AN HONEST RANGE FOR THEM IS WIDE
    (EXPLORATORY) (2026-12-31; note 91 is kept for the whole heads, note 93 for uneven brightness).** A volume cannot be checked by eye, two
    lines on a slice can. Protocol `protocols/two_diameters_protocol.md` (before the script), `src/neurovision/anatomy/diameters.py`,
    `scripts/two_diameters.py`, `results/diameters/`. The same rule measures the saved mask and the reference outline: no new model run,
    three models, six cohorts.

    **Enhancing tumour, `neurovision`** (patients in whom both outlines hold a measurable lesion; absolute error in mm):

        cohort            agree on "measurable"     longer: median, 90th pct     shorter: median, 90th pct
        BraTS test 189        97.9%                      0.8    5.7                    0.6    3.0
        SSA 60                98.3%                      1.6    7.4                    1.5    5.8
        BraTS-Africa 34      100%                        1.4   15.9                    1.7    6.8
        UCSF-PDGM 235         96.2%                      0.8    3.3                    0.8    3.4
        PED 99                85.9%                      2.1   16.1                    2.5   11.0

    **Rule for the tool: met.** The median error of both diameters is under 3 mm in all four adult cohorts, so the tool shows the pair.

    **The 90% range.** Fitted on BraTS validation it is about 8 mm wide and breaks its promise in 16 of 24 cells outside BraTS (three
    models, two diameters, four cohorts), and already for the longer diameter on BraTS test (`neurovision`, 15.4% [10.4%, 21.6%] outside).
    Fitted on several hospitals with the target left out it breaks in 3 of 24, none of them `neurovision`'s. The price: the tool's range is
    -10 to +14 mm for the longer and -4 to +15 mm for the shorter diameter. It is switched on together with the volume ranges.

    **Product or volume?** On the same mask, off by more than RANO's cut-offs (1.25 and 1.40, the same even growth):

        cohort               product off (three models)     volume off
        BraTS test, 177         9.0%  11.9%  10.2%            7.9%   7.3%   5.1%
        SSA, 57                19.3%  21.1%  17.5%           35.1%  33.3%  38.6%
        UCSF-PDGM, 146         11.0%  13.7%   9.6%           11.6%  10.3%  10.3%
        PED, 69                43.5%  37.7%  39.1%           40.6%  36.2%  30.4%

    On BraTS the volume is slightly steadier, on SSA the product: there the models draw the enhancing part too small in a third of the
    patients, but not too short. No difference survives a correction for the 15 tests (smallest p = 0.004, nnU-Net on SSA). So for one scan
    neither number is the better one; the literature's case for volume is about change over time, which this does not test.

    **Expectations:** all five met.

    **Limits.** The reference pair comes from an outline by our own rule, not from a doctor's ruler (note 95). Exploratory, cohorts read
    before. Median errors hide a tail: one patient in ten is off by more than 3 mm (UCSF-PDGM) to 16 mm
    (BraTS-Africa) in the longer diameter.

    **Checks.** Replayed masks gave the published Dice and volumes. A second program that tries every pair of voxels agrees on 240 of 240
    measurements, and one that rebuilds the reading stage on 750 of 750 numbers. Claim C58.

95. **AGAINST AN EXPERT'S OWN RULER THE SAME TWO DIAMETERS ARE OFF BY 5 TO 8 MM, AND A LINE THAT MAY CROSS THE CAVITY IS WORSE
    (EXPLORATORY) (2026-12-31).** Note 94 compares two outlines. Doctors do not use our rule. The public LUMIERE data (Suter et al. 2022,
    doi:10.1038/s41597-022-01881-7) hold the two diameters a neuroradiologist wrote down at 151 visits after surgery, and masks from two
    published programs. Protocol `protocols/expert_ruler_protocol.md` (before any mask was opened; the written numbers had been seen),
    `scripts/expert_ruler.py`, `results/expert_ruler/`. No model of ours is involved: this tests the way of drawing the lines.

    **Two rules.** Rule 1 looks only at the ends of a line (note 94). Rule 2 keeps the whole line inside the tumour, so it cannot cross
    the empty cavity, and makes the two lines cross. Chosen on one half of the 91 patients, checked on the other: **Rule 2**, 6.8 against
    8.5 mm, then 4.7 against 5.4 mm (mean of the median errors).

    **141 visits, 62 patients, Rule 2** (absolute error in mm, 95% interval over patients):

        masks of            longer diameter        shorter diameter      sum of products       same class of change
        HD-GLIO-AUTO         5.2 [3.9, 7.9]         3.7 [3.0, 5.6]          off by 43%            68% of 79
        DeepBraTumIA         8.2 [4.8, 16.3]        5.4 [3.7, 8.4]          off by 46%            72% of 79

    The masks' pairs are the larger ones (median +3.2 and +6.3 mm). Where the expert saw a complete response, a measurable lesion was drawn
    in 0 and 1 of 26 visits. Right after a complete resection DeepBraTumIA drew one in 51 of 78, HD-GLIO-AUTO, which learned on treated
    patients, in 2.

    **Reading.** An outline can agree with another outline to a millimetre and the pair still differ from what a doctor writes by five or
    more. Part of that is the masks, part is the doctor: two raters reached an intraclass correlation of 0.70 in Chang et al. 2019
    (doi:10.1093/neuonc/noz106). A pair from a program is a starting point to be checked, not a measurement to be copied.

    **What it changes.** For treated patients the tool will draw its lines by Rule 2. The page may not claim the 1 to 2 mm of note 94 as
    the distance from a doctor's measurement. The reading study asks readers for their own two lines (question 5).

    **Expectations:** 1 and 3 met; 2, 4 and 5 not (DeepBraTumIA: 8.2 and 5.4 mm, 45.6%; fewer false lesions than expected).

    **Limits.** One reader, one hospital, 2008 to 2017; the table does not say where a written lesion lies. Three visit names stand
    twice in the table and are left out. Independent recount: 980 measurements, none different; all tables rebuilt. Claim C59.

