# W3.1 lockbox one pass, steps 3a (nnU-Net) and 3b (QC and OOD signals) — 2026-12-11

Registered protocol: `docs/research_docs/preregistrations/preregistration_lockbox.md`, Zenodo DOI
10.5281/zenodo.25076626. This note records the two steps that sit between the in-house logits
(`w31_lockbox_logits_2026-12-11.md`) and `scripts/lockbox_apply.py`. Both ran on Kaggle because the author
was away from the Mac. **`lockbox_apply.py` has not run.** No lockbox metric, signal value or summary was
printed or read in either session.

## Step 3a, nnU-Net Gate A logits (Kaggle T4)

- Kernel `amishyadav123/neurovision-w31-lockbox-nnunet` v1, GPU T4, `GIT_REF
  a8ebb45c5fede7c6969bdecc5126297c30c58fd7`. The notebook asserts the protocol header at that SHA carries
  the DOI, and that `git diff --stat ca6c9db..GIT_REF` over the nnU-Net code path is empty (log:
  `NVX_CODE_DIFF_VS_W26: ''`), so the code is the code of the W2.6 probability export
  (`neurovision-w26-nnunet-probs`, bridge PASS vs note 62).
- Route: `scripts/nnunet_predict_probs.py` from the preprocessed arrays (the W2.6 route), not
  `scripts/nnunet_predict_session.py` which §Design 3a names. The probabilities land in the eval-dir layout
  `configs/analysis/lockbox_apply.yaml` documents ("the same layout as outputs/nnunet_gatea_probs/eval_test",
  i.e. the W2.6 output), the layout the driver bridge (§Design, 2026-12-03) reproduced the nnU-Net cells
  from. Model: Gate A `checkpoint_final.pth` from the `neurovision-gatea-s7` output, mirroring TTA on,
  `min_dice_wt_sanity=0.3` as for SSA/PED in W2.6. Split: `test` of `configs/data/splits_lockbox_ssa35.yaml`.
- Result: exit 0, 34/34 logit files (`COMPLETE`, `eval_config.yaml`, `logits/`,
  `nnunet_probs_summary.json`, `per_case_metrics.csv`, `summary.csv`), two predict calls of 25 and 9 cases,
  8.24 s/case, 7.0 min; session 520 s (0.14 GPU-h). The per-case Dice lines were filtered out of the log.

## Step 3b, QC and OOD signal files (Kaggle CPU)

Kernel `amishyadav123/neurovision-w31-lockbox-signals`, no accelerator, same `GIT_REF`. Inputs: the lockbox
prep, the `neurovision` eval dir from step 3a, `neurovision__qc__best.pt` (dataset
`neurovision-checkpoints`), and the BraTS, SSA and PED prep datasets for the OOD refit. Script output went to
log files in the kernel output; only exit codes and checks were printed.

- **v1 failed after both scripts finished** (QC exit 0 in 4.1 min, OOD exit 0 in 37.1 min): the notebook's
  own acceptance cell crashed writing JSON (`Object of type bool is not JSON serializable`, a NumPy bool).
  A bug in the notebook, not in the scripts. Fixed (`default=` for `json.dumps`, `bool(qc_ok)`), the fixed
  cells were run locally on the tracked `results/ood/` files before the rerun, and the input search was
  narrowed from a full `rglob` (10 min) to fixed globs. Nothing in v1's output was read.
- **v2 complete** (session 0.48 h, CPU):
  - QC: `scripts/validate_qc.py model=segqc device=cpu`, frozen checkpoint, one cohort
    (`lockbox_ssa35`, `entropy_cache: null`): exit 0, 3.2 min; `per_case_lockbox_ssa35.csv` has the 34
    ids and finite `qc_pred_WT` / `qc_pred_TC`. SHA-256
    `cf7b341eb909373647e337d78d293f360931b44af71c80196077c543899a42ac`.
  - OOD: `scripts/ood_score.py` with the lockbox appended to the default `test`, `ssa`, `ped` score cohorts
    (eval dirs from the tracked `results/`), refit from the train features: exit 0, 25.4 min.
  - **OOD acceptance rule (§Design 3b): FAILED.** Compared with the tracked `results/ood/` (the synced copy
    of `outputs/ood/`):

    | Check | Result |
    |---|---|
    | feature names, `n_fit` (875) | equal |
    | `center`, `scale` | **not equal** |
    | `precision`, largest relative difference | **0.0385** (bar 1e-9) |
    | caution / refuse cut, absolute difference | **2.28e-6 / 5.76e-6** (bar 1e-9) |
    | test / SSA / PED scores, largest absolute difference | **9.88e-5 / 7.81e-5 / 3.38e-5** (bar 1e-9) |
    | lockbox rows | 34 ids, all finite |

    The Mac rehearsal on SSA-60 (2026-12-10) reproduced the frozen run to 1.2e-14. The Kaggle refit does not:
    the features are float32 reductions (percentiles, skew, kurtosis) and differ at about 1e-5 relative on
    this machine and library stack, which the precision matrix amplifies. Under the registered rule OOD is
    therefore **not measured** if the one pass runs with this file; the lockbox OOD scores
    (`lockbox_ssa35_ood_score.csv`, SHA-256
    `190ba01a215e181588d82d43184c7c07e29d145536d2bcdc3a5bc08fa77ce852`) are not to be used.

## Where the one pass stands

Everything `lockbox_apply.py` needs exists on Kaggle except an OOD file that passes the acceptance rule.
Because the pass runs once and cannot be repeated, the choice between running it now (OOD "not measured",
§Design 3c on Kaggle CPU instead of the Mac) and running it on the Mac (OOD measured, as registered) is the
author's. The pass notebook (`neurovision-w31-lockbox-apply`) is built and dry-run tested but has never been
executed.

On the Mac, the equivalent is runbook steps 8 and 9 with the logits pulled from the two kernels:

    kaggle kernels output amishyadav123/neurovision-w31-lockbox-logits -p outputs/
    kaggle kernels output amishyadav123/neurovision-w31-lockbox-nnunet -p outputs/

then check that the eval dirs sit at `outputs/lockbox_ssa35/eval_*`, the paths
`configs/analysis/lockbox_apply.yaml` reads, before step 9.
