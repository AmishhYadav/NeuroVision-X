# Specification: reading the uneven-brightness runs

Protocol (binding): `docs/research_docs/protocols/shading_protocol.md`. Read all of it first. The runs are made by `scripts/shading_fields.py` and
`scripts/severity_ladder.py` (option `shading_dir`), on Kaggle. This script reads their tables. It runs no model.

Files to write, no others: `scripts/shading_effect.py`, `configs/analysis/shading_effect.yaml`, `tests/test_shading_effect.py`. Do not commit.

Follow `scripts/other_disease.py` and `configs/analysis/other_disease.yaml` for style (Hydra with `--config-name`-free default as that script does, `_resolve`, `overwrite`, `write_json`,
`git_revision`, the protocol path in the summary). Reuse, do not rewrite:

- `scripts.warsaw_apply`: `load_unlisted(folder, regions) -> Scored`, `bound_table({model: Scored}, cfg)`, `mcnemar_p`
- `scripts.after_treatment`: `Scored`, `bootstrap(per_patient, n_boot, seed) -> Estimate` (see `Estimate.row`)
- `neurovision.inference.gatekeeper`: `Thresholds.from_dict`, `judge_predicted_dice`, `Decision` (as in `scripts/skull_strip_score.py::gate_reading`, which gives counts; here a flag per scan is needed)
- `neurovision.uncertainty.volume_interval.clopper_pearson`

## Inputs

`scored_root` (default `outputs/shading/scored`): folders `<run>/<model>/<kind>/level<k>/{per_case.csv, curves.npz, shard_meta.json}`:

| Run | Model | Conditions |
|---|---|---|
| `val_as_is`, `val_repaired` | neurovision | none/level0, bias/level4 |
| `test_repaired` | neurovision | none/level0, bias/level2, 3, 4 |
| `test_repaired` | nnunet_gatea | none/level0, bias/level4 |
| `ssa_repaired`, `ped_repaired`, `lockbox_ssa35_repaired`, `ucsf_repaired` | neurovision | none/level0 |

`shard_meta.json` holds `brightness_repaired`; the script stops if it is not true for a `*_repaired` run and false for `val_as_is`, or if the case ids of the two sides of any comparison differ.

`fields_root` (default `outputs/shading/fields`): `<val|test|ssa|ped|lockbox_ssa35|ucsf>/strength.csv` with `case_id, kind, level, t1, t1ce, t2, flair, strength`.

Published results without repair (paths in the config):
- test, both models: `results/kaggle_kernels/w32-main/out-inhouse/severity_ladder/neurovision/<kind>/level<k>` and `.../out-nnunet-s1/severity_ladder/nnunet_gatea/<kind>/level<k>`, the same file layout
- the four other cohorts: Dice from `results/eval_ssa_neurovision/per_case_metrics.csv`, `results/eval_ped_neurovision/per_case_metrics.csv`, `results/lockbox_ssa35/eval_neurovision/per_case_metrics.csv`,
  `results/lockbox_ucsf/eval_neurovision/per_case_metrics.csv` (columns `case_id, dice_WT, dice_TC, dice_ET`); predicted Dice from `results/band_width_gate/per_case.csv` (columns `cohort` in {ssa, ped, lockbox_ssa35,
  lockbox_ucsf}, `case_id, predicted_dice_WT, predicted_dice_TC`)
- `results/severity_ladder_analysis/descriptive.csv`: published miss rates (`quantity == "realised_risk"`, `kind == "bias"`, `level_index == 4`, `method == "crc_v2"`, columns `model, region, alpha, value, verdict`)
- frozen fits: `results/conformal_v2/fits.csv` (neurovision), `results/conformal_v2_nnunet/fits.csv` (nnunet_gatea), `empty: {WT: exclude, TC: exclude, ET: zero}`; gate cuts `results/gatekeeper/thresholds.json`

## The three options

For one condition, `as_is` and `repaired` are two `Scored` objects on the same scans. An option picks one of the two rows (and curves) per scan:
`nothing` = always `as_is`; `all` = always `repaired`; `flagged` = `repaired` where the scan's strength in that condition is above the threshold, else `as_is`.

Write one function that returns a `Scored` for an option, used everywhere below.

**A silent failure**: accepted by the deployed gate (its decision on the predicted Dice of WT and TC is not REFUSE) and Dice of WT or TC below 0.7.

## Step 1: `stage=val`

1. Threshold: `np.quantile(strength of the validation scans at none:0, 0.98)`.
2. For each option: silent failures at none/level0 and at bias/level4 and their sum; mean Dice (WT, TC, ET) at none/level0 and its difference to `nothing`; number of repaired scans.
3. `eligible`: none of the three differences is below -0.005 (`nothing` is always eligible). Chosen: the eligible option with the smallest sum of silent failures; tie: the one that repairs fewer scans.
4. Output `<out_dir>/choice.json` (threshold, table, chosen, git revision, SHA-256 of the input tables) and `validation.csv`. If `choice.json` exists the stage stops unless `overwrite=true`.

## Step 2: `stage=test`

Stops if `choice.json` does not exist. Never recomputes or changes the choice. All tables have one row per option with a column `chosen`.

1. `bound.csv`: at bias/level4, both models, `bound_table` (CRC and RCPS, levels 0.05, 0.10, 0.20, regions WT and TC and ET) for each option. **Check first**: option `nothing` must return the 12 published CRC cells
   (WT and TC): value within 1e-6, same verdict; otherwise raise. Summary: of these 12 cells, per option, how many are VIOLATED, how many have a mean at or below the level.
2. `silent.csv`: neurovision at bias levels 2, 3, 4 and none/level0: per option n, refused, unusable, silent, share with Clopper-Pearson interval; exact McNemar against `nothing` (silent yes or no, same scans).
3. `price.csv`: scans as they are: test (both models) and the four other cohorts (neurovision): paired change of Dice (option minus `nothing`) per region, mean with 95% bootstrap interval (`bootstrap`, every scan its own patient, 10,000 draws,
   seed 42), and the silent failures of both sides.
4. `check.csv`: per cohort and condition: scans flagged, share with interval; without repair: silent failures, and how many of them are flagged.
5. `accuracy.csv`: mean Dice per model, condition, option and region.
6. `summary.json`: the choice, the answers, the tool rule and the expectations.

**Tool rule** (three yes or no answers for the chosen option, neurovision): (a) silent failures on test at level 4 at most 35; (b) every lower limit of the 95% interval of the Dice change on test as it is above -0.01 (WT, TC, ET);
(c) in none of the four other cohorts the mean Dice of WT or TC falls by more than 0.01. Outcome: all three: `"use the option"`. Otherwise, if (a) holds, or if at least 80% of the test scans at level 4 are flagged: `"check only, as a caution"`.
Otherwise `"nothing changes"`. If the chosen option is `nothing`, (a) is false by itself.

**Expectations** (list of `{text, met, value}` in the protocol's order): (1) flagged at level 4 at least 95% and at level 2 fewer than 50% of the test scans; (2) chosen option, level 4: silent share below 0.10; (3) chosen option: at most 4 of
the 12 cells VIOLATED; (4) option `all`: mean Dice change on test as it is above -0.01 for WT and TC; (5) more than 10% of the SSA scans flagged.

## Tests (`tests/test_shading_effect.py`)

Synthetic tables and curves, CPU, each under a second. Look at `tests/test_other_disease.py` for how a scored folder is made up. At least: the option function by hand on four scans (also that the curves follow the rows); the choice (eligibility bound, tie rule,
`nothing` always eligible) by hand; silent failures by hand, including a refused unusable mask; the test stage refuses to run without `choice.json`; a published cell that is not reproduced raises; wrong `brightness_repaired`
raises; different case ids raise; tool rule, all three outcomes; the whole run end to end on a small made-up cohort, with two or three numbers of the output checked by hand.

Run: `nice .venv/bin/python -m pytest tests/test_shading_effect.py` (no extra -q), `.venv/bin/ruff check` and `.venv/bin/black --check` on the two Python files.

## Rules of the project that matter here

No new dependency, no hardcoded path in code (config only), Python 3.11, type hints, short Google-style docstrings, `logging` not `print`. Clear code over clever code: the reader is new to deep learning. A pandas trap already met here: `table.empty` is a
property; use `table["empty"]` for a column of that name.
