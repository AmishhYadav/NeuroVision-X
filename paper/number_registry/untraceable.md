# Numbers the registry does not cover (audit of 2026-11-30, IST)

Literature figures quoted with a citation and protocol constants (alpha, delta, n, seeds,
resample counts, levels, thresholds) are not listed.

## A. No tracked machine-readable source under `results/`

| File:line (`paper/sections/`) | Number | Why |
|---|---|---|
| `05_results.tex:34`, `06_discussion.tex:11` | WT volume x1.09 to x1.14 under thick slices | Only in experiments.md note 71 and C36. `results/severity_ladder_analysis/descriptive.csv` has no volume quantity. |
| `05_results.tex:152` | paired CI [-0.133, -0.017] (nnU-Net minus deployed, SSA silent failure) | Only in note 68 and C33. The point -0.067 follows from the two taxonomy rows; the interval is stored nowhere. |
| `03_setting.tex:8`, `06_discussion.tex:2`, `07_limitations.tex:12` | 59 and 22 GPU-hours | Only in the notes and C29. |
| `03_setting.tex:8` | 12.87 M and 34.91 M parameters | 12.87 M only in docs; 34.91 M appears only in text logs (`results/sl_cpu_bridge.log`). |
| `03_setting.tex:8` | "about ten times" the U-Net's GPU time per epoch at 96^3 | Written as words; no results file. |

## B. Tracked source, but the script cannot express it (checked by hand with pandas/numpy)

The script reads one CSV or JSON file, one row or one aggregate. It cannot read `.npz` or
`.jsonl`, subtract, divide, combine files, filter on "or", or check numbers written as words.
**MISMATCH** marks a failed check.

| File:line | Number | Source and check | Result |
|---|---|---|---|
| 05:6, 05:24, 06:5 | 50 of 54 re-split cells | `conformal_v2{,_nnunet}/resplits.csv`, nnU-Net v1-grid rows removed from the first | ok |
| 05:6 | allowed 0.121 | delta + 2 x `mcse_p` = 0.1208 | ok |
| 06:5, 07:24 | "the four failures" sat at or below the ET miss floor | same files: 3 are ET alpha 0.05; the 4th is `baseline_unet3d` TC RCPS alpha 0.10 | **MISMATCH** |
| 05:6 | 6 of 6, three times; no feasible ET threshold at 0.05 | `conformal/*/realised_risk.csv`, `conformal_v2/realised.csv` | ok |
| 05:9 | four CRC intervals above 0.100; CRC-RCPS Dice gap at most 0.006 (max 0.0056) | `conformal_v2{,_nnunet}/realised.csv` | ok |
| 05 `tab_indist` | verdict column (registered CI rule, not the CSV `verdict` column) | `ci_hi` against 0.10 | ok |
| 05:51, 06:5 | CRC violated 7 / 7 / 7 of 12 | realised.csv, extended grid | ok |
| 05:51 | RCPS violated "4, 4 and 5" (dual, matched, nnU-Net) | counts are **5**, 4, 5 (dual: SSA TC 0.20; PED TC x3; PED WT 0.05) | **MISMATCH** |
| 05:54 | nnU-Net lower in 6/6 PED cells, higher in 4/6 SSA cells | realised.csv | ok |
| 05:64, 06:8 | PED TC floor 0.486 and 0.356 | `conformal_v2{,_nnunet}/curves/*/eval_ped*/curves.npz`, lowest threshold | ok |
| 05:64 | local-recalibration sweep "infeasible at PED TC for every alpha and k" | `local_recalibration/summary.csv`: alpha 0.20 feasible in up to 4.2% (matched U-Net) and 0.9% (dual) of splits; `recalibration_cost/splits_summary.csv`: up to 3.8% / 0.3%. nnU-Net is 0 | **MISMATCH** (not restorable, but not infeasible, for the two in-house models) |
| 05:67 | PED ratio 0.31 to 0.64 | `label_composition_d2/prediction_per_case.csv`, 49 held-out cases | ok |
| 05:67 | pooled PED TC floor 0.053 | `conformal/neurovision_pooled_d2/eval_d2_heldout_ped/curves.npz`: 0.05245, prints **0.052** (note 63, protocol and C31 also say 0.053) | **MISMATCH** |
| 03:25 | 4 of 1,251 BraTS cases under 5% oedema | `label_composition/reference_per_case.csv` | ok (an earlier "none" was fixed during this audit) |
| 05:34, 06:11 | WT Dice lower by 0.04 to 0.08 | descriptive.csv, clean minus level 4: 0.043 to 0.076 | ok |
| 05:77, 06:20 | about 5 / 15 labelled cases (alpha 0.20 / 0.10) | `k_needed.csv`, shifted WT CRC: 5; 15 to 20 (nnU-Net SSA is 20) | ok as "about" |
| 05:77 | nnU-Net needed no fewer cases than the in-house models | k_needed.csv: PED WT RCPS 0.20 is 15 vs 20 (dual); SSA ET CRC 0.20 is 20 vs 25 (dual) | **MISMATCH** |
| 05:77, 06:20 | RCPS about twice CRC | WT: x2 to x2.7 at 0.10, x3 to x4 at 0.20 | **loose** |
| 05:80, 06:11, 06:20 | 2.2 x volume; Dice 0.63 vs 0.89 (8 shifted CRC cells) | k_needed.csv medians: 2.195, 0.630, 0.893 | ok |
| 05:80 | ET restorable in five cells; PED ET and TC in none | k_needed.csv | ok |
| 05:80 | per-split violation "up to about 30%" | max `p_violation` at k needed = 0.337 | **loose** |
| 05:97, 07:39 | 18 of 24 contrasts inconclusive | `failure_detection/family.csv` | ok |
| 05:103, 06:17 | precision 0.88, recall 0.32, 2 of 60, 26, 12; no PED point above 0.5 | `error_budget/summary.csv`, `coverage_curve.csv` | ok |
| 05:106 | 5 / 5 / 5 cells; refused 42% and 15% | `risk_gate/cells.csv` (1 - coverage) | ok |
| 05:120 | 32 of 35 also above 3 mm | 35 - 3 (`spacing_extremes.json`) | ok |
| 05:123 | medians 0.97 / 0.73 / 0.91 over 37 | `real_dicom_v2/per_case.csv`, done and carry QC >= 0.9 | ok |
| 05:126 | 0.67 vs 0.65; 0.74 vs 0.89 | per_case.csv by `e2.json` excluded ids | ok |
| 05:126, 07:48 | 18/35 = 0.51 [0.34, 0.69] | Clopper-Pearson recomputed | ok |
| 05:132 | 6, 16, 15 | per_case.csv, e3_table.csv | ok |
| 05:135 | median 0.962 | `bridge.json` per_study | ok |
| 05:152 | -0.067 point | taxonomy rows (7 - 11) / 60 | ok |
| 05:155 | ET-only 23 of 27 (test), 21 of 26 (SSA) | `volume_endpoint/*/per_case_volumes.csv`: volume failures are **37** and **28**; ET fails in 27 / 26, alone in 23 / 21 | counts ok only if the denominator is "ET failures"; note 65 words it as "of the volume failures", which is wrong |
| 06:2, 07:54 | two empty-ET cases carry about 40% | `neurovision/eval_test` and `eval_test_baseline_unet3d` per-case: 0.0106 of 0.0267 | ok |
| 03:11 | +0.0165 on 184 cases | same files with `ref_empty_ET` false: 0.01652 | ok |
| 04:113 | carry spread at most 0.00062, median 0.00008, at most 0.0010, 50 times | `diagnostics/carry_repeat.jsonl`: max 0.000615 (rounds to **0.00061**; 0.00062 holds only as a loose bound), median 0.000077, 0.00099 | max: minor |
| 07:12 | lesion-wise 0.10 to 0.32 lower | `replay_lesionwise/*/per_case_default.csv`, the six original runs: 0.098 to 0.321 | ok (later runs reach 0.05) |
| 07:21, 07:36 | 2 of 6 and 4 of 6 predictions not met; four test cells | ledger C34, C36; realised.csv | ok |
