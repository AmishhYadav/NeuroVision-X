# Site onboarding report: lockbox_ucsf_v4

## Summary

- Q1 Does the site look like the training data? Frozen OOD flags: CAUTION or worse 0.047 [0.024, 0.082] vs 0.100 on BraTS val (lower); REFUSE 0.017 [0.005, 0.043] vs 0.020 on BraTS val (consistent).
- Q2 Does the shipped bound hold? The shipped bound was violated for TC at α=0.05 (CRC; miss rate 0.09 [0.06, 0.13]); TC at α=0.10 (CRC; miss rate 0.14 [0.10, 0.18]).
- Q3 Can recalibration restore it? Of 18 cells: 14 FEASIBLE, 4 NEEDS_MORE_CASES. Cells needing more cases need up to 934. Install the RCPS thresholds marked yes in section 3: 6 of 9: WT/0.05 (Dice 0.90, volume x1.17); WT/0.10 (Dice 0.95, volume x0.98); WT/0.20 (Dice 0.92, volume x0.87); TC/0.20 (Dice 0.95, volume x0.94); ET/0.10 (Dice 0.90, volume x1.14); ET/0.20 (Dice 0.90, volume x0.84). They promise, for this site, at most a 0.10-chance that the miss rate exceeds alpha. Do not install these, because the bound holds there only while the mask draws far too much at TC/0.10 (Dice 0.84, volume x1.27). CRC rows are for reference: CRC promises the miss rate only on average over many recalibrations, and with few cases its threshold can be optimistic.
- Q4 Which refusal gate? β=0.05: keep the shipped gate; β=0.10: use site gate.
- Q5 Can a printed volume be trusted here? WT: the shipped 90% range covered 218 of 235 cases (INCONCLUSIVE), so keep the shipped range. TC: the shipped 90% range covered 219 of 235 cases (INCONCLUSIVE), so keep the shipped range. ET: the shipped 90% range covered 224 of 235 cases (HOLDS), so keep the shipped range.

## 1. Shift check

Cases scored: 235.

| Flag | Site rate | 95% CI | Expected (BraTS val) | Verdict |
| --- | --- | --- | --- | --- |
| CAUTION or worse | 0.047 | [0.024, 0.082] | 0.100 | lower |
| REFUSE | 0.017 | [0.005, 0.043] | 0.020 | consistent |

## 2. Shipped bound

| Region | α | Guarantee | Threshold | Miss rate | 95% CI | Verdict | Dice | Volume ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.05 | CRC | 0.100 | 0.047 | [0.035, 0.063] | inconclusive | 0.902 | 1.125 |
| WT | 0.05 | RCPS | 0.025 | 0.033 | [0.021, 0.048] | holds | 0.872 | 1.243 |
| WT | 0.10 | CRC | 0.725 | 0.095 | [0.080, 0.111] | inconclusive | 0.914 | 0.981 |
| WT | 0.10 | RCPS | 0.550 | 0.080 | [0.067, 0.097] | holds | 0.915 | 1.012 |
| WT | 0.20 | CRC | 0.970 | 0.171 | [0.156, 0.189] | holds | 0.885 | 0.864 |
| WT | 0.20 | RCPS | 0.970 | 0.171 | [0.157, 0.188] | holds | 0.885 | 0.864 |
| TC | 0.05 | CRC | 0.016 | 0.094 | [0.059, 0.132] | VIOLATED | 0.728 | 30.740 |
| TC | 0.05 | RCPS | 0.003 | 0.075 | [0.043, 0.112] | inconclusive | 0.656 | 48.584 |
| TC | 0.10 | CRC | 0.600 | 0.139 | [0.104, 0.181] | VIOLATED | 0.796 | 13.120 |
| TC | 0.10 | RCPS | 0.225 | 0.120 | [0.084, 0.161] | inconclusive | 0.768 | 16.972 |
| TC | 0.20 | CRC | 0.980 | 0.204 | [0.168, 0.244] | inconclusive | 0.801 | 6.035 |
| TC | 0.20 | RCPS | 0.960 | 0.186 | [0.150, 0.226] | inconclusive | 0.801 | 7.578 |
| ET | 0.05 | CRC | — | — | — | infeasible | — | — |
| ET | 0.05 | RCPS | — | — | — | infeasible | — | — |
| ET | 0.10 | CRC | 0.063 | 0.082 | [0.060, 0.106] | inconclusive | 0.814 | 1.099 |
| ET | 0.10 | RCPS | 0.001 | 0.057 | [0.036, 0.081] | holds | 0.780 | 1.451 |
| ET | 0.20 | CRC | 0.925 | 0.150 | [0.126, 0.176] | holds | 0.817 | 0.852 |
| ET | 0.20 | RCPS | 0.875 | 0.139 | [0.114, 0.166] | holds | 0.821 | 0.880 |

## 3. Recalibration

| Region | α | Guarantee | Install | Threshold | Floor range | Verdict | k needed | Held-out risk ± MCSE | Restoration | Dice | Volume ratio | Over-draw | Hours (k needed) | Reference k | Reference hours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.05 | RCPS | yes | 0.025 | 0.000–0.019 | FEASIBLE | — | 0.025 ± 0.001 | RESTORED | 0.902 | 1.169 | 0.187 | — | 94–94 | 94.0–94.0 |
| WT | 0.10 | RCPS | yes | 0.575 | 0.000–0.019 | FEASIBLE | — | 0.072 ± 0.001 | RESTORED | 0.950 | 0.983 | 0.067 | — | 30–40 | 30.0–40.0 |
| WT | 0.20 | RCPS | yes | 0.970 | 0.000–0.019 | FEASIBLE | — | 0.165 ± 0.001 | RESTORED | 0.916 | 0.867 | 0.029 | — | 15–20 | 15.0–20.0 |
| TC | 0.05 | RCPS | no | — | 0.018–0.064 | NEEDS_MORE_CASES | 209 | 0.075 ± 0.002 | NOT_RESTORED | — | — | — | 209.0 | 94–94 | 94.0–94.0 |
| TC | 0.10 | RCPS | no: ruins the mask | 0.002 | 0.018–0.064 | FEASIBLE | — | 0.077 ± 0.001 | RESTORED | 0.844 | 1.267 | 0.420 | — | 40–50 | 40.0–50.0 |
| TC | 0.20 | RCPS | yes | 0.900 | 0.018–0.064 | FEASIBLE | — | 0.141 ± 0.002 | RESTORED | 0.955 | 0.941 | 0.142 | — | 20–20 | 20.0–20.0 |
| ET | 0.05 | RCPS | no | — | 0.032–0.075 | NEEDS_MORE_CASES | 934 | 0.069 ± 0.002 | NOT_RESTORED | — | — | — | 934.0 | —–— | —–— |
| ET | 0.10 | RCPS | yes | 0.013 | 0.032–0.075 | FEASIBLE | — | 0.077 ± 0.001 | RESTORED | 0.902 | 1.139 | 0.204 | — | 94–94 | 94.0–94.0 |
| ET | 0.20 | RCPS | yes | 0.960 | 0.032–0.075 | FEASIBLE | — | 0.155 ± 0.001 | RESTORED | 0.900 | 0.839 | 0.100 | — | 25–25 | 25.0–25.0 |
| WT | 0.05 | CRC | no | 0.079 | 0.000–0.019 | FEASIBLE | — | 0.041 ± 0.000 | RESTORED | 0.930 | 1.091 | 0.132 | — | 25–40 | 25.0–40.0 |
| WT | 0.10 | CRC | no | 0.725 | 0.000–0.019 | FEASIBLE | — | 0.091 ± 0.000 | RESTORED | 0.946 | 0.960 | 0.057 | — | 10–15 | 10.0–15.0 |
| WT | 0.20 | CRC | no | 0.980 | 0.000–0.019 | FEASIBLE | — | 0.182 ± 0.001 | RESTORED | 0.904 | 0.846 | 0.025 | — | 5–5 | 5.0–5.0 |
| TC | 0.05 | CRC | no | — | 0.018–0.064 | NEEDS_MORE_CASES | 209 | 0.075 ± 0.001 | NOT_RESTORED | — | — | — | 209.0 | 40–50 | 40.0–50.0 |
| TC | 0.10 | CRC | no | 0.016 | 0.018–0.064 | FEASIBLE | — | 0.090 ± 0.001 | RESTORED | 0.937 | 1.100 | 0.277 | — | 15–25 | 15.0–25.0 |
| TC | 0.20 | CRC | no | 0.970 | 0.018–0.064 | FEASIBLE | — | 0.186 ± 0.001 | RESTORED | 0.945 | 0.910 | 0.126 | — | 10–10 | 10.0–10.0 |
| ET | 0.05 | CRC | no | — | 0.032–0.075 | NEEDS_MORE_CASES | 934 | 0.070 ± 0.001 | NOT_RESTORED | — | — | — | 934.0 | —–— | —–— |
| ET | 0.10 | CRC | no | 0.250 | 0.032–0.075 | FEASIBLE | — | 0.092 ± 0.001 | RESTORED | 0.931 | 1.015 | 0.151 | — | 25–25 | 25.0–25.0 |
| ET | 0.20 | CRC | no | 0.980 | 0.032–0.075 | FEASIBLE | — | 0.184 ± 0.001 | RESTORED | 0.885 | 0.807 | 0.095 | — | 10–25 | 10.0–25.0 |

## 4. Refusal gate

| β | Site fit (λ, coverage) | Cross-fit (coverage, risk) | Shipped gate on this site | Recommendation | k needed |
| --- | --- | --- | --- | --- | --- |
| 0.05 | infeasible | cov 0.597, risk 0.056 | inconclusive: λ=0.100, cov 0.489, risk 0.026 [0.005, 0.074] | keep the shipped gate | 90 |
| 0.10 | λ=0.150, cov 0.800 | cov 0.738, risk 0.055 | inconclusive: λ=0.248, cov 0.894, risk 0.133 [0.090, 0.187] | use site gate | 28 |

## 5. Volume range

| Region | Shipped range covers | 95% CI | Verdict | Misses: too small / too large | Upper/lower factor | Local factor | Held-out share of the local range | Advice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.928 (218 of 235) | [0.887, 0.957] | INCONCLUSIVE | 8 / 9 | 1.65 | 1.43 | 0.906 ± 0.001 | keep the shipped range |
| TC | 0.932 (219 of 235) | [0.892, 0.961] | INCONCLUSIVE | 7 / 9 | 5.24 | 2.57 | 0.908 ± 0.001 | keep the shipped range |
| ET | 0.953 (224 of 235) | [0.918, 0.976] | HOLDS | 8 / 3 | 3.18 | 1.81 | 0.908 ± 0.001 | keep the shipped range |

The shipped range was fitted on scans before treatment and only on preprocessed images, so it does not cover what a DICOM front end loses.

## Limitations

- With k cases the intervals are wide; read them, not just the point estimates.
- Cross-fit estimates are retrospective, not prospective validation.
- Only preprocessed (BraTS-format) inputs were assessed; the DICOM front end is not assessed.
- The OOD check is frozen on BraTS training data.
- Research software, not for clinical use.
- CRC thresholds are shown for reference only; the installed thresholds are RCPS (high-probability, per site).

## Provenance

- Site: lockbox_ucsf_v4
- Model: neurovision
- k (cases): 235
- Case ids: 235
- Git SHA: fca3af1787548342daf355bd22219ce8d3af675e
- UTC time: 2026-12-30T18:58:40.793081+00:00
- Frozen inputs (SHA-256 or count):
  - cohort: per_case_metrics.csv: `e25f515cc5eb5c277aa31aab905840fc78779700f32bdc2747c28b2d58472eb7`
  - cohort: logits_n_files: `235`
  - cohort: logits_total_bytes: `4820881346`
  - ood: model_sha256: `4cf22f4cee90f8a94ca7db64cc16aac2aaf72b109e511206c4cf384db133d461`
  - ood: thresholds_sha256: `849565cd09ae23c3542bd94fbd20ff26d25d32be1977b7fc33b3e18bf3981dff`
  - conformal_fits[neurovision]: `1b91ff01180508e6b2b1a406ffd206bc1e47339ea7d9bc59d081ae1f49e55d7f`
  - risk_gate_fits: `2345768d1f957ee4f53d52aacd7ee88f3398f7fd7608f3dd2537cc40a5fdb57a`
  - ood_model: `4cf22f4cee90f8a94ca7db64cc16aac2aaf72b109e511206c4cf384db133d461`
  - ood_thresholds: `849565cd09ae23c3542bd94fbd20ff26d25d32be1977b7fc33b3e18bf3981dff`
  - w35_table: `cab1ab8dcbcbf0817884c55e39ceece9cf95ca92a9755a88aaf00282395927b0`
  - volume_interval_fits: `b484b2444f46575628cc6c0b5078476a24b9ac2781a59afff4e58e31da18fdba`
