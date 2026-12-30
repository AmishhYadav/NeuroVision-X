# Site onboarding report: bridge_ped_v4

## Summary

- Q1 Does the site look like the training data? Frozen OOD flags: CAUTION or worse 0.505 [0.403, 0.607] vs 0.100 on BraTS val (higher than BraTS val); REFUSE 0.101 [0.050, 0.178] vs 0.020 on BraTS val (higher than BraTS val).
- Q2 Does the shipped bound hold? The shipped bound was violated for WT at α=0.05 (CRC; miss rate 0.10 [0.07, 0.13]); WT at α=0.05 (RCPS; miss rate 0.08 [0.05, 0.11]); WT at α=0.10 (CRC; miss rate 0.14 [0.11, 0.17]); TC at α=0.05 (CRC; miss rate 0.57 [0.51, 0.64]); TC at α=0.05 (RCPS; miss rate 0.52 [0.46, 0.59]); TC at α=0.10 (CRC; miss rate 0.65 [0.59, 0.71]); TC at α=0.10 (RCPS; miss rate 0.63 [0.56, 0.69]); TC at α=0.20 (CRC; miss rate 0.73 [0.68, 0.79]); TC at α=0.20 (RCPS; miss rate 0.71 [0.65, 0.76]); ET at α=0.10 (CRC; miss rate 0.35 [0.27, 0.43]); ET at α=0.10 (RCPS; miss rate 0.31 [0.24, 0.39]); ET at α=0.20 (CRC; miss rate 0.41 [0.34, 0.49]); ET at α=0.20 (RCPS; miss rate 0.40 [0.33, 0.48]).
- Q3 Can recalibration restore it? Of 18 cells: 12 UNRESTORABLE, 6 FEASIBLE. Install the RCPS thresholds marked yes in section 3: 1 of 9: WT/0.20 (Dice 0.90, volume x0.99). They promise, for this site, at most a 0.10-chance that the miss rate exceeds alpha. Do not install these, because the bound holds there only while the mask draws far too much at WT/0.05 (Dice 0.37, volume x4.28), WT/0.10 (Dice 0.76, volume x1.54). CRC rows are for reference: CRC promises the miss rate only on average over many recalibrations, and with few cases its threshold can be optimistic.
- Q4 Which refusal gate? β=0.05: keep the shipped gate; β=0.10: keep the shipped gate.
- Q5 Can a printed volume be trusted here? WT: the shipped 90% range covered 80 of 99 cases (VIOLATED), so use the local range. TC: the shipped 90% range covered 41 of 99 cases (VIOLATED), so print no range. ET: the shipped 90% range covered 77 of 99 cases (VIOLATED), so print no range.
- UNRESTORABLE (ET, TC): No threshold reaches this alpha: even its largest mask misses this much of the reference tissue, so labelling more cases cannot help. Either your label definition differs from BraTS (check it first), or the model cannot see this tissue at your site.

## 1. Shift check

Cases scored: 99.

| Flag | Site rate | 95% CI | Expected (BraTS val) | Verdict |
| --- | --- | --- | --- | --- |
| CAUTION or worse | 0.505 | [0.403, 0.607] | 0.100 | higher than BraTS val |
| REFUSE | 0.101 | [0.050, 0.178] | 0.020 | higher than BraTS val |

## 2. Shipped bound

| Region | α | Guarantee | Threshold | Miss rate | 95% CI | Verdict | Dice | Volume ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.05 | CRC | 0.100 | 0.097 | [0.068, 0.132] | VIOLATED | 0.835 | 1.195 |
| WT | 0.05 | RCPS | 0.025 | 0.080 | [0.051, 0.114] | VIOLATED | 0.812 | 1.326 |
| WT | 0.10 | CRC | 0.725 | 0.139 | [0.107, 0.174] | VIOLATED | 0.851 | 1.029 |
| WT | 0.10 | RCPS | 0.550 | 0.127 | [0.096, 0.164] | inconclusive | 0.849 | 1.065 |
| WT | 0.20 | CRC | 0.970 | 0.200 | [0.167, 0.239] | inconclusive | 0.838 | 0.896 |
| WT | 0.20 | RCPS | 0.970 | 0.200 | [0.168, 0.238] | inconclusive | 0.838 | 0.896 |
| TC | 0.05 | CRC | 0.016 | 0.573 | [0.507, 0.639] | VIOLATED | 0.493 | 0.498 |
| TC | 0.05 | RCPS | 0.003 | 0.524 | [0.455, 0.590] | VIOLATED | 0.522 | 0.597 |
| TC | 0.10 | CRC | 0.600 | 0.651 | [0.591, 0.711] | VIOLATED | 0.434 | 0.374 |
| TC | 0.10 | RCPS | 0.225 | 0.625 | [0.562, 0.688] | VIOLATED | 0.455 | 0.411 |
| TC | 0.20 | CRC | 0.980 | 0.734 | [0.679, 0.787] | VIOLATED | 0.351 | 0.277 |
| TC | 0.20 | RCPS | 0.960 | 0.707 | [0.651, 0.761] | VIOLATED | 0.381 | 0.305 |
| ET | 0.05 | CRC | — | — | — | infeasible | — | — |
| ET | 0.05 | RCPS | — | — | — | infeasible | — | — |
| ET | 0.10 | CRC | 0.063 | 0.348 | [0.274, 0.426] | VIOLATED | 0.563 | 10.913 |
| ET | 0.10 | RCPS | 0.001 | 0.315 | [0.241, 0.392] | VIOLATED | 0.535 | 14.927 |
| ET | 0.20 | CRC | 0.925 | 0.413 | [0.340, 0.487] | VIOLATED | 0.565 | 7.410 |
| ET | 0.20 | RCPS | 0.875 | 0.403 | [0.330, 0.478] | VIOLATED | 0.568 | 7.752 |

## 3. Recalibration

| Region | α | Guarantee | Install | Threshold | Floor range | Verdict | k needed | Held-out risk ± MCSE | Restoration | Dice | Volume ratio | Over-draw | Reference k | Reference hours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.05 | RCPS | no: ruins the mask | 0.000 | 0.000–0.039 | FEASIBLE | — | 0.027 ± 0.001 | RESTORED | 0.372 | 4.279 | 0.742 | 94–94 | 94.0–94.0 |
| WT | 0.10 | RCPS | no: ruins the mask | 0.004 | 0.000–0.039 | FEASIBLE | — | 0.053 ± 0.001 | RESTORED | 0.762 | 1.544 | 0.387 | 30–40 | 30.0–40.0 |
| WT | 0.20 | RCPS | yes | 0.800 | 0.000–0.039 | FEASIBLE | — | 0.144 ± 0.001 | RESTORED | 0.901 | 0.992 | 0.116 | 15–20 | 15.0–20.0 |
| TC | 0.05 | RCPS | no | — | 0.300–0.425 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | 94–94 | 94.0–94.0 |
| TC | 0.10 | RCPS | no | — | 0.300–0.425 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | 40–50 | 40.0–50.0 |
| TC | 0.20 | RCPS | no | — | 0.300–0.425 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | 20–20 | 20.0–20.0 |
| ET | 0.05 | RCPS | no | — | 0.238–0.384 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | —–— | —–— |
| ET | 0.10 | RCPS | no | — | 0.238–0.384 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | 94–94 | 94.0–94.0 |
| ET | 0.20 | RCPS | no | — | 0.238–0.384 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | 25–25 | 25.0–25.0 |
| WT | 0.05 | CRC | no | 0.001 | 0.000–0.039 | FEASIBLE | — | 0.035 ± 0.001 | RESTORED | 0.612 | 2.120 | 0.541 | 25–40 | 25.0–40.0 |
| WT | 0.10 | CRC | no | 0.050 | 0.000–0.039 | FEASIBLE | — | 0.084 ± 0.001 | RESTORED | 0.880 | 1.152 | 0.211 | 10–15 | 10.0–15.0 |
| WT | 0.20 | CRC | no | 0.960 | 0.000–0.039 | FEASIBLE | — | 0.181 ± 0.001 | RESTORED | 0.892 | 0.932 | 0.087 | 5–5 | 5.0–5.0 |
| TC | 0.05 | CRC | no | — | 0.300–0.425 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | 40–50 | 40.0–50.0 |
| TC | 0.10 | CRC | no | — | 0.300–0.425 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | 15–25 | 15.0–25.0 |
| TC | 0.20 | CRC | no | — | 0.300–0.425 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | 10–10 | 10.0–10.0 |
| ET | 0.05 | CRC | no | — | 0.238–0.384 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | —–— | —–— |
| ET | 0.10 | CRC | no | — | 0.238–0.384 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | 25–25 | 25.0–25.0 |
| ET | 0.20 | CRC | no | — | 0.238–0.384 | UNRESTORABLE | — | 0.411 | BORDERLINE | — | — | — | 10–25 | 10.0–25.0 |

## 4. Refusal gate

| β | Site fit (λ, coverage) | Cross-fit (coverage, risk) | Shipped gate on this site | Recommendation | k needed |
| --- | --- | --- | --- | --- | --- |
| 0.05 | infeasible | cov —, risk — | VIOLATED: λ=0.100, cov 0.293, risk 0.621 [0.423, 0.793] | keep the shipped gate | 90 |
| 0.10 | infeasible | cov —, risk — | VIOLATED: λ=0.248, cov 0.808, risk 0.688 [0.574, 0.787] | keep the shipped gate | 44 |

## 5. Volume range

| Region | Shipped range covers | 95% CI | Verdict | Misses: too small / too large | Upper/lower factor | Local factor | Held-out share of the local range | Advice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.808 (80 of 99) | [0.717, 0.880] | VIOLATED | 9 / 10 | 1.65 | 2.08 | 0.902 ± 0.002 | use the local range |
| TC | 0.414 (41 of 99) | [0.316, 0.518] | VIOLATED | 58 / 0 | 5.63 | 1253.63 | 0.901 ± 0.002 | print no range |
| ET | 0.778 (77 of 99) | [0.683, 0.855] | VIOLATED | 16 / 6 | 3.20 | 7.96 | 0.905 ± 0.002 | print no range |

The shipped range was fitted on scans before treatment and only on preprocessed images, so it does not cover what a DICOM front end loses.

## Limitations

- With k cases the intervals are wide; read them, not just the point estimates.
- Cross-fit estimates are retrospective, not prospective validation.
- Only preprocessed (BraTS-format) inputs were assessed; the DICOM front end is not assessed.
- The OOD check is frozen on BraTS training data.
- Research software, not for clinical use.
- CRC thresholds are shown for reference only; the installed thresholds are RCPS (high-probability, per site).

## Provenance

- Site: bridge_ped_v4
- Model: neurovision
- k (cases): 99
- Case ids: 99
- Git SHA: 7d5686861a3dc7411e6436d3fb1d25a9bbdc0e99
- UTC time: 2026-12-30T18:53:17.880669+00:00
- Frozen inputs (SHA-256 or count):
  - cohort: per_case_metrics.csv: `05be48d7405e0be8e8b8f72b732e93eac362abe5c6d14e0ed364a0aa7d1d2c1f`
  - cohort: logits_n_files: `99`
  - cohort: logits_total_bytes: `1865483454`
  - ood: model_sha256: `4cf22f4cee90f8a94ca7db64cc16aac2aaf72b109e511206c4cf384db133d461`
  - ood: thresholds_sha256: `849565cd09ae23c3542bd94fbd20ff26d25d32be1977b7fc33b3e18bf3981dff`
  - conformal_fits[neurovision]: `1b91ff01180508e6b2b1a406ffd206bc1e47339ea7d9bc59d081ae1f49e55d7f`
  - risk_gate_fits: `2345768d1f957ee4f53d52aacd7ee88f3398f7fd7608f3dd2537cc40a5fdb57a`
  - ood_model: `4cf22f4cee90f8a94ca7db64cc16aac2aaf72b109e511206c4cf384db133d461`
  - ood_thresholds: `849565cd09ae23c3542bd94fbd20ff26d25d32be1977b7fc33b3e18bf3981dff`
  - w35_table: `cab1ab8dcbcbf0817884c55e39ceece9cf95ca92a9755a88aaf00282395927b0`
  - volume_interval_fits: `b484b2444f46575628cc6c0b5078476a24b9ac2781a59afff4e58e31da18fdba`
