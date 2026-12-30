# Site onboarding report: lockbox_ssa35_v4

## Summary

- Q1 Does the site look like the training data? Frozen OOD flags: CAUTION or worse 0.500 [0.324, 0.676] vs 0.100 on BraTS val (higher than BraTS val); REFUSE 0.147 [0.050, 0.311] vs 0.020 on BraTS val (higher than BraTS val).
- Q2 Does the shipped bound hold? The shipped bound was violated for TC at α=0.05 (CRC; miss rate 0.11 [0.06, 0.17]); TC at α=0.10 (CRC; miss rate 0.19 [0.13, 0.26]); TC at α=0.10 (RCPS; miss rate 0.16 [0.10, 0.22]); TC at α=0.20 (CRC; miss rate 0.33 [0.26, 0.40]); TC at α=0.20 (RCPS; miss rate 0.28 [0.22, 0.35]); ET at α=0.10 (CRC; miss rate 0.20 [0.12, 0.28]); ET at α=0.20 (CRC; miss rate 0.32 [0.24, 0.40]); ET at α=0.20 (RCPS; miss rate 0.30 [0.23, 0.38]).
- Q3 Can recalibration restore it? Of 18 cells: 10 FEASIBLE, 8 NEEDS_MORE_CASES. Cells needing more cases need up to 57. Install the RCPS thresholds marked yes in section 3: 2 of 9: WT/0.20 (Dice 0.94, volume x0.97); TC/0.20 (Dice 0.92, volume x1.02). They promise, for this site, at most a 0.10-chance that the miss rate exceeds alpha. Do not install these, because the bound holds there only while the mask draws far too much at WT/0.10 (Dice 0.61, volume x2.29), TC/0.10 (Dice 0.58, volume x2.21), ET/0.20 (Dice 0.80, volume x1.32). CRC rows are for reference: CRC promises the miss rate only on average over many recalibrations, and with few cases its threshold can be optimistic.
- Q4 Which refusal gate? β=0.05: keep the shipped gate; β=0.10: keep the shipped gate.
- Q5 Can a printed volume be trusted here? WT: the shipped 90% range covered 30 of 34 cases (INCONCLUSIVE), so keep the shipped range. TC: the shipped 90% range covered 31 of 34 cases (INCONCLUSIVE), so keep the shipped range. ET: the shipped 90% range covered 32 of 34 cases (INCONCLUSIVE), so keep the shipped range.

## 1. Shift check

Cases scored: 34.

| Flag | Site rate | 95% CI | Expected (BraTS val) | Verdict |
| --- | --- | --- | --- | --- |
| CAUTION or worse | 0.500 | [0.324, 0.676] | 0.100 | higher than BraTS val |
| REFUSE | 0.147 | [0.050, 0.311] | 0.020 | higher than BraTS val |

## 2. Shipped bound

| Region | α | Guarantee | Threshold | Miss rate | 95% CI | Verdict | Dice | Volume ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.05 | CRC | 0.100 | 0.083 | [0.045, 0.130] | inconclusive | 0.901 | 1.024 |
| WT | 0.05 | RCPS | 0.025 | 0.062 | [0.027, 0.106] | inconclusive | 0.874 | 1.140 |
| WT | 0.10 | CRC | 0.725 | 0.143 | [0.099, 0.198] | inconclusive | 0.899 | 0.889 |
| WT | 0.10 | RCPS | 0.550 | 0.125 | [0.083, 0.177] | inconclusive | 0.905 | 0.918 |
| WT | 0.20 | CRC | 0.970 | 0.238 | [0.190, 0.293] | inconclusive | 0.849 | 0.772 |
| WT | 0.20 | RCPS | 0.970 | 0.238 | [0.191, 0.295] | inconclusive | 0.849 | 0.772 |
| TC | 0.05 | CRC | 0.016 | 0.108 | [0.058, 0.171] | VIOLATED | 0.825 | 194.789 |
| TC | 0.05 | RCPS | 0.003 | 0.077 | [0.033, 0.135] | inconclusive | 0.757 | 267.868 |
| TC | 0.10 | CRC | 0.600 | 0.191 | [0.130, 0.263] | VIOLATED | 0.830 | 97.110 |
| TC | 0.10 | RCPS | 0.225 | 0.157 | [0.100, 0.225] | VIOLATED | 0.840 | 125.242 |
| TC | 0.20 | CRC | 0.980 | 0.325 | [0.263, 0.398] | VIOLATED | 0.760 | 8.583 |
| TC | 0.20 | RCPS | 0.960 | 0.279 | [0.219, 0.352] | VIOLATED | 0.784 | 33.900 |
| ET | 0.05 | CRC | — | — | — | infeasible | — | — |
| ET | 0.05 | RCPS | — | — | — | infeasible | — | — |
| ET | 0.10 | CRC | 0.063 | 0.195 | [0.121, 0.284] | VIOLATED | 0.813 | 1.072 |
| ET | 0.10 | RCPS | 0.001 | 0.144 | [0.069, 0.235] | inconclusive | 0.787 | 1.485 |
| ET | 0.20 | CRC | 0.925 | 0.316 | [0.245, 0.397] | VIOLATED | 0.769 | 0.713 |
| ET | 0.20 | RCPS | 0.875 | 0.296 | [0.226, 0.379] | VIOLATED | 0.780 | 0.738 |

## 3. Recalibration

| Region | α | Guarantee | Install | Threshold | Floor range | Verdict | k needed | Held-out risk ± MCSE | Restoration | Dice | Volume ratio | Over-draw | Hours (k needed) | Reference k | Reference hours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.05 | RCPS | no | — | 0.000–0.085 | NEEDS_MORE_CASES | — | — | INFEASIBLE | — | — | — | — | 94–94 | 94.0–94.0 |
| WT | 0.10 | RCPS | no: ruins the mask | 0.002 | 0.000–0.085 | FEASIBLE | — | — | INFEASIBLE † | 0.607 | 2.288 | 0.521 | — | 30–40 | 30.0–40.0 |
| WT | 0.20 | RCPS | yes | 0.550 | 0.000–0.085 | FEASIBLE | — | 0.056 ± 0.001 | RESTORED | 0.943 | 0.969 | 0.045 | — | 15–20 | 15.0–20.0 |
| TC | 0.05 | RCPS | no | — | 0.000–0.094 | NEEDS_MORE_CASES | 57 | — | INFEASIBLE | — | — | — | 57.0 | 94–94 | 94.0–94.0 |
| TC | 0.10 | RCPS | no: ruins the mask | 0.000 | 0.000–0.094 | FEASIBLE | — | — | INFEASIBLE † | 0.584 | 2.213 | 0.572 | — | 40–50 | 40.0–50.0 |
| TC | 0.20 | RCPS | yes | 0.063 | 0.000–0.094 | FEASIBLE | — | 0.081 ± 0.002 | RESTORED | 0.924 | 1.021 | 0.128 | — | 20–20 | 20.0–20.0 |
| ET | 0.05 | RCPS | no | — | 0.018–0.173 | NEEDS_MORE_CASES | — | — | INFEASIBLE | — | — | — | — | —–— | —–— |
| ET | 0.10 | RCPS | no | — | 0.018–0.173 | NEEDS_MORE_CASES | — | — | INFEASIBLE | — | — | — | — | 94–94 | 94.0–94.0 |
| ET | 0.20 | RCPS | no: ruins the mask | 0.000 | 0.018–0.173 | FEASIBLE | — | 0.179 ± 0.003 | RESTORED | 0.803 | 1.315 | 0.291 | — | 25–25 | 25.0–25.0 |
| WT | 0.05 | CRC | no | 0.000 | 0.000–0.085 | NEEDS_MORE_CASES | — | — | INFEASIBLE | 0.438 | 3.566 | 0.684 | — | 25–40 | 25.0–40.0 |
| WT | 0.10 | CRC | no | 0.050 | 0.000–0.085 | FEASIBLE | — | 0.052 ± 0.001 | RESTORED | 0.916 | 1.108 | 0.128 | — | 10–15 | 10.0–15.0 |
| WT | 0.20 | CRC | no | 0.875 | 0.000–0.085 | FEASIBLE | — | 0.153 ± 0.002 | RESTORED | 0.930 | 0.901 | 0.023 | — | 5–5 | 5.0–5.0 |
| TC | 0.05 | CRC | no | — | 0.000–0.094 | NEEDS_MORE_CASES | 57 | — | INFEASIBLE | — | — | — | 57.0 | 40–50 | 40.0–50.0 |
| TC | 0.10 | CRC | no | 0.002 | 0.000–0.094 | FEASIBLE | — | 0.086 ± 0.001 | RESTORED | 0.821 | 1.361 | 0.333 | — | 15–25 | 15.0–25.0 |
| TC | 0.20 | CRC | no | 0.425 | 0.000–0.094 | FEASIBLE | — | 0.159 ± 0.002 | RESTORED | 0.916 | 0.953 | 0.083 | — | 10–10 | 10.0–10.0 |
| ET | 0.05 | CRC | no | — | 0.018–0.173 | NEEDS_MORE_CASES | — | — | INFEASIBLE | — | — | — | — | —–— | —–— |
| ET | 0.10 | CRC | no | — | 0.018–0.173 | NEEDS_MORE_CASES | — | 0.179 ± 0.004 | NOT_RESTORED | — | — | — | — | 25–25 | 25.0–25.0 |
| ET | 0.20 | CRC | no | 0.016 | 0.018–0.173 | FEASIBLE | — | 0.168 ± 0.002 | RESTORED | 0.880 | 1.048 | 0.154 | — | 10–25 | 10.0–25.0 |

† fitted on all k cases it meets α, but refitted on half the cases it does not reliably, so treat as borderline.

## 4. Refusal gate

| β | Site fit (λ, coverage) | Cross-fit (coverage, risk) | Shipped gate on this site | Recommendation | k needed |
| --- | --- | --- | --- | --- | --- |
| 0.05 | infeasible | cov —, risk — | inconclusive: λ=0.100, cov 0.206, risk 0.000 [0.000, 0.410] | keep the shipped gate | 90 |
| 0.10 | infeasible | cov —, risk — | inconclusive: λ=0.248, cov 0.912, risk 0.065 [0.008, 0.214] | keep the shipped gate | 44 |

## 5. Volume range

| Region | Shipped range covers | 95% CI | Verdict | Misses: too small / too large | Upper/lower factor | Local factor | Held-out share of the local range | Advice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.882 (30 of 34) | [0.725, 0.967] | INCONCLUSIVE | 4 / 0 | 1.71 | 2.16 | 0.940 ± 0.002 | keep the shipped range |
| TC | 0.912 (31 of 34) | [0.763, 0.981] | INCONCLUSIVE | 2 / 1 | 5.62 | 8.30 | 0.943 ± 0.002 | keep the shipped range |
| ET | 0.941 (32 of 34) | [0.803, 0.993] | INCONCLUSIVE | 2 / 0 | 3.39 | 2.89 | 0.939 ± 0.002 | keep the shipped range |

The shipped range was fitted on scans before treatment and only on preprocessed images, so it does not cover what a DICOM front end loses.

## Limitations

- With k cases the intervals are wide; read them, not just the point estimates.
- Cross-fit estimates are retrospective, not prospective validation.
- Only preprocessed (BraTS-format) inputs were assessed; the DICOM front end is not assessed.
- The OOD check is frozen on BraTS training data.
- Research software, not for clinical use.
- CRC thresholds are shown for reference only; the installed thresholds are RCPS (high-probability, per site).

## Provenance

- Site: lockbox_ssa35_v4
- Model: neurovision
- k (cases): 34
- Case ids: 34
- Git SHA: fd2f9988c0b45537bfe5af0b77b1a1dbc3459fde
- UTC time: 2026-12-30T18:54:25.638861+00:00
- Frozen inputs (SHA-256 or count):
  - cohort: per_case_metrics.csv: `deb52f8dad40b1b20dfee6c370e3667fb04a1041756ee4e5bc916b7e2c860da8`
  - cohort: logits_n_files: `34`
  - cohort: logits_total_bytes: `629307524`
  - ood: model_sha256: `4cf22f4cee90f8a94ca7db64cc16aac2aaf72b109e511206c4cf384db133d461`
  - ood: thresholds_sha256: `849565cd09ae23c3542bd94fbd20ff26d25d32be1977b7fc33b3e18bf3981dff`
  - conformal_fits[neurovision]: `1b91ff01180508e6b2b1a406ffd206bc1e47339ea7d9bc59d081ae1f49e55d7f`
  - risk_gate_fits: `2345768d1f957ee4f53d52aacd7ee88f3398f7fd7608f3dd2537cc40a5fdb57a`
  - ood_model: `4cf22f4cee90f8a94ca7db64cc16aac2aaf72b109e511206c4cf384db133d461`
  - ood_thresholds: `849565cd09ae23c3542bd94fbd20ff26d25d32be1977b7fc33b3e18bf3981dff`
  - w35_table: `cab1ab8dcbcbf0817884c55e39ceece9cf95ca92a9755a88aaf00282395927b0`
  - volume_interval_fits: `b484b2444f46575628cc6c0b5078476a24b9ac2781a59afff4e58e31da18fdba`
