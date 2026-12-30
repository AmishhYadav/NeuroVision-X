# Site onboarding report: bridge_ssa_v4

## Summary

- Q1 Does the site look like the training data? Frozen OOD flags: CAUTION or worse 0.600 [0.465, 0.724] vs 0.100 on BraTS val (higher than BraTS val); REFUSE 0.150 [0.071, 0.266] vs 0.020 on BraTS val (higher than BraTS val).
- Q2 Does the shipped bound hold? The shipped bound was violated for TC at α=0.10 (CRC; miss rate 0.17 [0.13, 0.22]); TC at α=0.20 (CRC; miss rate 0.35 [0.29, 0.41]); TC at α=0.20 (RCPS; miss rate 0.30 [0.25, 0.36]); ET at α=0.10 (CRC; miss rate 0.23 [0.17, 0.29]); ET at α=0.20 (CRC; miss rate 0.38 [0.32, 0.44]); ET at α=0.20 (RCPS; miss rate 0.35 [0.29, 0.41]).
- Q3 Can recalibration restore it? Of 18 cells: 12 FEASIBLE, 4 NEEDS_MORE_CASES, 2 UNRESTORABLE. Install the RCPS thresholds marked yes in section 3: 4 of 9: WT/0.10 (Dice 0.93, volume x1.11); WT/0.20 (Dice 0.92, volume x0.92); TC/0.20 (Dice 0.90, volume x0.97); ET/0.20 (Dice 0.85, volume x1.10). They promise, for this site, at most a 0.10-chance that the miss rate exceeds alpha. Do not install these, because the bound holds there only while the mask draws far too much at WT/0.05 (Dice 0.46, volume x3.31), TC/0.10 (Dice 0.77, volume x1.48). CRC rows are for reference: CRC promises the miss rate only on average over many recalibrations, and with few cases its threshold can be optimistic.
- Q4 Which refusal gate? β=0.05: keep the shipped gate; β=0.10: keep the shipped gate.
- Q5 Can a printed volume be trusted here? WT: the shipped 90% range covered 56 of 60 cases (INCONCLUSIVE), so keep the shipped range. TC: the shipped 90% range covered 55 of 60 cases (INCONCLUSIVE), so keep the shipped range. ET: the shipped 90% range covered 54 of 60 cases (INCONCLUSIVE), so keep the shipped range.
- UNRESTORABLE (ET): No threshold reaches this alpha: even its largest mask misses this much of the reference tissue, so labelling more cases cannot help. Either your label definition differs from BraTS (check it first), or the model cannot see this tissue at your site.

## 1. Shift check

Cases scored: 60.

| Flag | Site rate | 95% CI | Expected (BraTS val) | Verdict |
| --- | --- | --- | --- | --- |
| CAUTION or worse | 0.600 | [0.465, 0.724] | 0.100 | higher than BraTS val |
| REFUSE | 0.150 | [0.071, 0.266] | 0.020 | higher than BraTS val |

## 2. Shipped bound

| Region | α | Guarantee | Threshold | Miss rate | 95% CI | Verdict | Dice | Volume ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.05 | CRC | 0.100 | 0.055 | [0.031, 0.092] | inconclusive | 0.883 | 1.144 |
| WT | 0.05 | RCPS | 0.025 | 0.038 | [0.017, 0.071] | inconclusive | 0.852 | 1.274 |
| WT | 0.10 | CRC | 0.725 | 0.107 | [0.080, 0.145] | inconclusive | 0.894 | 0.992 |
| WT | 0.10 | RCPS | 0.550 | 0.091 | [0.065, 0.130] | inconclusive | 0.896 | 1.024 |
| WT | 0.20 | CRC | 0.970 | 0.195 | [0.165, 0.233] | inconclusive | 0.860 | 0.859 |
| WT | 0.20 | RCPS | 0.970 | 0.195 | [0.166, 0.233] | inconclusive | 0.860 | 0.859 |
| TC | 0.05 | CRC | 0.016 | 0.072 | [0.039, 0.118] | inconclusive | 0.721 | 4.714 |
| TC | 0.05 | RCPS | 0.003 | 0.049 | [0.020, 0.090] | inconclusive | 0.630 | 6.090 |
| TC | 0.10 | CRC | 0.600 | 0.171 | [0.129, 0.221] | VIOLATED | 0.784 | 2.870 |
| TC | 0.10 | RCPS | 0.225 | 0.128 | [0.089, 0.176] | inconclusive | 0.778 | 3.434 |
| TC | 0.20 | CRC | 0.980 | 0.349 | [0.295, 0.410] | VIOLATED | 0.715 | 1.134 |
| TC | 0.20 | RCPS | 0.960 | 0.298 | [0.245, 0.356] | VIOLATED | 0.739 | 1.605 |
| ET | 0.05 | CRC | — | — | — | infeasible | — | — |
| ET | 0.05 | RCPS | — | — | — | infeasible | — | — |
| ET | 0.10 | CRC | 0.063 | 0.225 | [0.170, 0.288] | VIOLATED | 0.801 | 0.872 |
| ET | 0.10 | RCPS | 0.001 | 0.145 | [0.096, 0.206] | inconclusive | 0.771 | 1.177 |
| ET | 0.20 | CRC | 0.925 | 0.377 | [0.319, 0.440] | VIOLATED | 0.727 | 0.641 |
| ET | 0.20 | RCPS | 0.875 | 0.353 | [0.295, 0.415] | VIOLATED | 0.743 | 0.670 |

## 3. Recalibration

| Region | α | Guarantee | Install | Threshold | Floor range | Verdict | k needed | Held-out risk ± MCSE | Restoration | Dice | Volume ratio | Over-draw | Reference k | Reference hours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.05 | RCPS | no: ruins the mask | 0.000 | 0.000–0.045 | FEASIBLE | — | — | INFEASIBLE † | 0.462 | 3.311 | 0.704 | 94–94 | 94.0–94.0 |
| WT | 0.10 | RCPS | yes | 0.079 | 0.000–0.045 | FEASIBLE | — | 0.025 ± 0.001 | RESTORED | 0.927 | 1.108 | 0.155 | 30–40 | 30.0–40.0 |
| WT | 0.20 | RCPS | yes | 0.925 | 0.000–0.045 | FEASIBLE | — | 0.114 ± 0.001 | RESTORED | 0.920 | 0.917 | 0.062 | 15–20 | 15.0–20.0 |
| TC | 0.05 | RCPS | no | — | 0.000–0.064 | NEEDS_MORE_CASES | — | — | INFEASIBLE | — | — | — | 94–94 | 94.0–94.0 |
| TC | 0.10 | RCPS | no: ruins the mask | 0.006 | 0.000–0.064 | FEASIBLE | — | 0.055 ± 0.001 | RESTORED | 0.765 | 1.482 | 0.397 | 40–50 | 40.0–50.0 |
| TC | 0.20 | RCPS | yes | 0.525 | 0.000–0.064 | FEASIBLE | — | 0.111 ± 0.002 | RESTORED | 0.897 | 0.971 | 0.183 | 20–20 | 20.0–20.0 |
| ET | 0.05 | RCPS | no | — | 0.050–0.150 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | —–— | —–— |
| ET | 0.10 | RCPS | no | — | 0.050–0.150 | NEEDS_MORE_CASES | — | — | INFEASIBLE | — | — | — | 94–94 | 94.0–94.0 |
| ET | 0.20 | RCPS | yes | 0.003 | 0.050–0.150 | FEASIBLE | — | 0.160 ± 0.002 | RESTORED | 0.848 | 1.103 | 0.201 | 25–25 | 25.0–25.0 |
| WT | 0.05 | CRC | no | 0.016 | 0.000–0.045 | FEASIBLE | — | 0.024 ± 0.001 | RESTORED | 0.865 | 1.276 | 0.249 | 25–40 | 25.0–40.0 |
| WT | 0.10 | CRC | no | 0.450 | 0.000–0.045 | FEASIBLE | — | 0.070 ± 0.001 | RESTORED | 0.944 | 1.012 | 0.099 | 10–15 | 10.0–15.0 |
| WT | 0.20 | CRC | no | 0.960 | 0.000–0.045 | FEASIBLE | — | 0.166 ± 0.001 | RESTORED | 0.905 | 0.885 | 0.055 | 5–5 | 5.0–5.0 |
| TC | 0.05 | CRC | no | 0.000 | 0.000–0.064 | NEEDS_MORE_CASES | — | 0.056 ± 0.001 | NOT_RESTORED | 0.544 | 2.473 | 0.616 | 40–50 | 40.0–50.0 |
| TC | 0.10 | CRC | no | 0.032 | 0.000–0.064 | FEASIBLE | — | 0.072 ± 0.001 | RESTORED | 0.858 | 1.207 | 0.303 | 15–25 | 15.0–25.0 |
| TC | 0.20 | CRC | no | 0.700 | 0.000–0.064 | FEASIBLE | — | 0.173 ± 0.002 | RESTORED | 0.896 | 0.955 | 0.167 | 10–10 | 10.0–10.0 |
| ET | 0.05 | CRC | no | — | 0.050–0.150 | UNRESTORABLE | — | — | INFEASIBLE | — | — | — | —–— | —–— |
| ET | 0.10 | CRC | no | — | 0.050–0.150 | NEEDS_MORE_CASES | — | 0.179 ± 0.002 | NOT_RESTORED | — | — | — | 25–25 | 25.0–25.0 |
| ET | 0.20 | CRC | no | 0.008 | 0.050–0.150 | FEASIBLE | — | 0.175 ± 0.002 | RESTORED | 0.852 | 1.035 | 0.163 | 10–25 | 10.0–25.0 |

† fitted on all k cases it meets α, but refitted on half the cases it does not reliably, so treat as borderline.

## 4. Refusal gate

| β | Site fit (λ, coverage) | Cross-fit (coverage, risk) | Shipped gate on this site | Recommendation | k needed |
| --- | --- | --- | --- | --- | --- |
| 0.05 | infeasible | cov —, risk — | inconclusive: λ=0.100, cov 0.100, risk 0.000 [0.000, 0.459] | keep the shipped gate | 90 |
| 0.10 | λ=0.147, cov 0.500 | cov —, risk — | inconclusive: λ=0.248, cov 0.883, risk 0.113 [0.043, 0.230] | keep the shipped gate | 44 |

## 5. Volume range

| Region | Shipped range covers | 95% CI | Verdict | Misses: too small / too large | Upper/lower factor | Local factor | Held-out share of the local range | Advice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WT | 0.933 (56 of 60) | [0.838, 0.982] | INCONCLUSIVE | 1 / 3 | 1.66 | 1.63 | 0.907 ± 0.002 | keep the shipped range |
| TC | 0.917 (55 of 60) | [0.816, 0.972] | INCONCLUSIVE | 0 / 5 | 6.38 | 6.38 | 0.901 ± 0.002 | keep the shipped range |
| ET | 0.900 (54 of 60) | [0.795, 0.962] | INCONCLUSIVE | 6 / 0 | 3.52 | 3.67 | 0.901 ± 0.002 | keep the shipped range |

The shipped range was fitted on scans before treatment and only on preprocessed images, so it does not cover what a DICOM front end loses.

## Limitations

- With k cases the intervals are wide; read them, not just the point estimates.
- Cross-fit estimates are retrospective, not prospective validation.
- Only preprocessed (BraTS-format) inputs were assessed; the DICOM front end is not assessed.
- The OOD check is frozen on BraTS training data.
- Research software, not for clinical use.
- CRC thresholds are shown for reference only; the installed thresholds are RCPS (high-probability, per site).

## Provenance

- Site: bridge_ssa_v4
- Model: neurovision
- k (cases): 60
- Case ids: 60
- Git SHA: fd2f9988c0b45537bfe5af0b77b1a1dbc3459fde
- UTC time: 2026-12-30T18:54:05.681372+00:00
- Frozen inputs (SHA-256 or count):
  - cohort: per_case_metrics.csv: `6669ccf96074d789a4c2b5f94dabadebd5b7467958862f64ea4440bccc5c7e12`
  - cohort: logits_n_files: `60`
  - cohort: logits_total_bytes: `1169760078`
  - ood: model_sha256: `4cf22f4cee90f8a94ca7db64cc16aac2aaf72b109e511206c4cf384db133d461`
  - ood: thresholds_sha256: `849565cd09ae23c3542bd94fbd20ff26d25d32be1977b7fc33b3e18bf3981dff`
  - conformal_fits[neurovision]: `1b91ff01180508e6b2b1a406ffd206bc1e47339ea7d9bc59d081ae1f49e55d7f`
  - risk_gate_fits: `2345768d1f957ee4f53d52aacd7ee88f3398f7fd7608f3dd2537cc40a5fdb57a`
  - ood_model: `4cf22f4cee90f8a94ca7db64cc16aac2aaf72b109e511206c4cf384db133d461`
  - ood_thresholds: `849565cd09ae23c3542bd94fbd20ff26d25d32be1977b7fc33b3e18bf3981dff`
  - w35_table: `cab1ab8dcbcbf0817884c55e39ceece9cf95ca92a9755a88aaf00282395927b0`
  - volume_interval_fits: `b484b2444f46575628cc6c0b5078476a24b9ac2781a59afff4e58e31da18fdba`
