# EXPLORATORY — capstone simulated small sites; not external validation

## Site: ssa

Installed threshold (rcps): across judged cells, the share of site attempts that installed a threshold missing more than α on unseen cases was at most 0.020 (promise: ≤ δ = 0.1); 3 of 3 judged cells kept the promise.

### What a site would install (rcps)

| k | region | alpha | n_FEASIBLE | n_NEEDS_MORE_CASES | n_UNRESTORABLE | share broken per attempt | held-out miss (mean ± MCSE) | judged | promise kept | truly unrestorable |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | ET | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | ET | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | ET | 0.200 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | TC | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | TC | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | TC | 0.200 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | WT | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | WT | 0.200 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | ET | 0.050 | 0 | 99 | 1 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | ET | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | ET | 0.200 | 22 | 78 | 0 | 0.020 | 0.156 ± 0.005 | yes | yes | no |
| 20 | TC | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | TC | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | TC | 0.200 | 89 | 11 | 0 | 0.000 | 0.072 ± 0.004 | yes | yes | no |
| 20 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | WT | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | WT | 0.200 | 100 | 0 | 0 | 0.000 | 0.065 ± 0.004 | yes | yes | no |
| 40 | ET | 0.050 | 0 | 60 | 40 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | ET | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | ET | 0.200 | 48 | 52 | 0 | 0.120 | 0.162 ± 0.008 | held-out n < 30 | - | no |
| 40 | TC | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 40 | TC | 0.100 | 55 | 45 | 0 | 0.110 | 0.062 ± 0.005 | held-out n < 30 | - | no |
| 40 | TC | 0.200 | 100 | 0 | 0 | 0.080 | 0.116 ± 0.006 | held-out n < 30 | - | no |
| 40 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 40 | WT | 0.100 | 100 | 0 | 0 | 0.080 | 0.037 ± 0.004 | held-out n < 30 | - | no |
| 40 | WT | 0.200 | 100 | 0 | 0 | 0.060 | 0.123 ± 0.005 | held-out n < 30 | - | no |

### Reference only (crc)

| k | region | alpha | n_FEASIBLE | n_NEEDS_MORE_CASES | n_UNRESTORABLE | share broken per attempt | held-out miss (mean ± MCSE) | judged | promise kept | truly unrestorable |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | ET | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | ET | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | ET | 0.200 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | TC | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | TC | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | TC | 0.200 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | WT | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | WT | 0.200 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | ET | 0.050 | 0 | 99 | 1 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | ET | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | ET | 0.200 | 22 | 78 | 0 | 0.180 | 0.241 ± 0.008 | yes | no | no |
| 20 | TC | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | TC | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | TC | 0.200 | 89 | 11 | 0 | 0.140 | 0.159 ± 0.005 | yes | yes | no |
| 20 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | WT | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | WT | 0.200 | 100 | 0 | 0 | 0.000 | 0.143 ± 0.004 | yes | yes | no |
| 40 | ET | 0.050 | 0 | 60 | 40 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | ET | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | ET | 0.200 | 48 | 52 | 0 | 0.270 | 0.202 ± 0.010 | held-out n < 30 | - | no |
| 40 | TC | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 40 | TC | 0.100 | 55 | 45 | 0 | 0.290 | 0.098 ± 0.006 | held-out n < 30 | - | no |
| 40 | TC | 0.200 | 100 | 0 | 0 | 0.270 | 0.169 ± 0.005 | held-out n < 30 | - | no |
| 40 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 40 | WT | 0.100 | 100 | 0 | 0 | 0.310 | 0.074 ± 0.004 | held-out n < 30 | - | no |
| 40 | WT | 0.200 | 100 | 0 | 0 | 0.220 | 0.168 ± 0.004 | held-out n < 30 | - | no |

A cell is judged only if at least 30 held-out cases could be scored for every recommended draw; otherwise it is not judged.

CRC promises an average over many recalibrations, not a per-site promise.

## Site: ped

Installed threshold (rcps): across judged cells, the share of site attempts that installed a threshold missing more than α on unseen cases was at most 0.030 (promise: ≤ δ = 0.1); 3 of 3 judged cells kept the promise.

Label-definition check: cells that cannot be fixed on the full cohort (ET, TC) were given a threshold in 0 of 1800 draws.

### What a site would install (rcps)

| k | region | alpha | n_FEASIBLE | n_NEEDS_MORE_CASES | n_UNRESTORABLE | share broken per attempt | held-out miss (mean ± MCSE) | judged | promise kept | truly unrestorable |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | ET | 0.050 | 0 | 76 | 24 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | ET | 0.100 | 0 | 85 | 15 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | ET | 0.200 | 0 | 97 | 3 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | TC | 0.050 | 0 | 48 | 52 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | TC | 0.100 | 0 | 67 | 33 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | TC | 0.200 | 0 | 96 | 4 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | WT | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | WT | 0.200 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | ET | 0.050 | 0 | 10 | 90 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | ET | 0.100 | 0 | 28 | 72 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | ET | 0.200 | 0 | 85 | 15 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | TC | 0.050 | 0 | 0 | 100 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | TC | 0.100 | 0 | 3 | 97 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | TC | 0.200 | 0 | 49 | 51 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | WT | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | WT | 0.200 | 100 | 0 | 0 | 0.000 | 0.073 ± 0.004 | yes | yes | no |
| 40 | ET | 0.050 | 0 | 0 | 100 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | ET | 0.100 | 0 | 1 | 99 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | ET | 0.200 | 0 | 54 | 46 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | TC | 0.050 | 0 | 0 | 100 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | TC | 0.100 | 0 | 0 | 100 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | TC | 0.200 | 0 | 6 | 94 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 40 | WT | 0.100 | 100 | 0 | 0 | 0.020 | 0.041 ± 0.003 | yes | yes | no |
| 40 | WT | 0.200 | 100 | 0 | 0 | 0.030 | 0.127 ± 0.004 | yes | yes | no |

### Reference only (crc)

| k | region | alpha | n_FEASIBLE | n_NEEDS_MORE_CASES | n_UNRESTORABLE | share broken per attempt | held-out miss (mean ± MCSE) | judged | promise kept | truly unrestorable |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | ET | 0.050 | 0 | 76 | 24 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | ET | 0.100 | 0 | 85 | 15 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | ET | 0.200 | 0 | 97 | 3 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | TC | 0.050 | 0 | 48 | 52 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | TC | 0.100 | 0 | 67 | 33 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | TC | 0.200 | 0 | 96 | 4 | 0.000 | - ± - | no threshold recommended | - | yes |
| 10 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | WT | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 10 | WT | 0.200 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | ET | 0.050 | 0 | 10 | 90 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | ET | 0.100 | 0 | 28 | 72 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | ET | 0.200 | 0 | 85 | 15 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | TC | 0.050 | 0 | 0 | 100 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | TC | 0.100 | 0 | 3 | 97 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | TC | 0.200 | 0 | 49 | 51 | 0.000 | - ± - | no threshold recommended | - | yes |
| 20 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | WT | 0.100 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 20 | WT | 0.200 | 100 | 0 | 0 | 0.120 | 0.154 ± 0.004 | yes | yes | no |
| 40 | ET | 0.050 | 0 | 0 | 100 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | ET | 0.100 | 0 | 1 | 99 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | ET | 0.200 | 0 | 54 | 46 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | TC | 0.050 | 0 | 0 | 100 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | TC | 0.100 | 0 | 0 | 100 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | TC | 0.200 | 0 | 6 | 94 | 0.000 | - ± - | no threshold recommended | - | yes |
| 40 | WT | 0.050 | 0 | 100 | 0 | 0.000 | - ± - | no threshold recommended | - | no |
| 40 | WT | 0.100 | 100 | 0 | 0 | 0.250 | 0.077 ± 0.003 | yes | yes | no |
| 40 | WT | 0.200 | 100 | 0 | 0 | 0.230 | 0.174 ± 0.004 | yes | yes | no |

A cell is judged only if at least 30 held-out cases could be scored for every recommended draw; otherwise it is not judged.

CRC promises an average over many recalibrations, not a per-site promise.

## Site gate (all sites)

| site | k | beta | n_draws | share_keep_shipped | n_fitted | mean_heldout_risk | share_risk_le_beta | mean_coverage |
|---|---|---|---|---|---|---|---|---|
| ssa | 10 | 0.050 | 100 | 1.000 | 0 | - | - | - |
| ssa | 10 | 0.100 | 100 | 1.000 | 0 | - | - | - |
| ssa | 20 | 0.050 | 100 | 1.000 | 0 | - | - | - |
| ssa | 20 | 0.100 | 100 | 1.000 | 0 | - | - | - |
| ssa | 40 | 0.050 | 100 | 1.000 | 0 | - | - | - |
| ssa | 40 | 0.100 | 100 | 1.000 | 0 | - | - | - |
| ped | 10 | 0.050 | 100 | 1.000 | 0 | - | - | - |
| ped | 10 | 0.100 | 100 | 1.000 | 0 | - | - | - |
| ped | 20 | 0.050 | 100 | 1.000 | 0 | - | - | - |
| ped | 20 | 0.100 | 100 | 1.000 | 0 | - | - | - |
| ped | 40 | 0.050 | 100 | 1.000 | 0 | - | - | - |
| ped | 40 | 0.100 | 100 | 1.000 | 0 | - | - | - |
