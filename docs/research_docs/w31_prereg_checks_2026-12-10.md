# W3.1 checks before registration — Kaggle session `neurovision-w31-prereg-checks` (2026-12-10)

One Kaggle T4 session, `GIT_REF 7e4ca1e8db2ff7b6607b3aedadf401bffe80d0bb`, started 2026-12-10 ≈ 16:05 UTC,
**1.44 h** (`NVX_DONE session 1.44 h`; Kaggle: "Successfully ran in 5197.5 s", GPU T4 x2), hard-exit
watchdog 3 h, all exits 0. Kaggle kernel `amishyadav123/neurovision-w31-prereg-checks` (private, version 1).
Inputs: private datasets `neurovision-brats-prep`, `neurovision-brats-ssa-prep`,
`neurovision-lockbox-ssa34-prep`, `neurovision-checkpoints`.

**No model ran on a lockbox case.** The lockbox arrays were used only by the image-overlap check in
(1), which runs no model. Everything here is allowed before registration by
`preregistrations/preregistration_lockbox.md` §Design 1 and §Design 3.

Recorded from the session log and the kernel's Output tab. The per-case CSVs are still only in the
kernel output (see "Still to pull" below).

## 1. Overlap against BraTS 2021 — clean

`scripts/leakage_check.py` (image hash + coarse correlation, no model) over the 34 lockbox cases
plus all 1,251 BraTS 2021 cases (train + val + test), 1,285 cases in all, lockbox as the `test` split:

> `leakage: 0 exact groups, 0 flagged pairs, 0 split-overlap cases` (`NVX_LEAK exit 0`)

No lockbox case shares an image with, or is flagged as near-identical to, any BraTS 2021 case.
n stays 34. Output in the kernel: `leakage/`.

## 2. GPU-vs-CPU bridge — PASS for all four models

Rule (protocol §Design 3): each local model on the first 15 SSA-60 cases (already used, not lockbox)
on the T4 must match the saved CPU per-case Dice (`results/eval_ssa_<model>/per_case_metrics.csv`)
with **mean absolute difference ≤ 0.001 in every region**; a failing model runs on the CPU instead.
Settings as the lockbox pass will use them on the T4: `sw_batch_size=4`, `device=cuda`,
`save_logits=false` here (bridge only).

| Model | mean \|ΔDice\| ET | TC | WT | max \|ΔDice\| (worst region) | Verdict |
|---|---|---|---|---|---|
| `neurovision` | 0.000023 | 0.000037 | 0.000009 | 0.00022 (TC) | PASS |
| `neurovision_seed43` | 0.000048 | 0.000071 | 0.000020 | 0.00024 (TC) | PASS |
| `neurovision_heavy_aug` | 0.000204 | 0.000115 | 0.000007 | 0.00268 (ET) | PASS |
| `baseline_unet3d` | 0.000049 | 0.000073 | 0.000015 | 0.00035 (TC) | PASS |

Largest mean difference 0.0002 (heavy_aug ET), five times under the 0.001 bar. The one single-case
difference above 0.001 (heavy_aug ET, 0.0027 on one case) is inside the registered rule, which is on
the mean. So all four models may produce their lockbox logits on the T4. Run times on the T4:
3.8 / 3.4 / 3.3 / 1.7 min for 15 cases. Full numbers: `w31_prereg_checks_bridge.json`, rebuilt from the `NVX_BRIDGE` log line with the
notebook's own `json.dump(..., indent=2)` (1,394 bytes, the size Kaggle shows for `bridge.json`).

## 3. Training-set Dice of the deployed model (descriptive, exploratory)

189 random TRAIN cases (`random.Random(42).sample(train, 189)`, asserted disjoint from val and test),
scored exactly like the test split. Compared with the 189-case test set. Different cases, unpaired,
so this is a description, not a test, and it is not in `claims_and_evidence.md`.

| Model | Split | Dice ET | Dice TC | Dice WT | Dice mean |
|---|---|---|---|---|---|
| `neurovision` | train (189) | 0.8813 | 0.9259 | 0.9321 | 0.9131 |
| `neurovision` | test (189), `results/neurovision/eval_test/` | 0.8709 | 0.9161 | 0.9321 | 0.9063 |
| | train − test | +0.010 | +0.010 | 0.000 | +0.007 |
| `baseline_unet3d` | train (189) | 0.8606 | 0.9105 | 0.9282 | 0.8998 |
| `baseline_unet3d` | test (189), `results/eval_test_baseline_unet3d/` | 0.8442 | 0.9058 | 0.9276 | 0.8925 |
| | train − test | +0.016 | +0.005 | +0.001 | +0.007 |

Reading: both models score about 0.007 mean Dice higher on cases they trained on than on held-out
test cases (≈ 0.01–0.016 on ET, ~0 on WT). That is a small train–test gap: neither model is badly
overfit in-distribution. It says nothing about the SSA/PED shift. Run times: 35.4 min (`neurovision`),
15.7 min (`baseline_unet3d`) on the T4.

## Still to pull (author, on the Mac)

The per-case CSVs (`bridge_*/`, `eval_train_*/`, `leakage/`) are in the kernel output only (643 kB).
Pull them into the usual place and mirror the small files to `results/`:

```bash
kaggle kernels output amishyadav123/neurovision-w31-prereg-checks -p outputs/kaggle_kernels/w31-prereg-checks/out
.venv/bin/python scripts/sync_results.py dry_run=true   # then without dry_run
```

## What this unblocks

The commit `7e4ca1e` said "BraTS overlap check and GPU bridge still open". Both are now closed, so the
protocol is complete up to registration (runbook step 5: release tag `w3.1-prereg`, Zenodo snapshot,
DOI on the header line). That deposit is the author's step.
