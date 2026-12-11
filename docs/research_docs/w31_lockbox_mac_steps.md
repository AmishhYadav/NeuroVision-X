# W3.1 lockbox one pass on the Mac — exact steps (prepared 2026-12-11)

The author chose (2026-12-11) to run the one pass on the Mac, as registered, so that OOD can be
measured. Everything up to the pass is done on Kaggle: in-house logits (`neurovision-w31-lockbox-logits`,
record `w31_lockbox_logits_2026-12-11.md`) and nnU-Net logits (`neurovision-w31-lockbox-nnunet`, record
`w31_lockbox_nnunet_signals_2026-12-11.md`). What is left is runbook steps 8 to 10 on the Mac. The Kaggle
pass notebook `neurovision-w31-lockbox-apply` is never to be run.

Rules for the whole session: one heavy job at a time, `.venv/bin/python`, nothing printed from a lockbox
metric file before step 6 here. **Step 6 runs once.** If it crashes, record the crash in the protocol,
delete `outputs/lockbox_apply/lockbox_ssa35` by hand and run it once more; nothing else counts as a reason
to re-run.

## 0. Repo state

```bash
cd ~/path/to/neurovision-x          # your clone
git status --short                  # commit or stash anything local first
git checkout main && git pull --ff-only
git rev-parse HEAD:scripts/lockbox_apply.py | cut -c1-12              # must print 624fcf6b3daf
git rev-parse HEAD:configs/analysis/lockbox_apply.yaml | cut -c1-12  # must print 139580e20616
ls outputs/lockbox_apply/lockbox_ssa35 2>/dev/null && echo "STOP: pass output already exists"
```

If either hash differs, stop: the driver changed after registration.

## 1. Pull the logits from the two Kaggle kernels (about 1 GB)

```bash
kaggle kernels output amishyadav123/neurovision-w31-lockbox-logits -p outputs/kaggle_kernels/w31-lockbox-logits/out
kaggle kernels output amishyadav123/neurovision-w31-lockbox-nnunet -p outputs/kaggle_kernels/w31-lockbox-nnunet/out
mkdir -p outputs/lockbox_ssa35
cp -R outputs/kaggle_kernels/w31-lockbox-logits/out/lockbox_ssa35/eval_* outputs/lockbox_ssa35/
cp -R outputs/kaggle_kernels/w31-lockbox-nnunet/out/lockbox_ssa35/eval_nnunet_gatea outputs/lockbox_ssa35/
for d in outputs/lockbox_ssa35/eval_*; do echo "$d $(ls $d/logits | wc -l)"; done
```

The last line must list exactly five eval dirs (`baseline_unet3d`, `neurovision`, `neurovision_heavy_aug`,
`neurovision_seed43`, `nnunet_gatea`) with 34 files each. Do not open their
`per_case_metrics.csv` or `summary.csv`.

## 2. QC signal (frozen checkpoint, nothing refitted, ~4 min)

```bash
.venv/bin/python scripts/validate_qc.py model=segqc \
    "analysis.qc_validate.cohorts=[{name:lockbox_ssa35,eval_dir:outputs/lockbox_ssa35/eval_neurovision,prep_dir:data/preprocessed/lockbox_ssa35,entropy_cache:null}]" \
    analysis.qc_validate.out_dir=outputs/lockbox_ssa35/qc \
    > outputs/lockbox_ssa35/qc_run.log 2>&1; echo "exit $?"
shasum -a 256 outputs/lockbox_ssa35/qc/per_case_lockbox_ssa35.csv
```

Exit must be 0. The Kaggle CPU run of the same command gave SHA-256
`cf7b341eb909373647e337d78d293f360931b44af71c80196077c543899a42ac`; the same hash is a good sign, a different
one is not a failure (the Mac file is the one used) but note it.

## 3. OOD signal (refit, ~25 min)

```bash
.venv/bin/python scripts/ood_score.py analysis.ood.out_dir=outputs/lockbox_ssa35/ood \
    "analysis.ood.score_cohorts=[{name:test,prep_dir:data/preprocessed/brats,split:test,eval_dir:outputs/neurovision/eval_test},{name:ssa,prep_dir:data/preprocessed/brats_ssa,split:null,eval_dir:outputs/eval_ssa_neurovision},{name:ped,prep_dir:data/preprocessed/brats_ped,split:null,eval_dir:outputs/eval_ped_neurovision},{name:lockbox_ssa35,prep_dir:data/preprocessed/lockbox_ssa35,split:null,eval_dir:null}]" \
    > outputs/lockbox_ssa35/ood_run.log 2>&1; echo "exit $?"
```

## 4. OOD acceptance rule (§Design 3b), against the frozen `outputs/ood/`

```bash
.venv/bin/python - <<'EOF'
import json, numpy as np, pandas as pd
from pathlib import Path
new, ref = Path("outputs/lockbox_ssa35/ood"), Path("outputs/ood")
m1, m0 = (json.loads((d / "model.json").read_text()) for d in (new, ref))
t1, t0 = (json.loads((d / "thresholds.json").read_text()) for d in (new, ref))
p1, p0 = np.asarray(m1["precision"], float), np.asarray(m0["precision"], float)
rel = float(np.max(np.abs(p1 - p0) / np.maximum(np.abs(p0), 1e-300)))
ok = {"features": m1["feature_names"] == m0["feature_names"], "n_fit": m1["n_fit"] == m0["n_fit"],
      "center": m1["center"] == m0["center"], "scale": m1["scale"] == m0["scale"],
      "precision": p1.shape == p0.shape and rel <= 1e-9,
      "cuts": max(abs(t1["caution_cut"] - t0["caution_cut"]), abs(t1["refuse_cut"] - t0["refuse_cut"])) <= 1e-9}
for c in ("test", "ssa", "ped"):
    a, b = pd.read_csv(new / f"{c}_ood_score.csv"), pd.read_csv(ref / f"{c}_ood_score.csv")
    ok[c] = (list(a.case_id) == list(b.case_id) and list(a.ood_flag) == list(b.ood_flag)
             and float(np.max(np.abs(a.ood_score.to_numpy() - b.ood_score.to_numpy()))) <= 1e-9)
lb = pd.read_csv(new / "lockbox_ssa35_ood_score.csv")
ok["lockbox_rows"] = len(lb) == 34 and lb.case_id.is_unique and bool(np.isfinite(lb.ood_score).all())
print("precision max rel diff", rel); print(ok); print("ACCEPTED" if all(ok.values()) else "NOT ACCEPTED")
EOF
```

This prints only comparison flags and the precision difference, no lockbox score. `ACCEPTED`: use the OOD
file in step 6. `NOT ACCEPTED`: OOD is "not measured"; run step 6 with `ood_csv=null` instead and keep the
printout for the protocol.

## 5. Last look before the pass

```bash
ls outputs/lockbox_ssa35/qc/per_case_lockbox_ssa35.csv outputs/lockbox_ssa35/ood/lockbox_ssa35_ood_score.csv
ls outputs/lockbox_apply/lockbox_ssa35 2>/dev/null && echo "STOP: pass output already exists"
```

## 6. The one pass (runs once)

```bash
.venv/bin/python scripts/lockbox_apply.py \
    registration_id=10.5281/zenodo.25076626 \
    qc_csv=outputs/lockbox_ssa35/qc/per_case_lockbox_ssa35.csv \
    ood_csv=outputs/lockbox_ssa35/ood/lockbox_ssa35_ood_score.csv \
    2>&1 | tee outputs/lockbox_ssa35/apply_run.log
```

(`ood_csv=null` instead if step 4 printed `NOT ACCEPTED`.) The YAML already points at
`outputs/lockbox_ssa35/eval_*`, the three ensemble members and `data/preprocessed/lockbox_ssa35`.

## 7. Same day: sync and push

```bash
.venv/bin/python scripts/sync_results.py dry_run=true      # check lockbox_apply, qc and ood files are listed
.venv/bin/python scripts/sync_results.py
git checkout -b w31-lockbox-result
git add results/lockbox_apply results/lockbox_ssa35
git commit -m "results(W3.1): lockbox one pass on the Mac"
git push -u origin w31-lockbox-result
```

Then send Claude the word that it is pushed. Claude writes the protocol's Result section cell by cell
against the four registered predictions, the GPU ledger and history lines, and opens the PR. Nothing else
is launched until that is committed (§B3 rule 2).
