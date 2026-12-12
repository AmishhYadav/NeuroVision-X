# W3.1b UCSF-PDGM one pass on the Mac — exact steps (prepared 2026-12-12)

Amendment 1 (Zenodo DOI 10.5281/zenodo.25112686) §Design b–d: QC and OOD signals and the one pass run on the
author's Mac, as for SSA-35 (`w31_lockbox_mac_steps.md`). Logits come from the three Kaggle kernels recorded in
`w31b_ucsf_logits_2026-12-12.md`. The author said yes to this pass on 2026-12-12.

Rules for the whole session: one heavy job at a time, `.venv/bin/python`, nothing printed from a lockbox metric
file before step 6. **Step 6 runs once.** If it crashes, record the crash in Amendment 1, delete
`outputs/lockbox_apply/lockbox_ucsf` by hand and run it once more; nothing else counts as a reason to re-run.
Disk: about 35 GB free is needed (logits ≈ 28 GB, preprocessed arrays ≈ 7 GB).

## 0. Repo state

```bash
cd ~/path/to/neurovision-x          # your clone
git status --short                  # commit or stash anything local first
git checkout main && git pull --ff-only
git rev-parse HEAD:scripts/lockbox_apply.py | cut -c1-12              # must print 624fcf6b3daf
git rev-parse HEAD:configs/analysis/lockbox_apply.yaml | cut -c1-12  # must print 139580e20616
shasum -a 256 configs/data/splits_lockbox_ucsf.yaml                  # must start e6ca3904
ls outputs/lockbox_apply/lockbox_ucsf 2>/dev/null && echo "STOP: pass output already exists"
```

If any check differs, stop.

## 1. Pull the logits and the preprocessed cohort

```bash
K=outputs/kaggle_kernels
kaggle kernels output amishyadav123/neurovision-w31b-ucsf-logits-a -p $K/w31b-ucsf-logits-a/out
kaggle kernels output amishyadav123/neurovision-w31b-ucsf-logits-b -p $K/w31b-ucsf-logits-b/out
kaggle kernels output amishyadav123/neurovision-w31b-ucsf-nnunet   -p $K/w31b-ucsf-nnunet/out
kaggle kernels output amishyadav123/neurovision-w31b-ucsf-checks   -p $K/w31b-ucsf-checks/out
mkdir -p outputs/lockbox_ucsf data/preprocessed/lockbox_ucsf
for k in logits-a logits-b nnunet; do cp -R $K/w31b-ucsf-$k/out/lockbox_ucsf/eval_* outputs/lockbox_ucsf/; done
for d in outputs/lockbox_ucsf/eval_*; do echo "$d $(ls $d/logits | wc -l)"; done
# only the 235 registered cases (the checks output also holds the 20 bridge cases)
.venv/bin/python - <<'PY'
import shutil, yaml
from pathlib import Path
src = next(Path("outputs/kaggle_kernels/w31b-ucsf-checks/out").rglob("preprocessed"))
ids = yaml.safe_load(open("configs/data/splits_lockbox_ucsf.yaml"))["test"]
dst = Path("data/preprocessed/lockbox_ucsf")
for c in ids:
    shutil.copytree(src / c, dst / c, dirs_exist_ok=True)
print(len(ids), "cases;", len([p for p in dst.iterdir() if p.is_dir()]), "dirs in", dst)
PY
```

The loop must list exactly five eval dirs (`baseline_unet3d`, `neurovision`, `neurovision_heavy_aug`,
`neurovision_seed43`, `nnunet_gatea`) with 235 files each, and the last line must read `235 cases; 235 dirs`.
Do not open any `per_case_metrics.csv` or `summary.csv`.

## 2. QC signal (frozen checkpoint, nothing refitted)

```bash
.venv/bin/python scripts/validate_qc.py model=segqc \
    "analysis.qc_validate.cohorts=[{name:lockbox_ucsf,eval_dir:outputs/lockbox_ucsf/eval_neurovision,prep_dir:data/preprocessed/lockbox_ucsf,entropy_cache:null}]" \
    analysis.qc_validate.out_dir=outputs/lockbox_ucsf/qc \
    > outputs/lockbox_ucsf/qc_run.log 2>&1; echo "exit $?"
shasum -a 256 outputs/lockbox_ucsf/qc/per_case_lockbox_ucsf.csv
```

Exit must be 0.

## 3. OOD signal (refit, as for SSA-35)

```bash
.venv/bin/python scripts/ood_score.py analysis.ood.out_dir=outputs/lockbox_ucsf/ood \
    "analysis.ood.score_cohorts=[{name:test,prep_dir:data/preprocessed/brats,split:test,eval_dir:outputs/neurovision/eval_test},{name:ssa,prep_dir:data/preprocessed/brats_ssa,split:null,eval_dir:outputs/eval_ssa_neurovision},{name:ped,prep_dir:data/preprocessed/brats_ped,split:null,eval_dir:outputs/eval_ped_neurovision},{name:lockbox_ucsf,prep_dir:data/preprocessed/lockbox_ucsf,split:null,eval_dir:null}]" \
    > outputs/lockbox_ucsf/ood_run.log 2>&1; echo "exit $?"
```

## 4. OOD acceptance rule (W3.1 §Design 3b), against the frozen `outputs/ood/`

```bash
.venv/bin/python - <<'EOF'
import json, numpy as np, pandas as pd
from pathlib import Path
new, ref = Path("outputs/lockbox_ucsf/ood"), Path("outputs/ood")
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
lb = pd.read_csv(new / "lockbox_ucsf_ood_score.csv")
ok["lockbox_rows"] = len(lb) == 235 and lb.case_id.is_unique and bool(np.isfinite(lb.ood_score).all())
print("precision max rel diff", rel); print(ok); print("ACCEPTED" if all(ok.values()) else "NOT ACCEPTED")
EOF
```

Prints only comparison flags. `ACCEPTED`: use the OOD file in step 6. `NOT ACCEPTED`: OOD is "not measured";
run step 6 with `ood_csv=null` and keep the printout for Amendment 1.

## 5. Last look before the pass

```bash
ls outputs/lockbox_ucsf/qc/per_case_lockbox_ucsf.csv outputs/lockbox_ucsf/ood/lockbox_ucsf_ood_score.csv
ls outputs/lockbox_apply/lockbox_ucsf 2>/dev/null && echo "STOP: pass output already exists"
```

## 6. The one pass (runs once)

```bash
.venv/bin/python scripts/lockbox_apply.py \
    registration_id=10.5281/zenodo.25112686 \
    cohort=lockbox_ucsf \
    prep_dir=data/preprocessed/lockbox_ucsf \
    models.neurovision=outputs/lockbox_ucsf/eval_neurovision \
    models.baseline_unet3d=outputs/lockbox_ucsf/eval_baseline_unet3d \
    models.nnunet_gatea=outputs/lockbox_ucsf/eval_nnunet_gatea \
    "ensemble_members=[outputs/lockbox_ucsf/eval_neurovision,outputs/lockbox_ucsf/eval_neurovision_seed43,outputs/lockbox_ucsf/eval_neurovision_heavy_aug]" \
    qc_csv=outputs/lockbox_ucsf/qc/per_case_lockbox_ucsf.csv \
    ood_csv=outputs/lockbox_ucsf/ood/lockbox_ucsf_ood_score.csv \
    2>&1 | tee outputs/lockbox_ucsf/apply_run.log
```

(`ood_csv=null` instead if step 4 printed `NOT ACCEPTED`.) `out_dir` follows `cohort`, so the output lands in
`outputs/lockbox_apply/lockbox_ucsf`, separate from the SSA-35 pass.

## 7. Same day: sync and push

```bash
.venv/bin/python scripts/sync_results.py dry_run=true   # check lockbox_apply/lockbox_ucsf, qc and ood are listed
.venv/bin/python scripts/sync_results.py
git checkout -b w31b-ucsf-result
git add results/lockbox_apply results/lockbox_ucsf
git commit -m "results(W3.1b): UCSF-PDGM one pass on the Mac"
git push -u origin w31b-ucsf-result
```

Then tell Claude it is pushed. Claude writes the Amendment 1 Result section against the four registered
predictions, the ledger and history lines, and the paper update, and opens the PRs.
