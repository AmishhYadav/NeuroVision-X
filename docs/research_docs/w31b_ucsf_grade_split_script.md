# W3.1b: exploratory WHO-grade split of the UCSF-PDGM L1 cells

Amendment 1, exploratory and descriptive, not gating. No tests. Output:
`results/lockbox_apply/lockbox_ucsf/grade_split.csv`. No model and no `lockbox_apply.py` rerun.

- Metadata: `data/external/ucsf_pdgm/UCSF-PDGM-metadata_v5.csv` (untracked, local; HF copy MedOtter/UCSF-PDGM)
- Metadata sha256: `afc1c23a0eb0597b56e603741e72f2308b4860281187cd3808e05b7a0116fd78`
- Case IDs are matched by patient number (`-004` in the CSV, `-0004` in the curves). The six `_FUxxxd`
  follow-up rows are skipped; none of their patient numbers is in the 235-case cohort.
- Where the convention is `exclude`, cases with an empty reference are dropped, so `n` per group is smaller.
- Percentile bootstrap, 10,000 resamples, `default_rng(42)` afresh for each row and group.

Run: `python3 grade_split.py <repo> <metadata.csv>` (numpy 2.0.2)

## Script

```python
"""W3.1b exploratory: WHO-grade split (2-3 vs 4) of the UCSF-PDGM L1 cells. No tests, descriptive."""
import csv, hashlib, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

repo, meta = Path(sys.argv[1]), Path(sys.argv[2])
base = repo / "results/lockbox_apply/lockbox_ucsf"


def key(case_id):
    """UCSF-PDGM-004 (metadata) and UCSF-PDGM-0004 (curves) are the same patient."""
    m = re.match(r"UCSF-PDGM-0*(\d+)", case_id)
    return int(m.group(1))


rows = list(csv.DictReader(meta.open(encoding="utf-8-sig")))
grade = {}
followups = [r["ID"] for r in rows if "_FU" in r["ID"]]  # repeat scans of a patient, not cohort cases
print(f"metadata rows {len(rows)}; follow-up rows skipped {len(followups)}: {', '.join(followups)}")
for r in rows:
    if r["ID"] in followups:
        continue
    k = key(r["ID"])
    assert k not in grade, f"duplicate patient number {k}"
    grade[k] = int(r["WHO CNS Grade"])

realised = list(csv.DictReader((base / "realised.csv").open()))
curves, case_grades = {}, None
for model in sorted({r["model"] for r in realised}):
    curves[model] = np.load(base / f"curves/{model}/eval_{model}/curves.npz")
    for region in ("ET", "TC", "WT"):
        ids = [str(c) for c in curves[model][f"{region}__case_ids"]]
        assert len(ids) == 235 and len({key(c) for c in ids}) == 235
        g = [grade[key(c)] for c in ids]
        assert case_grades is None or ids == case_grades[0]
        case_grades = (ids, g)
counts = Counter(case_grades[1])
print(f"metadata sha256 {hashlib.sha256(meta.read_bytes()).hexdigest()}")
print(f"mapped cases {len(case_grades[0])}; grade counts {dict(sorted(counts.items()))}")

out, checked, worst = [], 0, 0.0
for r in realised:
    if not r["threshold"]:
        continue
    z, region = curves[r["model"]], r["region"]
    th = z["thresholds"]
    idx = np.flatnonzero(np.isclose(th, float(r["threshold"]), rtol=1e-9, atol=0.0))
    assert idx.size == 1, f"threshold {r['threshold']} not on grid"
    fn = z[f"{region}__fn_voxels"][:, idx[0]].astype(float)
    gt = z[f"{region}__gt_voxels"].astype(float)
    g = np.array([grade[key(str(c))] for c in z[f"{region}__case_ids"]])
    loss = np.divide(fn, gt, out=np.zeros_like(fn), where=gt > 0)
    assert r["empty"] in ("zero", "exclude")
    keep = gt > 0 if r["empty"] == "exclude" else np.ones(gt.size, dtype=bool)
    diff = abs(loss[keep].mean() - float(r["mean_miss_rate"]))
    worst, checked = max(worst, diff), checked + 1
    if diff > 1e-9 or int(keep.sum()) != int(float(r["n"])):
        sys.exit(f"GATE FAIL {r['model']} {region} {r['alpha']} {r['guarantee']}: "
                 f"diff {diff:.3g}, n {int(keep.sum())} vs {r['n']}")
    for name, sel in (("2-3", np.isin(g, [2, 3])), ("4", g == 4)):
        x = loss[keep & sel]
        rng = np.random.default_rng(42)
        boot = x[rng.integers(0, x.size, size=(10_000, x.size))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out.append([r["model"], region, r["alpha"], r["guarantee"], r["empty"], r["threshold"],
                    name, x.size, float(x.mean()), float(lo), float(hi)])

print(f"GATE PASS: {checked} rows with a threshold (of {len(realised)}), max |diff| {worst:.3g}, n matches")
with (base / "grade_split.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("model,region,alpha,guarantee,empty,threshold,group,n,mean_miss_rate,ci_lo,ci_hi".split(","))
    w.writerows(out)
print(f"wrote {len(out)} rows")
print("\nalpha 0.10 CRC, TC and WT")
for o in out:
    if o[2] == "0.1" and o[3] == "crc" and o[1] in ("TC", "WT"):
        print(f"{o[0]:16s} {o[1]} {o[6]:3s} n={o[7]:3d} mean={o[8]:.4f} [{o[9]:.4f}, {o[10]:.4f}]")
```

## Stdout

```text
metadata rows 501; follow-up rows skipped 6: UCSF-PDGM-0429_FU003d, UCSF-PDGM-0396_FU175d, UCSF-PDGM-0409_FU001d, UCSF-PDGM-0431_FU001d, UCSF-PDGM-0391_FU016d, UCSF-PDGM-0433_FU007d
metadata sha256 afc1c23a0eb0597b56e603741e72f2308b4860281187cd3808e05b7a0116fd78
mapped cases 235; grade counts {2: 56, 3: 43, 4: 136}
GATE PASS: 50 rows with a threshold (of 54), max |diff| 0, n matches
wrote 100 rows

alpha 0.10 CRC, TC and WT
neurovision      TC 2-3 n= 28 mean=0.4748 [0.3258, 0.6292]
neurovision      TC 4   n=136 mean=0.0704 [0.0543, 0.0897]
neurovision      WT 2-3 n= 99 mean=0.1085 [0.0801, 0.1426]
neurovision      WT 4   n=136 mean=0.0845 [0.0723, 0.0980]
baseline_unet3d  TC 2-3 n= 28 mean=0.3928 [0.2551, 0.5399]
baseline_unet3d  TC 4   n=136 mean=0.0705 [0.0531, 0.0911]
baseline_unet3d  WT 2-3 n= 99 mean=0.0928 [0.0627, 0.1297]
baseline_unet3d  WT 4   n=136 mean=0.0808 [0.0690, 0.0941]
nnunet_gatea     TC 2-3 n= 28 mean=0.3210 [0.1978, 0.4553]
nnunet_gatea     TC 4   n=136 mean=0.0655 [0.0494, 0.0851]
nnunet_gatea     WT 2-3 n= 99 mean=0.0747 [0.0510, 0.1043]
nnunet_gatea     WT 4   n=136 mean=0.0744 [0.0626, 0.0875]
```
