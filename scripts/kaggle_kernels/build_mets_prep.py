"""Builds the Kaggle CPU notebook that checks and prepares the brain-metastasis cohort.

Protocol: docs/research_docs/protocols/other_disease_protocol.md. Two public copies are compared
with each other and with the archive's own table (scripts/prepare_brain_mets.py), then every
patient is compared with BraTS 2021 and with the other half of the cohort for duplicates (file
hashes and coarse images). No model runs here. A flagged pair is for a person to judge.

usage: python scripts/kaggle_kernels/build_mets_prep.py GIT_SHA OWNER
"""

from __future__ import annotations

import sys

from notebook import HELPERS_CELL, INSTALL_CELL, clone_cell, write_kernel

sha, owner = sys.argv[1], sys.argv[2]
COPIES = ["nayeemasultana/pretreat-metstobrain-masks", "tanvi6406/brain-metastases"]

PREPARE = """
FIRST = "BraTS-MET-00086-000"
copies = sorted({p.parent.parent for p in near(FIRST + "/" + FIRST + "-t1n.nii", 9)})
print("copies", copies); assert len(copies) == 2
BRATS = only((p.parent.parent for p in near("BraTS2021_00724/label.npy", 9)), "brats")
OUT = Path("/kaggle/working/mets")
r = subprocess.run([sys.executable, str(REPO / "scripts/prepare_brain_mets.py"),
    "--copies", *map(str, copies), "--reference-prep", str(BRATS),
    "--prep-out", str(OUT / "preprocessed"), "--report-dir", str(OUT / "report")],
    env=ENV, cwd=REPO)
assert r.returncode == 0
shutil.copyfile(OUT / "report/splits.yaml", OUT / "splits.yaml")
print((OUT / "report/summary.json").read_text()[:4000])
"""

DUPLICATES = """
from omegaconf import OmegaConf
FARM = Path("/tmp/farm"); FARM.mkdir()
mets = sorted(p.parent.name for p in (OUT / "preprocessed").glob("*/label.npy"))
# The check knows three groups and compares between them, not inside one.
splits = {"train": sorted(p.parent.name for p in BRATS.glob("*/label.npy")),
          "val": mets[::2], "test": mets[1::2]}
for name, cases in splits.items():
    root = BRATS if name == "train" else OUT / "preprocessed"
    for case in cases: (FARM / case).symlink_to(root / case)
    print(name, len(cases))
assert len(splits["train"]) == 1251
OmegaConf.save(OmegaConf.create(splits), "/tmp/farm_splits.yaml")
o = "analysis.leakage."
r = subprocess.run([sys.executable, str(REPO / "scripts/leakage_check.py"),
    f"{o}prep_dir={FARM}", o + "splits_path=/tmp/farm_splits.yaml",
    f"{o}out_dir={OUT / 'report/duplicates'}"], env=ENV, cwd=REPO)
assert r.returncode == 0
print((OUT / "report/duplicates/summary.json").read_text()[:4000])
"""

CLEAN = """
shutil.rmtree(REPO, ignore_errors=True)
tot = sum(p.stat().st_size for p in Path("/kaggle/working").rglob("*") if p.is_file()) / 1e9
print(f"NVX_METS_PREP done, output {tot:.2f} GB, {(time.time()-T0)/60:.0f} min")
assert tot < 19.5
"""

out = write_kernel(
    slug="neurovision-mets-prep",
    owner=owner,
    title_md="# Brain metastases (Yale, CC BY 4.0): checks and preparation (CPU)\n\nProtocol: "
    "`docs/research_docs/protocols/other_disease_protocol.md`. No model runs here.",
    cells=[clone_cell(sha), INSTALL_CELL, HELPERS_CELL, PREPARE, DUPLICATES, CLEAN],
    gpu=False,
    dataset_sources=[f"{owner}/neurovision-brats-prep", *COPIES],
)
print("wrote", out)
