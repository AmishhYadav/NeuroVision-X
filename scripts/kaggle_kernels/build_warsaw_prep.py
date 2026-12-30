"""Builds the Kaggle CPU notebook that opens the sealed Warsaw cohort and prepares it.

Protocol: docs/research_docs/preregistrations/preregistration_warsaw.md, steps 3 and 4. Only after
the author has deposited it: the DOI is an argument here, `scripts/prepare_warsaw.py` stops without
one, and it is written into the report that the scoring notebook checks. Preparation first, then the
duplicate check of every examination against BraTS 2021 and the prepared MU-Glioma-Post visits (file
hashes and coarse images, no model). A flagged pair is for a person to judge.

usage: python scripts/kaggle_kernels/build_warsaw_prep.py GIT_SHA OWNER DOI
"""

from __future__ import annotations

import re
import sys

from notebook import HELPERS_CELL, INSTALL_CELL, clone_cell, write_kernel

sha, owner, doi = sys.argv[1], sys.argv[2], sys.argv[3]
if not re.fullmatch(r"10\.5281/zenodo\.\d+", doi):
    raise SystemExit("The third argument is the DOI of the deposited protocol.")

PREPARE = f"""
ARCHIVES = only((p.parent for p in Path("/kaggle/input").glob("**/3_1_preop_masks.zip")), "zips")
r = subprocess.run([sys.executable, str(REPO / "scripts/prepare_warsaw.py"),
    "--registration-id", {doi!r}, "--archives", str(ARCHIVES),
    "--prep-out", "/kaggle/working/warsaw/preprocessed",
    "--report-dir", "/kaggle/working/warsaw_report"], env=ENV, cwd=REPO)
assert r.returncode == 0
print((Path("/kaggle/working/warsaw_report") / "summary.json").read_text()[:3000])
"""

DUPLICATES = """
from omegaconf import OmegaConf
FARM = Path("/tmp/farm"); FARM.mkdir()
def cohort(case): return only((p.parent.parent for p in near(case + "/label.npy", 9)), case)
sources = {"train": cohort("BraTS2021_00724"), "val": cohort("MU-0003-1"),
           "test": Path("/kaggle/working/warsaw/preprocessed")}
splits = {}
for name, root in sources.items():
    splits[name] = sorted(p.parent.name for p in root.glob("*/label.npy"))
    for case in splits[name]: (FARM / case).symlink_to(root / case)
    print(name, root, len(splits[name]))
assert len(splits["train"]) == 1251 and len(splits["val"]) == 237
# The check knows three groups: here BraTS 2021, MU-Glioma-Post, Warsaw.
OmegaConf.save(OmegaConf.create(splits), "/tmp/farm_splits.yaml")
o = "analysis.leakage."
r = subprocess.run([sys.executable, str(REPO / "scripts/leakage_check.py"),
    f"{o}prep_dir={FARM}", o + "splits_path=/tmp/farm_splits.yaml",
    o + "out_dir=/kaggle/working/warsaw_report/duplicates"], env=ENV, cwd=REPO)
assert r.returncode == 0
print(Path("/kaggle/working/warsaw_report/duplicates/summary.json").read_text()[:3000])
"""

CLEAN = """
shutil.rmtree(REPO, ignore_errors=True)
tot = sum(p.stat().st_size for p in Path("/kaggle/working").rglob("*") if p.is_file()) / 1e9
print(f"NVX_WARSAW_PREP done, output {tot:.2f} GB, {(time.time()-T0)/60:.0f} min")
assert tot < 19.5
"""

out = write_kernel(
    slug="neurovision-warsaw-prep",
    owner=owner,
    title_md="# The sealed Warsaw cohort: preparation and duplicate check (CPU)\n\nProtocol: "
    f"`docs/research_docs/preregistrations/preregistration_warsaw.md`, deposited as {doi}. "
    "No model runs here.",
    cells=[clone_cell(sha), INSTALL_CELL, HELPERS_CELL, PREPARE, DUPLICATES, CLEAN],
    gpu=False,
    dataset_sources=[f"{owner}/neurovision-brats-prep"],
    kernel_sources=[f"{owner}/neurovision-warsaw-fetch", f"{owner}/neurovision-mu-prep"],
)
print("wrote", out)
