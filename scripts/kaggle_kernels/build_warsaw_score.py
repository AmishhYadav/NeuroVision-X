"""Builds the one GPU run on the sealed Warsaw cohort.

Protocol: docs/research_docs/preregistrations/preregistration_warsaw.md, step 4. Four frozen models
on the examinations before surgery (`val` in configs/data/splits_warsaw.yaml) and after surgery
(`test`). First, ten BraTS test scans are compared with the saved clean run, so that a changed
Kaggle image cannot pass unnoticed. The preparation's report must carry the same DOI.

usage: python scripts/kaggle_kernels/build_warsaw_score.py GIT_SHA OWNER DOI LAST_TRAINING_SESSION
"""

from __future__ import annotations

import re
import sys

from notebook import (
    FINISH_CELL,
    HELPERS_CELL,
    INSTALL_CELL,
    checkpoints_cell,
    clone_cell,
    cohort_cell,
    write_kernel,
)

sha, owner, doi, last = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
if not re.fullmatch(r"10\.5281/zenodo\.\d+", doi):
    raise SystemExit("The third argument is the DOI of the deposited protocol.")
MODELS = ["neurovision", "baseline_unet3d", "nnunet_gatea", "nnunet_prepost"]

FIND = f"""
def cohort(case): return only((p.parent.parent for p in near(case + "/label.npy", 9)), case)
report = only(Path("/kaggle/input").glob("**/warsaw_report/summary.json"), "report")
report = json.loads(report.read_text())
assert report["registration_id"] == {doi!r}, report["registration_id"]
print("prepared", report["prepared"], "left out", report["left_out"])
WARSAW, BRATS = cohort("WAW-0004-0"), cohort("BraTS2021_00724")
# Score exactly what was prepared; the analysis checks the list again.
from omegaconf import OmegaConf
S = OmegaConf.to_container(OmegaConf.load(REPO / "configs/data/splits_warsaw.yaml"))
S = {{k: [c for c in v if (WARSAW / c / "label.npy").is_file()] for k, v in S.items()}}
OmegaConf.save(OmegaConf.create(S), "/tmp/splits_warsaw.yaml")
print({{k: len(v) for k, v in S.items()}})
"""

jobs = [
    {
        "name": "bridge10",
        "prep": "BRATS",
        "splits": "REPO / 'configs/data/splits.yaml'",
        "split": "test",
        "models": MODELS[:3],
        "bridge": True,
        "extra": ["analysis.severity_ladder.case_limit=10"],
    },
    *(
        {
            "name": name,
            "prep": "WARSAW",
            "splits": "'/tmp/splits_warsaw.yaml'",
            "split": split,
            "models": MODELS,
        }
        for name, split in (("warsaw_before", "val"), ("warsaw_after", "test"))
    ),
]
out = write_kernel(
    slug="neurovision-warsaw-score",
    owner=owner,
    title_md="# The sealed Warsaw cohort: one scoring pass\n\nProtocol: "
    f"`docs/research_docs/preregistrations/preregistration_warsaw.md`, deposited as {doi}.",
    cells=[
        clone_cell(sha, watchdog_hours=5.0),
        INSTALL_CELL,
        HELPERS_CELL,
        checkpoints_cell(
            [
                "outputs/neurovision/checkpoints/best.pt",
                "outputs/checkpoints/baseline_unet3d/best.pt",
                "outputs/neurovision/qc/best.pt",
            ]
        ),
        FIND,
        cohort_cell(jobs, hours=2.0),
        FINISH_CELL,
    ],
    gpu=True,
    dataset_sources=[f"{owner}/neurovision-brats-prep", f"{owner}/neurovision-checkpoints"],
    kernel_sources=[
        f"{owner}/neurovision-warsaw-prep",
        f"{owner}/neurovision-gatea-s7",
        f"{owner}/neurovision-prepost-s{last}",
    ],
)
print("wrote", out)
