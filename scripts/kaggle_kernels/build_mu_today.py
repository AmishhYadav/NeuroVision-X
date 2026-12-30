"""Builds the Kaggle GPU run that scores today's three models on scans after treatment.

Protocol: docs/research_docs/protocols/after_treatment_protocol.md, Part 1. The calibration and test
visits of MU-Glioma-Post; no model here ever saw one. First, ten BraTS test scans are scored and
compared with the saved clean run, so that a changed Kaggle image cannot pass unnoticed.

usage: python scripts/kaggle_kernels/build_mu_today.py GIT_SHA OWNER
"""

from __future__ import annotations

import sys

from notebook import (
    FINISH_CELL,
    INSTALL_CELL,
    checkpoints_cell,
    clone_cell,
    cohort_cell,
    write_kernel,
)

sha, owner = sys.argv[1], sys.argv[2]
MODELS = ["neurovision", "baseline_unet3d", "nnunet_gatea"]

FIND = """
def only(paths, what):
    paths = sorted(set(paths)); assert len(paths) == 1, (what, paths); return paths[0]
I = Path("/kaggle/input")
MU = only((p.parent for p in I.glob("**/mu_post/splits.yaml")), "mu_post")
BRATS = only((p.parent for p in I.glob("**/splits.yaml") if (p.parent / "preprocessed").is_dir()
              and next((p.parent / "preprocessed").glob("BraTS2021_*"), None)), "brats")
print("MU", MU, "BRATS", BRATS)
"""

jobs = [
    {
        "name": "bridge10",
        "prep": "BRATS / 'preprocessed'",
        "splits": "REPO / 'configs/data/splits.yaml'",
        "split": "test",
        "models": MODELS,
        "bridge": True,
        "extra": ["analysis.severity_ladder.case_limit=10"],
    },
    *(
        {
            "name": f"mu_{split}",
            "prep": "MU / 'preprocessed'",
            "splits": "MU / 'splits.yaml'",
            "split": split,
            "models": MODELS,
        }
        for split in ("val", "test")
    ),
]
out = write_kernel(
    slug="neurovision-mu-today",
    owner=owner,
    title_md="# Today's models on scans after treatment\n\nProtocol: "
    "`docs/research_docs/protocols/after_treatment_protocol.md`, Part 1.",
    cells=[
        clone_cell(sha, watchdog_hours=3.5),
        INSTALL_CELL,
        checkpoints_cell(
            [
                "outputs/neurovision/checkpoints/best.pt",
                "outputs/checkpoints/baseline_unet3d/best.pt",
                "outputs/neurovision/qc/best.pt",
            ]
        ),
        FIND,
        cohort_cell(jobs, hours=1.5),
        FINISH_CELL,
    ],
    gpu=True,
    dataset_sources=[f"{owner}/neurovision-brats-prep", f"{owner}/neurovision-checkpoints"],
    kernel_sources=[f"{owner}/neurovision-mu-prep", f"{owner}/neurovision-gatea-s7"],
)
print("wrote", out)
