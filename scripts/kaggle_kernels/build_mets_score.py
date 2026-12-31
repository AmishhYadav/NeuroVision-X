"""Builds the Kaggle GPU run that scores the three published models on brain metastases, once.

Protocol: docs/research_docs/protocols/other_disease_protocol.md, "The one pass". First, ten BraTS
test scans are scored and compared with the saved clean run, so that a changed Kaggle image cannot
pass unnoticed. The class maps of the metastasis patients are kept: the question which lesions are
found needs them.

usage: python scripts/kaggle_kernels/build_mets_score.py GIT_SHA OWNER
"""

from __future__ import annotations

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

sha, owner = sys.argv[1], sys.argv[2]
MODELS = ["neurovision", "baseline_unet3d", "nnunet_gatea"]

FIND = """
METS = only((p.parent for p in near("mets/splits.yaml", 8)), "mets")
BRATS = only((p.parent.parent for p in near("BraTS2021_00724/label.npy", 9)), "brats")
n = len(list((METS / "preprocessed").glob("*/label.npy")))
print("METS", METS, n, "BRATS", BRATS); assert n > 150
"""

jobs = [
    {
        "name": "bridge10",
        "prep": "BRATS",
        "splits": "REPO / 'configs/data/splits.yaml'",
        "split": "test",
        "models": MODELS,
        "bridge": True,
        "extra": ["analysis.severity_ladder.case_limit=10"],
    },
    {
        "name": "mets",
        "prep": "METS / 'preprocessed'",
        "splits": "METS / 'splits.yaml'",
        "split": "test",
        "models": MODELS,
        "extra": ["analysis.severity_ladder.save_masks=true"],
    },
]
out = write_kernel(
    slug="neurovision-mets-score",
    owner=owner,
    title_md="# Three glioma models on brain metastases\n\nProtocol: "
    "`docs/research_docs/protocols/other_disease_protocol.md`, the one pass.",
    cells=[
        clone_cell(sha, watchdog_hours=3.0),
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
    kernel_sources=[f"{owner}/neurovision-mets-prep", f"{owner}/neurovision-gatea-s7"],
)
print("wrote", out)
