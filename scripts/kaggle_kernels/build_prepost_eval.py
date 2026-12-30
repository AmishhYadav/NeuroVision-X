"""Builds the Kaggle GPU run that scores the model for scans before and after treatment.

Protocol: docs/research_docs/protocols/after_treatment_protocol.md, Parts 2 and 3. One pass over
the calibration and test visits after treatment, and over the four adult cohorts from before
treatment. First, ten BraTS test scans with the old model are compared with its saved clean run, so
that a changed Kaggle image cannot pass unnoticed. Last, `neurovision` on BraTS test with a window
overlap of 0.25, the setting the clinical tool used until 2026-12-30.

usage: python scripts/kaggle_kernels/build_prepost_eval.py GIT_SHA OWNER LAST_TRAINING_SESSION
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

sha, owner, last = sys.argv[1], sys.argv[2], int(sys.argv[3])
NEW = ["nnunet_prepost"]

FIND = """
def cohort(case): return only((p.parent.parent for p in near(case + "/label.npy", 9)), case)
MU, BRATS = cohort("MU-0003-1"), cohort("BraTS2021_00724")
SSA, LOCKBOX = cohort("BraTS-SSA-00002-000"), cohort("BraTS-SSA-00125-000")
UCSF = cohort("UCSF-PDGM-0005")
SPLITS = REPO / "configs/data"
for name in ("MU", "BRATS", "SSA", "LOCKBOX", "UCSF"): print(name, globals()[name])
"""


def job(name: str, prep: str, splits: str, split: str, models: list[str], **more: object) -> dict:
    """One entry for `notebook.cohort_cell`."""
    return {
        "name": name,
        "prep": prep,
        "splits": f"SPLITS / '{splits}.yaml'",
        "split": split,
        "models": models,
        **more,
    }


jobs = [
    job(
        "bridge10",
        "BRATS",
        "splits",
        "test",
        ["nnunet_gatea"],
        bridge=True,
        extra=["analysis.severity_ladder.case_limit=10"],
    ),
    job("mu_val", "MU", "splits_mu_post", "val", NEW),
    job("mu_test", "MU", "splits_mu_post", "test", NEW),
    job("brats_test", "BRATS", "splits", "test", NEW),
    job("ssa", "SSA", "splits_ssa", "test", NEW),
    job("lockbox_ssa35", "LOCKBOX", "splits_lockbox_ssa35", "test", NEW),
    job("ucsf", "UCSF", "splits_lockbox_ucsf", "test", NEW),
    job(
        "overlap025",
        "BRATS",
        "splits",
        "test",
        ["neurovision"],
        extra=["analysis.severity_ladder.window_overlap=0.25"],
    ),
]
out = write_kernel(
    slug="neurovision-prepost-eval",
    owner=owner,
    title_md="# One model for scans before and after treatment: scoring\n\nProtocol: "
    "`docs/research_docs/protocols/after_treatment_protocol.md`, Parts 2 and 3.",
    cells=[
        clone_cell(sha, watchdog_hours=4.0),
        INSTALL_CELL,
        HELPERS_CELL,
        checkpoints_cell(
            ["outputs/neurovision/checkpoints/best.pt", "outputs/neurovision/qc/best.pt"]
        ),
        FIND,
        cohort_cell(jobs, hours=1.5),
        FINISH_CELL,
    ],
    gpu=True,
    dataset_sources=[
        f"{owner}/neurovision-brats-prep",
        f"{owner}/neurovision-brats-ssa-prep",
        f"{owner}/neurovision-lockbox-ssa34-prep",
        f"{owner}/neurovision-checkpoints",
    ],
    kernel_sources=[
        f"{owner}/neurovision-mu-prep",
        f"{owner}/neurovision-w31b-ucsf-checks",
        f"{owner}/neurovision-gatea-s7",
        f"{owner}/neurovision-prepost-s{last}",
    ],
)
print("wrote", out)
