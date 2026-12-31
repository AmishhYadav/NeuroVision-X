"""Builds the Kaggle GPU run for Part 2 of the diameter study: same patients, three image faults.

Protocol: docs/research_docs/protocols/two_diameters_protocol.md, Amendment 1. The deployed model
on the 189 BraTS test scans as they are (compared with the saved clean run) and with the strongest
thick slices, noise and bias field of the severity ladder. The class maps are kept, because the
published ladder saved none.

usage: python scripts/kaggle_kernels/build_diameters.py GIT_SHA OWNER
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
MODEL, LADDER = "neurovision", "analysis.severity_ladder."

FIND = """
BRATS = only((p.parent.parent for p in near("BraTS2021_00724/label.npy", 9)), "brats")
print("BRATS", BRATS)
"""

job = {
    "name": "image_change",
    "prep": "BRATS",
    "splits": "REPO / 'configs/data/splits.yaml'",
    "split": "test",
    "models": [MODEL],
    "bridge": True,
    "extra": [
        f"{LADDER}clean_only=false",
        f"{LADDER}skip_levels=[1,2,3]",
        f"+{LADDER}skip_model_kinds.{MODEL}=[gamma,motion]",
        f"{LADDER}save_masks=true",
    ],
}
out = write_kernel(
    slug="neurovision-diameters",
    owner=owner,
    title_md="# Two diameters: the same patient, another image\n\nProtocol: "
    "`docs/research_docs/protocols/two_diameters_protocol.md`, Amendment 1.",
    cells=[
        clone_cell(sha, watchdog_hours=2.5),
        INSTALL_CELL,
        HELPERS_CELL,
        checkpoints_cell(
            [f"outputs/{MODEL}/checkpoints/best.pt", "outputs/neurovision/qc/best.pt"]
        ),
        FIND,
        cohort_cell([job], hours=2.2),
        FINISH_CELL,
    ],
    gpu=True,
    dataset_sources=[f"{owner}/neurovision-brats-prep", f"{owner}/neurovision-checkpoints"],
)
print("wrote", out)
