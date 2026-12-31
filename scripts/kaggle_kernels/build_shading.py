"""Builds the three Kaggle GPU notebooks of the uneven-brightness study.

Protocol: docs/research_docs/protocols/shading_protocol.md.

- `val`: step 1, the validation scans as they are and strongly shaded, each without and with the
  repair. The unrepaired scans are first compared with the saved clean run, so that a changed
  Kaggle image cannot pass unnoticed.
- `test`: step 2, repaired images only; the numbers without repair are the published ones. Those of
  the four other cohorts were made on the Mac, so ten unrepaired scans of each are compared with
  them first. Build it only after step 1 has been read and its choice written down.
- `trained`: Amendment 1, the model that was trained with such faults, on the shaded test scans as
  they are. It uses no brightness field and does not depend on step 1.

The brightness fields come from `scripts/shading_fields.py`, run on the Mac and uploaded as the
private dataset `neurovision-shading-fields` (docs/research_docs/reproducibility.md, section 13).

usage: python scripts/kaggle_kernels/build_shading.py {val,test,trained} GIT_SHA OWNER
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

stage, sha, owner = sys.argv[1], sys.argv[2], sys.argv[3]
if stage not in ("val", "test", "trained"):
    raise SystemExit(__doc__)

LADDER = "analysis.severity_ladder."
OTHERS = "[thick_slice,rician,gamma,motion]"
COHORTS = {  # name: (variable of FIND, splits file)
    "brats": ("BRATS", "splits"),
    "ssa": ("SSA", "splits_ssa"),
    "ped": ("PED", "splits_ped"),
    "lockbox_ssa35": ("LOCKBOX", "splits_lockbox_ssa35"),
    "ucsf": ("UCSF", "splits_lockbox_ucsf"),
}
PUBLISHED = {  # per-case Dice of the deployed model, without repair
    "ssa": "results/eval_ssa_neurovision/per_case_metrics.csv",
    "ped": "results/eval_ped_neurovision/per_case_metrics.csv",
    "lockbox_ssa35": "results/lockbox_ssa35/eval_neurovision/per_case_metrics.csv",
    "ucsf": "results/lockbox_ucsf/eval_neurovision/per_case_metrics.csv",
}
FIND_BRATS = """
def cohort(case): return only((p.parent.parent for p in near(case + "/label.npy", 9)), case)
BRATS = cohort("BraTS2021_00724"); print("BRATS", BRATS)
SPLITS = REPO / "configs/data"
"""
FIND = FIND_BRATS + """
SSA, PED = cohort("BraTS-SSA-00002-000"), cohort("BraTS-PED-00002-000")
LOCKBOX, UCSF = cohort("BraTS-SSA-00125-000"), cohort("UCSF-PDGM-0005")
for name in ("BRATS", "SSA", "PED", "LOCKBOX", "UCSF"): print(name, globals()[name])
# A short, fixed path for the ladder's settings; outside the folder Kaggle keeps.
FIELDS = only((p.parent.parent for p in near("val/strength.csv", 9)), "fields")
Path("/tmp/fields").symlink_to(FIELDS); print("FIELDS", FIELDS)
COUNTS = {"val": 374, "test": 756, "ssa": 60, "ped": 99, "lockbox_ssa35": 34, "ucsf": 235}
for name, n in COUNTS.items():
    found = len(list((FIELDS / name).rglob("*.npz"))); print(name, found); assert found == n, name
"""


def job(name: str, cohort: str, split: str, model: str, repair: str | None, **more) -> dict:
    """One entry for `notebook.cohort_cell`; `repair` names the folder of saved fields."""
    prep, splits = COHORTS[cohort]
    extra = more.pop("extra", [])
    if repair:
        extra = [*extra, f"{LADDER}shading_dir=/tmp/fields/{repair}"]
    return {
        "name": name,
        "prep": prep,
        "splits": f"SPLITS / '{splits}.yaml'",
        "split": split,
        "models": [model],
        "extra": extra,
        **more,
    }


def shaded(model: str, skip: str) -> list[str]:
    """Settings for a run that also scores the ladder's shaded images."""
    return [
        f"{LADDER}clean_only=false",
        f"{LADDER}skip_levels={skip}",
        f"+{LADDER}skip_model_kinds.{model}={OTHERS}",
    ]


def reference(path: str) -> str:
    """Setting that compares the unrepaired scans with an earlier run of the same model."""
    return f"{LADDER}models.neurovision.reference_metrics={path}"


NV, NN, TRAINED = "neurovision", "nnunet_gatea", "neurovision_heavy_aug"
needs_fields = stage != "trained"
if stage == "trained":
    # Level 0 of all 189 scans runs first and must agree with the saved clean results.
    jobs = [
        job(
            "test_trained",
            "brats",
            "test",
            TRAINED,
            None,
            bridge=True,
            extra=shaded(TRAINED, "[1]"),
        )
    ]
    title, hours = "# Uneven brightness: a model trained with it (Amendment 1)", 2.0
elif stage == "val":
    level4 = shaded(NV, "[1,2,3]")
    saved = reference("results/neurovision/eval_val/per_case_metrics.csv")
    jobs = [
        job("val_as_is", "brats", "val", NV, None, bridge=True, extra=[*level4, saved]),
        job("val_repaired", "brats", "val", NV, "val", extra=level4),
    ]
    title, hours = "# Uneven brightness: step 1, validation", 2.5
else:
    ten = f"{LADDER}case_limit=10"
    jobs = [
        *(
            job(f"{c}_bridge", c, "test", NV, None, bridge=True, extra=[ten, reference(path)])
            for c, path in PUBLISHED.items()
        ),
        job("test_repaired", "brats", "test", NV, "test", extra=shaded(NV, "[1]")),
        *(job(f"{c}_repaired", c, "test", NV, c) for c in PUBLISHED),
        job("test_repaired", "brats", "test", NN, "test", extra=shaded(NN, "[1,2,3]")),
    ]
    title, hours = "# Uneven brightness: step 2, one reading", 5.0

out = write_kernel(
    slug=f"neurovision-shading-{stage}",
    owner=owner,
    title_md=f"{title}\n\nProtocol: `docs/research_docs/protocols/shading_protocol.md`.",
    cells=[
        clone_cell(sha, watchdog_hours=hours),
        INSTALL_CELL,
        HELPERS_CELL,
        checkpoints_cell(
            [
                f"outputs/{TRAINED if stage == 'trained' else NV}/checkpoints/best.pt",
                "outputs/neurovision/qc/best.pt",
            ]
        ),
        FIND if needs_fields else FIND_BRATS,
        cohort_cell(jobs, hours=min(2.5, hours - 0.2)),
        FINISH_CELL,
    ],
    gpu=True,
    dataset_sources=[
        f"{owner}/neurovision-brats-prep",
        f"{owner}/neurovision-checkpoints",
        *(
            f"{owner}/neurovision-{name}"
            for name in ("brats-ssa-prep", "brats-ped-prep", "lockbox-ssa34-prep", "shading-fields")
            if needs_fields
        ),
    ],
    kernel_sources=[
        f"{owner}/neurovision-{name}" for name in ("w31b-ucsf-checks", "gatea-s7") if needs_fields
    ],
)
print("wrote", out)
