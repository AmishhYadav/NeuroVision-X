"""Builds the three Kaggle notebooks of the uneven-brightness study.

Protocol: docs/research_docs/protocols/shading_protocol.md.

- `fields` (CPU, no quota): N4's brightness field of every scan and condition, small files only.
- `val` (GPU): step 1, the validation scans as they are and strongly shaded, each without and with
  the repair. The unrepaired scans are first compared with the saved clean run, so that a changed
  Kaggle image cannot pass unnoticed.
- `test` (GPU): step 2, repaired images only; the numbers without repair are the published ones.
  Those of the four other cohorts were made on the Mac, so ten unrepaired scans of each are
  compared with them first. Build it only after step 1 has been read and its choice written down.

usage: python scripts/kaggle_kernels/build_shading.py {fields,val,test} GIT_SHA OWNER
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
if stage not in ("fields", "val", "test"):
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
SOURCES = {
    "dataset_sources": [
        f"{owner}/neurovision-brats-prep",
        f"{owner}/neurovision-brats-ssa-prep",
        f"{owner}/neurovision-brats-ped-prep",
        f"{owner}/neurovision-lockbox-ssa34-prep",
        f"{owner}/neurovision-checkpoints",
    ],
}
FIND = """
def cohort(case): return only((p.parent.parent for p in near(case + "/label.npy", 9)), case)
BRATS, SSA = cohort("BraTS2021_00724"), cohort("BraTS-SSA-00002-000")
PED, LOCKBOX = cohort("BraTS-PED-00002-000"), cohort("BraTS-SSA-00125-000")
UCSF = cohort("UCSF-PDGM-0005")
SPLITS = REPO / "configs/data"
for name in ("BRATS", "SSA", "PED", "LOCKBOX", "UCSF"): print(name, globals()[name])
"""

if stage == "fields":
    # (output folder, cohort, split, conditions)
    runs = [
        ("val", *COHORTS["brats"], "val", ["none:0", "bias:4"]),
        ("test", *COHORTS["brats"], "test", ["none:0", "bias:2", "bias:3", "bias:4"]),
        *((name, *COHORTS[name], "test", ["none:0"]) for name in list(COHORTS)[1:]),
    ]
    work = f"""
OUT = Path("/kaggle/working/fields")
for name, prep, splits, split, conditions in {runs!r}:
    t = time.time()
    subprocess.run([sys.executable, str(REPO / "scripts/shading_fields.py"),
        "--prep", str(globals()[prep]), "--splits", str(SPLITS / f"{{splits}}.yaml"),
        "--split", split, "--out", str(OUT / name), "--workers", str(os.cpu_count()),
        "--conditions", *conditions], env=ENV, cwd=REPO, check=True)
    rows = len((OUT / name / "strength.csv").read_text().splitlines()) - 1
    print("NVX_FIELDS", name, rows, f"{{(time.time()-t)/60:.1f}} min", flush=True)
"""
    cells = [
        clone_cell(sha),
        """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "SimpleITK==2.5.6",
    "hydra-core==1.3.4", "monai==1.6.0"], check=True)
ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONUNBUFFERED="1")
import importlib.metadata as im
print({p: im.version(p) for p in ("SimpleITK", "numpy", "omegaconf")})
""",
        HELPERS_CELL,
        FIND,
        work,
        FINISH_CELL,
    ]
    kernels = [f"{owner}/neurovision-w31b-ucsf-checks"]
    title = "# Uneven brightness: the fields"
else:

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

    if stage == "val":
        level4 = shaded("neurovision", "[1,2,3]")
        saved = reference("results/neurovision/eval_val/per_case_metrics.csv")
        jobs = [
            job("val_as_is", "brats", "val", "neurovision", None, bridge=True,
                extra=[*level4, saved]),
            job("val_repaired", "brats", "val", "neurovision", "val", extra=level4),
        ]  # fmt: skip
    else:
        jobs = [
            *(job(f"{name}_bridge", name, "test", "neurovision", None, bridge=True,
                  extra=[f"{LADDER}case_limit=10", reference(path)])
              for name, path in PUBLISHED.items()),
            job("test_repaired", "brats", "test", "neurovision", "test",
                extra=shaded("neurovision", "[1]")),
            *(job(f"{name}_repaired", name, "test", "neurovision", name)
              for name in list(COHORTS)[1:]),
            job("test_repaired", "brats", "test", "nnunet_gatea", "test",
                extra=shaded("nnunet_gatea", "[1,2,3]")),
        ]  # fmt: skip
    cells = [
        clone_cell(sha, watchdog_hours=2.5 if stage == "val" else 5.0),
        INSTALL_CELL,
        HELPERS_CELL,
        checkpoints_cell(
            ["outputs/neurovision/checkpoints/best.pt", "outputs/neurovision/qc/best.pt"]
        ),
        FIND,
        # A short, fixed path for the ladder's settings; outside the folder Kaggle keeps.
        """
FIELDS = only((p.parent.parent for p in near("fields/val/strength.csv", 9)), "fields")
Path("/tmp/fields").symlink_to(FIELDS); print("FIELDS", FIELDS)
""",
        cohort_cell(jobs, hours=2.5),
        FINISH_CELL,
    ]  # fmt: skip
    kernels = [
        f"{owner}/neurovision-shading-fields",
        f"{owner}/neurovision-w31b-ucsf-checks",
        f"{owner}/neurovision-gatea-s7",
    ]
    title = (
        f"# Uneven brightness: {'step 1, validation' if stage == 'val' else 'step 2, one reading'}"
    )

out = write_kernel(
    slug=f"neurovision-shading-{stage}",
    owner=owner,
    title_md=f"{title}\n\nProtocol: `docs/research_docs/protocols/shading_protocol.md`.",
    cells=cells,
    gpu=stage != "fields",
    kernel_sources=kernels,
    **SOURCES,
)
print("wrote", out)
