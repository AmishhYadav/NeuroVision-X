"""Path and runtime settings for the demo backend.

Every path is resolved from an environment variable with a repo-relative
default, never hardcoded to one machine -- the same rule the training code
follows (`CLAUDE.md` constraint 2). Nothing here reaches into Hydra: the
Hydra config is composed lazily inside `inference.py`, so the API can serve
precomputed cases even on a machine with no checkpoint present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# app/backend/config.py -> app/backend -> app -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]


# experiment -> (eval_dir, checkpoint, report_dir). The three must agree: the
# report provenance guard refuses a report made from another model's masks, so
# picking an experiment picks all three together unless an env var overrides one.
_EXPERIMENT_PATHS: dict[str, tuple[str, str, str]] = {
    "neurovision": (
        "outputs/neurovision/eval_test",
        "outputs/neurovision/checkpoints/best.pt",
        "outputs/report_neurovision/reports",
    ),
    "baseline_unet3d": (
        "outputs/eval_test_baseline_unet3d",
        "outputs/checkpoints/baseline_unet3d/best.pt",
        "outputs/report_baseline/reports",
    ),
}


def _experiment_defaults(experiment: str) -> tuple[str, str, str]:
    """Returns (eval_dir, checkpoint, report_dir) defaults for an experiment.

    An experiment missing from the table falls back to the repo's naming
    convention rather than raising.
    """
    if experiment in _EXPERIMENT_PATHS:
        return _EXPERIMENT_PATHS[experiment]
    return (
        f"outputs/{experiment}/eval_test",
        f"outputs/{experiment}/checkpoints/best.pt",
        f"outputs/report_{experiment}/reports",
    )


def _path_env(name: str, default: str) -> Path:
    """Reads a path from the environment, resolving relative values to the repo root."""
    raw = os.environ.get(name, default)
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings for one server process.

    Attributes:
        prep_dir: Preprocessed case root, one directory per case holding
            `image.npy` / `label.npy` / `meta.json`.
        eval_dir: An evaluation output directory holding `predictions/`,
            `per_case_metrics.csv` and optionally `logits/`. Supplies the
            precomputed results the demo serves instantly.
        checkpoint: Checkpoint used for live inference.
        experiment: Hydra experiment name whose config the checkpoint was
            trained under.
        cache_dir: Where live-inference results are written so a case is
            only ever segmented once.
        max_cases: Upper bound on how many cases the case list exposes.
        demo_overlap: Sliding-window overlap for LIVE inference. Lower than
            the 0.5 used for reported metrics: measured on an M4 CPU, 0.5
            takes ~153 s per case against ~66 s at 0.25, and the visual
            difference is imperceptible. The demo is a viewer, not a
            measuring instrument -- reported numbers still come from
            `scripts/evaluate.py` at 0.5.
        report_dir: `scripts/report.py` output directory -- one
            `<case_id>.json` (and, optionally, `<case_id>.md`) per case. It
            must have been generated from the SAME segmentation the demo is
            serving from `eval_dir`: `report.py`'s own provenance block
            names the directory its segmentation came from, and
            `api.get_report` refuses to serve a report whose provenance
            names a different directory than `predictions_dir` (or
            `prep_dir`, for a ground-truth report) -- see the "Three eval
            directories differ only by suffix" note in CLAUDE.md, which this
            guard exists to prevent from happening to reports too.
        training_overlap_registry: YAML listing DICOM series UIDs of studies
            that are known BraTS training patients (`training_overlap.py`).
            Defaults via `field` so existing direct `Settings(...)` calls in
            tests keep working.
    """

    prep_dir: Path
    eval_dir: Path
    checkpoint: Path
    experiment: str
    cache_dir: Path
    max_cases: int
    demo_overlap: float
    report_dir: Path
    training_overlap_registry: Path = field(
        default_factory=lambda: _path_env(
            "NEUROVISION_TRAINING_OVERLAP", "knowledge/known_training_overlap.yaml"
        )
    )

    @property
    def predictions_dir(self) -> Path:
        return self.eval_dir / "predictions"

    @property
    def metrics_csv(self) -> Path:
        return self.eval_dir / "per_case_metrics.csv"

    @property
    def logits_dir(self) -> Path:
        return self.eval_dir / "logits"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Builds the settings once per process.

    `NVX_EXPERIMENT` (default `neurovision`) picks the default eval dir,
    checkpoint and report dir together; each `NVX_*` path variable still
    overrides its own default independently.
    """
    experiment = os.environ.get("NVX_EXPERIMENT", "neurovision")
    eval_default, checkpoint_default, report_default = _experiment_defaults(experiment)
    settings = Settings(
        prep_dir=_path_env("NVX_PREP_DIR", "data/preprocessed/brats"),
        eval_dir=_path_env("NVX_EVAL_DIR", eval_default),
        checkpoint=_path_env("NVX_CHECKPOINT", checkpoint_default),
        experiment=experiment,
        cache_dir=_path_env("NVX_CACHE_DIR", "outputs/demo_cache"),
        # 200 covers the whole 189-case test split. Listing them costs one
        # meta.json read each (~90 ms measured), and the case list is the only
        # way to reach a hard case -- capping below the split size hides
        # exactly the failures the demo exists to show.
        max_cases=int(os.environ.get("NVX_MAX_CASES", "200")),
        demo_overlap=float(os.environ.get("NVX_DEMO_OVERLAP", "0.25")),
        report_dir=_path_env("NVX_REPORT_DIR", report_default),
        training_overlap_registry=_path_env(
            "NEUROVISION_TRAINING_OVERLAP", "knowledge/known_training_overlap.yaml"
        ),
    )
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    # Unlike cache_dir, report_dir is NOT created here: a demo with no reports
    # generated yet is a valid configuration, and /api/health and has_report
    # are what report that honestly rather than a silently-created empty dir.
    return settings
