"""Hydra entry point: compute the paper numbers that had no tracked machine-readable source.

Three small jobs (see `paper/number_registry/untraceable.md`, section A):
  (a) parameter counts of the two in-house models and of the nnU-Net checkpoint,
  (b) the paired bootstrap CI on the SSA silent-failure rate, nnU-Net minus deployed,
  (c) the median predicted/reference WT volume under thick slices.

Each output records its source paths and the git SHA. A quantity whose source is missing is
written as "not measured: <reason>" rather than failing or being invented.

Example usage:

    python scripts/paper_provenance.py
    python scripts/sync_results.py      # mirrors outputs/paper_provenance -> results/
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch import nn

from neurovision.analysis.statistics import paired_bootstrap_ci
from neurovision.models.registry import build_model
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


def _rel(path: Path) -> str:
    """Repo-relative POSIX path when possible, so output files do not embed a home directory."""
    try:
        return path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def git_sha() -> str:
    """Returns `git rev-parse HEAD`, or "unknown" if git is unavailable (best effort)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _not_measured(reason: str) -> dict[str, Any]:
    """The record written when a quantity cannot be computed locally."""
    return {"measured": False, "value": f"not measured: {reason}"}


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Counts parameters of a module.

    Args:
        model: Any `nn.Module`.

    Returns:
        `{"total": ..., "trainable": ...}`, trainable meaning `requires_grad=True`.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def count_state_dict_parameters(state_dict: dict[str, torch.Tensor]) -> int:
    """Sums the element count of every floating-point tensor in a state dict.

    Integer entries (e.g. BatchNorm's `num_batches_tracked`) are buffers, not weights, so
    they are skipped.
    """
    return int(sum(t.numel() for t in state_dict.values() if t.dtype.is_floating_point))


def _load_nnunet_weights(path: Path) -> dict[str, torch.Tensor]:
    """Loads `network_weights` from an nnU-Net `checkpoint_final.pth` without nnunetv2.

    nnU-Net checkpoints also pickle plain Python objects (trainer args), which the
    `weights_only=True` loader rejects. So we try the safe loader first and fall back to the
    full unpickler only for this local, hash-pinned file (docs/data_manifests/checkpoints.sha256).
    """
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - any unpickling refusal means "use the fallback"
        logger.info("weights_only load refused for %s; using the full unpickler", path.name)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt["network_weights"]


def compute_param_counts(cfg: DictConfig) -> dict[str, Any]:
    """(a) Parameter counts of the configured models and the nnU-Net checkpoint.

    Must be called inside a Hydra app (it uses `hydra.compose` with the app's search path).
    """
    models: dict[str, Any] = {}
    for spec in cfg.param_models:
        # Same composition as scripts/train.py: configs/config.yaml plus the experiment override.
        model_cfg = hydra.compose(config_name="config", overrides=list(spec.overrides))
        model = build_model(model_cfg)  # CPU, random weights: only the shapes matter here
        models[spec.name] = {"measured": True, **count_parameters(model)}
        logger.info("%s: %s parameters", spec.name, models[spec.name]["total"])

    ckpt_path = _resolve(cfg.nnunet_checkpoint)
    if ckpt_path.is_file():
        total = count_state_dict_parameters(_load_nnunet_weights(ckpt_path))
        models["nnunet_gatea"] = {
            "measured": True,
            "total": total,
            # A state dict has no requires_grad flag; every entry is a trained weight.
            "trainable": total,
            "note": "sum over network_weights; includes the deep-supervision seg_layers",
        }
    else:
        models["nnunet_gatea"] = _not_measured(f"checkpoint not found at {_rel(ckpt_path)}")
    return {
        "models": models,
        "sources": {"nnunet_checkpoint": _rel(ckpt_path)},
        "git_sha": git_sha(),
    }


def silent_failure_indicator(per_case: pd.DataFrame) -> pd.Series:
    """1.0 where a case was accepted by the gate AND the mask was not usable, else 0.0.

    Args:
        per_case: Table indexed by `case_id` with boolean `accepted` and `usable` columns.
    """
    accepted = per_case["accepted"].astype(bool)
    usable = per_case["usable"].astype(bool)
    return (accepted & ~usable).astype(float)


def paired_silent_failure(
    table_a: pd.DataFrame,
    table_b: pd.DataFrame,
    n_boot: int,
    ci: float,
    seed: int,
) -> dict[str, Any]:
    """(b) Paired difference (a minus b) of the silent-failure rate with a bootstrap CI.

    Uses the project's `paired_bootstrap_ci` (percentile, case resampling), the same routine
    that produced the note 68 interval.

    Args:
        table_a: Per-case table of model A, with `case_id`, `accepted`, `usable`.
        table_b: Per-case table of model B, same cases.
        n_boot: Number of resamples.
        ci: Central interval mass.
        seed: Seed for the bootstrap's own `np.random.default_rng`.

    Raises:
        ValueError: The two tables do not hold the same case ids.
    """
    a = table_a.set_index("case_id")
    b = table_b.set_index("case_id")
    if set(a.index) != set(b.index):
        raise ValueError("the two per-case tables do not cover the same case ids")
    b = b.loc[a.index]  # same row order, so row i is the same case in both (this is the pairing)
    sf_a = silent_failure_indicator(a).to_numpy()
    sf_b = silent_failure_indicator(b).to_numpy()
    res = paired_bootstrap_ci(
        sf_a, sf_b, n_boot=n_boot, ci=ci, generator=np.random.default_rng(seed)
    )
    return {
        "n": int(res.n),
        "n_silent_a": int(sf_a.sum()),
        "n_silent_b": int(sf_b.sum()),
        "rate_a": float(sf_a.mean()),
        "rate_b": float(sf_b.mean()),
        "difference_a_minus_b": float(res.point),
        "ci_lo": float(res.lo),
        "ci_hi": float(res.hi),
        "ci": ci,
        "n_boot": int(res.n_boot),
        "seed": seed,
        "method": res.method,
    }


def compute_silent_failure(cfg: DictConfig) -> dict[str, Any]:
    """(b) Loads the two per-case SSA tables named in the config and runs the paired CI."""
    sf = cfg.silent_failure
    path_a, path_b = _resolve(sf.table_nnunet), _resolve(sf.table_deployed)
    missing = [p for p in (path_a, path_b) if not p.is_file()]
    if missing:
        return {
            **_not_measured("per-case table missing: " + ", ".join(_rel(p) for p in missing)),
            "git_sha": git_sha(),
        }
    result = paired_silent_failure(
        pd.read_csv(path_a), pd.read_csv(path_b), sf.n_boot, sf.ci, sf.seed
    )
    return {
        "measured": True,
        "label_a": sf.label_a,
        "label_b": sf.label_b,
        "cohort": "ssa",
        **result,
        "sources": {sf.label_a: _rel(path_a), sf.label_b: _rel(path_b)},
        "git_sha": git_sha(),
    }


def thick_slice_volume_table(files: list[Path]) -> pd.DataFrame:
    """(c) Median per-case predicted/reference WT volume ratio for each per_case.csv.

    The ratio is taken per case first and the median second (a median of ratios, not a ratio
    of medians: the two differ, e.g. 1.14 vs 1.25 for the baseline U-Net at 7 mm). Cases with an
    empty reference WT are dropped, since the ratio is undefined there.

    Args:
        files: Severity-ladder `per_case.csv` files with `model`, `kind`, `level_index`,
            `severity`, `pred_voxels_WT`, `gt_voxels_WT`.

    Returns:
        One row per file: model, kind, level_index, severity_mm, n_cases, median_wt_volume_ratio.
    """
    rows = []
    for f in files:
        df = pd.read_csv(f)
        df = df[df["gt_voxels_WT"] > 0]
        ratio = df["pred_voxels_WT"] / df["gt_voxels_WT"]
        rows.append(
            {
                "model": df["model"].iloc[0],
                "kind": df["kind"].iloc[0],
                "level_index": int(df["level_index"].iloc[0]),
                "severity_mm": float(df["severity"].iloc[0]),
                "n_cases": int(len(df)),
                "median_wt_volume_ratio": float(ratio.median()),
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "level_index"]).reset_index(drop=True)


def find_ladder_files(roots: list[Path], patterns: list[str]) -> list[Path]:
    """All files matching any pattern under any existing root, sorted for determinism."""
    found: set[Path] = set()
    for root in roots:
        for pattern in patterns:
            found.update(root.glob(pattern))
    return sorted(found)


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Writes `payload` as indented, key-sorted JSON (byte-deterministic)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def run(cfg: DictConfig) -> list[Path]:
    """Computes (a), (b), (c) and writes the three output files. Returns their paths."""
    out_dir = _resolve(cfg.out_dir)
    written = [
        write_json(out_dir / "param_counts.json", compute_param_counts(cfg)),
        write_json(out_dir / "ssa_silent_failure_paired.json", compute_silent_failure(cfg)),
    ]

    roots = [_resolve(r) for r in cfg.thick_slice.roots]
    files = find_ladder_files(roots, list(cfg.thick_slice.patterns))
    if files:
        csv_path = out_dir / "thick_slice_volume.csv"
        thick_slice_volume_table(files).to_csv(csv_path, index=False, float_format="%.6f")
        written.append(csv_path)
        # A CSV has no room for provenance, so it gets a sidecar file.
        meta = {"sources": [_rel(f) for f in files], "git_sha": git_sha()}
    else:
        written.append(
            write_json(
                out_dir / "thick_slice_volume.json",
                _not_measured("no per-case severity-ladder file found under the configured roots"),
            )
        )
        meta = {"sources": [], "git_sha": git_sha()}
    written.append(write_json(out_dir / "thick_slice_volume.meta.json", meta))
    return written


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/paper_provenance")
def main(cfg: DictConfig) -> None:
    """Computes the three provenance quantities."""
    setup_logging(level="INFO")
    for p in run(cfg):
        logger.info("wrote %s", p)


if __name__ == "__main__":
    main()
