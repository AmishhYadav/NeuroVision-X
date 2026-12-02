"""Hydra entry point: lockbox check of a newly downloaded external cohort (MasterPlan W3.1).

Run this FIRST and ONLY on the raw download, before registration and before any model sees it.
It reads raw NIfTI files only, to (a) hash them and (b) check the label format. It never reads
model outputs and never computes anything from image intensities: the only array statistic is
`np.unique` on the label volume.

Outputs in `out_dir`: `sha256_manifest.txt`, `label_check.csv`, `summary.json`.
Exit status is non-zero if any case fails (after all outputs are written).

Run:  python scripts/lockbox_check.py raw_dir=<cohort dir>
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import hydra
import nibabel as nib
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from neurovision.utils.io import ensure_dir, write_json
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")
_CHUNK_BYTES = 1 << 20  # hash 1 MiB at a time so big volumes are never held in memory
MODALITIES = ("t1", "t1ce", "t2", "flair")


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


def git_sha() -> str:
    """Returns `git rev-parse HEAD`, or "unknown" if git is unavailable."""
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


def sha256_file(path: Path) -> str:
    """Returns the hex SHA-256 of a file, read in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_id_file(path: Path) -> list[str]:
    """Reads one case id per line; blank lines and `#` comment lines are ignored."""
    lines = (line.strip() for line in path.read_text().splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def select_cases(
    raw_dir: Path, case_ids_file: Path | None, exclude_ids_file: Path | None
) -> list[str]:
    """Decides which case directories are included, sorted by id.

    Raises:
        ValueError: An id is in both the include and the exclude list, or an id in the include
            list has no directory under `raw_dir`.
    """
    on_disk = sorted(p.name for p in raw_dir.iterdir() if p.is_dir())
    wanted = read_id_file(case_ids_file) if case_ids_file else on_disk
    excluded = set(read_id_file(exclude_ids_file)) if exclude_ids_file else set()
    overlap = sorted(set(wanted) & excluded) if case_ids_file else []
    if overlap:
        raise ValueError(f"ids in both case_ids_file and exclude_ids_file: {overlap}")
    missing = sorted(set(wanted) - set(on_disk))
    if missing:
        raise ValueError(f"case ids with no directory under {raw_dir}: {missing}")
    return sorted(set(wanted) - excluded)


def write_manifest(raw_dir: Path, case_ids: list[str], out_path: Path) -> int:
    """Writes `<sha256>  <relative path>` for every file under every included case.

    Same two-space format as `sha256sum`, sorted by path. Returns the number of files hashed.
    """
    files = sorted(
        (p for cid in case_ids for p in (raw_dir / cid).rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(raw_dir).as_posix(),
    )
    with out_path.open("w") as handle:
        for p in files:
            handle.write(f"{sha256_file(p)}  {p.relative_to(raw_dir).as_posix()}\n")
    return len(files)


def check_case(
    case_dir: Path, label_glob: str, modality_globs: dict[str, str], allowed: set[int]
) -> dict[str, Any]:
    """Checks one case: files present, label values, and label/modality geometry.

    Args:
        case_dir: Directory of one case.
        label_glob: Glob for the label file, matched inside `case_dir` (not recursive).
        modality_globs: `{modality: glob}`.
        allowed: Label values the cohort's format permits.

    Returns:
        One CSV row ; `status` is `ok` or
        `fail` and `reason` lists every problem found, separated by `; `.
    """
    reasons: list[str] = []
    row: dict[str, Any] = {"case_id": case_dir.name}

    labels = sorted(case_dir.glob(label_glob))
    row["label_file"] = labels[0].name if labels else ""
    if len(labels) != 1:
        reasons.append(f"{len(labels)} label files match {label_glob!r}, need exactly 1")

    found: dict[str, Path] = {}
    for mod, pattern in modality_globs.items():
        matches = sorted(case_dir.glob(pattern))
        row[f"n_{mod}"] = len(matches)
        if len(matches) != 1:
            reasons.append(f"{len(matches)} {mod} files match {pattern!r}, need exactly 1")
        else:
            found[mod] = matches[0]

    row.update({"label_values_found": "", "unexpected_values": None, "label_empty": None})
    for mod in modality_globs:
        row[f"shape_match_{mod}"] = None
        row[f"affine_match_{mod}"] = None

    if len(labels) == 1:
        try:
            label_img = nib.load(str(labels[0]))
            # Only np.unique on the label: no intensity statistics are ever computed.
            values = np.unique(np.asanyarray(label_img.dataobj))
        except Exception as exc:  # unreadable/corrupt file is a failed case, not a crash
            reasons.append(f"label unreadable: {exc}")
        else:
            row["label_values_found"] = " ".join(f"{v:g}" for v in values)
            unexpected = sorted(float(v) for v in values if float(v) not in allowed)
            row["unexpected_values"] = bool(unexpected)
            row["label_empty"] = not bool(np.any(values != 0))
            if unexpected:
                reasons.append(f"unexpected label values {[f'{v:g}' for v in unexpected]}")
            if row["label_empty"]:
                reasons.append("label is empty (no nonzero voxel)")
            for mod, path in found.items():
                try:
                    mod_img = nib.load(str(path))  # header only: shape and affine
                except Exception as exc:
                    reasons.append(f"{mod} unreadable: {exc}")
                    continue
                shape_ok = tuple(mod_img.shape) == tuple(label_img.shape)
                affine_ok = bool(np.allclose(mod_img.affine, label_img.affine))
                row[f"shape_match_{mod}"] = shape_ok
                row[f"affine_match_{mod}"] = affine_ok
                if not shape_ok:
                    reasons.append(f"{mod} shape {tuple(mod_img.shape)} != label")
                if not affine_ok:
                    reasons.append(f"{mod} affine != label")

    row["status"] = "fail" if reasons else "ok"
    row["reason"] = "; ".join(reasons)
    return row


def run(cfg: DictConfig) -> dict[str, Any]:
    """Runs the lockbox check and writes all three outputs.

    Returns:
        The summary dict that is also written to `summary.json`.
    """
    raw_dir = _resolve(cfg.raw_dir)
    out_dir = ensure_dir(_resolve(cfg.out_dir))
    ids_file = _resolve(cfg.case_ids_file) if cfg.case_ids_file else None
    excl_file = _resolve(cfg.exclude_ids_file) if cfg.exclude_ids_file else None
    case_ids = select_cases(raw_dir, ids_file, excl_file)
    modality_globs = {str(k): str(v) for k, v in cfg.modality_globs.items()}
    allowed = {int(v) for v in cfg.allowed_label_values}

    n_files = write_manifest(raw_dir, case_ids, out_dir / "sha256_manifest.txt")
    logger.info("hashed %d files in %d cases", n_files, len(case_ids))

    rows = []
    for cid in case_ids:  # one case at a time: only one label volume in memory
        rows.append(check_case(raw_dir / cid, str(cfg.label_glob), modality_globs, allowed))
        logger.info("%s: %s", cid, rows[-1]["status"])
    pd.DataFrame(rows).to_csv(out_dir / "label_check.csv", index=False)

    failing = [
        {"case_id": r["case_id"], "reason": r["reason"]} for r in rows if r["status"] == "fail"
    ]
    summary = {
        "n_cases": len(rows),
        "n_ok": len(rows) - len(failing),
        "n_fail": len(failing),
        "failing_cases": failing,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "git_sha": git_sha(),
        "timestamp_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_json(summary, out_dir / "summary.json")
    return summary


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/lockbox_check")
def main(cfg: DictConfig) -> None:
    """Runs the lockbox check per `configs/analysis/lockbox_check.yaml`; exits 1 on any failure."""
    setup_logging(level="INFO")
    summary = run(cfg)
    if summary["n_fail"]:
        logger.error("%d of %d cases FAILED", summary["n_fail"], summary["n_cases"])
        sys.exit(1)
    logger.info("all %d cases ok", summary["n_cases"])


if __name__ == "__main__":
    main()
