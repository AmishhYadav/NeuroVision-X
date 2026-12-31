"""Does fitting at half the promised level survive a degraded image? (EXPLORATORY, post hoc)

The table of kinds in the paper says how many violated cells keep their promise once the threshold
is fitted at half the level (note 89). For the severity ladder that column was empty. This script
fills it: the thresholds of note 89, the rule of note 89 (a violated cell is repaired if its mean
miss rate is at most alpha), the ladder's saved curves. Nothing is chosen here and no model runs.

Run:  python scripts/ladder_margin.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.after_treatment import Scored, _resolve, bound_rows, margin_fits  # noqa: E402
from scripts.warsaw_apply import _plain, load_unlisted  # noqa: E402

from neurovision.utils.io import ensure_dir, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402
from neurovision.utils.provenance import git_revision  # noqa: E402

logger = logging.getLogger(__name__)

_KEYS = ["model", "kind", "level", "region", "alpha"]


def volume_ratio(data: Scored, region: str, threshold: float) -> float:
    """Median mask volume at a threshold over the reference volume (scans with a reference)."""
    ratios = []
    for curve in data.curves[region]:
        if curve.gt_voxels:
            at = int(np.argmin(np.abs(np.asarray(curve.thresholds) - threshold)))
            ratios.append(curve.mask_voxels[at] / curve.gt_voxels)
    return float(np.median(ratios))


def cells(data: Scored, own: pd.DataFrame, half: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """One condition of one model: every region and level, at both thresholds.

    Args:
        data: The scored condition.
        own: The model's published fits.
        half: The thresholds fitted at half the level, shaped like `own` (`margin_fits`).
        cfg: See `configs/analysis/ladder_margin.yaml`.

    Returns:
        Columns `region`, `alpha`, then `miss_*`, `verdict`, `threshold`, `volume_ratio` for the
        published threshold and the same with the suffix `_half`, `repaired`, `newly_violated`.
    """
    sides = []
    for fits in (own, half):
        rows = bound_rows(
            data,
            fits,
            [float(a) for a in cfg.alphas],
            dict(cfg.empty),
            int(cfg.n_boot),
            int(cfg.seed),
            ("crc",),
        )
        for row in rows:
            if "threshold" in row:
                row["volume_ratio"] = volume_ratio(data, row["region"], row["threshold"])
        sides.append(pd.DataFrame(rows).drop(columns="guarantee"))
    table = sides[0].merge(sides[1], on=["region", "alpha"], suffixes=("", "_half"))
    violated = table["verdict"] == "VIOLATED"
    table["repaired"] = violated & (table["miss_mean_half"] <= table["alpha"])
    table["newly_violated"] = ~violated & (table["verdict_half"] == "VIOLATED")
    return table


def check_published(table: pd.DataFrame, published: pd.DataFrame) -> int:
    """The cells at the published thresholds must equal the ladder's own analysis.

    Args:
        table: All cells.
        published: `descriptive.csv` of the ladder analysis.

    Returns:
        How many cells were compared.

    Raises:
        ValueError: A cell is missing on one side, or a mean differs.
    """
    rows = published[
        (published["quantity"] == "realised_risk") & (published["method"] == "crc_v2")
    ].rename(columns={"level_index": "level"})
    ours = table[table["threshold"].notna()]
    both = ours.merge(rows[[*_KEYS, "value"]], on=_KEYS)
    if not len(ours) == len(both) == int(rows["value"].notna().sum()):
        raise ValueError(f"{len(ours)} cells here, {len(rows)} published, {len(both)} in common")
    if not np.allclose(both["miss_mean"], both["value"], atol=1e-6):
        raise ValueError("a published mean is not reproduced")
    return len(both)


def run(cfg: DictConfig) -> dict[str, Any]:
    """Reads every condition of the ladder and writes `cells.csv` and `summary.json`."""
    out = _resolve(cfg.out_dir)
    if (out / "summary.json").exists() and not cfg.overwrite:
        raise ValueError(f"{cfg.out_dir} is not empty; set overwrite=true")
    margin = pd.read_csv(_resolve(cfg.margin.published))
    parts = []
    for model, root in cfg.ladder.items():
        fits = pd.read_csv(_resolve(cfg.conformal_fits[model]))
        own = fits[(fits["model"] == model) & (fits["grid"] == "extended")]
        half = margin_fits(margin, model, float(cfg.margin.factor), dict(cfg.empty))
        for folder in sorted(_resolve(root).glob("*/level*")):
            data = load_unlisted(folder, [str(r) for r in cfg.regions])
            table = cells(data, own, half, cfg)
            table.insert(0, "level", int(folder.name.removeprefix("level")))
            table.insert(0, "kind", folder.parent.name)
            table.insert(0, "model", model)
            parts.append(table)
            logger.info("%s %s %s", model, folder.parent.name, folder.name)
    table = pd.concat(parts, ignore_index=True)
    compared = check_published(table, pd.read_csv(_resolve(cfg.published_ladder)))

    main = table[table["region"].isin([str(r) for r in cfg.main_regions])]
    counts = [
        {
            "kind": kind,
            "level": int(level),
            "cells": len(part),
            "violated": int((part["verdict"] == "VIOLATED").sum()),
            "repaired": int(part["repaired"].sum()),
            "violated_at_half": int((part["verdict_half"] == "VIOLATED").sum()),
            "newly_violated": int(part["newly_violated"].sum()),
        }
        for (kind, level), part in main.groupby(["kind", "level"])
    ]
    code, modified = git_revision(REPO_ROOT)
    summary = _plain(
        {
            "label": "exploratory, post hoc",
            "code": code,
            "code_modified": modified,
            "cells_equal_to_published": compared,
            "counts": counts,
        }
    )
    ensure_dir(out)
    table.to_csv(out / "cells.csv", index=False)
    write_json(summary, out / "summary.json")
    return summary


@hydra.main(
    version_base="1.3",
    config_path=str(REPO_ROOT / "configs"),
    config_name="analysis/ladder_margin",
)
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/ladder_margin.yaml`."""
    setup_logging(level="INFO")
    run(cfg)


if __name__ == "__main__":
    main()
