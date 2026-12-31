"""Do a new site's outlines mean the same as the BraTS outlines? A test for the first few cases.

A site with few outlined cases cannot fit its own threshold (at 5% that takes at least 19 cases).
It can start with the BraTS threshold that was fitted at HALF the promised miss rate, which kept
the promise in 56 of 60 cells at other hospitals (note 90). That fails where the label means
something else, as tumour core does in children. Ten outlined cases expose that almost always:
here they are a bet against the promise (`neurovision.uncertainty.e_value`), and the alarm
sounds when the money reaches `alarm_at`. If the promise holds, that happens with a chance of at
most `1 / alarm_at`, for any distribution of the miss rates.

No alarm is not a proof that the promise holds; a few cases cannot give one.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurovision.onboarding.site_cohort import SiteCohort
from neurovision.uncertainty.conformal import CaseLossCurve
from neurovision.uncertainty.e_value import e_value

logger = logging.getLogger(__name__)

__all__ = ["label_check", "ALARM", "BAD_MASK", "NO_ALARM", "NO_THRESHOLD", "NOT_TESTED"]

ALARM = "alarm: do not use it"
BAD_MASK = "no alarm, but it ruins the mask: do not use it"
NO_ALARM = "no alarm: can be used as a start"
NO_THRESHOLD = "no such threshold exists"
NOT_TESTED = "not tested: no case has this region"

_GRID_TOL = 1e-6


def _cautious_thresholds(csv: Path, model: str) -> dict[tuple[str, float], float]:
    """(region, alpha) -> the BraTS threshold fitted at alpha / 2; NaN where none exists.

    Raises:
        ValueError: `model` is not in the table, or a cell has two different thresholds.
    """
    table = pd.read_csv(csv)
    table = table[table["model"] == model]
    if table.empty:
        raise ValueError(f"{csv} has no cautious thresholds for model {model!r}.")
    out: dict[tuple[str, float], float] = {}
    for (region, alpha), cell in table.groupby(["region", "alpha"]):
        values = cell["margin_threshold"].dropna().unique()
        if len(values) > 1:
            raise ValueError(f"{csv}: {model} {region} {alpha} has thresholds {values.tolist()}.")
        out[(str(region), round(float(alpha), 6))] = float(values[0]) if len(values) else np.nan
    return out


def _mask_quality(curve: CaseLossCurve, index: int) -> tuple[float, float]:
    """(Dice, mask volume over reference volume) of one case; NaN for an empty reference."""
    if curve.empty_gt:
        return float("nan"), float("nan")
    hit = curve.gt_voxels - curve.fn_voxels[index]
    mask = curve.mask_voxels[index]
    return 2.0 * hit / (mask + curve.gt_voxels), mask / curve.gt_voxels


def label_check(
    cohort: SiteCohort,
    margins_csv: Path,
    *,
    alphas: Sequence[float],
    empty: Mapping[str, str],
    alarm_at: float = 10.0,
    n_bets: int = 21,
    min_mask_dice: float = 0.70,
    volume_ratio_range: tuple[float, float] = (0.75, 1.25),
) -> pd.DataFrame:
    """Tests the cautious BraTS threshold on a site's outlined cases. Nothing is fitted.

    Args:
        cohort: The validated site cohort.
        margins_csv: Table with `model, region, alpha, margin_threshold`
            (`results/margin_check/alarms.csv`).
        alphas: Promised miss rates.
        empty: region -> how a case with an empty reference is scored ("exclude" or "zero").
        alarm_at: E-value from which the alarm sounds.
        n_bets: Bet sizes the evidence is averaged over.
        min_mask_dice: Below this median Dice the threshold is not advised, alarm or not. A low
            miss rate can be bought with a mask far larger than the tumour.
        volume_ratio_range: The same for the median of mask volume over reference volume.

    Returns:
        One row per region and alpha: `region, alpha, k` (cases scored), `threshold,
        mean_miss_rate, e_value, dice_median, volume_ratio_median, advice` (`ALARM`, `BAD_MASK`,
        `NO_ALARM`, `NO_THRESHOLD` or `NOT_TESTED`).

    Raises:
        ValueError: The table has no row for the model, a region or an alpha, or its threshold
            is not on the curves' grid.
    """
    thresholds = _cautious_thresholds(margins_csv, cohort.model)
    rows: list[dict[str, Any]] = []
    for region, curves in cohort.curves.items():
        for alpha in alphas:
            key = (region, round(float(alpha), 6))
            if key not in thresholds:
                raise ValueError(f"{margins_csv} has no row for {cohort.model} {key}.")
            tau = thresholds[key]
            row: dict[str, Any] = {"region": region, "alpha": float(alpha), "threshold": tau}
            if np.isnan(tau):
                rows.append({**row, "k": len(curves), "advice": NO_THRESHOLD})
                continue
            misses, quality = [], []
            for curve in curves:
                grid = np.asarray(curve.thresholds)
                index = int(np.argmin(np.abs(grid - tau)))
                if abs(grid[index] - tau) > _GRID_TOL:
                    raise ValueError(f"threshold {tau} is not on the grid of {curve.case_id}.")
                misses.append(curve.miss_rate_with(str(empty[region]))[index])
                quality.append(_mask_quality(curve, index))
            x = np.asarray(misses, dtype=float)
            x = x[~np.isnan(x)]  # "exclude": a case without this region says nothing
            if all(curve.empty_gt for curve in curves):
                rows.append({**row, "k": int(x.size), "advice": NOT_TESTED})
                continue
            evidence = float(e_value(x[None, :], float(alpha), n_bets)[0])
            dice, ratio = (float(np.nanmedian(q)) for q in np.asarray(quality, dtype=float).T)
            low, high = volume_ratio_range
            good = dice >= min_mask_dice and low <= ratio <= high
            rows.append(
                {
                    **row,
                    "k": int(x.size),
                    "mean_miss_rate": float(x.mean()),
                    "e_value": evidence,
                    "dice_median": dice,
                    "volume_ratio_median": ratio,
                    "advice": ALARM if evidence >= alarm_at else NO_ALARM if good else BAD_MASK,
                }
            )
    columns = [
        "region", "alpha", "k", "threshold", "mean_miss_rate", "e_value", "dice_median",
        "volume_ratio_median", "advice",
    ]  # fmt: skip
    table = pd.DataFrame(rows).reindex(columns=columns)
    logger.info(
        "label check: %d alarm(s) in %d cells", (table["advice"] == ALARM).sum(), len(table)
    )
    return table
