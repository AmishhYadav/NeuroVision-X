"""Does the printed tumour volume's range hold at this site?

The tool prints a tumour volume with a 90% range. The range was fitted on other hospitals' scans
(`results/volume_interval/fits.json`), so a new site has to check it on its own labelled cases.

The range for one scan: the mask at a HIGH probability threshold is small, the mask at a LOW
threshold is large, and one fitted number `q` widens (or narrows) those two volumes. This module
answers, per region:

- the SHIPPED range: in how many site cases does it contain the reference volume?
- a LOCAL range: the same construction with `q` fitted on the site's own cases, how wide it is,
  and how often it covers cases it was not fitted on.
- one of three pieces of advice (see `KEEP`, `USE_LOCAL`, `NO_RANGE`). The local range is
  advised only where the shipped one fails, and only if it was read on held-out cases and is
  narrow enough to say something.

No inference: the volumes come from the loss curves the kit already has. The only file read is
the fits JSON. Maths: `neurovision.uncertainty.volume_interval`.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurovision.analysis.local_recalibration import draw_split
from neurovision.onboarding.site_cohort import SiteCohort
from neurovision.uncertainty.conformal import CaseLossCurve
from neurovision.uncertainty.volume_interval import (
    TOLERANCE_CM3,
    BandFit,
    band_interval,
    clopper_pearson,
    covered,
    fit_band,
    width_factor,
)

logger = logging.getLogger(__name__)

__all__ = ["volume_check", "KEEP", "USE_LOCAL", "NO_RANGE"]

KEEP = "keep the shipped range"
USE_LOCAL = "use the local range"
NO_RANGE = "print no range"

_THRESHOLD_TOL = 1e-9
_MM3_PER_CM3 = 1000.0


def _threshold_index(curve: CaseLossCurve, value: float) -> int:
    """Position of `value` in the curve's threshold grid; ValueError if it is not there."""
    hits = np.flatnonzero(np.abs(np.asarray(curve.thresholds) - value) <= _THRESHOLD_TOL)
    if hits.size == 0:
        raise ValueError(f"threshold {value} is missing from the curve grid of {curve.case_id}.")
    return int(hits[0])


def _volumes(
    curves: list[CaseLossCurve],
    voxel_mm3: Mapping[str, float],
    thr_small: float,
    thr_large: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(reference, small, large)` volumes in cm3, one value per case, each shape `(k,)`."""
    missing = [c.case_id for c in curves if c.case_id not in voxel_mm3]
    if missing:
        raise ValueError(f"no voxel volume for case(s) {missing[:5]}.")
    cm3 = np.asarray([voxel_mm3[c.case_id] / _MM3_PER_CM3 for c in curves], dtype=np.float64)
    reference = np.asarray([c.gt_voxels for c in curves], dtype=np.float64)
    small = np.asarray([c.mask_voxels[_threshold_index(c, thr_small)] for c in curves])
    large = np.asarray([c.mask_voxels[_threshold_index(c, thr_large)] for c in curves])
    return reference * cm3, small * cm3, large * cm3


def _verdict(n_missed: int, n: int, allowed: float) -> str:
    """The project's rule on the MISSED share, read from its exact 95% interval."""
    low, high = clopper_pearson(n_missed, n)
    if low > allowed:
        return "VIOLATED"
    if high <= allowed:
        return "HOLDS"
    return "INCONCLUSIVE"


def _heldout_share(
    small: np.ndarray,
    large: np.ndarray,
    reference: np.ndarray,
    level: float,
    splits: list[tuple[list[int], list[int]]],
) -> tuple[float, float]:
    """Mean covered share on cases the local range was NOT fitted on, and its Monte Carlo SE.

    NaN when the fit on the calibration part is infinite (too few cases): an open range covers
    everything, so its 100% coverage would say nothing.
    """
    shares = []
    for cal, held in splits:
        fit = fit_band(small[cal], large[cal], reference[cal], level)
        if math.isinf(fit.q):
            return float("nan"), float("nan")  # every split has the same size, so all are
        lower, upper = band_interval(small[held], large[held], fit)
        shares.append(float(covered(lower, upper, reference[held]).mean()))
    values = np.asarray(shares)
    mcse = float(values.std(ddof=1) / math.sqrt(values.size)) if values.size > 1 else float("nan")
    return float(values.mean()), mcse


def volume_check(
    cohort: SiteCohort,
    voxel_mm3: Mapping[str, float],
    fits_path: Path,
    *,
    level: float = 0.9,
    fit_name: str = "F3",
    n_splits: int = 1000,
    calib_frac: float = 0.5,
    seed: int = 42,
    max_factor: float = 3.0,
) -> pd.DataFrame:
    """Checks the shipped volume range on the site's cases and fits a local one.

    Args:
        cohort: The site's cohort; only its `case_ids` and loss `curves` are used.
        voxel_mm3: case id -> volume of one voxel in mm3.
        fits_path: `fits.json` of the volume-interval analysis.
        level: Promised coverage of the range.
        fit_name: Which shipped fit to check ("F3" is the one the tool uses).
        n_splits: Random fit/read splits for the local range's held-out coverage.
        calib_frac: Share of the cases used to fit in each split; the rest is read.
        seed: Seeds the one generator behind the splits.
        max_factor: A local range whose median upper/lower factor is above this is too wide to
            be worth printing.

    Returns:
        One row per region with columns `region, level, k, shipped_covered, shipped_share,
        shipped_ci_lo, shipped_ci_hi` (95% interval of the covered share), `shipped_verdict,
        n_reference_above` (the tool measured too little), `n_reference_below` (too much),
        `shipped_factor, local_q, local_factor, local_heldout_share, local_heldout_mcse,
        local_feasible, advice`.

    Raises:
        ValueError: Bad arguments, a case without a voxel volume, a region or level the fits
            file does not have, or a band threshold missing from a curve grid.
    """
    if not 0.0 < calib_frac < 1.0:
        raise ValueError(f"calib_frac must be in (0, 1), got {calib_frac}.")
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits}.")
    k = len(cohort.case_ids)
    if k < 2:
        raise ValueError(f"need at least 2 cases to split, got {k}.")

    data: dict[str, Any] = json.loads(Path(fits_path).read_text(encoding="utf-8"))
    thr_small = float(data["thresholds"]["small_mask"])
    thr_large = float(data["thresholds"]["large_mask"])
    key = f"{level:.2f}"  # the file's key format
    allowed = round(1.0 - level, 9)  # so that 1 - 0.9 is exactly 0.1

    # The splits are drawn once and reused for every region, as in `recalibrate_site`.
    rng = np.random.default_rng(seed)
    k_cal = min(max(1, int(round(calib_frac * k))), k - 1)
    position = {cid: i for i, cid in enumerate(cohort.case_ids)}
    splits = []
    for _ in range(n_splits):
        cal_ids, held_ids = draw_split(cohort.case_ids, k_cal, rng)
        splits.append(([position[c] for c in cal_ids], [position[c] for c in held_ids]))

    rows: list[dict[str, Any]] = []
    for region, curves in cohort.curves.items():
        try:
            shipped = BandFit.from_dict(data["fits"][region][key]["band"][fit_name])
        except KeyError as err:
            raise ValueError(
                f"{fits_path} has no band fit {fit_name!r} for region {region!r} at level {key}."
            ) from err
        reference, small, large = _volumes(curves, voxel_mm3, thr_small, thr_large)

        lower, upper = band_interval(small, large, shipped)
        n_covered = int(covered(lower, upper, reference).sum())
        ci_lo, ci_hi = clopper_pearson(n_covered, k)
        verdict = _verdict(k - n_covered, k, allowed)

        local = fit_band(small, large, reference, level)
        feasible = not math.isinf(local.q)
        local_q = local_factor = share = mcse = float("nan")
        if feasible:
            local_q = local.q
            local_lower, local_upper = band_interval(small, large, local)
            local_factor = float(np.median(width_factor(local_lower, local_upper)))
            share, mcse = _heldout_share(small, large, reference, level, splits)

        if verdict != "VIOLATED":
            advice = KEEP
        elif local_factor <= max_factor and not math.isnan(share):
            # Without a held-out share (too few cases) nobody has seen the local range work.
            advice = USE_LOCAL
        else:
            advice = NO_RANGE

        rows.append(
            {
                "region": region,
                "level": level,
                "k": k,
                "shipped_covered": n_covered,
                "shipped_share": n_covered / k,
                "shipped_ci_lo": ci_lo,
                "shipped_ci_hi": ci_hi,
                "shipped_verdict": verdict,
                "n_reference_above": int((reference > upper + TOLERANCE_CM3).sum()),
                "n_reference_below": int((reference < lower - TOLERANCE_CM3).sum()),
                "shipped_factor": float(np.median(width_factor(lower, upper))),
                "local_q": local_q,
                "local_factor": local_factor,
                "local_heldout_share": share,
                "local_heldout_mcse": mcse,
                "local_feasible": feasible,
                "advice": advice,
            }
        )
        logger.info("volume range %s: %s, advice: %s", region, verdict, advice)
    return pd.DataFrame(rows)
