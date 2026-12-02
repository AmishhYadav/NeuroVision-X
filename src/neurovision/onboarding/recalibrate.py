"""M3 of the site onboarding kit: what threshold should this site install, and what will it cost?

Background for a reader new to conformal prediction. The model gives each voxel a tumour
probability. A mask keeps the voxels whose probability is >= a threshold `tau`. A LOWER `tau`
gives a BIGGER mask and so fewer missed tumour voxels. A "conformal" fit picks the largest `tau`
whose miss rate on labelled calibration cases is still small enough, so the promise
"the average miss rate on a new case is <= alpha" holds when new cases look like the calibration
cases. Two flavours (both from `neurovision.uncertainty.conformal`):

- CRC: promise about the EXPECTED miss rate. Needs a tiny finite-sample correction.
- RCPS: promise that the miss rate is <= alpha with probability >= 1 - delta over the draw of the
  calibration cases. Needs more cases, and lands on a lower `tau` (bigger mask) than CRC.

For every region x alpha x guarantee this module returns one row answering five things:

(a) RECOMMENDATION: the threshold fitted on ALL `k` site cases.
(b) FLOOR / VERDICT: can this alpha be reached at all, and if not, would more cases help?
(c) HONEST ESTIMATE: fitting and scoring on the same cases flatters the fit, so `n_splits` random
    splits calibrate on one part of the site's cases and read the risk on the rest. Fit and
    evaluation never share a case.
(d) MASK COST at the recommended threshold: precision, Dice, mask size.
(e) MORE CASES: the k at which the W3.5 reference cohorts were restored, and annotation hours.

## UNRESTORABLE vs NEEDS_MORE_CASES (the rule, reused from W3.5 / local_recalibration)

`local_recalibration.min_feasible_k` (C24 / note 74) looks at `R_min`, the site's mean miss rate at
the SMALLEST grid threshold (the biggest mask the grid can make). The CRC inequality at `n` cases
is `(n * R_min + 1) / (n + 1) <= alpha`, i.e. `n >= (1 - alpha) / (alpha - R_min)`:

- `R_min >= alpha`: the left side only grows with `n`, so NO number of cases helps. The model
  misses tissue at every threshold. Verdict UNRESTORABLE (min_feasible_k's "never").
- `R_min < alpha` but the fit on the `k` cases is infeasible: more cases would help. Verdict
  NEEDS_MORE_CASES with `k_needed = ceil((1 - alpha) / (alpha - R_min))`.
- Otherwise the fit is feasible: verdict FEASIBLE.

`min_feasible_k` only supports the "exclude" empty-reference rule, so the same arithmetic is done
here on the fit's own `R_min` (which respects the "zero" rule for ET); a test checks the two agree
where both apply. For RCPS the arithmetic gives only a LOWER bound on `k_needed` (the confidence
bound is stricter than CRC), so `k_needed` is left NaN if that bound is already below `k`.

This is a counterfactual read of the site's own data, never a guarantee for a future case.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurovision.analysis.local_recalibration import draw_split
from neurovision.analysis.recalibration_cost import (
    CostSplitResult,
    annotation_hours,
    evaluate_cost_split,
    summarise_cost,
)
from neurovision.onboarding.site_cohort import SiteCohort, _load_script
from neurovision.uncertainty.conformal import (
    CaseLossCurve,
    fit_threshold_crc,
    fit_threshold_rcps,
    mask_quality,
)

logger = logging.getLogger(__name__)

__all__ = ["recalibrate_site", "UNRESTORABLE_MESSAGE"]

UNRESTORABLE_MESSAGE = (
    "No threshold reaches this alpha: even its largest mask misses this much of the reference "
    "tissue, so labelling more cases cannot help. Either your label definition differs from "
    "BraTS (check it first), or the model cannot see this tissue at your site."
)
_GUARANTEES = ("crc", "rcps")
_REFERENCE_THRESHOLD = 0.5  # the ordinary point-estimate mask the cost is compared against


def _median(values: np.ndarray) -> float:
    """NaN-aware median; NaN when every value is NaN."""
    finite = values[~np.isnan(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def _k_needed_arithmetic(r_min: float, alpha: float) -> int | None:
    """Smallest n with `(n * r_min + 1) / (n + 1) <= alpha`; None if `r_min >= alpha` (never).

    Same formula and floating-point nudge as `local_recalibration.min_feasible_k`.
    """
    if r_min >= alpha:
        return None
    return max(1, math.ceil((1.0 - alpha) / (alpha - r_min) - 1e-9))


def _reference_guidance(
    w35: pd.DataFrame | None, model: str, region: str, alpha: float, guarantee: str
) -> tuple[float, float, str]:
    """Reads the W3.5 `k_needed.csv` rows for this model/region/alpha/guarantee.

    Returns:
        `(k_min, k_max, text)` over the reference cohorts that were restored; NaN, NaN, "" when
        there is no table, no matching row, or no restored cohort.
    """
    nan = float("nan")
    if w35 is None:
        return nan, nan, ""
    rows = w35[
        (w35["model"] == model)
        & (w35["region"] == region)
        & (w35["method"] == guarantee)
        & np.isclose(w35["alpha"].astype(float), alpha)
        & w35["restorable"].astype(bool)
    ]
    if rows.empty:
        return nan, nan, ""
    ks = rows["k_needed"].astype(float)
    text = ", ".join(f"{c}: {int(k)}" for c, k in zip(rows["cohort"], ks, strict=True))
    return float(ks.min()), float(ks.max()), text


def _hours(k: float, minutes: float | None) -> float:
    """Annotation hours for `k` cases, NaN when no per-case minutes were supplied."""
    if minutes is None or math.isnan(k):
        return float("nan")
    return annotation_hours(k, minutes)


def _message(verdict: str, guarantee: str, k: int, threshold: float | None, k_needed: float) -> str:
    """The one-sentence human reading of a verdict."""
    if verdict == "UNRESTORABLE":
        return UNRESTORABLE_MESSAGE
    if verdict == "NEEDS_MORE_CASES":
        if math.isnan(k_needed):
            return (
                f"Infeasible with {k} cases and {guarantee.upper()} needs more cases than CRC; "
                "see the reference cohort guidance."
            )
        qualifier = "at least " if guarantee == "rcps" else ""
        return f"Infeasible with {k} cases; label {qualifier}{int(k_needed)} cases for this alpha."
    return f"Install threshold {threshold:g} ({guarantee.upper()}, fitted on {k} cases)."


def recalibrate_site(
    cohort: SiteCohort,
    *,
    alphas: Sequence[float] = (0.05, 0.10, 0.20),
    guarantees: Sequence[str] = ("crc", "rcps"),
    delta: float = 0.1,
    empty: Mapping[str, str],
    n_splits: int = 1000,
    calib_frac: float = 0.5,
    seed: int = 42,
    w35_table: Path | None = None,
    annotation_minutes_per_case: float | None = None,
) -> pd.DataFrame:
    """Recommends a threshold per region x alpha x guarantee and says what it would cost.

    Args:
        cohort: The site's validated cohort (`k` labelled cases with loss curves).
        alphas: Target miss-rate levels.
        guarantees: Subset of ("crc", "rcps").
        delta: RCPS confidence parameter (guarantee holds with probability >= 1 - delta).
        empty: region -> "zero" | "exclude": how an empty reference is scored (must cover every
            region in `cohort.curves`; pass the same rules the cohort was built with).
        n_splits: Random calibrate/evaluate splits for the honest estimate.
        calib_frac: Fraction of the `k` cases used to calibrate in each split; the rest is read.
        seed: Seeds the one generator behind the splits and the RCPS case order (deterministic).
        w35_table: Optional path to the W3.5 `k_needed.csv` (reference cohort guidance).
        annotation_minutes_per_case: Minutes to label one case; the CALLER supplies it from the
            protocol (nothing is assumed here). None leaves the hour columns NaN.

    Returns:
        One row per region x alpha x guarantee with columns: `region, alpha, guarantee, k, n_used,
        threshold, feasible, calibrated_risk, ucb, min_achievable, r_min, structural_floor_k,
        verdict, k_needed, message` (recommendation, floor, verdict; `ucb` is RCPS only,
        `min_achievable` is the smallest adjusted risk on the grid: CRC `(n R + 1)/(n + 1)` or
        RCPS UCB); `heldout_risk, heldout_mcse, restoration_class, feasible_rate, n_feasible,
        n_splits, k_calibration` (honest estimate); `precision_median, dice_median,
        volume_ratio_median, inflation_vs_0.5_median, dice_median_at_0.5` (mask cost, in-sample on
        the `k` cases); `reference_k_min, reference_k_max, reference_cohorts, hours_k_needed,
        reference_hours_min, reference_hours_max` (more cases). `verdict` is one of
        UNRESTORABLE, NEEDS_MORE_CASES, FEASIBLE (see the module docstring).

    Raises:
        ValueError: Unknown guarantee, bad `calib_frac`/`n_splits`, or a region lacking an
            `empty` rule.
    """
    bad = [g for g in guarantees if g not in _GUARANTEES]
    if bad:
        raise ValueError(f"guarantees must be among {_GUARANTEES}, got {bad}.")
    if not (0.0 < calib_frac < 1.0):
        raise ValueError(f"calib_frac must be in (0, 1), got {calib_frac}.")
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits}.")
    regions = list(cohort.curves)
    missing = [r for r in regions if r not in empty]
    if missing:
        raise ValueError(f"empty rule missing for region(s) {missing}.")
    k = len(cohort.case_ids)
    if k < 2:
        raise ValueError(f"need at least 2 cases to split, got {k}.")

    # One generator, and the splits are drawn ONCE then reused for every region, alpha and
    # guarantee, so CRC vs RCPS differ only in the rule, not in luck of the draw.
    rng = np.random.default_rng(seed)
    k_cal = min(max(1, int(round(calib_frac * k))), k - 1)
    position = {cid: i for i, cid in enumerate(cohort.case_ids)}
    splits = []
    for _ in range(n_splits):
        cal_ids, hold_ids = draw_split(cohort.case_ids, k_cal, rng)
        splits.append(([position[c] for c in cal_ids], [position[c] for c in hold_ids]))

    w35 = pd.read_csv(w35_table) if w35_table is not None else None
    structural_floor = _load_script("local_recalibration")._structural_floor

    # The fitters log one WARNING per infeasible fit; across thousands of splits that is noise
    # (infeasibility is reported through `feasible_rate` instead).
    conformal_logger = logging.getLogger("neurovision.uncertainty.conformal")
    old_level = conformal_logger.level
    rows: list[dict[str, Any]] = []
    try:
        for region in regions:
            curves: list[CaseLossCurve] = cohort.curves[region]
            rule = empty[region]
            for alpha in alphas:
                for guarantee in guarantees:
                    conformal_logger.setLevel(old_level)
                    row = _recommend(curves, region, float(alpha), guarantee, delta, rule, seed)
                    conformal_logger.setLevel(logging.ERROR)
                    row["structural_floor_k"] = structural_floor(float(alpha))
                    row.update(
                        _honest_estimate(
                            cohort, curves, splits, float(alpha), guarantee, delta, rule, seed
                        )
                    )
                    row.update(_mask_cost(curves, row["threshold"]))
                    ref_min, ref_max, ref_text = _reference_guidance(
                        w35, cohort.model, region, float(alpha), guarantee
                    )
                    row.update(
                        reference_k_min=ref_min,
                        reference_k_max=ref_max,
                        reference_cohorts=ref_text,
                        hours_k_needed=_hours(row["k_needed"], annotation_minutes_per_case),
                        reference_hours_min=_hours(ref_min, annotation_minutes_per_case),
                        reference_hours_max=_hours(ref_max, annotation_minutes_per_case),
                    )
                    rows.append(row)
    finally:
        conformal_logger.setLevel(old_level)
    return pd.DataFrame(rows)


def _recommend(
    curves: Sequence[CaseLossCurve],
    region: str,
    alpha: float,
    guarantee: str,
    delta: float,
    rule: str,
    seed: int,
) -> dict[str, Any]:
    """Fits on ALL site cases and decides the verdict (recommendation + floor)."""
    nan = float("nan")
    # CRC is always fitted too: its risk curve gives R_min, the quantity the verdict rests on.
    crc = fit_threshold_crc(curves, alpha, empty=rule)
    r_min = crc.risk_curve[0]  # mean miss rate at the smallest grid threshold (biggest mask)
    if guarantee == "crc":
        fit_feasible, threshold = crc.feasible, crc.threshold
        calibrated, ucb, min_achievable = crc.calibrated_risk, nan, crc.min_achievable_risk
    else:
        rcps = fit_threshold_rcps(curves, alpha, delta, order_seed=seed, empty=rule)
        fit_feasible, threshold = rcps.feasible, rcps.threshold
        calibrated = rcps.calibrated_risk
        ucb = rcps.ucb_at_threshold if rcps.ucb_at_threshold is not None else nan
        min_achievable = rcps.min_ucb

    n_needed = _k_needed_arithmetic(r_min, alpha)
    k_needed = nan
    if fit_feasible:
        verdict = "FEASIBLE"
    elif n_needed is None:
        verdict = "UNRESTORABLE"  # R_min >= alpha: no number of cases can help
    else:
        verdict = "NEEDS_MORE_CASES"
        # For RCPS the arithmetic is only a lower bound; it is useful only if above what we have.
        if guarantee == "crc" or n_needed > crc.n_calibration:
            k_needed = float(n_needed)
    return {
        "region": region,
        "alpha": alpha,
        "guarantee": guarantee,
        "k": len(curves),
        "n_used": crc.n_calibration,
        "threshold": threshold,
        "feasible": bool(fit_feasible),
        "calibrated_risk": calibrated if calibrated is not None else nan,
        "ucb": ucb,
        "min_achievable": min_achievable,
        "r_min": float(r_min),
        "verdict": verdict,
        "k_needed": k_needed,
        "message": _message(verdict, guarantee, len(curves), threshold, k_needed),
    }


def _honest_estimate(
    cohort: SiteCohort,
    curves: Sequence[CaseLossCurve],
    splits: Sequence[tuple[list[int], list[int]]],
    alpha: float,
    guarantee: str,
    delta: float,
    rule: str,
    seed: int,
) -> dict[str, Any]:
    """Cross-fit: calibrate on one part of the cases, read the miss rate on the rest."""
    results: list[CostSplitResult] = [
        evaluate_cost_split(
            curves,
            cal,
            hold,
            alpha=alpha,
            method=guarantee,
            delta=delta,
            empty=rule,
            order_seed=seed,
            model=cohort.model,
            cohort="site",
            k=len(cal),
            split_index=i,
        )
        for i, (cal, hold) in enumerate(splits)
    ]
    summary = summarise_cost(results).iloc[0]
    return {
        "heldout_risk": float(summary["mean_realised_risk"]),
        "heldout_mcse": float(summary["mc_se"]),
        "restoration_class": str(summary["verdict"]),  # the C24 rule, see recalibration_cost
        "feasible_rate": float(summary["feasible_rate"]),
        "n_feasible": int(summary["n_feasible"]),
        "n_splits": int(summary["n_splits"]),
        "k_calibration": len(splits[0][0]),
    }


def _mask_cost(curves: Sequence[CaseLossCurve], threshold: float | None) -> dict[str, float]:
    """Median precision, Dice and size of the mask at the recommended threshold (in-sample)."""
    nan = float("nan")
    keys = (
        "precision_median",
        "dice_median",
        "volume_ratio_median",
        "inflation_vs_0.5_median",
        "dice_median_at_0.5",
    )
    if threshold is None:
        return {key: nan for key in keys}
    quality = mask_quality(curves, threshold)
    inflation = np.asarray(
        [c.mask_inflation(_REFERENCE_THRESHOLD)[_idx(c, threshold)] for c in curves]
    )
    return {
        "precision_median": _median(quality["precision"]),
        "dice_median": _median(quality["dice"]),
        "volume_ratio_median": _median(quality["volume_ratio"]),
        "inflation_vs_0.5_median": _median(inflation),
        "dice_median_at_0.5": _median(mask_quality(curves, _REFERENCE_THRESHOLD)["dice"]),
    }


def _idx(curve: CaseLossCurve, threshold: float) -> int:
    """Index of `threshold` in a curve's grid (the threshold comes from that grid)."""
    return int(np.argmin(np.abs(np.asarray(curve.thresholds) - threshold)))
