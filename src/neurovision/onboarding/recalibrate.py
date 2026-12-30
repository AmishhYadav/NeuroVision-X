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
(d) MASK COST at the recommended threshold: precision, Dice, mask size, over-draw.
(e) MORE CASES: the k at which the W3.5 reference cohorts were restored, and annotation hours.

## UNRESTORABLE vs NEEDS_MORE_CASES (kit v2 verdict rule, "v2-floor-ci")

`R_min` is the site's mean miss rate at the SMALLEST grid threshold (the biggest mask the grid can
make). It is the FLOOR: no threshold on the grid can do better. If the true floor is >= alpha, no
number of labelled cases can help (UNRESTORABLE); if it is below alpha, more cases will eventually
make the fit feasible. The CRC inequality at `n` cases is `(n * R_min + 1) / (n + 1) <= alpha`,
i.e. `n >= (1 - alpha) / (alpha - R_min)` (same arithmetic as `local_recalibration.min_feasible_k`).

Kit v1 treated the k-case R_min as exact. A simulation of small sites (10-40 cases, see
`results/onboarding_sim/`) showed that is wrong in both directions:

1. FALSE FEASIBLE (3-6% of draws in truly unrestorable cells): by luck the k cases had a floor
   below alpha, the fit succeeded, and the installed threshold then missed more than alpha on new
   cases.
2. FALSE UNRESTORABLE (up to 28% of draws at k = 10): by luck the k cases had a floor above alpha
   although the full cohort's floor is below it, so the kit told the site to give up.

v2 puts a two-sided confidence interval `[floor_lo, floor_hi]` on the floor, using the
Waudby-Smith-Ramdas betting bound (the one RCPS uses) on the per-case miss rates at the smallest
threshold, each side one-sided at `delta_floor`. Verdict:

- `floor_lo > alpha`: confident the floor is above alpha. UNRESTORABLE.
- else if the fit is feasible AND `floor_hi <= alpha`: confident the floor is below alpha. FEASIBLE.
- else NEEDS_MORE_CASES: with this many cases the kit cannot tell whether the target is reachable.
  `k_needed` comes from the arithmetic above when `R_min < alpha`, and is NaN otherwise. For RCPS
  the arithmetic is only a LOWER bound, so `k_needed` is left NaN if it is not above what we have.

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
    _prepare_calibration,
    fit_threshold_crc,
    fit_threshold_rcps,
    mask_quality,
    wsr_upper_bound,
)

logger = logging.getLogger(__name__)

__all__ = ["recalibrate_site", "UNRESTORABLE_MESSAGE", "VERDICT_RULE"]

VERDICT_RULE = "v2-floor-ci"  # written into every row so reports show which rule decided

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


def _message(
    verdict: str,
    guarantee: str,
    k: int,
    threshold: float | None,
    k_needed: float,
    floor_unclear: bool = False,
) -> str:
    """The one-sentence human reading of a verdict."""
    if verdict == "UNRESTORABLE":
        return UNRESTORABLE_MESSAGE
    if verdict == "NEEDS_MORE_CASES":
        if floor_unclear:
            text = (
                f"With {k} cases the kit cannot tell whether this alpha is reachable; "
                "label more cases."
            )
            if not math.isnan(k_needed):
                qualifier = "at least " if guarantee == "rcps" else ""
                text += f" If it is, about {qualifier}{int(k_needed)} cases are needed."
            return text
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
    delta_floor: float | None = None,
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
        delta_floor: Confidence level of each one-sided bound on the floor `R_min`; None means
            use `delta`.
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
        threshold, feasible, calibrated_risk, ucb, min_achievable, r_min, floor_lo, floor_hi,
        structural_floor_k, verdict, verdict_rule, k_needed, message` (recommendation, floor,
        verdict; `ucb` is RCPS only, `min_achievable` is the smallest adjusted risk on the grid:
        CRC `(n R + 1)/(n + 1)` or
        RCPS UCB); `heldout_risk, heldout_mcse, restoration_class, feasible_rate, n_feasible,
        n_splits, k_calibration` (honest estimate); `precision_median, dice_median,
        volume_ratio_median, inflation_vs_0.5_median, dice_median_at_0.5, overdraw_mean` (mask
        cost, in-sample on the `k` cases; `overdraw_mean` is the mean share of the mask that lies
        outside the reference, 0 for an empty mask); `reference_k_min, reference_k_max,
        reference_cohorts, hours_k_needed, reference_hours_min, reference_hours_max` (more cases).
        `verdict` is one of UNRESTORABLE, NEEDS_MORE_CASES, FEASIBLE (see the module docstring).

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
                    row = _recommend(
                        curves, region, float(alpha), guarantee, delta, rule, seed, delta_floor
                    )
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
    delta_floor: float | None = None,
) -> dict[str, Any]:
    """Fits on ALL site cases and decides the verdict (recommendation + floor interval)."""
    nan = float("nan")
    delta_floor = delta if delta_floor is None else delta_floor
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

    # Floor interval from the per-case miss rates at the smallest threshold (same scorable cases
    # and empty rule as the fit). WSR depends on case order, so shuffle with a seeded generator
    # after sorting by case_id (the convention of fit_threshold_rcps).
    _, _, used, _, losses, _ = _prepare_calibration(curves, alpha, rule, 1e-9, "recalibrate_site")
    by_id = np.argsort(np.asarray([c.case_id for c in used]), kind="stable")
    x = losses[by_id][np.random.default_rng(seed).permutation(len(used)), 0]
    floor_hi = wsr_upper_bound(x, delta_floor)
    floor_lo = 1.0 - wsr_upper_bound(1.0 - x, delta_floor)  # lower bound = mirror of the upper

    n_needed = _k_needed_arithmetic(r_min, alpha)
    k_needed = nan
    floor_unclear = False
    if floor_lo > alpha:
        verdict = "UNRESTORABLE"  # confident the floor is above alpha: more cases cannot help
    elif fit_feasible and floor_hi <= alpha:
        verdict = "FEASIBLE"
    else:
        verdict = "NEEDS_MORE_CASES"
        # Reason is the floor when we cannot rule out floor >= alpha, or the point floor is
        # already above alpha (so the fit failed because of it, not because of the case count).
        floor_unclear = floor_hi > alpha or n_needed is None
        # k_needed only when informative: above what we already have (always true for an
        # infeasible CRC fit; only a lower bound for RCPS).
        if n_needed is not None and (
            (guarantee == "crc" and not fit_feasible) or n_needed > crc.n_calibration
        ):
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
        "floor_lo": float(floor_lo),
        "floor_hi": float(floor_hi),
        "verdict": verdict,
        "verdict_rule": VERDICT_RULE,
        "k_needed": k_needed,
        "message": _message(verdict, guarantee, len(curves), threshold, k_needed, floor_unclear),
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
    """Median precision, Dice and size, and mean over-draw, at the recommended threshold."""
    nan = float("nan")
    keys = (
        "precision_median",
        "dice_median",
        "volume_ratio_median",
        "inflation_vs_0.5_median",
        "dice_median_at_0.5",
        "overdraw_mean",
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
        "overdraw_mean": _overdraw_mean(curves, threshold),
    }


def _overdraw_mean(curves: Sequence[CaseLossCurve], threshold: float) -> float:
    """Mean over cases of the share of mask voxels that lie outside the reference."""
    shares = []
    for curve in curves:
        i = _idx(curve, threshold)
        mask = curve.mask_voxels[i]
        true_positive = curve.gt_voxels - curve.fn_voxels[i]
        # An empty mask draws nothing wrong.
        shares.append((mask - true_positive) / mask if mask > 0 else 0.0)
    return float(np.mean(shares))


def _idx(curve: CaseLossCurve, threshold: float) -> int:
    """Index of `threshold` in a curve's grid (the threshold comes from that grid)."""
    return int(np.argmin(np.abs(np.asarray(curve.thresholds) - threshold)))
