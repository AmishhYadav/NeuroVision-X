"""Simulated small sites: does the onboarding kit keep its promises when a site is small?

A real site that onboards has, say, k = 20 labelled cases. The kit fits a threshold on them and
promises something ("the miss rate on your future cases is at most alpha"). We cannot check that
on the real site's future cases, but we CAN simulate it with a big cohort we already have (BraTS-
Africa SSA with 60 cases, paediatric PED with 99):

1. Draw k cases at random. These are the "given" cases: the only ones the kit ever sees.
2. Run the kit (frozen-bound check, recalibration, refusal gate) on the given cases alone.
3. Score what the kit recommended on the REMAINING cases, the "held-out" cases.

The held-out cases are never shown to the kit. If they were, the check would be circular: a
threshold is always good on the cases it was chosen on, so only unseen cases can tell us whether
the promise holds. Repeating this for many random draws gives a rate: "in what share of draws did
the promise hold?". That table is the capstone's main result.

Pure functions only: no file reading beyond the frozen-fits CSV the caller names, no Hydra, no
global state. Everything is deterministic given `seed`.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurovision.analysis.risk_gate import apply_gate
from neurovision.onboarding.recalibrate import recalibrate_site
from neurovision.onboarding.shift_check import frozen_bound_check
from neurovision.onboarding.site_cohort import SiteCohort
from neurovision.onboarding.site_gate import site_gate, site_gate_cases
from neurovision.uncertainty.conformal import CaseLossCurve

logger = logging.getLogger(__name__)

__all__ = [
    "subset_cohort",
    "draw_given",
    "heldout_miss",
    "full_cohort_truth",
    "simulate_site",
    "summarise",
    "summarise_gate",
]

_TOL = 1e-12  # float slack when comparing a miss rate with alpha
_LOG_EVERY = 10  # progress line every this many draws
_MAX_SEED = 2**31 - 1


def subset_cohort(cohort: SiteCohort, case_ids: Sequence[str]) -> SiteCohort:
    """Restricts a cohort to some cases, keeping every per-case container aligned.

    Args:
        cohort: The full cohort.
        case_ids: Cases to keep. Order is irrelevant; the result is sorted (the `SiteCohort`
            contract), so curve i always belongs to `result.case_ids[i]`.

    Returns:
        A new `SiteCohort`. `n_excluded_empty` is recounted for the subset: a region whose full
        count is 0 stays 0 (its rule is "zero", or it has no empty case), otherwise the subset's
        own empty-reference cases are counted. `sha256_inputs` is copied plus `subset_note` and
        `subset_n_cases`, so a subset can never be mistaken for the real cohort's provenance.

    Raises:
        ValueError: A duplicate id, or an id not in the cohort.
    """
    ids = list(case_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("subset_cohort: duplicate case ids.")
    position = {cid: i for i, cid in enumerate(cohort.case_ids)}
    unknown = [c for c in ids if c not in position]
    if unknown:
        raise ValueError(f"subset_cohort: unknown case ids {sorted(unknown)[:5]}.")
    ids = sorted(ids)
    idx = [position[c] for c in ids]
    curves = {region: [lst[i] for i in idx] for region, lst in cohort.curves.items()}
    n_excluded = {
        region: (sum(c.empty_gt for c in curves[region]) if n_full > 0 else 0)
        for region, n_full in cohort.n_excluded_empty.items()
    }
    sha = dict(cohort.sha256_inputs)
    sha["subset_note"] = "simulated subset of a larger cohort; not the real input set"
    sha["subset_n_cases"] = str(len(ids))
    return replace(
        cohort,
        case_ids=tuple(ids),
        curves=curves,
        dice=cohort.dice.loc[ids],
        ent=cohort.ent.loc[ids],
        n_excluded_empty=n_excluded,
        sha256_inputs=sha,
    )


def draw_given(
    case_ids: Sequence[str], k: int, rng: np.random.Generator
) -> tuple[list[str], list[str]]:
    """Samples `k` "given" cases without replacement; the rest are "held out".

    Args:
        case_ids: All case ids of the cohort.
        k: Number of given cases.
        rng: The one generator that drives the whole simulation.

    Returns:
        `(given, held_out)`, each sorted, disjoint, and together equal to `case_ids`.

    Raises:
        ValueError: `k` is not in `[1, len(case_ids) - 1]` (nothing would be held out).
    """
    ids = sorted(case_ids)
    if not 1 <= k < len(ids):
        raise ValueError(f"draw_given: need 1 <= k < {len(ids)} cases, got k={k}.")
    chosen = set(rng.choice(len(ids), size=k, replace=False).tolist())
    given = [c for i, c in enumerate(ids) if i in chosen]
    held_out = [c for i, c in enumerate(ids) if i not in chosen]
    return given, held_out


def _scorable(curves: Sequence[CaseLossCurve], empty: str) -> list[CaseLossCurve]:
    """Cases that count towards a mean miss rate: all, except empty references under "exclude"."""
    return [c for c in curves if not (c.empty_gt and empty == "exclude")]


def heldout_miss(
    curves_heldout: Sequence[CaseLossCurve], threshold: float | None, empty: str
) -> float:
    """Mean miss rate of some cases at one threshold, with the kit's empty-reference rule.

    Args:
        curves_heldout: One region's loss curves for the cases being scored.
        threshold: A value on the curves' threshold grid (None or NaN means "no recommendation").
        empty: "exclude" (an empty-reference case is left out of the mean) or "zero" (it counts
            as miss rate 0), exactly as `CaseLossCurve.miss_rate_with`.

    Returns:
        The mean miss rate, or NaN if there is no threshold or no scorable case.

    Raises:
        ValueError: `threshold` is not on a curve's grid.
    """
    if threshold is None or math.isnan(threshold):
        return float("nan")
    values = []
    for curve in curves_heldout:
        grid = np.asarray(curve.thresholds)
        i = int(np.argmin(np.abs(grid - threshold)))
        if not np.isclose(grid[i], threshold):
            raise ValueError(f"heldout_miss: threshold {threshold} is not on the curve grid.")
        values.append(curve.miss_rate_with(empty)[i])
    values_arr = np.asarray(values, dtype=float)
    values_arr = values_arr[~np.isnan(values_arr)]  # NaN rows are the "exclude" cases
    return float(values_arr.mean()) if values_arr.size else float("nan")


def full_cohort_truth(
    cohort: SiteCohort,
    *,
    alphas: Sequence[float],
    regions: Sequence[str],
    empty: Mapping[str, str],
) -> pd.DataFrame:
    """The ground truth the kit's "unrestorable" verdict is judged against.

    `r_min` is the full cohort's mean miss rate at its LOWEST grid threshold (the biggest mask
    the grid can make), the same quantity `recalibrate_site` calls `r_min`. If `r_min > alpha`
    no threshold reaches alpha on this cohort, however many cases are labelled.

    Returns:
        One row per region x alpha: `region, alpha, r_min, truly_unrestorable`.
    """
    rows = []
    for region in regions:
        curves = cohort.curves[region]
        r_min = heldout_miss(curves, curves[0].thresholds[0], empty[region])
        for alpha in alphas:
            rows.append(
                {
                    "region": region,
                    "alpha": float(alpha),
                    "r_min": r_min,
                    "truly_unrestorable": bool(r_min > alpha),
                }
            )
    return pd.DataFrame(rows, columns=["region", "alpha", "r_min", "truly_unrestorable"])


def _gate_rows(
    given: SiteCohort,
    scores: np.ndarray,
    unusable: np.ndarray,
    held_idx: list[int],
    *,
    betas: Sequence[float],
    delta: float,
    dice_bar: float,
    n_splits: int,
    calib_frac: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Runs the kit's gate on the given cases and scores its site gate on the held-out ones."""
    table = site_gate(
        given,
        betas=betas,
        delta=delta,
        dice_bar=dice_bar,
        n_splits=n_splits,
        calib_frac=calib_frac,
        seed=seed,
    )
    nan = float("nan")
    rows = []
    for row in table.itertuples(index=False):
        out = {
            "beta": float(row.beta),
            "kit_decision": str(row.recommendation),
            "site_feasible": bool(row.site_feasible),
            "site_lam": float(row.site_lam),
            "heldout_n": len(held_idx),
            "heldout_n_accepted": 0,
            "heldout_selective_risk": nan,
            "heldout_coverage": nan,
        }
        if row.site_feasible:  # an infeasible fit has no lambda to apply
            app = apply_gate(scores[held_idx], unusable[held_idx], float(row.site_lam), row.beta)
            out["heldout_n_accepted"] = int(app.n_accepted)
            out["heldout_coverage"] = float(app.coverage)
            if app.n_accepted > 0:  # selective risk is 0/0 when nothing is accepted
                out["heldout_selective_risk"] = float(app.selective_risk)
        rows.append(out)
    return rows


def simulate_site(
    cohort: SiteCohort,
    *,
    ks: Sequence[int],
    n_draws: int,
    alphas: Sequence[float],
    guarantees: Sequence[str],
    regions: Sequence[str],
    empty: Mapping[str, str],
    delta: float,
    betas: Sequence[float],
    dice_bar: float,
    n_splits_inner: int,
    calib_frac: float,
    seed: int,
    frozen_fits_csv: Path,
    n_boot: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs the kit on random small subsets of a cohort and scores it on the unseen rest.

    Draws come from one `numpy.random.Generator(seed)` in a fixed order (k ascending, then draw
    index); each draw also takes one integer from it to seed the kit's own internal randomness,
    so the whole result is deterministic.

    Args:
        cohort: The full cohort (every region in `regions` must have curves).
        ks: Given-set sizes. Each must be smaller than the cohort.
        n_draws: Random draws per k.
        alphas, guarantees, regions, empty, delta: As in `recalibrate_site`.
        betas, dice_bar: As in `site_gate`.
        n_splits_inner: Splits for the kit's internal honest estimate (not used here, so keep it
            small; `recalibrate_site` and `site_gate` accept any value >= 1).
        calib_frac: Calibration share for those internal splits.
        seed: Seed of the one generator.
        frozen_fits_csv: Frozen BraTS-val `fits.csv`, for the frozen-bound check.
        n_boot: Bootstrap resamples inside the frozen-bound check (only its verdict is used).

    Returns:
        `(per_draw, gate_draws)`. `per_draw` has one row per k x draw x region x alpha x
        guarantee: `k, draw, region, alpha, guarantee, kit_verdict, kit_threshold, heldout_n`
        (scorable held-out cases), `heldout_miss` (NaN when no threshold was recommended),
        `promise_target` (= alpha), `truly_unrestorable`, `frozen_verdict_k` (frozen bound on the
        k given cases), `frozen_verdict_full` (same check on the whole cohort, computed once).
        `gate_draws` has one row per k x draw x beta: `kit_decision` ("use site gate" / "keep
        the shipped gate"), `site_feasible`, `site_lam`, and, only if a site lambda was fitted,
        the held-out `heldout_selective_risk` (P(unusable | accepted)) and `heldout_coverage`.

    Raises:
        ValueError: Some k is >= the cohort size.
    """
    n = len(cohort.case_ids)
    for k in ks:
        if k >= n:
            raise ValueError(f"simulate_site: k={k} must be smaller than the cohort ({n} cases).")
    regions, alphas, guarantees = list(regions), list(alphas), list(guarantees)

    truth = full_cohort_truth(cohort, alphas=alphas, regions=regions, empty=empty)
    unrestorable = {
        (r.region, r.alpha): r.truly_unrestorable for r in truth.itertuples(index=False)
    }
    full_frozen = frozen_bound_check(
        cohort, frozen_fits_csv, alphas=alphas, guarantees=guarantees, n_boot=n_boot, seed=seed
    )
    frozen_full = {
        (r.region, float(r.alpha), r.guarantee): r.verdict
        for r in full_frozen.itertuples(index=False)
    }

    position = {cid: i for i, cid in enumerate(cohort.case_ids)}
    gate_scores = site_gate_cases(cohort, dice_bar)  # ENT and unusable, in cohort order
    scores = gate_scores["ENT"].to_numpy(dtype=float)
    unusable = gate_scores["unusable"].to_numpy(dtype=bool)

    rng = np.random.default_rng(seed)
    draw_rows: list[dict[str, Any]] = []
    gate_rows: list[dict[str, Any]] = []
    for k in sorted(ks):
        for draw in range(n_draws):
            given_ids, held_ids = draw_given(cohort.case_ids, k, rng)
            draw_seed = int(rng.integers(0, _MAX_SEED))
            given = subset_cohort(cohort, given_ids)
            held_idx = [position[c] for c in held_ids]

            rec = recalibrate_site(
                given,
                alphas=alphas,
                guarantees=guarantees,
                delta=delta,
                empty=empty,
                n_splits=n_splits_inner,
                calib_frac=calib_frac,
                seed=draw_seed,
            )
            frozen_k = frozen_bound_check(
                given,
                frozen_fits_csv,
                alphas=alphas,
                guarantees=guarantees,
                n_boot=n_boot,
                seed=draw_seed,
            )
            frozen_k_verdict = {
                (r.region, float(r.alpha), r.guarantee): r.verdict
                for r in frozen_k.itertuples(index=False)
            }
            held_curves = {r: [cohort.curves[r][i] for i in held_idx] for r in regions}
            for r in rec.itertuples(index=False):
                key = (r.region, float(r.alpha), r.guarantee)
                threshold = float(r.threshold) if r.verdict == "FEASIBLE" else float("nan")
                draw_rows.append(
                    {
                        "k": k,
                        "draw": draw,
                        "region": r.region,
                        "alpha": float(r.alpha),
                        "guarantee": r.guarantee,
                        "kit_verdict": r.verdict,
                        "kit_threshold": threshold,
                        "heldout_n": len(_scorable(held_curves[r.region], empty[r.region])),
                        "heldout_miss": heldout_miss(
                            held_curves[r.region], threshold, empty[r.region]
                        ),
                        "promise_target": float(r.alpha),
                        "truly_unrestorable": unrestorable[(r.region, float(r.alpha))],
                        "frozen_verdict_k": frozen_k_verdict[key],
                        "frozen_verdict_full": frozen_full[key],
                    }
                )
            for g in _gate_rows(
                given,
                scores,
                unusable,
                held_idx,
                betas=betas,
                delta=delta,
                dice_bar=dice_bar,
                n_splits=n_splits_inner,
                calib_frac=calib_frac,
                seed=draw_seed,
            ):
                gate_rows.append({"k": k, "draw": draw, **g})
            if (draw + 1) % _LOG_EVERY == 0:
                logger.info("simulate_site: k=%d, %d/%d draws done", k, draw + 1, n_draws)
    return pd.DataFrame(draw_rows), pd.DataFrame(gate_rows)


def summarise(per_draw: pd.DataFrame, delta: float, *, min_heldout_n: int = 30) -> pd.DataFrame:
    """Collapses the draws into one row per k x region x alpha x guarantee.

    Two different views of "did the kit keep its promise" are reported, and they answer
    different questions:

    * `promise_kept` is judged over ACCEPTED draws only, meaning draws where the kit
      recommended a threshold. This is what a site experiences once it installs a threshold.
      CRC promises the AVERAGE held-out miss rate is <= alpha, so it is kept iff
      `mean_heldout_miss <= alpha`; RCPS promises that a draw's miss rate exceeds alpha with
      probability at most `delta`, so it is kept iff `p_heldout_exceeds_alpha <= delta`.
      NaN when no draw recommended a threshold.
    * `share_broken_promise` is per site ATTEMPT, so it does not condition on acceptance:
      (draws where a threshold was recommended AND the held-out miss rate exceeded alpha)
      divided by `n_draws`. A refusal (NEEDS_MORE_CASES or UNRESTORABLE) never breaks a
      promise, because no threshold was handed out.

    `promise_kept` is only trustworthy when enough cases are held out. With few held-out
    cases (for example 20) the sample mean miss rate exceeds alpha often by chance even if
    the true risk does not, so the cell would "fail" from evaluation noise rather than kit
    error. When the smallest held-out count among recommended draws is below `min_heldout_n`,
    `promise_kept` is set to NaN and `judged` is False, with the reason in `not_judged_reason`.

    Args:
        per_draw: Output of `simulate_site`, one row per draw.
        delta: RCPS failure probability.
        min_heldout_n: Fewest held-out scorable cases for which `promise_kept` is judged.

    Returns:
        Columns: `k, region, alpha, guarantee, n_draws, n_FEASIBLE, n_NEEDS_MORE_CASES,
        n_UNRESTORABLE, n_recommended, mean_heldout_miss, mcse_heldout_miss` (Monte Carlo
        standard error over draws), `p_heldout_exceeds_alpha, share_broken_promise,
        heldout_n_min, judged, not_judged_reason, promise_kept, truly_unrestorable,
        unrestorable_said, unrestorable_correct, unrestorable_missed, frozen_agreement`.
    """
    keys = ["k", "region", "alpha", "guarantee"]
    rows = []
    for (k, region, alpha, guarantee), g in per_draw.groupby(keys, sort=True):
        miss = g["heldout_miss"].dropna().to_numpy(dtype=float)  # recommended AND scorable
        recommended = int(g["kit_threshold"].notna().sum())
        mean_miss = float(miss.mean()) if miss.size else float("nan")
        mcse = float(miss.std(ddof=1) / math.sqrt(miss.size)) if miss.size > 1 else float("nan")
        p_exceed = float((miss > alpha + _TOL).mean()) if miss.size else float("nan")
        if not miss.size:
            kept = float("nan")
        elif guarantee == "crc":
            kept = bool(mean_miss <= alpha + _TOL)
        else:
            kept = bool(p_exceed <= delta + _TOL)
        # Unconditional view: refusals have a NaN held-out miss, so they never count as broken.
        n_broken = int((g["heldout_miss"] > alpha + _TOL).sum())
        heldout_n = g.loc[g["kit_threshold"].notna(), "heldout_n"]
        heldout_n_min = float(heldout_n.min()) if len(heldout_n) else float("nan")
        if math.isnan(heldout_n_min):
            judged, reason = False, "no threshold recommended"
        elif heldout_n_min < min_heldout_n:
            judged, reason = False, f"held-out n < {min_heldout_n}"
        else:
            judged, reason = True, ""
        if not judged:
            kept = float("nan")  # too few held-out cases to tell kit error from noise
        said = g["kit_verdict"] == "UNRESTORABLE"
        truly = g["truly_unrestorable"].astype(bool)
        rows.append(
            {
                "k": k,
                "region": region,
                "alpha": alpha,
                "guarantee": guarantee,
                "n_draws": len(g),
                "n_FEASIBLE": int((g["kit_verdict"] == "FEASIBLE").sum()),
                "n_NEEDS_MORE_CASES": int((g["kit_verdict"] == "NEEDS_MORE_CASES").sum()),
                "n_UNRESTORABLE": int(said.sum()),
                "n_recommended": recommended,
                "mean_heldout_miss": mean_miss,
                "mcse_heldout_miss": mcse,
                "p_heldout_exceeds_alpha": p_exceed,
                "share_broken_promise": n_broken / len(g),
                "heldout_n_min": heldout_n_min,
                "judged": judged,
                "not_judged_reason": reason,
                "promise_kept": kept,
                "truly_unrestorable": bool(truly.iloc[0]),
                "unrestorable_said": int(said.sum()),
                "unrestorable_correct": int((said & truly).sum()),
                "unrestorable_missed": int((truly & g["kit_threshold"].notna()).sum()),
                "frozen_agreement": float(
                    (g["frozen_verdict_k"] == g["frozen_verdict_full"]).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def summarise_gate(gate_draws: pd.DataFrame) -> pd.DataFrame:
    """Collapses the gate draws into one row per k x beta.

    "Fitted" draws are those where LTT certified a site lambda (`site_feasible`); only they have
    held-out numbers. A fitted lambda can still be judged "keep the shipped gate" by the kit's
    own cross-check, which is why `share_keep_shipped` and `n_fitted` are separate.

    Returns:
        Columns: `k, beta, n_draws, share_keep_shipped, n_fitted, mean_heldout_risk,
        share_risk_le_beta` (over fitted draws that accepted a held-out case), `mean_coverage`.
    """
    rows = []
    for (k, beta), g in gate_draws.groupby(["k", "beta"], sort=True):
        fitted = g[g["site_feasible"].astype(bool)]
        risk = fitted["heldout_selective_risk"].dropna().to_numpy(dtype=float)
        rows.append(
            {
                "k": k,
                "beta": beta,
                "n_draws": len(g),
                "share_keep_shipped": float((g["kit_decision"] == "keep the shipped gate").mean()),
                "n_fitted": len(fitted),
                "mean_heldout_risk": float(risk.mean()) if risk.size else float("nan"),
                "share_risk_le_beta": (
                    float((risk <= beta + _TOL).mean()) if risk.size else float("nan")
                ),
                "mean_coverage": (
                    float(fitted["heldout_coverage"].mean()) if len(fitted) else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)
