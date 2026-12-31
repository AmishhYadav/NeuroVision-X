"""Hydra entry point: a new hospital has a few outlined cases. Check, or refit? (exploratory)

A new hospital can take the BraTS threshold fitted at HALF the promised miss rate (the "margin")
without outlining anything. Once it has outlined k of its own cases it can either CHECK that
threshold (an alarm test on the k miss rates) or REFIT a threshold on the k cases. This script
tries 1,000 random choices of the k cases per hospital and reads every result on the cases that
were not chosen. Three ways are compared: `margin`, `check` and `refit`.

Before anything is written it checks that the margin reproduces the published full-cohort rows
and that the refit agrees with the earlier recalibration-cost run.

No inference and no model: it reads saved per-case miss-rate curves.

Protocol: docs/research_docs/protocols/margin_check_protocol.md (binding; read it first).

Run:  python scripts/margin_check.py
Then: python scripts/sync_results.py   (mirrors outputs/margin_check/ into results/)
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from neurovision.utils.io import ensure_dir
from neurovision.utils.logging import setup_logging
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")
_PROTOCOL = "docs/research_docs/protocols/margin_check_protocol.md"
# Tag of the random stream that picks the outlined cases. The calibration-draw script, whose
# stream function is reused, already uses 0 and 1.
_PURPOSE_OUTLINED = 2
_TOL = 1e-9
_WAYS = ("margin", "check", "refit")
_GROUPS = ("label_changed", "holds", "small_failure", "no_margin")
_CELL = ["model", "cohort", "region", "alpha"]
# Expectation 5: levels at which the protocol expects no refit with 5 cases.
_REFIT_ALPHAS = (0.05, 0.10)


def _load_unlabelled_site() -> Any:
    """Loads `scripts/unlabelled_site.py` by path (scripts/ is not a package)."""
    name = "unlabelled_site_script"
    if name in sys.modules:
        return sys.modules[name]
    path = _REPO_ROOT / "scripts" / "unlabelled_site.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise ImportError("margin_check: cannot import scripts/unlabelled_site.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


us = _load_unlabelled_site()


# ---------------------------------------------------------------------------
# One cell, one k
# ---------------------------------------------------------------------------


def draw_orders(n: int, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Random orders of a hospital's cases; the first k of a row are the outlined ones.

    Returns:
        Integer array `(D, n)`; every row is its own permutation of `0 ... n-1`.
    """
    return rng.permuted(np.tile(np.arange(n), (n_draws, 1)), axis=1)


def e_value(x: np.ndarray, alpha: float, n_bets: int) -> np.ndarray:
    """Evidence that the true mean miss rate is above alpha, from k outlined cases.

    Think of a game: stake 1, bet `b` that the next case misses more than alpha; the money is
    multiplied by `1 + b * (x_i - alpha)`. If the true mean is at most alpha no bet wins on
    average, so the expected money at the end is at most 1. By Markov's inequality the chance of
    reaching 10 is then at most 10%: that is the false-alarm guarantee of `E >= 10`. (It also
    holds for cases drawn without replacement, as here.) We do not know which bet size is best,
    so we average over a fixed set of them. The average of products does not depend on the order
    of the cases. The largest bet is `1/alpha`: any larger and a case with nothing missed would
    make the money negative.

    Args:
        x: Miss rates in [0, 1], `(D, k)`: D draws of k cases.
        alpha: Promised mean miss rate.
        n_bets: Number of equally spaced bet sizes from 0 to 1/alpha.

    Returns:
        `(D,)`, the E-value of each draw.
    """
    bets = np.linspace(0.0, 1.0 / alpha, n_bets)  # (B,)
    factors = 1.0 + bets[None, :, None] * (x[:, None, :] - alpha)  # (D, B, k)
    # Rounding can leave -1e-16 at the largest bet and x = 0; the money cannot go below 0.
    return np.maximum(factors, 0.0).prod(axis=2).mean(axis=1)


def refit_indices(
    losses: np.ndarray, orders: np.ndarray, k: int, alphas: list[float]
) -> np.ndarray:
    """CRC threshold fitted on the k outlined cases of every draw.

    Args:
        losses: Miss rate of each hospital case at each threshold, `(n, T)`.
        orders: Output of `draw_orders`, `(D, n)`.
        k: Number of outlined cases.
        alphas: Alpha levels (length A).

    Returns:
        Integer array `(D, A)`: grid index, or -1 where no threshold qualifies.
    """
    outlined = np.zeros(orders.shape)  # (D, n), 1 where the case is outlined in that draw
    np.put_along_axis(outlined, orders[:, :k], 1.0, axis=1)
    return us.cd.crc_index(outlined @ losses / k, k, alphas)


def held_out_readings(
    index: np.ndarray,
    orders: np.ndarray,
    k: int,
    losses: np.ndarray,
    dice: np.ndarray,
    volume: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the chosen thresholds do on the cases that were NOT outlined.

    Args:
        index: Chosen grid index of each draw, `(D,)`; -1 means no threshold.
        orders: Output of `draw_orders`, `(D, n)`.
        k: Number of outlined cases; they are the first k columns and are never read here.
        losses: Miss rate, `(n, T)`.
        dice: Dice, `(n, T)`.
        volume: Mask volume over reference volume, `(n, T)`; NaN for an empty reference.

    Returns:
        `(mean miss rate, median Dice, median volume ratio)`, each `(D,)`; NaN where the index
        is -1.
    """
    held = orders[:, k:]  # (D, n - k)
    miss, dice_median, volume_median = (np.full(len(index), np.nan) for _ in range(3))
    has = index >= 0
    if has.any():
        cases, picks = held[has], index[has][:, None]
        miss[has] = losses[cases, picks].mean(axis=1)
        with warnings.catch_warnings():  # a draw with no defined value stays NaN, as intended
            warnings.simplefilter("ignore", RuntimeWarning)
            dice_median[has] = np.nanmedian(dice[cases, picks], axis=1)
            volume_median[has] = np.nanmedian(volume[cases, picks], axis=1)
    return miss, dice_median, volume_median


def way_indices(margin_index: int, alarm: np.ndarray, refit: np.ndarray) -> dict[str, np.ndarray]:
    """The threshold each of the three ways uses in every draw, `(D,)`; -1 means none.

    `margin` ignores the outlines. `check` keeps the margin unless the alarm sounds, and then
    refits (which may give nothing). `refit` always refits.
    """
    margin = np.full(len(alarm), margin_index, dtype=np.int64)
    return {"margin": margin, "check": np.where(alarm, refit, margin), "refit": refit}


def read_draws(
    *,
    orders: np.ndarray,
    k: int,
    margin_index: int,
    refit_index: np.ndarray,
    alpha: float,
    losses: np.ndarray,
    dice: np.ndarray,
    volume: np.ndarray,
    n_bets: int,
    alarm_at: float,
    min_share: float,
) -> tuple[float, list[dict[str, Any]]]:
    """The alarm share and the three ways of one cell at one k.

    Args:
        orders: Output of `draw_orders`, `(D, n)`.
        k: Number of outlined cases.
        margin_index: Grid index of the margin, -1 if none exists for this cell.
        refit_index: Refit index of each draw at this alpha, `(D,)`.
        alpha: Promised mean miss rate.
        losses: Miss rate, `(n, T)`.
        dice: Dice, `(n, T)`.
        volume: Volume ratio, `(n, T)`.
        n_bets: See `e_value`.
        alarm_at: E-value from which the alarm sounds.
        min_share: A way works only if at least this share of draws has a threshold.

    Returns:
        `(share of draws with an alarm, one row per way)`. Without a margin there is nothing to
        check: the share is NaN and `margin` and `check` give no threshold.
    """
    alarm, alarm_share = np.zeros(len(orders), dtype=bool), float("nan")
    if margin_index >= 0:
        alarm = e_value(losses[orders[:, :k], margin_index], alpha, n_bets) >= alarm_at
        alarm_share = float(alarm.mean())
    rows = []
    for way, index in way_indices(margin_index, alarm, refit_index).items():
        miss, dice_median, volume_median = held_out_readings(index, orders, k, losses, dice, volume)
        used = miss[index >= 0]
        share = float((index >= 0).mean())
        mean = float(used.mean()) if used.size else float("nan")
        rows.append(
            {
                "way": way,
                "share_with_threshold": share,
                "n_draws_used": int(used.size),
                "mean_miss_rate": mean,
                # Monte Carlo standard error: how far 1,000 draws are from "all draws".
                "mc_se": (
                    float(used.std(ddof=1) / np.sqrt(used.size)) if used.size >= 2 else float("nan")
                ),
                "dice_median": us._median(dice_median),
                "volume_ratio_median": us._median(volume_median),
                "works": bool(share >= min_share and mean <= alpha),  # NaN mean: False
            }
        )
    return alarm_share, rows


def cell_group(
    margin_index: int,
    miss_all: float,
    alpha: float,
    cohort: str,
    region: str,
    paediatric_cohort: str,
    paediatric_region: str,
) -> str:
    """Group of a cell, from what the margin does on ALL the hospital's cases."""
    if margin_index < 0:
        return "no_margin"
    if cohort == paediatric_cohort and region == paediatric_region:
        return "label_changed"
    return "holds" if miss_all <= alpha else "small_failure"


# ---------------------------------------------------------------------------
# The margin and the two hard checks
# ---------------------------------------------------------------------------


def margin_cells(losses: dict, cfg: DictConfig) -> pd.DataFrame:
    """The margin threshold of every model x hospital x region x alpha, read on all cases.

    Args:
        losses: Output of `us.load_all_losses` (its first item).
        cfg: The config.

    Returns:
        One row per cell with `margin_index` (-1 = none), threshold, miss rate and group.
    """
    factor = float(cfg.margin_check.margin_factor)
    rows = []
    for model, per_cohort in losses.items():
        for cohort in (str(h) for h in cfg.hospitals):
            for region in (str(r) for r in cfg.regions):
                _, cal, grid = per_cohort["calibration"][region]
                _, site, _ = per_cohort[cohort][region]
                for alpha in (float(a) for a in cfg.alphas):
                    index = int(
                        us.cd.crc_index(cal.mean(axis=0)[None, :], len(cal), [factor * alpha])[0, 0]
                    )
                    miss = float(site[:, index].mean()) if index >= 0 else float("nan")
                    rows.append(
                        {
                            "model": model,
                            "cohort": cohort,
                            "region": region,
                            "alpha": alpha,
                            "n_patients": len(site),
                            "margin_index": index,
                            "margin_threshold": float(grid[index]) if index >= 0 else float("nan"),
                            "margin_miss_rate_all": miss,
                            "group": cell_group(
                                index,
                                miss,
                                alpha,
                                cohort,
                                region,
                                str(cfg.paediatric_cohort),
                                str(cfg.paediatric_region),
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def check_margin(cells: pd.DataFrame, published: pd.DataFrame, factor: float) -> int:
    """Hard check: the margin equals the published row of every cell.

    Args:
        cells: Output of `margin_cells`.
        published: `posthoc_margin.csv` of the unlabelled-site run.
        factor: Which published factor is the margin.

    Returns:
        Number of cells checked.

    Raises:
        ValueError: A cell has not exactly one published row, or it differs.
    """
    rows = published[np.isclose(published["factor"], factor)]
    for cell in cells.itertuples():
        name = f"{cell.model}/{cell.cohort}/{cell.region}/alpha={cell.alpha:g}"
        match = rows[
            (rows["model"] == cell.model)
            & (rows["cohort"] == cell.cohort)
            & (rows["region"] == cell.region)
            & np.isclose(rows["alpha"], cell.alpha)
        ]
        if len(match) != 1:
            raise ValueError(f"{name}: {len(match)} published margin rows, expected 1")
        theirs = match[["mean_miss_rate", "threshold_median"]].to_numpy(dtype=np.float64)[0]
        ours = np.array([cell.margin_miss_rate_all, cell.margin_threshold])
        # equal_nan: a cell with no margin here must be infeasible there, and the reverse.
        if not np.allclose(ours, theirs, rtol=0.0, atol=_TOL, equal_nan=True):
            raise ValueError(
                f"{name}: margin (miss rate, threshold) {ours} differs from published {theirs}"
            )
    return len(cells)


def check_refit(
    ways: pd.DataFrame, reference: pd.DataFrame, min_draws: int, max_se: float
) -> dict[str, Any]:
    """Hard check: the refit's held-out miss rate agrees with the recalibration-cost run.

    The two runs drew different cases at random, so they agree only up to Monte Carlo noise.

    Args:
        ways: The `ways.csv` table.
        reference: `splits_summary.csv` of the recalibration-cost run.
        min_draws: A pair is compared only if both sides have at least this many usable draws.
        max_se: Largest allowed difference, in combined standard errors.

    Returns:
        `{"n_reference_rows_matched", "n_pairs_compared", "max_deviation_se"}`.

    Raises:
        ValueError: A pair disagrees, or rows match but none of them can be compared.
    """
    crc = reference[reference["method"] == "crc"]
    crc = crc.assign(alpha=crc["alpha"].round(6))
    ours = ways[ways["way"] == "refit"]
    ours = ours.assign(alpha=ours["alpha"].round(6))
    pairs = ours.merge(crc, on=[*_CELL, "k"], suffixes=("", "_ref"), validate="1:1")
    both = pairs[(pairs["n_draws_used"] >= min_draws) & (pairs["n_feasible"] >= min_draws)]
    if len(pairs) and both.empty:
        raise ValueError(
            f"refit check: {len(pairs)} reference rows match but none has {min_draws} usable draws"
        )
    worst, worst_name = 0.0, ""
    for row in both.itertuples():
        difference = abs(row.mean_miss_rate - row.mean_realised_risk)
        se = float(np.hypot(row.mc_se, row.mc_se_ref))
        # Without any spread the two numbers must simply be equal.
        deviation = difference / se if se > 0 else (0.0 if difference <= _TOL else np.inf)
        if not deviation <= worst:  # "not <=" also catches a NaN, which must fail
            worst = float(deviation)
            worst_name = f"{row.model}/{row.cohort}/{row.region}/alpha={row.alpha:g}/k={row.k}"
    if not worst <= max_se:
        raise ValueError(
            f"refit check: {worst_name} differs from the reference by {worst:.2f} standard errors"
        )
    return {
        "n_reference_rows_matched": len(pairs),
        "n_pairs_compared": len(both),
        "max_deviation_se": worst if len(both) else None,
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _number(value: float) -> float | None:
    """NaN becomes null: JSON has no NaN."""
    return None if np.isnan(value) else float(value)


def _spread(values: pd.Series) -> dict[str, Any]:
    return {
        "n_cells": len(values),
        "min": _number(values.min()),
        "median": _number(values.median()),
        "max": _number(values.max()),
    }


def summarise(
    alarms: pd.DataFrame,
    ways: pd.DataFrame,
    *,
    main_regions: list[str],
    k_label: int,
    label_min_alarm: float,
    max_false_alarm: float,
    k_small: int,
    small_max_alarm: float,
) -> dict[str, Any]:
    """Counts over the main regions and whether each of the five expectations came true.

    Cells without a margin are left out of every count. An expectation with no cell to test it
    on is reported as not met.

    Args:
        alarms: The `alarms.csv` table.
        ways: The `ways.csv` table.
        main_regions: Regions that count (ET is only listed).
        k_label: The k of expectations 1 and 5.
        label_min_alarm: Expectation 1: smallest alarm share where the label changed.
        max_false_alarm: Expectation 2: largest alarm share where the margin holds.
        k_small: The k of expectation 3.
        small_max_alarm: Expectation 3: the alarm share must stay below this.

    Returns:
        `{"groups", "alarms", "ways", "expectations"}`.
    """
    alarms = alarms[alarms["region"].isin(main_regions)]
    ways = ways[ways["region"].isin(main_regions)]
    ks = sorted(int(k) for k in alarms["k"].unique())
    groups = alarms.drop_duplicates(_CELL)["group"].value_counts()

    alarm_list, way_list = [], []
    check_at_least_margin, refit_worse = [], False
    for k in ks:
        at_k = alarms[alarms["k"] == k]
        share = {g: at_k.loc[at_k["group"] == g, "alarm_share"] for g in _GROUPS}
        alarm_list.append(
            {
                "k": k,
                "label_changed": {
                    **_spread(share["label_changed"]),
                    "n_at_least_label_min_alarm": int(
                        (share["label_changed"] >= label_min_alarm).sum()
                    ),
                },
                "holds": {
                    **_spread(share["holds"]),
                    "n_above_max_false_alarm": int((share["holds"] > max_false_alarm).sum()),
                },
                "small_failure": _spread(share["small_failure"]),
            }
        )

        # One table per way, rows in the same cell order.
        by_way = {
            w: g.set_index(_CELL).sort_index() for w, g in ways[ways["k"] == k].groupby("way")
        }
        check, refit = by_way["check"], by_way["refit"]
        tested = check["group"].isin(["holds", "small_failure"])
        both = tested & check["works"] & refit["works"]
        n_both = int(both.sum())
        higher = int((check.loc[both, "dice_median"] > refit.loc[both, "dice_median"]).sum())
        n_works = {w: int(by_way[w].loc[tested, "works"].sum()) for w in _WAYS}
        changed = check["group"] == "label_changed"
        way_list.append(
            {
                "k": k,
                "n_cells": int(tested.sum()),
                "n_works": n_works,
                "check_vs_refit": {
                    "n_both": n_both,
                    "n_check_higher_dice": higher,
                    **{
                        f"{column}_{w}": _number(by_way[w].loc[both, column].median())
                        for column in ("dice_median", "volume_ratio_median")
                        for w in ("check", "refit")
                    },
                },
                "label_changed": {
                    "n_cells": int(changed.sum()),
                    "share_with_threshold_median": {
                        w: _number(by_way[w].loc[changed, "share_with_threshold"].median())
                        for w in _WAYS
                    },
                },
            }
        )
        check_at_least_margin.append(bool(tested.any()) and n_works["check"] >= n_works["margin"])
        if k == ks[-1]:
            refit_worse = higher > n_both / 2  # False when no cell has both

    label = alarms[(alarms["group"] == "label_changed") & (alarms["k"] == k_label)]["alarm_share"]
    holds = alarms[alarms["group"] == "holds"]["alarm_share"]
    small = alarms[(alarms["group"] == "small_failure") & (alarms["k"] == k_small)]["alarm_share"]
    strict = ways[
        (ways["way"] == "refit")
        & (ways["k"] == k_label)
        & (ways["group"] != "no_margin")
        & np.isclose(ways["alpha"].to_numpy()[:, None], _REFIT_ALPHAS).any(axis=1)
    ]["works"]
    return {
        "groups": {g: int(groups.get(g, 0)) for g in _GROUPS},
        "alarms": alarm_list,
        "ways": way_list,
        "expectations": {
            "label_change_seen": bool(len(label) and (label >= label_min_alarm).all()),
            "false_alarms_bounded": bool(len(holds) and (holds <= max_false_alarm).all()),
            "small_failures_unseen": bool(len(small) and (small < small_max_alarm).all()),
            "check_at_least_margin": all(check_at_least_margin),
            "refit_impossible_at_5_and_worse_at_20": bool(
                len(strict) and not strict.any() and refit_worse
            ),
        },
    }


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> list[Path]:
    """Runs the margin check and writes the outputs.

    Returns:
        Paths written: `alarms.csv`, `ways.csv`, `summary.json`.

    Raises:
        FileExistsError: `summary.json` exists and `overwrite` is false.
        ValueError: A hard check fails, or a k leaves no held-out case.
    """
    t0 = time.perf_counter()
    out_dir = ensure_dir(us._resolve(cfg.out_dir))
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not bool(cfg.overwrite):
        raise FileExistsError(f"{us._rel(summary_path)} exists; pass overwrite=true to replace it")

    mc = cfg.margin_check
    regions = [str(r) for r in cfg.regions]
    alphas = [float(a) for a in cfg.alphas]
    ks, n_draws = [int(k) for k in mc.ks], int(mc.n_draws)
    empty = {r: str(cfg.empty[r]) for r in regions}
    losses, curve_paths = us.load_all_losses(cfg.models, regions, empty)
    cells = margin_cells(losses, cfg)
    published_path = us._resolve(mc.published_margin)
    n_checked = check_margin(cells, pd.read_csv(published_path), float(mc.margin_factor))
    logger.info("margin check: %d published cells reproduced", n_checked)

    alarm_rows: list[dict[str, Any]] = []
    way_rows: list[dict[str, Any]] = []
    for (model, cohort), group in cells.groupby(["model", "cohort"], sort=False):
        ids, curves = us.load_case_curves(us._resolve(cfg.models[model].cohorts[cohort]), regions)
        position = {case: i for i, case in enumerate(ids)}
        for region in regions:
            logger.info("%s / %s / %s", model, cohort, region)
            loss_ids, site, _ = losses[model][cohort][region]
            if max(ks) >= len(site):
                raise ValueError(f"{cohort}/{region}: k={max(ks)} leaves no held-out case")
            # Only the cases that have a miss rate, in the order of the loss matrix.
            dice, volume = us.quality_matrices([curves[region][position[c]] for c in loss_ids])
            # The stream depends on hospital and region only: all models see the same draws.
            rng = us.cd._stream(int(cfg.seed), _PURPOSE_OUTLINED, cohort, region)
            orders = draw_orders(len(site), n_draws, rng)
            refits = {k: refit_indices(site, orders, k, alphas) for k in ks}  # (D, A) each
            for cell in group[group["region"] == region].itertuples():
                a = alphas.index(cell.alpha)
                for k in ks:
                    alarm_share, rows = read_draws(
                        orders=orders,
                        k=k,
                        margin_index=cell.margin_index,
                        refit_index=refits[k][:, a],
                        alpha=cell.alpha,
                        losses=site,
                        dice=dice,
                        volume=volume,
                        n_bets=int(mc.n_bets),
                        alarm_at=float(mc.alarm_at),
                        min_share=float(mc.min_share),
                    )
                    key = {"model": model, "cohort": cohort, "region": region, "alpha": cell.alpha}
                    alarm_rows.append(
                        {
                            **key,
                            "k": k,
                            "group": cell.group,
                            "n_patients": cell.n_patients,
                            "margin_threshold": cell.margin_threshold,
                            "margin_miss_rate_all": cell.margin_miss_rate_all,
                            "alarm_share": alarm_share,
                        }
                    )
                    way_rows += [
                        {**key, "k": k, "way": r.pop("way"), "group": cell.group, **r} for r in rows
                    ]

    alarms, ways = pd.DataFrame(alarm_rows), pd.DataFrame(way_rows)
    reference_path = us._resolve(mc.refit_reference)
    agreement = check_refit(
        ways,
        pd.read_csv(reference_path),
        int(mc.reference_min_draws),
        float(mc.reference_max_se),
    )
    logger.info("refit check: %s", agreement)
    expect = mc.expect
    summary = {
        "label": "exploratory",
        "protocol": _PROTOCOL,
        "git_sha": us.git_sha(),
        "seed": int(cfg.seed),
        "n_draws": n_draws,
        "n_margin_cells_checked": n_checked,
        "refit_agreement": agreement,
        "sources": [us._rel(p) for p in [*curve_paths, published_path, reference_path]],
        **summarise(
            alarms,
            ways,
            main_regions=[str(r) for r in cfg.main_regions],
            k_label=int(expect.k_label),
            label_min_alarm=float(expect.label_min_alarm),
            max_false_alarm=float(expect.max_false_alarm),
            k_small=int(expect.k_small),
            small_max_alarm=float(expect.small_max_alarm),
        ),
    }

    alarms.to_csv(out_dir / "alarms.csv", index=False)
    ways.to_csv(out_dir / "ways.csv", index=False)
    summary["wall_time_s"] = round(time.perf_counter() - t0, 1)
    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
    summary_path.write_text(text, encoding="utf-8")
    return [out_dir / "alarms.csv", out_dir / "ways.csv", summary_path]


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/margin_check")
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/margin_check.yaml`."""
    setup_logging(level="INFO")
    set_seed(int(cfg.seed))
    for p in run(cfg):
        logger.info("wrote %s", p)


if __name__ == "__main__":
    main()
