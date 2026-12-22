"""Hydra entry point: one threshold, two promises -- miss rate and over-draw rate (exploratory).

The published conformal bound caps the MISS rate |G \\ M| / |G| (tumour left out). It cannot see a
mask that is too big. This script adds the second error, the OVER-DRAW rate |M \\ G| / |M| (one
minus precision; 0 when the mask is empty), and asks whether ONE threshold can keep both under the
same level.

  * Each error gives one side of a WINDOW of thresholds: the miss rate rises with the threshold, so
    it gives the highest allowed one (`hi`); the over-draw rate falls (after taking its running
    maximum), so it gives the lowest allowed one (`lo`). A window exists if lo <= hi.
  * Then: in-distribution re-splits, the window frozen on every cohort, the two-sided floor,
    the over-draw at the published one-sided threshold, and the severity ladder.

No inference: it reads saved per-case curves. Before anything is written it recomputes every
published one-sided CRC threshold and mean miss rate and raises if one differs.

Protocol: docs/research_docs/protocols/two_sided_bound_protocol.md (binding; read it first).

Run:  python scripts/conformal_two_sided.py
Then: python scripts/sync_results.py   (mirrors outputs/conformal_two_sided/ into results/)
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from neurovision.uncertainty.conformal import load_curves_npz, wsr_upper_bound
from neurovision.utils.io import ensure_dir, write_json
from neurovision.utils.logging import setup_logging
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")
_PROTOCOL = "docs/research_docs/protocols/two_sided_bound_protocol.md"
_EXTENDED_GRID_SIZE = 73
_GUARANTEES = ("crc", "rcps")
_VARIANT_ALL = "all"
_VARIANT_SMALL = "small_mask_zero"
_TIE_DECIMALS = 12  # two grid thresholds this close to the default count as equally near
# Stream tags (the sister script uses 0 and 1), so every resample here is independent.
_PURPOSE_FROZEN_MISS = 10
_PURPOSE_FROZEN_OVER = 11
_PURPOSE_FLOOR = 12
_PURPOSE_LADDER = 13
# `cell_verdict` applies the interval rule to every cohort except one called "test" (there it
# compares the POINT with alpha). The protocol wants the interval rule everywhere, so we always
# call it with this label and the interval rule is what it applies.
_INTERVAL_RULE_LABEL = "ssa"


def _load_script(name: str) -> Any:
    """Loads `scripts/<name>.py` by path (scripts/ is not a package); reuses a loaded copy."""
    key = f"{name}_script"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, _REPO_ROOT / "scripts" / f"{name}.py")
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise ImportError(f"conformal_two_sided: cannot import scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


_cd = _load_script("conformal_calibration_draw")  # sister script: loaders, CRC index, streams
_v2 = _load_script("conformal_v2")  # published verdict rule, re-split permutations

_resolve = _cd._resolve
_rel = _cd._rel
_stream = _cd._stream
_percentiles = _cd._percentiles
git_sha = _cd.git_sha


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class RegionData:
    """Everything one cohort holds for one region, cases sorted by id.

    Attributes:
        case_ids: Case ids, sorted.
        gt: Reference voxel count per case, shape `(n,)`.
        fn: False-negative voxels per case and threshold, shape `(n, T)`.
        mask: Predicted-mask voxels per case and threshold, shape `(n, T)`.
        miss: Miss rate under the empty-reference convention, shape `(n, T)`. Rows of excluded
            (empty-reference) cases are all NaN.
        grid: Thresholds, strictly increasing, shape `(T,)`.
    """

    case_ids: list[str]
    gt: np.ndarray
    fn: np.ndarray
    mask: np.ndarray
    miss: np.ndarray
    grid: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        """Boolean `(n,)`: the case counts on the miss side (not excluded)."""
        return ~np.isnan(self.miss[:, 0])

    def over(self, small_mask_voxels: int | None = None) -> np.ndarray:
        """Raw over-draw rate, shape `(n, T)` (see `over_matrix`)."""
        return over_matrix(self.gt, self.fn, self.mask, small_mask_voxels)


def load_region_data(
    path: Path, regions: list[str], empty: dict[str, str]
) -> dict[str, RegionData]:
    """Reads one `curves.npz` into per-region arrays.

    The miss rate comes from the same loss matrix the published tables use.

    Args:
        path: A `curves.npz` on the 73-point extended grid.
        regions: Regions to read.
        empty: `{region: "zero" | "exclude"}`, the empty-reference convention of the MISS rate.

    Returns:
        `{region: RegionData}`, cases sorted by id.

    Raises:
        ValueError: Wrong grid size, or a case id appears twice in the file.
    """
    curves = load_curves_npz(path, regions)
    out: dict[str, RegionData] = {}
    for region in regions:
        items = sorted(curves[region], key=lambda c: c.case_id)
        if not items or len(items[0].thresholds) != _EXTENDED_GRID_SIZE:
            got = len(items[0].thresholds) if items else 0
            raise ValueError(f"{path}: grid has {got} points, expected {_EXTENDED_GRID_SIZE}")
        ids = [c.case_id for c in items]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{path}: duplicate case ids in region {region}")
        out[region] = RegionData(
            case_ids=ids,
            gt=np.asarray([c.gt_voxels for c in items], dtype=np.int64),
            fn=np.asarray([c.fn_voxels for c in items], dtype=np.int64),
            mask=np.asarray([c.mask_voxels for c in items], dtype=np.int64),
            miss=_v2.loss_matrix(items, empty[region]),
            grid=np.asarray(items[0].thresholds, dtype=np.float64),
        )
    return out


def pool_region(a: RegionData, b: RegionData) -> RegionData:
    """Pools two cohorts of one region (validation + test) and sorts by case id.

    Raises:
        ValueError: A case id is in both cohorts (it would be counted twice), or the grids differ.
    """
    if not np.array_equal(a.grid, b.grid):
        raise ValueError("pool_region: grids differ")
    ids = a.case_ids + b.case_ids
    if len(set(ids)) != len(ids):
        raise ValueError("pool_region: case ids are not unique across the pool")
    order = np.argsort(np.asarray(ids), kind="stable")
    return RegionData(
        case_ids=[ids[i] for i in order],
        gt=np.concatenate([a.gt, b.gt])[order],
        fn=np.concatenate([a.fn, b.fn])[order],
        mask=np.concatenate([a.mask, b.mask])[order],
        miss=np.concatenate([a.miss, b.miss])[order],
        grid=a.grid,
    )


def over_matrix(
    gt: np.ndarray, fn: np.ndarray, mask: np.ndarray, small_mask_voxels: int | None = None
) -> np.ndarray:
    """Over-draw rate `|M \\ G| / |M|` per case and threshold.

    True positives are `gt - fn`, so the voxels drawn where there is no tumour are
    `mask - (gt - fn)`. An empty mask scores 0. NO case is excluded: when the reference is empty,
    any mask scores 1.

    Args:
        gt: Reference voxels, shape `(n,)`.
        fn: False-negative voxels, shape `(n, T)`.
        mask: Mask voxels, shape `(n, T)`.
        small_mask_voxels: If given, a mask smaller than this on an EMPTY reference scores 0
            (the protocol's sensitivity variant: one stray voxel should not count as a failure).

    Returns:
        Array `(n, T)` in `[0, 1]`.

    Raises:
        ValueError: A value falls outside `[0, 1]` (inconsistent voxel counts).
    """
    false_pos = mask - (gt[:, None] - fn)
    over = np.zeros(mask.shape, dtype=np.float64)
    nonempty = mask > 0
    over[nonempty] = false_pos[nonempty] / mask[nonempty]
    if small_mask_voxels is not None:
        over[(gt[:, None] == 0) & (mask < small_mask_voxels)] = 0.0
    if over.size and (over.min() < 0.0 or over.max() > 1.0):
        raise ValueError("over-draw rate outside [0, 1]: voxel counts are inconsistent")
    return over


def over_envelope(over: np.ndarray) -> np.ndarray:
    """Running maximum of the over-draw rate over thresholds `t' >= t`, per case.

    The raw over-draw rate usually falls with the threshold but need not. The envelope never
    rises, so a lowest allowed threshold exists, and it is at least the raw rate.

    Args:
        over: Raw over-draw rate, shape `(n, T)`, thresholds increasing.

    Returns:
        Array `(n, T)`, non-increasing along axis 1.
    """
    return np.maximum.accumulate(over[:, ::-1], axis=1)[:, ::-1]


# ---------------------------------------------------------------------------
# The betting bound, vectorised over thresholds
# ---------------------------------------------------------------------------


def wsr_passes(losses_ordered: np.ndarray, level: float, delta: float) -> np.ndarray:
    """For every column: does the WSR upper confidence bound fall below `level`?

    `wsr_upper_bound(col, delta) < level` bisects for the bound. The bound is the smallest R at
    which the betting capital process exceeds 1/delta, and the capital is non-decreasing in R. So
    "bound < level" is the same as "the capital process at R = level exceeds 1/delta". This
    evaluates that for all columns at once, with the same formulas as `wsr_upper_bound`.

    The two agree except when the true bound lies within the bisection tolerance (1e-6) below
    `level`: the bisection returns a value up to 1e-6 ABOVE the true bound, so it can say "fails"
    where this says "passes". That is a difference of at most 1e-6 in risk.

    Args:
        losses_ordered: Losses in `[0, 1]` in the case order to use, shape `(n, T)`.
        level: Target level in `(0, 1]`.
        delta: Confidence level in `(0, 1)`.

    Returns:
        Boolean array `(T,)`.

    Raises:
        ValueError: Not 2-D, empty, outside `[0, 1]` (tolerance 1e-12), or `delta` not in (0, 1).
    """
    arr = np.asarray(losses_ordered, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("losses_ordered must be a non-empty 2-D array")
    if arr.min() < -1e-12 or arr.max() > 1.0 + 1e-12:
        raise ValueError("losses must lie in [0, 1]")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    arr = np.clip(arr, 0.0, 1.0)
    n, n_t = arr.shape
    steps = np.arange(1, n + 1, dtype=np.float64)[:, None]
    mu = (0.5 + np.cumsum(arr, axis=0)) / (1.0 + steps)
    sigma2 = (0.25 + np.cumsum((arr - mu) ** 2, axis=0)) / (1.0 + steps)
    sigma2_prev = np.vstack([np.full((1, n_t), 0.25), sigma2[:-1]])  # sigma2_{i-1}
    log_inv_delta = float(np.log(1.0 / delta))
    nu = np.minimum(1.0, np.sqrt(2.0 * log_inv_delta / (n * sigma2_prev)))
    factors = np.maximum(1.0 - nu * (arr - level), 0.0)  # a zero factor means capital 0
    with np.errstate(divide="ignore"):
        log_capital = np.cumsum(np.log(factors), axis=0)
    return np.asarray(log_capital.max(axis=0) > log_inv_delta)


def _ucb_passes(ordered: np.ndarray, level: float, delta: float, fast: bool) -> np.ndarray:
    """`UCB < level` per column: vectorised (`fast`) or by the published bisection."""
    if fast:
        return wsr_passes(ordered, level, delta)
    return np.array(
        [wsr_upper_bound(ordered[:, t], delta) < level for t in range(ordered.shape[1])]
    )


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """Thresholds (grid indices) allowed by both errors.

    Attributes:
        lo: Smallest index the over-draw side allows, or None if that side is infeasible.
        hi: Largest index the miss side allows, or None if that side is infeasible.
    """

    lo: int | None
    hi: int | None

    @property
    def feasible(self) -> bool:
        """True when both sides are feasible and `lo <= hi`."""
        return self.lo is not None and self.hi is not None and self.lo <= self.hi

    @property
    def side_infeasible(self) -> str:
        """ "" if there is a window, else "miss", "over", "both" or "crossed" (lo > hi)."""
        if self.lo is None and self.hi is None:
            return "both"
        if self.hi is None:
            return "miss"
        if self.lo is None:
            return "over"
        return "" if self.lo <= self.hi else "crossed"


def _crc_hi(miss: np.ndarray, level: float) -> int | None:
    """Largest index with adjusted mean miss `(n R + 1) / (n + 1) <= level` (published CRC)."""
    n = miss.shape[0]
    if n == 0:
        return None
    idx = int(_cd.crc_index(miss.mean(axis=0)[None, :], n, [level])[0, 0])
    return None if idx < 0 else idx


def _crc_lo(over_env: np.ndarray, level: float) -> int | None:
    """Smallest index such that it AND everything above has adjusted mean over-draw <= level."""
    n = over_env.shape[0]
    adjusted = (n * over_env.mean(axis=0) + 1.0) / (n + 1.0)
    ok_from_here_up = np.logical_and.accumulate((adjusted <= level)[::-1])[::-1]
    return int(np.argmax(ok_from_here_up)) if ok_from_here_up.any() else None


def _rcps_hi(
    miss: np.ndarray, level: float, delta: float, order_seed: int, fast: bool
) -> int | None:
    """Scan thresholds UP; `hi` is the last one before the first whose bound is >= level."""
    n = miss.shape[0]
    if n == 0:
        return None
    ordered = miss[np.random.default_rng(order_seed).permutation(n)]
    passes = _ucb_passes(ordered, level, delta, fast)
    failing = np.flatnonzero(~passes)
    first_fail = int(failing[0]) if failing.size else passes.size
    return first_fail - 1 if first_fail > 0 else None


def _rcps_lo(
    over_env: np.ndarray, level: float, delta: float, order_seed: int, fast: bool
) -> int | None:
    """Scan thresholds DOWN from the top; `lo` is the last one before the first failure."""
    n = over_env.shape[0]
    ordered = over_env[np.random.default_rng(order_seed).permutation(n)]
    passes = _ucb_passes(ordered, level, delta, fast)
    failing = np.flatnonzero(~passes)
    last_fail = int(failing[-1]) if failing.size else -1
    return last_fail + 1 if last_fail < passes.size - 1 else None


def fit_window(
    miss: np.ndarray,
    over_env: np.ndarray,
    level: float,
    guarantee: str,
    delta: float,
    order_seed: int,
    *,
    fast: bool = False,
) -> Window:
    """Fits the window on calibration losses.

    Args:
        miss: Miss rates of the cases that count, rows sorted by case id, shape `(n_miss, T)`.
        over_env: Over-draw envelope of ALL cases, rows sorted by case id, shape `(n_over, T)`.
        level: The level both errors must stay under.
        guarantee: `"crc"` (each side in expectation) or `"rcps"` (each side at `delta / 2`, so
            both hold together with probability at least `1 - delta`, by the union bound).
        delta: Total RCPS failure probability (ignored by CRC).
        order_seed: Seed of the one case permutation fed to the betting bound.
        fast: Use `wsr_passes` instead of the bisection (for the many re-splits).

    Returns:
        A `Window`. Each side uses its own n (TC/WT can exclude cases on the miss side only).
    """
    if guarantee == "crc":
        return Window(lo=_crc_lo(over_env, level), hi=_crc_hi(miss, level))
    if guarantee == "rcps":
        half = delta / 2.0
        return Window(
            lo=_rcps_lo(over_env, level, half, order_seed, fast),
            hi=_rcps_hi(miss, level, half, order_seed, fast),
        )
    raise ValueError(f"unknown guarantee {guarantee!r}")


def operating_index(grid: np.ndarray, window: Window, default_threshold: float) -> int:
    """The grid index in the window nearest `default_threshold`; a tie goes to the lower one.

    Raises:
        ValueError: The window is empty.
    """
    if not window.feasible:
        raise ValueError("operating_index: no window")
    assert window.lo is not None and window.hi is not None
    span = grid[window.lo : window.hi + 1]
    # Round so two thresholds that are equally near in exact arithmetic really tie; argmin then
    # returns the first, which is the lower threshold.
    distance = np.round(np.abs(span - default_threshold), _TIE_DECIMALS)
    return window.lo + int(np.argmin(distance))


# ---------------------------------------------------------------------------
# Bootstrap helpers (counts-matrix trick: no (B, n, T) arrays)
# ---------------------------------------------------------------------------


def counts_matrix(indices: np.ndarray, n: int) -> np.ndarray:
    """How often each case appears in each resample: `(B, n)` from indices `(B, n_draw)`."""
    b = indices.shape[0]
    flat = (np.arange(b)[:, None] * n + indices).ravel()
    return np.bincount(flat, minlength=b * n).reshape(b, n).astype(np.float64)


def boot_means(counts: np.ndarray, losses: np.ndarray) -> np.ndarray:
    """Mean loss of every resample and threshold: `(B, n) @ (n, T) / n_draw` -> `(B, T)`."""
    return (counts @ losses) / counts[0].sum()


def interval_at(
    values: np.ndarray, boot_col: np.ndarray, ci_level: float
) -> tuple[float, float, float]:
    """Point estimate and percentile interval of one side's mean loss.

    Fewer than 2 cases: NaN limits (as the published cells). Identical losses (e.g. all 0): the
    interval is the point itself, never NaN.

    Args:
        values: The per-case losses at the operating threshold, shape `(n,)`.
        boot_col: Mean of each bootstrap resample at that threshold, shape `(B,)`.
        ci_level: Interval level, e.g. 0.95.

    Returns:
        `(point, lo, hi)`.
    """
    if values.size == 0:
        nan = float("nan")
        return nan, nan, nan
    point = float(values.mean())
    if values.size < 2:
        return point, float("nan"), float("nan")
    if np.ptp(values) == 0.0:
        return point, point, point
    lo, hi = _percentiles(boot_col, ci_level)
    return point, lo, hi


def side_verdict(point: float, lo: float, hi: float, level: float) -> str:
    """The published verdict rule (95% interval) applied to ANY cohort, including `test`."""
    return str(_v2.cell_verdict(_INTERVAL_RULE_LABEL, point, lo, hi, level))


def two_sided_verdict(miss_verdict: str, over_verdict: str, has_window: bool) -> tuple[str, str]:
    """Combines the two sides.

    Returns:
        `(verdict, failing_side)`. VIOLATED if either side is, "holds" if both hold, else
        "inconclusive"; "infeasible" when there is no window. `failing_side` is "miss", "over",
        "both" or "" (when nothing is VIOLATED).
    """
    if not has_window:
        return "infeasible", ""
    miss_bad, over_bad = miss_verdict == "VIOLATED", over_verdict == "VIOLATED"
    side = "both" if miss_bad and over_bad else "miss" if miss_bad else "over" if over_bad else ""
    if miss_bad or over_bad:
        return "VIOLATED", side
    if miss_verdict == "holds" and over_verdict == "holds":
        return "holds", ""
    return "inconclusive", ""


# ---------------------------------------------------------------------------
# Published cells and the hard check
# ---------------------------------------------------------------------------


def check_one_sided(
    models: dict[str, dict[str, Any]],
    regions: list[str],
    levels: list[float],
    published: pd.DataFrame,
) -> dict[tuple[str, str, float], int]:
    """HARD CHECK: the one-sided CRC threshold and mean miss rate match the published tables.

    Args:
        models: `{model: {"cal": {region: RegionData}, "cohorts": {cohort: {region: RegionData}}}}`.
        regions: Regions.
        levels: Levels (the published alphas).
        published: Output of `load_published` (CRC, extended grid).

    Returns:
        `{(model, region, level): grid index or -1}` of the one-sided CRC threshold.

    Raises:
        ValueError: A published row is missing or differs from the recomputed value by > 1e-9
            (including a cell that is infeasible on one side only).
    """
    index: dict[tuple[str, str, float], int] = {}
    for model, md in models.items():
        for region in regions:
            cal = md["cal"][region]
            cal_miss = cal.miss[cal.valid]
            idx = _cd.crc_index(cal_miss.mean(axis=0)[None, :], cal_miss.shape[0], levels)[0]
            for a, level in enumerate(levels):
                index[(model, region, level)] = int(idx[a])
                for cohort, per_region in md["cohorts"].items():
                    coh = per_region[region]
                    risk = (
                        float(coh.miss[coh.valid][:, idx[a]].mean())
                        if idx[a] >= 0
                        else float("nan")
                    )
                    cell = {
                        "model": model,
                        "cohort": cohort,
                        "region": region,
                        "alpha": level,
                        "threshold_full": float(cal.grid[idx[a]]) if idx[a] >= 0 else float("nan"),
                        "risk_full": risk,
                    }
                    _cd.check_against_published(cell, published)
    return index


# ---------------------------------------------------------------------------
# Re-splits (protocol item 3)
# ---------------------------------------------------------------------------


def resplit_two_sided(
    pool: RegionData,
    perms: np.ndarray,
    levels: list[float],
    delta: float,
    order_seed: int,
    default_threshold: float,
) -> dict[tuple[float, str], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fits the window on one half of each permutation and reads both errors on the other half.

    Same halving as the published re-splits: the calibration half is the FIRST `N // 2` entries of
    each permutation (kept in id order), the evaluation half the rest. The held-out over-draw is
    the RAW rate (the envelope only bounds it).

    Args:
        pool: Validation + test pooled, sorted by id.
        perms: Permutations, shape `(S, N)`.
        levels: Levels.
        delta: RCPS total failure probability.
        order_seed: RCPS case-order seed.
        default_threshold: Operating point target.

    Returns:
        `{(level, guarantee): (has_window (S,) bool, held_out_miss (S,), held_out_over (S,))}`;
        the means are NaN where no window was issued.

    Raises:
        ValueError: A held-out half holds no case with a reference.
    """
    n_splits, n_pool = perms.shape
    half = n_pool // 2
    miss_all = pool.miss
    over_raw = pool.over()
    over_env = over_envelope(over_raw)
    out = {
        (lv, g): (
            np.zeros(n_splits, dtype=bool),
            np.full(n_splits, np.nan),
            np.full(n_splits, np.nan),
        )
        for lv in levels
        for g in _GUARANTEES
    }
    for s in range(n_splits):
        cal_idx = np.sort(perms[s, :half])  # id order preserved: the pool is sorted by id
        ev_idx = perms[s, half:]
        cal_miss = miss_all[cal_idx]
        cal_miss = cal_miss[~np.isnan(cal_miss[:, 0])]
        cal_over = over_env[cal_idx]
        ev_miss = miss_all[ev_idx]
        ev_miss = ev_miss[~np.isnan(ev_miss[:, 0])]
        if ev_miss.shape[0] == 0:
            raise ValueError("resplit_two_sided: a held-out half has no case with a reference")
        ev_miss_mean = ev_miss.mean(axis=0)
        ev_over_mean = over_raw[ev_idx].mean(axis=0)
        for level in levels:
            for g in _GUARANTEES:
                win = fit_window(cal_miss, cal_over, level, g, delta, order_seed, fast=True)
                if not win.feasible:
                    continue
                op = operating_index(pool.grid, win, default_threshold)
                has, m, o = out[(level, g)]
                has[s], m[s], o[s] = True, ev_miss_mean[op], ev_over_mean[op]
    return out


def summarise_two_sided(
    has_window: np.ndarray,
    held_miss: np.ndarray,
    held_over: np.ndarray,
    level: float,
    guarantee: str,
    delta: float,
    min_window_fraction: float,
) -> dict[str, Any]:
    """Re-split summary and the protocol's item-3 reading rule.

    RCPS holds if the share of ALL halvings with a window whose held-out miss or over-draw
    exceeds the level is at most `delta + 2 MCSE`. CRC holds if each held-out mean (over the
    halvings with a window) is at most `level + 2 MCSE`. Below `min_window_fraction` the cell is
    "not_readable".

    Returns:
        Dict with the `resplits.csv` columns after the keys.
    """
    n_splits = int(has_window.size)
    k = int(has_window.sum())
    nan = float("nan")
    window_fraction = k / n_splits

    def mean_mcse(x: np.ndarray) -> tuple[float, float]:
        v = x[has_window]
        if v.size == 0:
            return nan, nan
        return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0)

    mean_miss, mcse_miss = mean_mcse(held_miss)
    mean_over, mcse_over = mean_mcse(held_over)
    exceed = has_window & ((held_miss > level) | (held_over > level))  # NaN compares False
    p = float(exceed.sum() / n_splits)  # share of ALL halvings, as the protocol words it
    mcse_p = float(np.sqrt(p * (1.0 - p) / n_splits))
    row: dict[str, Any] = {
        "n_resplits": n_splits,
        "n_window": k,
        "window_fraction": window_fraction,
        "mean_miss": mean_miss,
        "mcse_miss": mcse_miss,
        "mean_over": mean_over,
        "mcse_over": mcse_over,
        "exceed_fraction": p,
        "mcse_exceed": mcse_p,
        "allowed_exceed": delta + 2.0 * mcse_p if guarantee == "rcps" else nan,
        "allowed_miss": level + 2.0 * mcse_miss if guarantee == "crc" else nan,
        "allowed_over": level + 2.0 * mcse_over if guarantee == "crc" else nan,
    }
    if window_fraction < min_window_fraction:
        row["verdict"] = "not_readable"
    elif guarantee == "rcps":
        row["verdict"] = "holds" if p <= row["allowed_exceed"] else "fails"
    else:
        ok = mean_miss <= row["allowed_miss"] and mean_over <= row["allowed_over"]
        row["verdict"] = "holds" if ok else "fails"
    return row


# ---------------------------------------------------------------------------
# Floor (protocol item 5)
# ---------------------------------------------------------------------------


def two_sided_floor(
    miss: np.ndarray,
    over: np.ndarray,
    grid: np.ndarray,
    counts: np.ndarray,
    levels: list[float],
    ci_level: float,
) -> dict[str, Any]:
    """Smallest value over thresholds of the larger of the two mean rates, with an interval.

    The cases are resampled JOINTLY: one draw gives both means. The miss mean is over the drawn
    cases that have a reference; a resample with none is dropped and counted. The minimum over
    thresholds is retaken in each resample.

    Args:
        miss: Miss rates with NaN rows for excluded cases, shape `(n, T)`.
        over: RAW over-draw rate (not the envelope), shape `(n, T)`.
        grid: Thresholds `(T,)`.
        counts: Resample counts `(B, n)` from `counts_matrix`.
        levels: Levels for the `above_<level>` flags.
        ci_level: Interval level.

    Returns:
        Dict: `two_sided_floor`, `tau`, `miss_at_tau`, `over_at_tau`, `floor_lo`, `floor_hi`,
        `n_dropped_resamples`, and `above_<level>` (lower limit > level).
    """
    nan = float("nan")
    valid = ~np.isnan(miss[:, 0])
    row: dict[str, Any] = {
        k: nan
        for k in ("two_sided_floor", "tau", "miss_at_tau", "over_at_tau", "floor_lo", "floor_hi")
    }
    row["n_dropped_resamples"] = int(counts.shape[0])
    if valid.any():
        miss_mean = miss[valid].mean(axis=0)
        over_mean = over.mean(axis=0)
        curve = np.maximum(miss_mean, over_mean)
        t = int(np.argmin(curve))  # ties: the lowest threshold
        num = counts @ np.where(valid[:, None], miss, 0.0)
        den = counts @ valid.astype(np.float64)
        keep = den > 0
        boot_curve = np.maximum(num[keep] / den[keep, None], (counts[keep] @ over) / over.shape[0])
        lo, hi = _percentiles(boot_curve.min(axis=1), ci_level)
        row.update(
            {
                "two_sided_floor": float(curve[t]),
                "tau": float(grid[t]),
                "miss_at_tau": float(miss_mean[t]),
                "over_at_tau": float(over_mean[t]),
                "floor_lo": lo,
                "floor_hi": hi,
                "n_dropped_resamples": int((~keep).sum()),
            }
        )
    for level in levels:
        row[f"above_{level}"] = bool(row["floor_lo"] > level)  # NaN gives False
    return row


# ---------------------------------------------------------------------------
# Small helpers for the run
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _variants(cfg: DictConfig) -> dict[str, int | None]:
    return {_VARIANT_ALL: None, _VARIANT_SMALL: int(cfg.small_mask_voxels)}


def _check_same_cases(first: RegionData, other: RegionData, name: str) -> None:
    """Resample indices are shared across models, so the cases must match."""
    if first.case_ids != other.case_ids or not np.array_equal(first.valid, other.valid):
        raise ValueError(f"{name}: case ids (or the excluded cases) differ from the first model's")


def _window_row(
    model: str,
    variant: str,
    region: str,
    level: float,
    guarantee: str,
    win: Window,
    n_miss: int,
    n_over: int,
    cal_miss_mean: np.ndarray,
    cal_over_mean: np.ndarray,
    grid: np.ndarray,
    op: int | None,
) -> dict[str, Any]:
    nan = float("nan")
    return {
        "model": model,
        "variant": variant,
        "region": region,
        "level": level,
        "guarantee": guarantee,
        "n_miss": n_miss,
        "n_over": n_over,
        "tau_lo": float(grid[win.lo]) if win.lo is not None else nan,
        "tau_hi": float(grid[win.hi]) if win.hi is not None else nan,
        "feasible": win.feasible,
        "side_infeasible": win.side_infeasible,
        "tau_op": float(grid[op]) if op is not None else nan,
        "calibration_miss": float(cal_miss_mean[op]) if op is not None else nan,
        "calibration_over": float(cal_over_mean[op]) if op is not None else nan,
    }


def _ladder_files(
    cfg: DictConfig, model: str
) -> tuple[dict[tuple[str, int], Path], list[str], Path]:
    """Finds the ladder files of one model.

    Returns:
        `({(kind, level): path}, skipped "model/kind" names, clean file path)`.

    Raises:
        FileNotFoundError: The clean file is missing, or a kind has some levels but not all.
    """
    root = _resolve(cfg.ladder.roots[model])
    levels = [int(v) for v in cfg.ladder.levels]
    clean = root / model / str(cfg.ladder.clean_kind) / "level0" / "curves.npz"
    if not clean.exists():
        raise FileNotFoundError(f"ladder: clean file missing for {model}: {clean}")
    found: dict[tuple[str, int], Path] = {}
    skipped: list[str] = []
    for kind in cfg.ladder.kinds:
        paths = {lv: root / model / str(kind) / f"level{lv}" / "curves.npz" for lv in levels}
        present = [lv for lv, p in paths.items() if p.exists()]
        if not present:
            skipped.append(f"{model}/{kind}")
        elif len(present) != len(levels):
            missing = [str(paths[lv]) for lv in levels if lv not in present]
            raise FileNotFoundError(f"ladder: {model}/{kind} has some levels but not {missing}")
        else:
            found.update({(str(kind), lv): p for lv, p in paths.items()})
    return found, skipped, clean


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> list[Path]:
    """Runs the two-sided analysis and writes the outputs.

    Returns:
        Paths written: `windows.csv`, `resplits.csv`, `frozen.csv`, `floor.csv`,
        `one_sided.csv`, `ladder.csv`, `summary.json`.

    Raises:
        ValueError: A published cell is not reproduced, a grid is wrong, case ids differ across
            models, or the pool is not disjoint.
        FileNotFoundError: A ladder file is missing for a kind that has other levels.
    """
    t0 = time.perf_counter()
    regions = [str(r) for r in cfg.regions]
    empty = {r: str(cfg.empty[r]) for r in regions}
    levels = [float(v) for v in cfg.levels]
    delta, seed, order_seed = float(cfg.delta), int(cfg.seed), int(cfg.order_seed)
    ci_level = float(cfg.ci_level)
    default_threshold = float(cfg.default_threshold)
    reference_cohorts = [str(c) for c in cfg.reference_cohorts]
    variants = _variants(cfg)
    inputs: list[Path] = []

    # --- load -----------------------------------------------------------------------------
    published_paths = [_resolve(p) for p in cfg.published]
    inputs += published_paths
    published = _cd.load_published(published_paths)
    models: dict[str, dict[str, Any]] = {}
    for model, mcfg in cfg.models.items():
        cal_path = _resolve(mcfg.calibration)
        inputs.append(cal_path)
        md: dict[str, Any] = {"cal": load_region_data(cal_path, regions, empty), "cohorts": {}}
        for cohort, path in mcfg.cohorts.items():
            inputs.append(_resolve(path))
            md["cohorts"][str(cohort)] = load_region_data(_resolve(path), regions, empty)
            if not np.array_equal(
                md["cohorts"][str(cohort)][regions[0]].grid, md["cal"][regions[0]].grid
            ):
                raise ValueError(f"{model}/{cohort}: grid differs from calibration")
        models[str(model)] = md
    first_model = next(iter(models))

    # --- HARD CHECK, before anything else ------------------------------------------------
    one_sided_index = check_one_sided(models, regions, levels, published)
    logger.info("hard check passed: one-sided thresholds and miss rates match the published cells")

    # --- windows (protocol items 1-2), fitted on the calibration (validation) curves ------
    windows: dict[tuple[str, str, str, float, str], tuple[Window, int | None]] = {}
    window_rows: list[dict[str, Any]] = []
    for model, md in models.items():
        for region in regions:
            cal = md["cal"][region]
            cal_miss = cal.miss[cal.valid]
            for variant, small in variants.items():
                raw = cal.over(small)
                env = over_envelope(raw)
                for level in levels:
                    for g in _GUARANTEES:
                        win = fit_window(cal_miss, env, level, g, delta, order_seed)
                        op = (
                            operating_index(cal.grid, win, default_threshold)
                            if win.feasible
                            else None
                        )
                        windows[(model, variant, region, level, g)] = (win, op)
                        window_rows.append(
                            _window_row(
                                model, variant, region, level, g, win, cal_miss.shape[0],
                                env.shape[0], cal_miss.mean(axis=0), raw.mean(axis=0), cal.grid, op,
                            )
                        )  # fmt: skip
    logger.info("windows fitted (%d cells)", len(window_rows))

    # --- re-splits (item 3): validation + test pooled, halved ----------------------------
    resplit_rows: list[dict[str, Any]] = []
    perms: np.ndarray | None = None
    for model, md in models.items():
        for region in regions:
            pool = pool_region(md["cal"][region], md["cohorts"]["test"][region])
            if perms is None or perms.shape[1] != len(pool.case_ids):
                perms = _v2.make_perms(len(pool.case_ids), int(cfg.n_resplits), seed)
            logger.info("resplits: %s / %s (pool %d)", model, region, len(pool.case_ids))
            res = resplit_two_sided(pool, perms, levels, delta, order_seed, default_threshold)
            for (level, g), (has, hm, ho) in res.items():
                resplit_rows.append(
                    {
                        "model": model,
                        "region": region,
                        "level": level,
                        "guarantee": g,
                        **summarise_two_sided(
                            has, hm, ho, level, g, delta, float(cfg.min_window_fraction)
                        ),
                    }
                )

    # --- frozen cells (item 4), floor (item 5), one-sided over-draw (item 6) ---------------
    frozen_rows: list[dict[str, Any]] = []
    floor_rows: list[dict[str, Any]] = []
    one_sided_rows: list[dict[str, Any]] = []
    n_boot, n_boot_floor = int(cfg.n_boot), int(cfg.n_boot_floor)
    pub_alpha = float(cfg.published_alpha)
    if pub_alpha not in levels:
        raise ValueError(f"published_alpha {pub_alpha} must be one of levels {levels}")
    for cohort in models[first_model]["cohorts"]:
        for region in regions:
            ref = models[first_model]["cohorts"][cohort][region]
            for model, md in models.items():
                _check_same_cases(ref, md["cohorts"][cohort][region], f"{model}/{cohort}/{region}")
            n_all = len(ref.case_ids)
            valid = ref.valid
            n_valid = int(valid.sum())
            n_empty = int((ref.gt == 0).sum())
            # Resample indices are drawn once per cohort and region and shared by every model,
            # variant and level, so the models are compared on the same draws.
            rng_m = _stream(seed, _PURPOSE_FROZEN_MISS, cohort, region)
            rng_o = _stream(seed, _PURPOSE_FROZEN_OVER, cohort, region)
            rng_f = _stream(seed, _PURPOSE_FLOOR, cohort, region)
            counts_miss = (
                counts_matrix(rng_m.integers(0, max(n_valid, 1), (n_boot, n_valid)), n_valid)
                if n_valid
                else None
            )
            counts_over = counts_matrix(rng_o.integers(0, n_all, (n_boot, n_all)), n_all)
            counts_floor = counts_matrix(rng_f.integers(0, n_all, (n_boot_floor, n_all)), n_all)
            for model, md in models.items():
                coh = md["cohorts"][cohort][region]
                miss_v = coh.miss[valid]
                miss_boot = boot_means(counts_miss, miss_v) if counts_miss is not None else None
                for variant, small in variants.items():
                    over = coh.over(small)
                    over_boot = boot_means(counts_over, over)
                    floor_rows.append(
                        {
                            "model": model,
                            "cohort": cohort,
                            "region": region,
                            "variant": variant,
                            **two_sided_floor(
                                coh.miss, over, coh.grid, counts_floor, levels, ci_level
                            ),
                        }
                    )
                    # One-sided CRC threshold at the published alpha: what the deployed mask does.
                    idx1 = one_sided_index[(model, region, pub_alpha)]
                    nan = float("nan")
                    row1: dict[str, Any] = {
                        "model": model, "cohort": cohort, "region": region, "variant": variant,
                        "tau": nan, "miss": nan, "over": nan, "over_lo": nan, "over_hi": nan,
                        "n_empty_reference": n_empty, "n_empty_reference_with_mask": 0,
                    }  # fmt: skip
                    if idx1 >= 0:
                        o_pt, o_lo, o_hi = interval_at(over[:, idx1], over_boot[:, idx1], ci_level)
                        row1.update(
                            {
                                "tau": float(coh.grid[idx1]),
                                "miss": float(miss_v[:, idx1].mean()) if n_valid else nan,
                                "over": o_pt,
                                "over_lo": o_lo,
                                "over_hi": o_hi,
                                "n_empty_reference_with_mask": int(
                                    ((coh.gt == 0) & (coh.mask[:, idx1] > 0)).sum()
                                ),
                            }
                        )
                    one_sided_rows.append(row1)
                    for level in levels:
                        for g in _GUARANTEES:
                            win, op = windows[(model, variant, region, level, g)]
                            row: dict[str, Any] = {
                                "model": model, "cohort": cohort, "region": region,
                                "level": level, "guarantee": g, "variant": variant,
                                "tau_op": nan, "n_miss": n_valid, "n_over": n_all,
                                "n_empty_reference": n_empty,
                            }  # fmt: skip
                            for side in ("miss", "over"):
                                row.update({f"{side}_{k}": nan for k in ("point", "lo", "hi")})
                                row[f"{side}_verdict"] = "infeasible"
                            if op is not None:
                                row["tau_op"] = float(coh.grid[op])
                                sides = {
                                    "miss": (
                                        miss_v[:, op],
                                        None if miss_boot is None else miss_boot[:, op],
                                    ),
                                    "over": (over[:, op], over_boot[:, op]),
                                }
                                for side, (vals, boot) in sides.items():
                                    if boot is None:
                                        continue
                                    pt, lo, hi = interval_at(vals, boot, ci_level)
                                    row.update(
                                        {f"{side}_point": pt, f"{side}_lo": lo, f"{side}_hi": hi}
                                    )
                                    row[f"{side}_verdict"] = side_verdict(pt, lo, hi, level)
                            row["two_sided"], row["failing_side"] = two_sided_verdict(
                                row["miss_verdict"], row["over_verdict"], op is not None
                            )
                            frozen_rows.append(row)
            logger.info("frozen / floor / one-sided: %s / %s", cohort, region)

    # --- severity ladder (item 6, descriptive) --------------------------------------------
    ladder_rows: list[dict[str, Any]] = []
    skipped_ladder: list[str] = []
    for model, md in models.items():
        found, skipped, clean = _ladder_files(cfg, model)
        skipped_ladder += skipped
        files: list[tuple[str, int, Path]] = [(str(cfg.ladder.clean_kind), 0, clean)]
        files += [(k, lv, p) for (k, lv), p in found.items()]
        for kind, severity, path in files:
            inputs.append(path)
            data = load_region_data(path, regions, empty)
            for region in regions:
                d = data[region]
                idx1 = one_sided_index[(model, region, pub_alpha)]
                tau = float(md["cal"][region].grid[idx1]) if idx1 >= 0 else float("nan")
                row2: dict[str, Any] = {
                    "model": model, "kind": kind, "severity": severity, "region": region,
                    "tau": tau, "n": len(d.case_ids), "n_miss": int(d.valid.sum()),
                    "miss_mean": float("nan"), "over_mean": float("nan"),
                    "over_lo": float("nan"), "over_hi": float("nan"),
                }  # fmt: skip
                if idx1 >= 0:
                    hits = np.flatnonzero(np.isclose(d.grid, tau, rtol=0.0, atol=1e-12))
                    if hits.size != 1:
                        raise ValueError(f"ladder {path}: grid does not contain threshold {tau}")
                    t = int(hits[0])
                    over_col = d.over()[:, t]
                    rng = _stream(seed, _PURPOSE_LADDER, f"{model}/{kind}/{severity}", region)
                    boot = over_col[rng.integers(0, over_col.size, (n_boot, over_col.size))].mean(
                        axis=1
                    )
                    o_pt, o_lo, o_hi = interval_at(over_col, boot, ci_level)
                    row2.update(
                        {
                            "miss_mean": (
                                float(d.miss[d.valid][:, t].mean())
                                if d.valid.any()
                                else float("nan")
                            ),
                            "over_mean": o_pt,
                            "over_lo": o_lo,
                            "over_hi": o_hi,
                        }
                    )
                ladder_rows.append(row2)
        logger.info("ladder: %s", model)

    # --- write ------------------------------------------------------------------------------
    out_dir = ensure_dir(_resolve(cfg.out_dir))
    tables = {
        "windows.csv": window_rows,
        "resplits.csv": resplit_rows,
        "frozen.csv": frozen_rows,
        "floor.csv": floor_rows,
        "one_sided.csv": one_sided_rows,
        "ladder.csv": ladder_rows,
    }
    written: list[Path] = []
    for name, rows in tables.items():
        path = out_dir / name
        pd.DataFrame(rows).to_csv(path, index=False)
        written.append(path)

    frozen = pd.DataFrame(frozen_rows)
    shifted = frozen[
        frozen["region"].isin(["WT", "TC"])
        & ~frozen["cohort"].isin(reference_cohorts)
        & (frozen["variant"] == _VARIANT_ALL)
    ]
    summary_path = out_dir / "summary.json"
    write_json(
        {
            "protocol": _PROTOCOL,
            "label": "exploratory",
            "git_sha": git_sha(),
            "config": OmegaConf.to_container(cfg, resolve=True),
            "wall_time_s": round(time.perf_counter() - t0, 1),
            "shifted_wt_tc_two_sided": {
                g: shifted[shifted["guarantee"] == g]["two_sided"].value_counts().to_dict()
                for g in _GUARANTEES
            },
            "shifted_wt_tc_failing_side": {
                g: shifted[(shifted["guarantee"] == g) & (shifted["two_sided"] == "VIOLATED")][
                    "failing_side"
                ]
                .value_counts()
                .to_dict()
                for g in _GUARANTEES
            },
            "ladder_skipped": skipped_ladder,
            "inputs_sha256": {_rel(p): _sha256(p) for p in sorted(set(inputs))},
        },
        summary_path,
    )
    written.append(summary_path)
    return written


@hydra.main(
    version_base="1.3",
    config_path=_CONFIG_DIR,
    config_name="analysis/conformal_two_sided",
)
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/conformal_two_sided.yaml`."""
    setup_logging(level="INFO")
    set_seed(int(cfg.seed))
    for p in run(cfg):
        logger.info("wrote %s", p)


if __name__ == "__main__":
    main()
