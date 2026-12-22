"""Tests for scripts/conformal_two_sided.py. Synthetic arrays only, CPU, no real data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from neurovision.uncertainty.conformal import (
    CaseLossCurve,
    fit_threshold_crc,
    fit_threshold_rcps,
    load_curves_npz,
    wsr_upper_bound,
)
from tests.script_loader import load_script

ts = load_script("conformal_two_sided")

N_GRID = 73  # the extended grid size the script insists on
GRID = np.linspace(0.01, 0.99, N_GRID)

# ---------------------------------------------------------------------------
# Over-draw rate and its envelope (hand-computed)
# ---------------------------------------------------------------------------


def test_over_matrix_hand_values_empty_reference_and_empty_mask() -> None:
    # Case 0: reference 10 voxels. True positives are gt - fn = 10, 5, 0.
    #   t0: mask 20 -> 10 drawn outside -> 10/20 = 0.5
    #   t1: mask 6  -> 1 outside        -> 1/6
    #   t2: mask 0  -> empty mask       -> 0 (not NaN)
    # Case 1: EMPTY reference. Any mask is all wrong: 3 voxels -> 1; empty mask -> 0.
    gt = np.array([10, 0])
    fn = np.array([[0, 5, 10], [0, 0, 0]])
    mask = np.array([[20, 6, 0], [3, 0, 0]])
    over = ts.over_matrix(gt, fn, mask)
    np.testing.assert_allclose(over, [[0.5, 1 / 6, 0.0], [1.0, 0.0, 0.0]])


def test_over_matrix_small_mask_variant_zeroes_only_small_masks_on_empty_reference() -> None:
    gt = np.array([0, 0, 10])
    fn = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    mask = np.array([[150, 50, 0], [99, 100, 0], [12, 12, 12]])
    over = ts.over_matrix(gt, fn, mask, small_mask_voxels=100)
    # Row 0: 150 stays 1, 50 -> 0. Row 1: 99 -> 0, 100 is NOT under 100 so stays 1.
    # Row 2 has a reference: untouched (2 of 12 voxels outside the tumour).
    np.testing.assert_allclose(over, [[1, 0, 0], [0, 1, 0], [2 / 12] * 3])


def test_over_matrix_rejects_inconsistent_counts() -> None:
    # 8 true positives (gt - fn) cannot fit in a mask of 5 voxels.
    with pytest.raises(ValueError, match="outside"):
        ts.over_matrix(np.array([10]), np.array([[2]]), np.array([[5]]))


def test_envelope_hand_example_and_monotone() -> None:
    env = ts.over_envelope(np.array([[0.2, 0.5, 0.1, 0.3]]))
    np.testing.assert_allclose(env, [[0.5, 0.5, 0.3, 0.3]])  # max over t' >= t
    rng = np.random.default_rng(0)
    raw = rng.uniform(size=(20, 30))
    env = ts.over_envelope(raw)
    assert np.all(np.diff(env, axis=1) <= 0) and np.all(env >= raw)


# ---------------------------------------------------------------------------
# Window (hand-computed)
# ---------------------------------------------------------------------------

G5 = np.array([0.1, 0.4, 0.6, 0.8, 0.9])
N9 = 9  # CRC at level 0.2 with n = 9 needs mean <= (0.2 * 10 - 1) / 9 = 1/9


def _rows(values: list[float], n: int = N9) -> np.ndarray:
    """n identical cases, so the mean is the value itself."""
    return np.tile(np.array(values, dtype=float), (n, 1))


def test_crc_window_found_and_operating_point_tie_goes_low() -> None:
    miss = _rows([0.0, 0.0, 0.1, 0.3, 1.0])  # adjusted (9 R + 1) / 10: .1 .1 .19 .37 1 -> hi = 2
    env = _rows([1.0, 0.1, 0.05, 0.0, 0.0])  # adjusted: 1 .19 .145 .1 .1 -> lo = 1
    win = ts.fit_window(miss, env, 0.2, "crc", 0.1, 42)
    assert (win.lo, win.hi) == (1, 2) and win.feasible and win.side_infeasible == ""
    # Thresholds 0.4 and 0.6 are equally near 0.5: the lower one wins.
    assert ts.operating_index(G5, win, 0.5) == 1
    # A window of one point returns that point.
    assert ts.operating_index(G5, ts.Window(3, 3), 0.5) == 3
    # Nearest, not lowest: 0.9 is the closest grid point to 0.88; 0.85 ties 0.8 and 0.9 -> lower.
    assert ts.operating_index(G5, ts.Window(0, 4), 0.88) == 4
    assert ts.operating_index(G5, ts.Window(0, 4), 0.85) == 3


def test_crc_window_crossed_and_each_side_infeasible() -> None:
    env_late = _rows([1.0, 0.6, 0.3, 0.1, 0.0])  # adjusted .. .37 at idx 2, .19 at idx 3 -> lo = 3
    miss_early = _rows([0.0, 0.1, 0.3, 0.6, 1.0])  # adjusted .1 .19 .37 -> hi = 1
    crossed = ts.fit_window(miss_early, env_late, 0.2, "crc", 0.1, 42)
    assert (crossed.lo, crossed.hi) == (3, 1)
    assert not crossed.feasible and crossed.side_infeasible == "crossed"

    ones = _rows([1.0] * 5)
    zeros = _rows([0.0] * 5)
    assert ts.fit_window(ones, zeros, 0.2, "crc", 0.1, 42).side_infeasible == "miss"
    assert ts.fit_window(zeros, ones, 0.2, "crc", 0.1, 42).side_infeasible == "over"
    both = ts.fit_window(ones, ones, 0.2, "crc", 0.1, 42)
    assert both.side_infeasible == "both" and both.lo is None and both.hi is None


def test_miss_and_over_sides_use_their_own_n() -> None:
    # 9 miss cases but 19 over cases: the CRC cut is (n R + 1) / (n + 1) with each side's n.
    miss = _rows([0.0, 0.1, 0.3, 0.6, 1.0], n=9)  # 0.19 at idx 1 -> hi = 1
    env = _rows([1.0, 1.0, 0.1, 0.0, 0.0], n=19)  # (19 * .1 + 1) / 20 = .145 -> lo = 2
    win = ts.fit_window(miss, env, 0.2, "crc", 0.1, 42)
    assert (win.lo, win.hi) == (2, 1) and win.side_infeasible == "crossed"


def test_rcps_window_extremes_and_step() -> None:
    zeros, ones = _rows([0.0] * 5, n=100), _rows([1.0] * 5, n=100)
    win = ts.fit_window(zeros, zeros, 0.2, "rcps", 0.1, 42)
    assert (win.lo, win.hi) == (0, 4)  # a clean zero loss passes everywhere
    assert ts.fit_window(ones, ones, 0.2, "rcps", 0.1, 42).side_infeasible == "both"
    # Over side scans DOWN: ones at idx 0-2, zeros at 3-4 -> the first failure from the top is
    # idx 2, so lo = 3.
    step = _rows([1.0, 1.0, 1.0, 0.0, 0.0], n=100)
    assert ts.fit_window(zeros, step, 0.2, "rcps", 0.1, 42).lo == 3
    # Miss side scans UP: zeros at 0-2, ones at 3-4 -> hi = 2.
    assert ts.fit_window(_rows([0, 0, 0, 1, 1], n=100), zeros, 0.2, "rcps", 0.1, 42).hi == 2


@pytest.mark.parametrize("fast", [False, True])
def test_rcps_miss_side_matches_fit_threshold_rcps(fast: bool) -> None:
    rng = np.random.default_rng(3)
    curves = []
    for i in range(60):
        gt = 100
        fn = np.minimum(gt, np.round(gt * rng.uniform(0.1, 1.2) * np.linspace(0, 1, N_GRID) ** 2))
        curves.append(
            CaseLossCurve(
                f"c{i:03d}",
                "WT",
                gt,
                tuple(GRID),
                tuple(fn.astype(int).tolist()),
                tuple((gt - fn + 5).astype(int).tolist()),
            )
        )
    miss = np.stack([c.miss_rate() for c in curves])
    zeros = np.zeros_like(miss)
    for level in (0.1, 0.2, 0.4):
        fit = fit_threshold_rcps(curves, level, 0.05, order_seed=42, empty="exclude")
        win = ts.fit_window(miss, zeros, level, "rcps", 0.1, 42, fast=fast)  # delta/2 = 0.05
        expected = None if fit.threshold is None else int(np.flatnonzero(GRID == fit.threshold)[0])
        assert win.hi == expected


def test_crc_miss_side_matches_fit_threshold_crc() -> None:
    rng = np.random.default_rng(4)
    curves = [
        CaseLossCurve(
            f"c{i:03d}",
            "WT",
            100,
            tuple(GRID),
            tuple(np.round(100 * rng.uniform(0.1, 1.0) * np.linspace(0, 1, N_GRID)).astype(int)),
            (100,) * N_GRID,
        )
        for i in range(30)
    ]
    miss = np.stack([c.miss_rate() for c in curves])
    fit = fit_threshold_crc(curves, 0.2, empty="exclude")
    win = ts.fit_window(miss, np.zeros_like(miss), 0.2, "crc", 0.1, 42)
    assert GRID[win.hi] == fit.threshold


# ---------------------------------------------------------------------------
# The vectorised betting bound
# ---------------------------------------------------------------------------


def test_wsr_passes_agrees_with_wsr_upper_bound() -> None:
    rng = np.random.default_rng(0)
    n = 40
    cols = [
        np.zeros(n),
        np.ones(n),
        np.full(n, 0.5),
        *[rng.uniform(0, 1, n) * s for s in (0.05, 0.1, 0.2, 0.3, 0.6, 1.0)],
        *[(rng.uniform(size=n) < p).astype(float) for p in (0.02, 0.1, 0.5)],
        *[rng.beta(0.5, 5.0, n) for _ in range(4)],
    ]
    losses = np.stack(cols, axis=1)
    for delta in (0.05, 0.1):
        for level in (0.05, 0.1, 0.2, 0.5):
            fast = ts.wsr_passes(losses, level, delta)
            for t in range(losses.shape[1]):
                ucb = wsr_upper_bound(losses[:, t], delta)
                if fast[t] != (ucb < level):
                    # Only allowed within the bisection tolerance of the level: the bisection
                    # returns a value up to 1e-6 above the true bound.
                    assert abs(ucb - level) <= 1e-6 + 1e-9
    # Edge columns: all zeros pass, all ones never do.
    assert ts.wsr_passes(losses, 0.2, 0.05)[0] and not ts.wsr_passes(losses, 0.2, 0.05)[1]


def test_wsr_passes_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        ts.wsr_passes(np.array([[1.5]]), 0.2, 0.05)
    with pytest.raises(ValueError):
        ts.wsr_passes(np.zeros(5), 0.2, 0.05)


# ---------------------------------------------------------------------------
# Verdict logic and intervals
# ---------------------------------------------------------------------------


def test_side_verdict_uses_the_interval_rule_even_for_test() -> None:
    # Point 0.05 is under 0.1, but the interval's lower limit is above it. The published rule for
    # the `test` cohort would say "holds" (point rule); the protocol wants the interval rule.
    assert ts._v2.cell_verdict("test", 0.05, 0.12, 0.3, 0.1) == "holds"
    assert ts.side_verdict(0.05, 0.12, 0.3, 0.1) == "VIOLATED"
    assert ts.side_verdict(0.05, 0.02, 0.09, 0.1) == "holds"
    assert ts.side_verdict(0.1, 0.05, 0.15, 0.1) == "inconclusive"
    assert ts.side_verdict(0.1, float("nan"), float("nan"), 0.1) == "inconclusive"


@pytest.mark.parametrize(
    ("miss", "over", "has_window", "expected"),
    [
        ("holds", "holds", True, ("holds", "")),
        ("holds", "inconclusive", True, ("inconclusive", "")),
        ("inconclusive", "holds", True, ("inconclusive", "")),
        ("VIOLATED", "holds", True, ("VIOLATED", "miss")),
        ("holds", "VIOLATED", True, ("VIOLATED", "over")),
        ("VIOLATED", "VIOLATED", True, ("VIOLATED", "both")),
        ("VIOLATED", "inconclusive", True, ("VIOLATED", "miss")),
        ("infeasible", "infeasible", False, ("infeasible", "")),
    ],
)
def test_two_sided_verdict(miss: str, over: str, has_window: bool, expected: tuple) -> None:
    assert ts.two_sided_verdict(miss, over, has_window) == expected


def test_interval_at_identical_losses_is_the_point_not_nan() -> None:
    boot = np.zeros(100)
    assert ts.interval_at(np.zeros(30), boot, 0.95) == (0.0, 0.0, 0.0)
    pt, lo, hi = ts.interval_at(np.full(30, 0.1), np.full(100, 0.1 + 1e-17), 0.95)
    assert lo == hi == pt == pytest.approx(0.1)
    pt, lo, hi = ts.interval_at(np.array([0.2]), boot, 0.95)  # one case: no interval
    assert pt == 0.2 and np.isnan(lo) and np.isnan(hi)


def test_counts_matrix_matches_published_boot_mean_risk() -> None:
    rng = np.random.default_rng(0)
    losses = rng.uniform(size=(12, 7))
    idx = rng.integers(0, 12, size=(5, 12))
    counts = ts.counts_matrix(idx, 12)
    np.testing.assert_allclose(ts.boot_means(counts, losses), ts._cd.boot_mean_risk(losses, idx))


# ---------------------------------------------------------------------------
# Floor (hand example)
# ---------------------------------------------------------------------------


def test_floor_hand_example_and_dropped_resamples() -> None:
    # Four identical cases, 3 thresholds: miss = 0, .5, 1; over = 1, .5, 0.
    # max(miss, over) = 1, .5, 1 -> floor 0.5 at threshold index 1, whatever the resample.
    miss = np.tile([0.0, 0.5, 1.0], (4, 1))
    over = np.tile([1.0, 0.5, 0.0], (4, 1))
    grid = np.array([0.2, 0.5, 0.8])
    rng = np.random.default_rng(0)
    counts = ts.counts_matrix(rng.integers(0, 4, size=(50, 4)), 4)
    row = ts.two_sided_floor(miss, over, grid, counts, [0.2, 0.6], 0.95)
    assert row["two_sided_floor"] == 0.5 and row["tau"] == 0.5
    assert row["miss_at_tau"] == 0.5 and row["over_at_tau"] == 0.5
    assert row["floor_lo"] == row["floor_hi"] == 0.5 and row["n_dropped_resamples"] == 0
    assert row["above_0.2"] is True and row["above_0.6"] is False

    # Case 3 has no reference (miss NaN, excluded). A resample made only of case 3 has no miss
    # mean: it is dropped and counted, never scored.
    miss_nan = miss.copy()
    miss_nan[3] = np.nan
    counts = np.array([[1, 1, 1, 1], [0, 0, 0, 4], [2, 2, 0, 0.0]])
    row = ts.two_sided_floor(miss_nan, over, grid, counts, [0.2], 0.95)
    assert row["n_dropped_resamples"] == 1 and row["two_sided_floor"] == 0.5


def test_floor_uses_raw_over_not_envelope() -> None:
    # Raw over dips to 0 at idx 1 and returns to 1 at idx 2; the envelope would hide the dip.
    miss = np.tile([0.0, 0.0, 0.0], (3, 1))
    over = np.tile([1.0, 0.0, 1.0], (3, 1))
    counts = ts.counts_matrix(np.zeros((4, 3), dtype=int), 3)
    row = ts.two_sided_floor(miss, over, np.array([0.1, 0.5, 0.9]), counts, [0.2], 0.95)
    assert row["two_sided_floor"] == 0.0 and row["tau"] == 0.5


# ---------------------------------------------------------------------------
# Re-splits
# ---------------------------------------------------------------------------


def _region_data(rng: np.random.Generator, ids: list[str], empty_ids: tuple[str, ...] = ()):
    """RegionData of monotone synthetic curves; `empty_ids` have no reference tumour."""
    n = len(ids)
    gt = np.where(np.isin(ids, empty_ids), 0, 200).astype(np.int64)
    u = np.linspace(0, 1, N_GRID)
    speed = rng.uniform(0.2, 1.4, size=(n, 1))
    fn = np.minimum(gt[:, None], np.round(gt[:, None] * speed * u**2)).astype(np.int64)
    extra = np.round(rng.uniform(5, 80, size=(n, 1)) * (1 - u)).astype(np.int64)
    mask = gt[:, None] - fn + extra
    miss = np.where(
        (gt == 0)[:, None], np.nan, fn / np.maximum(gt, 1)[:, None]
    )  # "exclude" convention
    return ts.RegionData(ids, gt, fn, mask, miss, GRID.copy())


def test_pool_region_rejects_shared_case_ids_and_sorts() -> None:
    rng = np.random.default_rng(0)
    a = _region_data(rng, ["c1", "c3"])
    b = _region_data(rng, ["c2", "c4"])
    assert ts.pool_region(a, b).case_ids == ["c1", "c2", "c3", "c4"]
    with pytest.raises(ValueError, match="unique"):
        ts.pool_region(a, _region_data(rng, ["c3", "c9"]))


def test_resplit_two_sided_shapes_and_nan_without_window() -> None:
    rng = np.random.default_rng(1)
    ids = [f"c{i:03d}" for i in range(40)]
    pool = _region_data(rng, ids, empty_ids=("c005", "c017"))
    perms = ts._v2.make_perms(40, 6, 42)
    out = ts.resplit_two_sided(pool, perms, [0.2, 0.5], 0.1, 42, 0.5)
    assert set(out) == {(lv, g) for lv in (0.2, 0.5) for g in ("crc", "rcps")}
    for has, held_miss, held_over in out.values():
        assert has.shape == held_miss.shape == held_over.shape == (6,)
        assert np.array_equal(has, ~np.isnan(held_miss)) and np.array_equal(
            has, ~np.isnan(held_over)
        )
    # RCPS with n = 20 per half cannot reach level 0.2: no window anywhere.
    assert not out[(0.2, "rcps")][0].any()


def test_summarise_two_sided_readings() -> None:
    s = 200
    has = np.ones(s, dtype=bool)
    ok = np.full(s, 0.05)
    row = ts.summarise_two_sided(has, ok, ok, 0.1, "rcps", 0.1, 0.9)
    assert row["window_fraction"] == 1.0 and row["exceed_fraction"] == 0.0
    assert row["allowed_exceed"] == 0.1 and row["verdict"] == "holds"
    bad = ok.copy()
    bad[:60] = 0.2  # 30% of halvings exceed
    assert ts.summarise_two_sided(has, ok, bad, 0.1, "rcps", 0.1, 0.9)["verdict"] == "fails"
    # CRC reads the MEAN: an occasional exceedance is fine while the mean stays under the level.
    few = ok.copy()
    few[:6] = 0.2  # mean 0.0545
    assert ts.summarise_two_sided(has, ok, few, 0.1, "crc", 0.1, 0.9)["verdict"] == "holds"
    # Half the halvings issue no window: not readable, and the exceed share counts ALL halvings.
    half = np.zeros(s, dtype=bool)
    half[:100] = True
    row = ts.summarise_two_sided(half, np.full(s, 0.5), ok, 0.1, "rcps", 0.1, 0.9)
    assert row["verdict"] == "not_readable" and row["exceed_fraction"] == 0.5
    none = np.zeros(s, dtype=bool)
    row = ts.summarise_two_sided(none, ok, ok, 0.1, "crc", 0.1, 0.9)
    assert row["verdict"] == "not_readable" and np.isnan(row["mean_miss"])


# ---------------------------------------------------------------------------
# End to end on synthetic files, including the hard check
# ---------------------------------------------------------------------------


def _write_npz(path: Path, per_region: dict[str, ts.RegionData]) -> None:
    data: dict[str, np.ndarray] = {"thresholds": GRID}
    for region, d in per_region.items():
        data[f"{region}__case_ids"] = np.array(d.case_ids)
        data[f"{region}__gt_voxels"] = d.gt
        data[f"{region}__fn_voxels"] = d.fn
        data[f"{region}__mask_voxels"] = d.mask
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def _published_row(
    cal_path: Path, coh_path: Path, cohort: str, region: str, level: float, empty: str
):
    cal = load_curves_npz(cal_path, [region])[region]
    coh = load_curves_npz(coh_path, [region])[region]
    fit = fit_threshold_crc(cal, level, empty=empty)
    if fit.threshold is None:
        thr, risk = np.nan, np.nan
    else:
        idx = list(GRID).index(fit.threshold)
        vals = [c.miss_rate_with(empty)[idx] for c in coh if empty == "zero" or not c.empty_gt]
        thr, risk = fit.threshold, float(np.mean(vals))
    return {
        "model": "m1",
        "cohort": cohort,
        "region": region,
        "alpha": level,
        "guarantee": "crc",
        "grid": "extended",
        "threshold": thr,
        "mean_miss_rate": risk,
    }


def _build_run(tmp_path: Path, tweak: bool = False, ladder_levels: tuple[int, ...] = (2, 3)):
    rng = np.random.default_rng(11)
    regions = ["ET", "WT"]
    empty = {"ET": "zero", "WT": "exclude"}
    levels = [0.2, 0.5]
    sizes = {"cal": 30, "test": 24, "ssa": 20}
    paths: dict[str, Path] = {}
    for name, size in sizes.items():
        ids = [f"{name[0]}{i:03d}" for i in range(size)]
        data = {r: _region_data(rng, ids, empty_ids=(ids[2], ids[7])) for r in regions}
        paths[name] = tmp_path / "m1" / f"{name}.npz"
        _write_npz(paths[name], data)
    rows = []
    for cohort in ("test", "ssa"):
        for region in regions:
            for level in levels:
                rows.append(
                    _published_row(
                        paths["cal"], paths[cohort], cohort, region, level, empty[region]
                    )
                )
    if tweak:
        rows[0]["threshold"] = (
            rows[0]["threshold"] + 1e-3 if rows[0]["threshold"] == rows[0]["threshold"] else 0.3
        )
    pub = tmp_path / "published.csv"
    pd.DataFrame(rows).to_csv(pub, index=False)

    root = tmp_path / "ladder"
    for kind, level in [("none", 0), *[("bias", lv) for lv in ladder_levels]]:
        d = root / "m1" / kind / f"level{level}"
        _write_npz(
            d / "curves.npz",
            {r: _region_data(rng, [f"t{i:03d}" for i in range(24)]) for r in regions},
        )
    return OmegaConf.create(
        {
            "out_dir": str(tmp_path / "out"),
            "seed": 42,
            "order_seed": 42,
            "levels": levels,
            "delta": 0.1,
            "ci_level": 0.95,
            "n_boot": 40,
            "n_boot_floor": 30,
            "n_resplits": 8,
            "min_window_fraction": 0.9,
            "default_threshold": 0.5,
            "small_mask_voxels": 100,
            "regions": regions,
            "empty": empty,
            "reference_cohorts": ["test"],
            "models": {
                "m1": {
                    "calibration": str(paths["cal"]),
                    "cohorts": {"test": str(paths["test"]), "ssa": str(paths["ssa"])},
                }
            },
            "published": [str(pub)],
            "published_alpha": 0.2,
            "ladder": {
                "roots": {"m1": str(root)},
                "clean_kind": "none",
                "kinds": ["bias", "gamma"],
                "levels": [2, 3],
            },
        }
    )


def test_run_writes_every_output_and_is_reproducible(tmp_path: Path) -> None:
    cfg = _build_run(tmp_path)
    paths = ts.run(cfg)
    names = {p.name for p in paths}
    assert names == {
        "windows.csv",
        "resplits.csv",
        "frozen.csv",
        "floor.csv",
        "one_sided.csv",
        "ladder.csv",
        "summary.json",
    }
    out = tmp_path / "out"
    windows, frozen = pd.read_csv(out / "windows.csv"), pd.read_csv(out / "frozen.csv")
    assert len(windows) == 2 * 2 * 2 * 2  # regions x variants x levels x guarantees
    assert len(frozen) == 2 * 2 * 2 * 2 * 2  # cohorts added
    assert len(pd.read_csv(out / "resplits.csv")) == 2 * 2 * 2
    assert len(pd.read_csv(out / "floor.csv")) == 2 * 2 * 2
    ladder = pd.read_csv(out / "ladder.csv")
    assert len(ladder) == 3 * 2  # clean + bias levels 2, 3; two regions
    assert set(ladder["kind"]) == {"none", "bias"}

    # The frozen operating point is the window's, and "infeasible" appears exactly when no window.
    merged = frozen.merge(windows, on=["model", "variant", "region", "level", "guarantee"])
    same = (merged["tau_op_x"] == merged["tau_op_y"]) | merged["tau_op_x"].isna()
    assert same.all()
    assert ((frozen["two_sided"] == "infeasible") == frozen["tau_op"].isna()).all()
    assert set(windows["side_infeasible"].fillna("")) <= {"", "miss", "over", "both", "crossed"}

    summary = json.loads((out / "summary.json").read_text())
    assert summary["ladder_skipped"] == ["m1/gamma"]
    assert summary["git_sha"] and len(summary["inputs_sha256"]) >= 6

    first = {n: (out / n).read_text() for n in names if n.endswith(".csv")}
    ts.run(cfg)
    assert {n: (out / n).read_text() for n in first} == first


def test_run_hard_check_raises_on_mismatch_and_writes_nothing(tmp_path: Path) -> None:
    cfg = _build_run(tmp_path, tweak=True)
    with pytest.raises(ValueError, match="published"):
        ts.run(cfg)
    assert not (tmp_path / "out").exists()


def test_run_raises_when_a_ladder_level_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="bias"):
        ts.run(_build_run(tmp_path, ladder_levels=(2,)))
