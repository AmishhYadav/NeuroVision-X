"""Tests for scripts/margin_check.py. Synthetic data only, CPU, no real data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from neurovision.uncertainty.conformal import (
    EXTENDED_THRESHOLDS,
    CaseLossCurve,
    fit_threshold_crc,
)
from tests.script_loader import load_script

mc = load_script("margin_check")

GRID = np.asarray(EXTENDED_THRESHOLDS)
REGIONS = ["ET", "TC", "WT"]
EMPTY = {"ET": "zero", "TC": "exclude", "WT": "exclude"}
CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


# ---------------------------------------------------------------------------
# The alarm
# ---------------------------------------------------------------------------


def test_e_value_by_hand() -> None:
    # alpha 0.25, bets 0, 2, 4. One case: x = 0 -> (1 + 0.5 + 0) / 3; x = 1 -> (1 + 2.5 + 4) / 3.
    np.testing.assert_allclose(mc.e_value(np.array([[0.0], [1.0]]), 0.25, 3), [0.5, 2.5])
    # Two cases: (1, 0) -> (1 + 2.5 * 0.5 + 0) / 3; (1, 1) -> (1 + 6.25 + 16) / 3.
    two = mc.e_value(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), 0.25, 3)
    np.testing.assert_allclose(two, [0.75, 0.75, 7.75])


def test_e_value_ignores_case_order() -> None:
    x = np.random.default_rng(0).uniform(size=(5, 8))
    np.testing.assert_allclose(mc.e_value(x[:, ::-1], 0.1, 21), mc.e_value(x, 0.1, 21))


def test_e_value_without_any_miss_stays_below_one() -> None:
    for alpha in (0.05, 0.1, 0.2):
        e = mc.e_value(np.zeros((1, 20)), alpha, 21)
        assert 0.0 < e[0] <= 1.0
        # Bets 0 and 1/alpha only: the large bet loses everything, so (1 + 0) / 2.
        assert mc.e_value(np.zeros((1, 1)), alpha, 2)[0] == 0.5


def test_false_alarms_are_bounded_and_large_failures_are_seen() -> None:
    rng = np.random.default_rng(0)
    at_the_limit = (rng.uniform(size=(4000, 10)) < 0.1).astype(float)  # mean exactly alpha
    assert (mc.e_value(at_the_limit, 0.1, 21) >= 10.0).mean() <= 0.10
    far_above = rng.beta(6.0, 4.0, size=(4000, 5))  # mean 0.6
    assert (mc.e_value(far_above, 0.1, 21) >= 10.0).mean() > 0.9


# ---------------------------------------------------------------------------
# Draws, refit and held-out readings
# ---------------------------------------------------------------------------


def test_draw_orders_are_reproducible_permutations() -> None:
    orders = mc.draw_orders(9, 50, np.random.default_rng(3))
    assert orders.shape == (50, 9)
    np.testing.assert_array_equal(np.sort(orders, axis=1), np.tile(np.arange(9), (50, 1)))
    assert len({tuple(row) for row in orders}) > 40  # each row its own order
    np.testing.assert_array_equal(mc.draw_orders(9, 50, np.random.default_rng(3)), orders)


def test_refit_uses_only_the_outlined_cases() -> None:
    losses = np.array([[0.0, 0.1], [0.0, 0.1], [0.9, 1.0], [0.9, 1.0]])
    orders = np.array([[0, 1, 2, 3], [2, 3, 0, 1]])
    # k = 2: (sum + 1) / 3 <= alpha. Draw 0 sums (0, 0.2); draw 1 sums (1.8, 2.0).
    index = mc.refit_indices(losses, orders, 2, [0.35, 0.5])
    np.testing.assert_array_equal(index, [[0, 1], [-1, -1]])


def test_held_out_readings_never_use_an_outlined_case() -> None:
    # Cases 0 and 1 miss everything; they are the outlined ones of draw 0.
    losses = np.array([[1.0, 1.0], [1.0, 1.0], [0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
    dice = np.array([[0.0, 0.0], [0.0, 0.0], [0.7, 0.6], [np.nan, np.nan], [0.9, 0.8]])
    volume = dice * 2
    orders = np.array([[0, 1, 2, 3, 4], [4, 3, 0, 1, 2], [0, 1, 2, 3, 4]])
    miss, dice_median, volume_median = mc.held_out_readings(
        np.array([0, 1, -1]), orders, 2, losses, dice, volume
    )
    # Draw 0 reads cases 2, 3, 4 at threshold 0; draw 1 reads cases 0, 1, 2 at threshold 1.
    np.testing.assert_allclose(miss[:2], [0.2, (1.0 + 1.0 + 0.4) / 3])
    np.testing.assert_allclose(dice_median[:2], [0.8, 0.0])  # the NaN is left out
    np.testing.assert_allclose(volume_median[:2], [1.6, 0.0])
    assert np.isnan([miss[2], dice_median[2], volume_median[2]]).all()


def test_check_is_the_margin_without_alarm_and_the_refit_with_it() -> None:
    alarm = np.array([False, True, True, False])
    ways = mc.way_indices(7, alarm, np.array([1, 2, -1, 3]))
    np.testing.assert_array_equal(ways["margin"], [7, 7, 7, 7])
    np.testing.assert_array_equal(ways["check"], [7, 2, -1, 7])
    np.testing.assert_array_equal(ways["refit"], [1, 2, -1, 3])


def _read(margin_index: int, losses: np.ndarray):
    """Four draws of four cases with k = 2, refit index 1 everywhere."""
    orders = mc.draw_orders(len(losses), 4, np.random.default_rng(0))
    return mc.read_draws(
        orders=orders,
        k=2,
        margin_index=margin_index,
        refit_index=np.ones(4, dtype=np.int64),
        alpha=0.2,
        losses=losses,
        dice=np.tile([0.9, 0.5], (len(losses), 1)),
        volume=np.ones((len(losses), 2)),
        n_bets=21,
        alarm_at=10.0,
        min_share=0.9,
    )


def test_an_alarm_sends_check_to_the_refit() -> None:
    losses = np.tile([1.0, 0.0], (4, 1))  # margin (index 0) misses everything, refit nothing
    share, rows = _read(0, losses)
    by_way = {r["way"]: r for r in rows}
    assert share == 1.0
    assert by_way["margin"]["mean_miss_rate"] == 1.0 and not by_way["margin"]["works"]
    assert by_way["check"] == {**by_way["refit"], "way": "check"}
    assert by_way["check"]["mean_miss_rate"] == 0.0 and by_way["check"]["works"]
    assert by_way["check"]["dice_median"] == 0.5 and by_way["check"]["mc_se"] == 0.0


def test_without_a_margin_only_the_refit_is_read() -> None:
    share, rows = _read(-1, np.tile([1.0, 0.1], (4, 1)))
    by_way = {r["way"]: r for r in rows}
    assert np.isnan(share)
    for way in ("margin", "check"):
        assert by_way[way]["share_with_threshold"] == 0.0 and by_way[way]["n_draws_used"] == 0
        assert np.isnan(by_way[way]["mean_miss_rate"]) and not by_way[way]["works"]
    assert by_way["refit"]["mean_miss_rate"] == pytest.approx(0.1) and by_way["refit"]["works"]


def test_four_groups() -> None:
    def group(index: int, miss: float, cohort: str, region: str) -> str:
        return mc.cell_group(index, miss, 0.1, cohort, region, "ped", "TC")

    assert group(-1, np.nan, "ped", "TC") == "no_margin"
    assert group(3, 0.01, "ped", "TC") == "label_changed"
    assert group(3, 0.1, "ped", "WT") == "holds"  # equality keeps the promise
    assert group(3, 0.11, "ssa", "TC") == "small_failure"


# ---------------------------------------------------------------------------
# Hard checks
# ---------------------------------------------------------------------------


def test_margin_check_passes_and_raises() -> None:
    names = {"model": "m", "cohort": "ssa", "region": "WT"}
    cells = pd.DataFrame(
        [
            {**names, "alpha": 0.1, "margin_threshold": 0.3, "margin_miss_rate_all": 0.05},
            {**names, "alpha": 0.2, "margin_threshold": np.nan, "margin_miss_rate_all": np.nan},
        ]
    )
    published = pd.DataFrame(
        [
            {**names, "alpha": 0.1, "factor": 0.5, "threshold_median": 0.3, "mean_miss_rate": 0.05},
            {**names, "alpha": 0.2, "factor": 0.5},  # infeasible: NaN
            {**names, "alpha": 0.1, "factor": 1.0, "threshold_median": 0.9, "mean_miss_rate": 0.9},
        ]
    )
    assert mc.check_margin(cells, published, 0.5) == 2
    for column in ("mean_miss_rate", "threshold_median"):
        for row in (0, 1):  # a changed value, and a value where the cell had none
            changed = published.copy()
            changed.loc[row, column] = 0.3 + 1e-6 if row else changed.loc[row, column] + 1e-6
            with pytest.raises(ValueError, match="m/ssa/WT"):
                mc.check_margin(cells, changed, 0.5)
    with pytest.raises(ValueError, match="0 published margin rows"):
        mc.check_margin(cells, published.drop(index=1), 0.5)


def _refit_pair(ours: float, our_se: float, theirs: float, their_se: float, n: int = 1000):
    names = {"model": "m", "cohort": "ssa", "region": "WT", "alpha": 0.1, "k": 5}
    ways = pd.DataFrame(
        [{**names, "way": "refit", "n_draws_used": 1000, "mean_miss_rate": ours, "mc_se": our_se}]
    )
    reference = pd.DataFrame(
        [{**names, "method": "crc", "n_feasible": n, "mc_se": their_se}]
    ).assign(mean_realised_risk=theirs)
    return ways, reference


def test_refit_check_passes_and_raises() -> None:
    # Combined standard error 0.005: 0.019 is 3.8 of them, 0.021 is 4.2.
    ok = mc.check_refit(*_refit_pair(0.100, 0.003, 0.119, 0.004), 900, 4.0)
    assert ok["n_pairs_compared"] == 1 and ok["max_deviation_se"] == pytest.approx(3.8)
    with pytest.raises(ValueError, match="m/ssa/WT/alpha=0.1/k=5"):
        mc.check_refit(*_refit_pair(0.100, 0.003, 0.121, 0.004), 900, 4.0)
    assert mc.check_refit(*_refit_pair(0.1, 0.0, 0.1, 0.0), 900, 4.0)["max_deviation_se"] == 0.0
    for theirs in (0.1 + 1e-6, np.nan):
        with pytest.raises(ValueError, match="standard errors"):
            mc.check_refit(*_refit_pair(0.1, 0.0, theirs, 0.0), 900, 4.0)


def test_refit_check_needs_a_comparable_pair_unless_nothing_matches() -> None:
    ways, reference = _refit_pair(0.1, 0.01, 0.1, 0.01, n=899)
    with pytest.raises(ValueError, match="none has 900"):
        mc.check_refit(ways, reference, 900, 4.0)
    out = mc.check_refit(ways, reference.assign(method="rcps"), 900, 4.0)
    assert out == {"n_reference_rows_matched": 0, "n_pairs_compared": 0, "max_deviation_se": None}


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One cell per group plus an ET cell, k = 5 and 20, all expectations true."""
    cells = [
        # cohort, region, alpha, group, alarm at k=5, alarm at k=20
        ("ped", "TC", 0.1, "label_changed", 0.95, 1.0),
        ("ssa", "WT", 0.1, "holds", 0.02, 0.10),
        ("ssa", "TC", 0.1, "small_failure", 0.10, 0.20),
        ("ped", "WT", 0.1, "no_margin", np.nan, np.nan),
        ("ssa", "ET", 0.1, "holds", 0.9, 0.9),  # ET must not count
    ]
    alarms, ways = [], []
    for cohort, region, alpha, group, at5, at20 in cells:
        key = {"model": "m", "cohort": cohort, "region": region, "alpha": alpha, "group": group}
        for k, share in ((5, at5), (20, at20)):
            alarms.append({**key, "k": k, "alarm_share": share})
            works = {"margin": group == "holds", "check": group == "holds", "refit": k == 20}
            dice = {"margin": 0.8, "check": 0.8, "refit": 0.7}
            for way in ("margin", "check", "refit"):
                ways.append(
                    {
                        **key,
                        "k": k,
                        "way": way,
                        "works": works[way] and group != "no_margin",
                        "share_with_threshold": 1.0 if way == "margin" else 0.25,
                        "dice_median": dice[way],
                        "volume_ratio_median": 2.0 * dice[way],
                    }
                )
    return pd.DataFrame(alarms), pd.DataFrame(ways)


def _summary(alarms: pd.DataFrame, ways: pd.DataFrame) -> dict:
    return mc.summarise(
        alarms,
        ways,
        main_regions=["WT", "TC"],
        k_label=5,
        label_min_alarm=0.9,
        max_false_alarm=0.1,
        k_small=20,
        small_max_alarm=0.25,
    )


def test_summary_counts_by_hand() -> None:
    out = _summary(*_tables())
    assert out["groups"] == {"label_changed": 1, "holds": 1, "small_failure": 1, "no_margin": 1}
    five, twenty = out["alarms"]
    assert five["label_changed"]["n_at_least_label_min_alarm"] == 1
    assert five["holds"] == {
        "n_cells": 1,
        "min": 0.02,
        "median": 0.02,
        "max": 0.02,
        "n_above_max_false_alarm": 0,
    }
    assert twenty["small_failure"]["median"] == 0.2
    at5, at20 = out["ways"]
    assert at5["n_cells"] == 2 and at5["n_works"] == {"margin": 1, "check": 1, "refit": 0}
    assert at5["check_vs_refit"]["n_both"] == 0
    assert at5["check_vs_refit"]["dice_median_check"] is None
    assert at20["check_vs_refit"]["n_both"] == 1
    assert at20["check_vs_refit"]["n_check_higher_dice"] == 1
    assert at20["check_vs_refit"]["dice_median_refit"] == 0.7
    assert at20["check_vs_refit"]["volume_ratio_median_check"] == 1.6
    assert at20["label_changed"]["share_with_threshold_median"] == {
        "margin": 1.0,
        "check": 0.25,
        "refit": 0.25,
    }
    assert out["expectations"] == {
        "label_change_seen": True,
        "false_alarms_bounded": True,
        "small_failures_unseen": True,
        "check_at_least_margin": True,
        "refit_impossible_at_5_and_worse_at_20": True,
    }


@pytest.mark.parametrize(
    "expectation, table, where, column, value",
    [
        ("label_change_seen", 0, {"group": "label_changed", "k": 5}, "alarm_share", 0.89),
        ("false_alarms_bounded", 0, {"group": "holds", "k": 20}, "alarm_share", 0.11),
        ("small_failures_unseen", 0, {"group": "small_failure", "k": 20}, "alarm_share", 0.25),
        ("check_at_least_margin", 1, {"way": "check", "group": "holds", "k": 5}, "works", False),
        # A refit that works at 5 cases, even in the label-changed cell.
        (
            "refit_impossible_at_5_and_worse_at_20",
            1,
            {"way": "refit", "group": "label_changed", "k": 5},
            "works",
            True,
        ),
        # A refit as good as the check at 20 cases.
        (
            "refit_impossible_at_5_and_worse_at_20",
            1,
            {"way": "refit", "group": "holds", "k": 20},
            "dice_median",
            0.8,
        ),
    ],
)
def test_each_expectation_can_fail(
    expectation: str, table: int, where: dict, column: str, value: float
) -> None:
    tables = _tables()
    frame = tables[table]
    mask = np.ones(len(frame), dtype=bool)
    for name, wanted in where.items():
        mask &= (frame[name] == wanted).to_numpy()
    mask &= (frame["region"] != "ET").to_numpy()
    assert mask.sum() == 1
    frame.loc[mask, column] = value
    result = _summary(*tables)["expectations"]
    assert result.pop(expectation) is False
    assert all(result.values())


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def _random_curves(rng: np.random.Generator, ids: list[str], region: str) -> list[CaseLossCurve]:
    """Cases whose miss rate rises from 0 with the threshold; some miss far less than others."""
    curves = []
    for case in ids:
        gt = int(rng.integers(2000, 9000))
        speed = rng.uniform(0.05, 1.2)
        fn = np.minimum(gt, np.round(gt * speed * np.linspace(0, 1, len(GRID)) ** 2)).astype(int)
        mask = gt - fn + int(rng.integers(10, 3000)) * (1 - np.linspace(0, 1, len(GRID)))
        curves.append(
            CaseLossCurve(
                case, region, gt, tuple(GRID), tuple(fn.tolist()), tuple(mask.astype(int).tolist())
            )
        )
    return curves


def _write_npz(path: Path, per_region: dict[str, list[CaseLossCurve]]) -> None:
    data: dict[str, np.ndarray] = {"thresholds": GRID}
    for region, curves in per_region.items():
        data[f"{region}__case_ids"] = np.array([c.case_id for c in curves])
        data[f"{region}__gt_voxels"] = np.array([c.gt_voxels for c in curves], dtype=np.int64)
        data[f"{region}__fn_voxels"] = np.array([c.fn_voxels for c in curves], dtype=np.int64)
        data[f"{region}__mask_voxels"] = np.array([c.mask_voxels for c in curves], dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def _build_run(tmp_path: Path):
    """Two models, one hospital plus the paediatric one, with both comparison files.

    The published margin and the refit reference are built here with `fit_threshold_crc`, one
    case list at a time, so they do not share code with the vectorised versions under test.
    """
    rng = np.random.default_rng(7)
    sizes = {"calibration": 30, "ssa": 12, "ped": 11}
    alphas, ks, n_draws, seed = [0.2, 0.5], [3, 5], 40, 42
    models: dict = {}
    published, reference = [], []
    for model in ["m1", "m2"]:
        curves = {
            name: {r: _random_curves(rng, [f"{name}{i:03d}" for i in range(n)], r) for r in REGIONS}
            for name, n in sizes.items()
        }
        paths = {name: str(tmp_path / model / f"{name}.npz") for name in sizes}
        for name in sizes:
            _write_npz(Path(paths[name]), curves[name])
        models[model] = {
            "calibration": paths["calibration"],
            "cohorts": {n: paths[n] for n in ["ssa", "ped"]},
        }
        for cohort in ["ssa", "ped"]:
            for region in REGIONS:
                site = curves[cohort][region]
                stream = mc.us.cd._stream(seed, 2, cohort, region)
                orders = mc.draw_orders(len(site), n_draws, stream)
                for alpha in alphas:
                    key = {"model": model, "cohort": cohort, "region": region, "alpha": alpha}
                    fit = fit_threshold_crc(
                        curves["calibration"][region], 0.5 * alpha, empty=EMPTY[region]
                    )
                    i = list(GRID).index(fit.threshold)
                    miss = float(np.mean([c.miss_rate()[i] for c in site]))
                    published.append(
                        {**key, "factor": 0.5, "mean_miss_rate": miss}
                        | {"threshold_median": fit.threshold}
                    )
                    for k in ks:
                        risks = []
                        for order in orders:
                            refit = fit_threshold_crc(
                                [site[j] for j in order[:k]], alpha, empty=EMPTY[region]
                            )
                            if refit.threshold is not None:
                                j = list(GRID).index(refit.threshold)
                                risks.append(np.mean([site[c].miss_rate()[j] for c in order[k:]]))
                        se = np.std(risks, ddof=1) / np.sqrt(len(risks)) if len(risks) > 1 else None
                        reference.append(
                            {**key, "method": "crc", "k": k, "n_feasible": len(risks)}
                            | {
                                "mean_realised_risk": np.mean(risks) if risks else None,
                                "mc_se": se,
                            }
                        )
    pd.DataFrame(published).to_csv(tmp_path / "margin.csv", index=False)
    pd.DataFrame(reference).to_csv(tmp_path / "splits.csv", index=False)
    cfg = OmegaConf.create(
        {
            "out_dir": str(tmp_path / "out"),
            "overwrite": False,
            "seed": seed,
            "alphas": alphas,
            "regions": REGIONS,
            "empty": EMPTY,
            "main_regions": ["WT", "TC"],
            "hospitals": ["ssa", "ped"],
            "paediatric_cohort": "ped",
            "paediatric_region": "TC",
            "models": models,
            "margin_check": {
                "margin_factor": 0.5,
                "ks": ks,
                "n_draws": n_draws,
                "n_bets": 21,
                "alarm_at": 10.0,
                "min_share": 0.9,
                "published_margin": str(tmp_path / "margin.csv"),
                "refit_reference": str(tmp_path / "splits.csv"),
                "reference_min_draws": 2,
                "reference_max_se": 4.0,
                "expect": {
                    "k_label": 3,
                    "label_min_alarm": 0.9,
                    "max_false_alarm": 0.1,
                    "k_small": 5,
                    "small_max_alarm": 0.25,
                },
            },
        }
    )
    return cfg, pd.DataFrame(reference)


def _no_constant(name: str) -> None:
    raise AssertionError(f"the JSON holds {name}")


def test_run_end_to_end_and_refuses_to_overwrite(tmp_path: Path) -> None:
    cfg, reference = _build_run(tmp_path)
    paths = mc.run(cfg)
    assert [p.name for p in paths] == ["alarms.csv", "ways.csv", "summary.json"]
    alarms = pd.read_csv(tmp_path / "out" / "alarms.csv")
    ways = pd.read_csv(tmp_path / "out" / "ways.csv")
    cell = ["model", "cohort", "region", "alpha", "k"]
    assert list(alarms.columns) == [
        *cell,
        "group",
        "n_patients",
        "margin_threshold",
        "margin_miss_rate_all",
        "alarm_share",
    ]
    assert list(ways.columns) == [
        *cell,
        "way",
        "group",
        "share_with_threshold",
        "n_draws_used",
        "mean_miss_rate",
        "mc_se",
        "dice_median",
        "volume_ratio_median",
        "works",
    ]
    # 2 models x 2 hospitals x 3 regions x 2 alphas x 2 k, and three ways each.
    assert len(alarms) == 48 and len(ways) == 144
    assert alarms["alarm_share"].between(0, 1).all()

    # Same draws as the reference, so the refit must agree exactly, not just within the noise.
    both = ways[ways["way"] == "refit"].merge(reference, on=cell, suffixes=("", "_ref"))
    assert len(both) == 48 and (both["n_feasible"] > 0).any()
    np.testing.assert_array_equal(both["n_draws_used"], both["n_feasible"])
    np.testing.assert_allclose(both["mean_miss_rate"], both["mean_realised_risk"])

    summary = json.loads(
        (tmp_path / "out" / "summary.json").read_text(), parse_constant=_no_constant
    )
    assert summary["label"] == "exploratory" and summary["n_draws"] == 40
    assert summary["n_margin_cells_checked"] == 24
    assert summary["refit_agreement"]["n_reference_rows_matched"] == 48
    assert summary["refit_agreement"]["n_pairs_compared"] > 0
    assert sum(summary["groups"].values()) == 16  # main regions only

    with pytest.raises(FileExistsError):
        mc.run(cfg)
    cfg.overwrite = True
    mc.run(cfg)
    first = [p.read_bytes() for p in paths[:2]]
    mc.run(cfg)
    assert [p.read_bytes() for p in paths[:2]] == first


def test_a_wrong_published_margin_stops_the_run_before_writing(tmp_path: Path) -> None:
    cfg, _ = _build_run(tmp_path)
    published = pd.read_csv(tmp_path / "margin.csv")
    published.loc[5, "mean_miss_rate"] += 1e-6
    published.to_csv(tmp_path / "margin.csv", index=False)
    with pytest.raises(ValueError, match="differs from published"):
        mc.run(cfg)
    assert not list((tmp_path / "out").iterdir())


def test_config_composes_and_inherits_the_neighbour_blocks() -> None:
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose(config_name="analysis/margin_check")
    assert list(cfg.models) == ["neurovision", "baseline_unet3d", "nnunet_gatea"]
    assert cfg.out_dir == "outputs/margin_check" and cfg.seed == 42
    assert cfg.hospitals == ["ssa", "ped", "lockbox_ssa35", "lockbox_ucsf"]
    assert cfg.margin_check.ks == [3, 5, 10, 15, 20]
    assert cfg.margin_check.expect.k_small == 20
