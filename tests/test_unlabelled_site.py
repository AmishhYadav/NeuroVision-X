"""Tests for scripts/unlabelled_site.py. Synthetic data only, CPU, no real data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from scipy.optimize import minimize

from neurovision.uncertainty.conformal import (
    EXTENDED_THRESHOLDS,
    CaseLossCurve,
    fit_threshold_crc,
    mask_quality,
)
from tests.script_loader import load_script

us = load_script("unlabelled_site")

GRID = np.asarray(EXTENDED_THRESHOLDS)  # 73 points; holds 0.1, 0.5 and 0.9
REGIONS = ["ET", "TC", "WT"]
EMPTY = {"ET": "zero", "TC": "exclude", "WT": "exclude"}


def _random_curves(
    rng: np.random.Generator, ids: list[str], region: str = "WT", miss: float = 1.0
) -> list[CaseLossCurve]:
    """Cases whose miss rate rises with the threshold; `miss` scales how much is missed."""
    curves = []
    for case in ids:
        gt = int(rng.integers(2000, 9000))
        speed = miss * rng.uniform(0.2, 1.2)
        fn = np.minimum(gt, np.round(gt * speed * np.linspace(0, 1, len(GRID)) ** 2)).astype(int)
        mask = gt - fn + int(rng.integers(10, 3000)) * (1 - np.linspace(0, 1, len(GRID)))
        curves.append(
            CaseLossCurve(
                case, region, gt, tuple(GRID), tuple(fn.tolist()), tuple(mask.astype(int).tolist())
            )
        )
    return curves


def _ids(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i:03d}" for i in range(n)]


# ---------------------------------------------------------------------------
# Logistic regression
# ---------------------------------------------------------------------------


def test_logistic_gradient_is_zero_and_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3))
    y = np.where(rng.uniform(size=60) < 0.3, 1.0, -1.0)  # unbalanced on purpose
    b, a = us.fit_logistic(x, y, 1.0)
    theta = np.append(b, a)
    assert np.linalg.norm(us.logistic_objective(theta, x, y, 1.0)[1]) < 1e-8

    # The same objective written out independently.
    n_pos = np.sum(y > 0)
    s = np.where(y > 0, 60 / (2 * n_pos), 60 / (2 * (60 - n_pos)))

    def objective(t: np.ndarray) -> float:
        return 0.5 * np.sum(t[:3] ** 2) + np.sum(s * np.log1p(np.exp(-y * (x @ t[:3] + t[3]))))

    other = minimize(objective, np.zeros(4), method="BFGS", options={"gtol": 1e-9})
    np.testing.assert_allclose(theta, other.x, atol=1e-5)


def test_logistic_converges_on_separable_data_because_of_the_ridge() -> None:
    x = np.array([[-200.0], [-100.0], [100.0], [200.0]])
    y = np.array([-1.0, -1.0, 1.0, 1.0])
    b, a = us.fit_logistic(x, y, 1.0)
    assert np.isfinite(b).all() and b[0] > 0
    assert np.linalg.norm(us.logistic_objective(np.append(b, a), x, y, 1.0)[1]) < 1e-8


def test_auroc_counts_a_tie_as_one_half() -> None:
    # Pairs: 0.9>0.5, 0.9>0.1, 0.5=0.5 (half), 0.5>0.1 -> 3.5 of 4.
    assert us.auroc(np.array([0.9, 0.5]), np.array([0.5, 0.1])) == 0.875


# ---------------------------------------------------------------------------
# Weighted threshold
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_equal_weights_give_fit_threshold_crc(seed: int) -> None:
    curves = _random_curves(np.random.default_rng(seed), _ids("c", 10))
    losses = np.stack([c.miss_rate() for c in curves])
    alphas = [0.05, 0.13, 0.23, 0.47]  # 0.05 is below 1/11, so never feasible
    index = us.weighted_threshold_index(losses, np.zeros(10), np.zeros(1), alphas)[0]
    assert index[0] == -1
    for a, alpha in enumerate(alphas):
        fit = fit_threshold_crc(curves, alpha, empty="exclude")
        assert (None if index[a] < 0 else GRID[index[a]]) == fit.threshold


# Three calibration cases, two thresholds.
HAND_LOSSES = np.array([[0.0, 0.1], [0.0, 0.3], [0.2, 0.8]])
HAND_LOG_W = np.log([2.0, 1.0, 1.0])


def test_weighted_threshold_by_hand() -> None:
    # w(x) = 1: risk at t0 = (0.2 + 1) / 5 = 0.24; at t1 = (0.2 + 0.3 + 0.8 + 1) / 5 = 0.46.
    index = us.weighted_threshold_index(HAND_LOSSES, HAND_LOG_W, np.log([1.0]), [0.2, 0.3, 0.5])
    np.testing.assert_array_equal(index, [[-1, 0, 1]])


def test_weighted_threshold_infeasible_when_patient_weight_dominates() -> None:
    # w(x) = 100: risk at t0 = (0.2 + 100) / 104 = 0.963. The second patient (w = 1) is fine.
    index = us.weighted_threshold_index(HAND_LOSSES, HAND_LOG_W, np.log([100.0, 1.0]), [0.5])
    np.testing.assert_array_equal(index, [[-1], [1]])


def test_constant_factor_on_all_ratios_changes_nothing() -> None:
    rng = np.random.default_rng(1)
    losses = np.stack([c.miss_rate() for c in _random_curves(rng, _ids("c", 30))])
    cal, patients = rng.normal(size=30), rng.normal(size=8)
    alphas = [0.05, 0.1, 0.2]
    base = us.weighted_threshold_index(losses, cal, patients, alphas)
    for shift in (np.log(7.0), 2000.0, -2000.0):  # exp(2000) alone would overflow
        moved = us.weighted_threshold_index(losses, cal + shift, patients + shift, alphas)
        np.testing.assert_array_equal(moved, base)
    np.testing.assert_allclose(us.effective_size(cal + 2000.0), us.effective_size(cal))


def test_weights_move_the_threshold_the_expected_way() -> None:
    step = np.linspace(0, 1, 20)
    easy, hard = 0.2 * step, np.minimum(1.0, 1.5 * step)
    losses = np.stack([easy] * 20 + [hard] * 20)

    def index(log_w: np.ndarray) -> int:
        return int(us.weighted_threshold_index(losses, log_w, np.zeros(1), [0.2])[0, 0])

    uniform = index(np.zeros(40))
    on_hard = index(np.repeat([-10.0, 0.0], 20))
    on_easy = index(np.repeat([0.0, -10.0], 20))
    assert 0 <= on_hard < uniform < on_easy


def test_effective_size_by_hand() -> None:
    # (2+1+1)^2 / (4+1+1) = 16/6
    assert us.effective_size(HAND_LOG_W) == pytest.approx(16 / 6)


# ---------------------------------------------------------------------------
# Cross-fitting
# ---------------------------------------------------------------------------


def test_folds_are_disjoint_cover_everybody_and_are_near_equal() -> None:
    folds = us.make_folds(23, 5, np.random.default_rng(42))
    assert folds.shape == (23,)  # one fold number each: disjoint and complete
    assert sorted(np.bincount(folds, minlength=5).tolist()) == [4, 4, 5, 5, 5]


@pytest.mark.parametrize("control", [False, True])
def test_own_scan_never_trains_its_classifier(monkeypatch, control: bool) -> None:
    trained_on: list[set[float]] = []

    def spy(x: np.ndarray, y: np.ndarray, c: float) -> tuple[np.ndarray, float]:
        trained_on.append(set(x[:, 0].tolist()))
        return np.zeros(1), float(len(trained_on) - 1)  # intercept = fit number

    monkeypatch.setattr(us, "fit_logistic", spy)
    x_brats = np.arange(100.0, 123.0)[:, None]  # every scan has its own value
    x_cal = np.zeros((3, 1))
    if control:
        x_site = x_brats
        fit = us.cross_fit_control(x_brats, x_cal, [42, 43], 5, 1.0)
        per_seed = 10
    else:
        x_site = np.arange(0.0, 13.0)[:, None]
        fit = us.cross_fit_hospital(x_site, x_brats, x_cal, [42, 43], 5, 1.0)
        per_seed = 5
    assert fit.cal_log.shape == (2, per_seed, 3)
    for s in range(2):
        for p in range(len(x_site)):
            used = s * per_seed + int(fit.classifier[s, p])
            assert x_site[p, 0] not in trained_on[used]
            # The patient's ratio comes from the same classifier as its calibration weights.
            assert fit.patient_log[s, p] == used == fit.cal_log[s, fit.classifier[s, p], 0]


def test_limit_weights_caps_and_shuffles_only_the_calibration_weights() -> None:
    rng = np.random.default_rng(0)
    cal_log = rng.normal(scale=3.0, size=(2, 5, 40))  # (seeds, classifiers, calibration cases)
    fit = us.CrossFit(cal_log, np.zeros((2, 4), int), rng.normal(size=(2, 4)) + 3, np.ones(2))

    capped = us.limit_weights(fit, 10.0, None)
    np.testing.assert_allclose(capped.cal_log, np.log(np.minimum(np.exp(cal_log), 10.0)))
    assert capped.patient_log.max() <= np.log(10.0)

    shuffled = us.limit_weights(fit, None, 7)
    np.testing.assert_array_equal(shuffled.patient_log, fit.patient_log)
    # Same weights per classifier, so the same effective size; other owners.
    np.testing.assert_array_equal(np.sort(shuffled.cal_log), np.sort(cal_log))
    np.testing.assert_allclose(us.effective_size(shuffled.cal_log), us.effective_size(cal_log))
    assert (shuffled.cal_log != cal_log).mean() > 0.9
    # Every classifier gets its own permutation.
    order = [
        np.argsort(cal_log[0, k])[np.argsort(np.argsort(shuffled.cal_log[0, k]))] for k in (0, 1)
    ]
    assert (order[0] != order[1]).any()

    untouched = us.limit_weights(fit, None, None)
    np.testing.assert_array_equal(untouched.cal_log, cal_log)


def test_margin_summary_counts_repairs_and_the_price_at_home() -> None:
    cfg = OmegaConf.create(
        {
            "main_regions": ["WT", "TC"],
            "hospitals": ["ssa", "ped"],
            "paediatric_cohort": "ped",
            "paediatric_region": "TC",
            "reference_cohort": "test",
        }
    )
    rows = [  # cohort, region, published, repaired, volume ratio, dice, published dice
        ("ssa", "WT", "VIOLATED", True, 1.1, 0.80, 0.85),
        ("ssa", "TC", "VIOLATED", False, 1.0, 0.80, 0.85),
        ("ssa", "ET", "VIOLATED", True, 1.0, 0.80, 0.85),  # ET is not a main region
        ("ped", "TC", "VIOLATED", False, 0.3, 0.40, 0.45),
        ("ssa", "WT", "holds", False, 1.0, 0.80, 0.85),
        ("test", "WT", "holds", False, 1.2, 0.90, 0.95),
        ("test", "TC", "holds", False, 1.4, 0.92, 0.95),
    ]
    names = ["cohort", "region", "published_verdict", "repaired", "volume_ratio_median"]
    table = pd.DataFrame(rows, columns=[*names, "dice_median", "frozen_dice_median"])
    table["factor"] = 0.5
    (row,) = us.margin_summary(table, cfg)
    assert row["n_violated_published"] == {"ped_tc": 1, "other": 2}
    assert row["n_repaired"] == {"ped_tc": 0, "other": 1}
    assert row["home_volume_ratio_median"] == pytest.approx(1.3)
    assert row["home_dice_change_median"] == pytest.approx(-0.04)


def test_best_setting_and_shuffled_runs_by_hand() -> None:
    variants = pd.DataFrame(
        {
            "shuffle_seed": [np.nan, np.nan, np.nan, 0.0, 1.0],
            "repaired_other": [11, 19, 19, 2, 30],  # a lucky shuffle never counts as a setting
            "newly_violated": [2, 4, 0, 9, 9],
        }
    )
    assert us.variants_summary(variants) == {
        "n_settings": 3,
        "best_repaired_other": 19,
        "best_newly_violated": 0,
        "n_shuffled_runs": 2,
        "shuffled_most_repaired_other": 30,
    }


def test_margin_beside_the_labelled_repair_by_hand() -> None:
    names = ["model", "cohort", "region", "alpha"]
    cells = [("m", "ssa", "WT", 0.1), ("m", "ssa", "TC", 0.1), ("m", "ped", "WT", 0.2)]
    margin = pd.DataFrame(cells, columns=names).assign(
        factor=0.5,
        mean_miss_rate=[0.08, 0.12, 0.10],  # the second is above its promise
        dice_median=[0.90, 0.95, 0.80],
        volume_ratio_median=[1.1, 1.0, 1.3],
    )
    margin = pd.concat([margin, margin.assign(factor=1.0, mean_miss_rate=0.9)])
    k_table = pd.DataFrame([*cells, *cells], columns=names).assign(
        method=["crc"] * 3 + ["rcps"] * 3,
        restorable=True,
        k_needed=15.0,
        dice_median=[0.80, 0.70, 0.85] * 2,
        volume_ratio_median=[1.4, 1.5, 1.2] * 2,
    )
    table = us.compare_with_labelled(margin, k_table, 0.5)
    assert table["margin_keeps_promise"].tolist() == [True, False, True]
    assert table["margin_has_higher_dice"].tolist() == [True, True, False]
    summary = us.comparison_summary(table)
    assert summary["n_cells_restored_with_labels"] == 3 and summary["n_margin_keeps_promise"] == 2
    assert summary["n_margin_has_higher_dice"] == 1  # only cells that keep the promise count
    assert summary["dice_median_margin"] == pytest.approx(0.85)  # of 0.90 and 0.80
    assert summary["volume_ratio_median_labelled"] == pytest.approx(1.3)

    k_table.loc[0, "restorable"] = False  # a cell no number of outlines restores is left out
    assert len(us.compare_with_labelled(margin, k_table, 0.5)) == 2


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------


def _feature_frame(rng: np.random.Generator, ids: list[str], n_columns: int = 8) -> pd.DataFrame:
    mix = np.random.default_rng(99).normal(size=(n_columns, n_columns))  # correlated columns
    values = rng.normal(size=(len(ids), n_columns)) @ mix + 3.0
    frame = pd.DataFrame(values, columns=[f"f{i}" for i in range(n_columns)])
    frame.insert(0, "case_id", ids)
    return frame


def test_image_features_have_unit_variance_and_ignore_row_order(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    train = _feature_frame(rng, _ids("t", 50))
    other = _feature_frame(rng, _ids("o", 7))
    results = []
    for name, frames in {
        "sorted": (train, other),
        "shuffled": (train.sample(frac=1, random_state=1), other.sample(frac=1, random_state=2)),
    }.items():
        paths = [tmp_path / f"{name}_{i}.csv" for i in range(2)]
        for frame, path in zip(frames, paths):
            frame.to_csv(path, index=False)
        tr, ot = (us.load_feature_table(p) for p in paths)
        results.append(us.image_features(tr, {"train": tr, "other": ot}, 5))
    scores = results[0]["train"]
    assert scores.shape == (50, 5)
    np.testing.assert_allclose(scores.mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(scores.T @ scores / 50, np.eye(5), atol=1e-9)  # unit, uncorrelated
    np.testing.assert_allclose(results[1]["other"], results[0]["other"], atol=1e-9)


def test_image_features_raise_on_constant_train_column() -> None:
    frame = _feature_frame(np.random.default_rng(0), _ids("t", 20)).set_index("case_id")
    frame["f3"] = 0.1
    with pytest.raises(ValueError, match="zero standard deviation"):
        us.image_features(frame, {}, 5)


def test_duplicated_or_missing_case_raises(tmp_path: Path) -> None:
    frame = _feature_frame(np.random.default_rng(0), ["a", "a", "b"])
    frame.to_csv(tmp_path / "f.csv", index=False)
    with pytest.raises(ValueError, match="duplicated"):
        us.load_feature_table(tmp_path / "f.csv")
    table = frame.iloc[1:].set_index("case_id")
    with pytest.raises(ValueError, match="disagree"):
        us.check_same_cases(table, ["a", "b", "c"], "x")


def test_output_features_by_hand() -> None:
    grid = (0.1, 0.5, 0.9)
    curve = CaseLossCurve("a", "WT", 5000, grid, (0, 100, 4000), (8000, 3500, 1000))
    out = us.output_features({"WT": [curve]}, ["WT"], 0.5, 0.1, 0.9, 0.5)
    # 3.5 cm3 at 0.5 -> ln(4.0); 8 cm3 at 0.1 and 1 cm3 at 0.9 -> ln(8.5) - ln(1.5).
    np.testing.assert_allclose(out, [[np.log(4.0), np.log(8.5) - np.log(1.5)]])
    with pytest.raises(ValueError, match="grid points"):
        us.output_features({"WT": [curve]}, ["WT"], 0.3, 0.1, 0.9, 0.5)


def test_standardise_uses_the_reference() -> None:
    reference = np.array([[1.0], [3.0]])  # mean 2, sd 1 (ddof=0)
    np.testing.assert_allclose(us.standardise(np.array([[5.0]]), reference), [[3.0]])


# ---------------------------------------------------------------------------
# Reading cells
# ---------------------------------------------------------------------------


def test_patient_means_use_only_seeds_with_a_threshold() -> None:
    values = np.array([[1.0, 2.0], [3.0, 4.0]])  # 2 patients x 2 thresholds
    index = np.array([[0, -1], [1, -1]])  # 2 seeds
    out = us.patient_means(index, values)
    assert out[0] == 1.5 and np.isnan(out[1])


def test_read_cell_share_and_infeasible() -> None:
    grid = np.array([0.1, 0.5])
    values = np.array([[0.1, 0.3], [0.2, 0.4]])
    outcomes = us.Outcomes(np.arange(2), values, values, values)
    common = dict(cohort="ssa", region="WT", alpha=0.2, grid=grid, outcomes=outcomes)
    common.update(n_boot=50, seed=42, ci_level=0.95)
    cell = us.read_cell(index=np.array([[1, -1], [0, -1]]), **common)
    assert cell["share_with_threshold"] == 0.5
    assert cell["n_patients"] == 2 and cell["n_patients_with_value"] == 1
    assert cell["mean_miss_rate"] == pytest.approx(0.2)  # patient 0: (0.3 + 0.1) / 2
    assert cell["threshold_median"] == pytest.approx(0.3)
    none = us.read_cell(index=np.full((2, 2), -1), **common)
    assert none["verdict"] == "infeasible" and np.isnan(none["mean_miss_rate"])
    assert np.isnan(none["ci_lo"]) and none["share_with_threshold"] == 0.0


def _table(rows: list[tuple]) -> pd.DataFrame:
    columns = [
        "cohort",
        "region",
        "published_verdict",
        "verdict",
        "share_with_threshold",
        "mean_miss_rate",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    frame["alpha"] = 0.1
    frame["model"] = "m"
    frame["description"] = "IMG"
    return frame


def _summarise(cells: pd.DataFrame) -> dict:
    return us.summarise(
        cells,
        hospitals=["ssa", "ped"],
        control_name="control",
        main_regions=["WT", "TC"],
        paediatric_cohort="ped",
        paediatric_region="TC",
        min_fraction=0.8,
    )


def test_repair_needs_share_and_risk() -> None:
    cells = us.add_repair_flags(
        _table(
            [
                ("ssa", "WT", "VIOLATED", "holds", 0.90, 0.10),  # repaired (both on the limit)
                ("ssa", "TC", "VIOLATED", "holds", 0.89, 0.05),  # too few patients
                ("ssa", "WT", "VIOLATED", "inconclusive", 1.0, 0.11),  # still too high
                ("ssa", "TC", "VIOLATED", "infeasible", 0.0, np.nan),
                ("ssa", "WT", "holds", "VIOLATED", 1.0, 0.4),  # newly violated
                ("ssa", "WT", "holds", "holds", 1.0, 0.01),  # not a violation to repair
            ]
        ),
        0.9,
    )
    assert cells["repaired"].tolist() == [True, False, False, False, False, False]
    assert cells["newly_violated"].tolist() == [False, False, False, False, True, False]


def test_substitute_rule() -> None:
    good = ("ssa", "WT", "VIOLATED", "holds", 1.0, 0.05)
    bad = ("ssa", "WT", "VIOLATED", "VIOLATED", 1.0, 0.5)
    ped_core = ("ped", "TC", "VIOLATED", "VIOLATED", 1.0, 0.5)  # counted apart

    result = _summarise(us.add_repair_flags(_table([good] * 4 + [bad, ped_core]), 0.9))
    img = result["descriptions"]["IMG"]
    assert img["n_violated_published"] == {"ped_tc": 1, "other": 5}
    assert img["n_repaired"] == {"ped_tc": 0, "other": 4}
    assert img["newly_violated"] == [] and img["n_newly_violated_in_control"] == 0
    assert img["substitute"] is True and result["decision"] is True  # 4 of 5 = 80%

    worse = _summarise(us.add_repair_flags(_table([good] * 3 + [bad]), 0.9))  # 75%
    assert worse["decision"] is False

    # "No cell that was not VIOLATED becomes so": any region counts, and the control too.
    for cohort, region in [("ssa", "TC"), ("ssa", "ET"), ("control", "WT")]:
        broke = (cohort, region, "holds", "VIOLATED", 1.0, 0.5)
        new = _summarise(us.add_repair_flags(_table([good] * 4 + [broke]), 0.9))
        img = new["descriptions"]["IMG"]
        assert new["decision"] is False and len(img["newly_violated"]) == 1
        assert img["n_newly_violated_in_control"] == int(cohort == "control")

    # An 89% share is not a repair, so the description does not qualify.
    low_share = ("ssa", "WT", "VIOLATED", "holds", 0.89, 0.05)
    assert _summarise(us.add_repair_flags(_table([low_share]), 0.9))["decision"] is False


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def _write_npz(path: Path, per_region: dict[str, list[CaseLossCurve]]) -> None:
    data: dict[str, np.ndarray] = {"thresholds": GRID}
    for region, curves in per_region.items():
        data[f"{region}__case_ids"] = np.array([c.case_id for c in curves])
        data[f"{region}__gt_voxels"] = np.array([c.gt_voxels for c in curves], dtype=np.int64)
        data[f"{region}__fn_voxels"] = np.array([c.fn_voxels for c in curves], dtype=np.int64)
        data[f"{region}__mask_voxels"] = np.array([c.mask_voxels for c in curves], dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def _build_run(tmp_path: Path, tweak_threshold: bool = False):
    """Two models, BraTS test plus one hospital, with a matching published CSV."""
    rng = np.random.default_rng(7)
    sizes = {"calibration": 30, "test": 16, "ssa": 12}
    ids = {name: _ids(name[:3], n) for name, n in sizes.items()}
    alphas = [0.2]
    features: dict = {"cohorts": {}}
    _feature_frame(rng, _ids("tr", 40)).to_csv(tmp_path / "train.csv", index=False)
    features["train"] = str(tmp_path / "train.csv")
    for name in sizes:
        path = tmp_path / f"feat_{name}.csv"
        _feature_frame(rng, ids[name]).sample(frac=1, random_state=3).to_csv(path, index=False)
        if name == "calibration":
            features["calibration"] = str(path)
        else:
            features["cohorts"][name] = str(path)

    models: dict = {}
    published = []
    for model in ["m1", "m2"]:
        curves = {
            name: {
                r: _random_curves(rng, ids[name], r, miss=2.0 if name == "ssa" else 0.6)
                for r in REGIONS
            }
            for name in sizes
        }
        paths = {}
        for name in sizes:
            paths[name] = str(tmp_path / model / f"{name}.npz")
            _write_npz(Path(paths[name]), curves[name])
        models[model] = {
            "calibration": paths["calibration"],
            "cohorts": {n: paths[n] for n in ["test", "ssa"]},
        }
        for cohort in ["test", "ssa"]:
            for region in REGIONS:
                fit = fit_threshold_crc(
                    curves["calibration"][region], alphas[0], empty=EMPTY[region]
                )
                assert fit.threshold is not None
                i = list(GRID).index(fit.threshold)
                quality = mask_quality(curves[cohort][region], fit.threshold)
                published.append(
                    {
                        "model": model,
                        "cohort": cohort,
                        "region": region,
                        "alpha": alphas[0],
                        "guarantee": "crc",
                        "grid": "extended",
                        "threshold": fit.threshold,
                        "verdict": "VIOLATED" if cohort == "ssa" else "holds",
                        "mean_miss_rate": float(
                            np.mean([c.miss_rate()[i] for c in curves[cohort][region]])
                        ),
                        "volume_ratio_median": float(np.median(quality["volume_ratio"])),
                        "dice_median": float(np.median(quality["dice"])),
                    }
                )
    if tweak_threshold:
        published[3]["threshold"] += 1e-3
    pd.DataFrame(published).to_csv(tmp_path / "published.csv", index=False)
    labelled = pd.DataFrame(published)[["model", "cohort", "region", "alpha"]]
    labelled = labelled.assign(
        method="crc", restorable=True, k_needed=5.0, dice_median=0.5, volume_ratio_median=2.0
    )
    labelled.to_csv(tmp_path / "k_needed.csv", index=False)
    return OmegaConf.create(
        {
            "out_dir": str(tmp_path / "out"),
            "overwrite": False,
            "alphas": alphas,
            "regions": REGIONS,
            "empty": EMPTY,
            "main_regions": ["WT", "TC"],
            "n_boot": 50,
            "seed": 42,
            "ci_level": 0.95,
            "fold_seeds": [42, 43],
            "n_folds": 5,
            "ridge_c": 1.0,
            "n_components": 5,
            "out_thresholds": {"point": 0.5, "low": 0.1, "high": 0.9},
            "log_offset_cm3": 0.5,
            "reference_cohort": "test",
            "hospitals": ["ssa"],
            "control_name": "control",
            "paediatric_cohort": "ped",
            "paediatric_region": "TC",
            "repair_min_share": 0.9,
            "substitute_min_fraction": 0.8,
            "features": features,
            "models": models,
            "published": [str(tmp_path / "published.csv")],
            "posthoc": {
                "enabled": True,
                "n_boot": 20,
                "descriptions": ["IMG", "BOTH"],
                "ridge_cs": [0.1],
                "caps": [None, 10.0],
                "shuffle_seeds": [0],
                "shuffled": [{"description": "OUT", "ridge_c": 1.0, "cap": None}],
                "factors": [1.0, 0.5],
                "labelled": str(tmp_path / "k_needed.csv"),
                "labelled_factor": 0.5,
            },
        }
    )


def test_run_end_to_end_and_refuses_to_overwrite(tmp_path: Path) -> None:
    cfg = _build_run(tmp_path)
    paths = us.run(cfg)
    assert [p.name for p in paths] == [
        "cells.csv",
        "ratios.csv",
        "posthoc_variants.csv",
        "posthoc_margin.csv",
        "posthoc_margin_vs_labelled.csv",
        "summary.json",
    ]
    cells = pd.read_csv(tmp_path / "out" / "cells.csv")
    # 2 descriptions x 2 models x (1 hospital + control) x 3 regions x 1 alpha
    assert len(cells) == 24
    assert set(cells["cohort"]) == {"ssa", "control"}
    assert (cells.loc[cells["cohort"] == "control", "published_verdict"] == "holds").all()
    assert cells["share_with_threshold"].between(0, 1).all()
    ratios = pd.read_csv(tmp_path / "out" / "ratios.csv")
    assert len(ratios) == 6  # IMG: "all" x 2 cohorts; OUT: 2 models x 2 cohorts
    assert set(ratios.loc[ratios["description"] == "IMG", "model"]) == {"all"}
    assert ratios["auroc_mean"].between(0, 1).all()
    assert ratios["ess_median"].between(1, 30).all()
    text = (tmp_path / "out" / "summary.json").read_text()
    summary = json.loads(text)
    assert summary["n_cells_checked_equal_weights"] == 12  # 2 x 2 x 3 x 1
    assert summary["label"] == "exploratory"
    assert list(summary) == sorted(summary)
    assert summary["descriptions"]["IMG"]["n_violated_published"] == {"ped_tc": 0, "other": 4}

    # Post hoc: 2 x 1 x 2 settings + 1 shuffled; 2 factors x 2 models x 2 cohorts x 3 regions.
    variants = pd.read_csv(tmp_path / "out" / "posthoc_variants.csv")
    assert len(variants) == 5 and variants["shuffle_seed"].notna().sum() == 1
    margin = pd.read_csv(tmp_path / "out" / "posthoc_margin.csv")
    assert len(margin) == 24
    same = margin[margin["factor"] == 1.0]  # factor 1 is the published threshold itself
    np.testing.assert_allclose(same["mean_miss_rate"], same["published_mean_miss_rate"])
    np.testing.assert_allclose(same["dice_median"], same["frozen_dice_median"])
    assert not same["repaired"].any() or (same["mean_miss_rate"] <= same["alpha"]).any()
    half = margin[margin["factor"] == 0.5]
    keys = ["model", "cohort", "region", "alpha"]
    both = same.merge(half, on=keys, suffixes=("", "_half"))
    assert (both["mean_miss_rate_half"] <= both["mean_miss_rate"]).all()  # stricter misses less

    beside = summary["posthoc_margin_vs_labelled"]
    assert beside["n_cells_restored_with_labels"] == 4  # 2 models x 1 hospital x WT, TC

    with pytest.raises(FileExistsError):
        us.run(cfg)
    first = (tmp_path / "out" / "cells.csv").read_text()
    cfg.overwrite = True
    us.run(cfg)
    assert (tmp_path / "out" / "cells.csv").read_text() == first


def test_altered_published_threshold_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="differs from published"):
        us.run(_build_run(tmp_path, tweak_threshold=True))
    assert not (tmp_path / "out" / "cells.csv").exists()
