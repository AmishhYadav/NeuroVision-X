"""Tests for scripts/two_diameters.py: synthetic masks and tables with answers worked by hand."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from tests.script_loader import load_script

mod = load_script("two_diameters")

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "analysis" / "two_diameters.yaml"
SHAPE = (24, 24, 14)


def _config(**overrides: object) -> DictConfig:
    cfg = OmegaConf.load(CONFIG)
    for key, value in overrides.items():
        cfg[key] = value  # assignment replaces a whole block instead of merging into it
    return cfg


# ---------------------------------------------------------------------------
# 1. Stage "measure"
# ---------------------------------------------------------------------------


def _cross(first_row: int, last_row: int) -> np.ndarray:
    """A plus sign of enhancing tumour on 6 slices: an arm along axis 0 and 11 voxels along 1."""
    classes = np.zeros(SHAPE, dtype=np.uint8)
    classes[first_row : last_row + 1, 12, 3:9] = 3
    classes[12, 7:18, 3:9] = 3
    return classes


def _fake_cohort(tmp_path: Path) -> DictConfig:
    """Two cases. caseA: model draws a shorter arm. caseB: model draws nothing."""
    reference = _cross(4, 20)  # 17 + 11 - 1 = 27 voxels a slice, 162 in all
    models = {"caseA": _cross(6, 18), "caseB": np.zeros(SHAPE, dtype=np.uint8)}  # 138 voxels
    data_dir, eval_dir = tmp_path / "data", tmp_path / "eval"
    (eval_dir / "logits").mkdir(parents=True)
    for case_id, model in models.items():
        (data_dir / case_id).mkdir(parents=True)
        np.save(data_dir / case_id / "label.npy", reference)
        meta = {"affine": np.diag([-1.0, -1.0, 1.0, 1.0]).tolist(), "spacing": [1, 1, 1]}
        (data_dir / case_id / "meta.json").write_text(json.dumps(meta))
        # Class 3 lies in all three regions, so the three channels are the same.
        logits = np.where(model == 3, 8.0, -8.0).astype(np.float16)
        np.save(eval_dir / "logits" / f"{case_id}.npy", np.stack([logits] * 3))
    dice = [2 * 138 / (138 + 162), 0.0]
    pd.DataFrame(
        {"case_id": list(models), "dice_ET": dice, "dice_TC": dice, "dice_WT": dice}
    ).to_csv(eval_dir / "per_case_metrics.csv", index=False)
    volumes = pd.DataFrame({"case_id": list(models)})
    for region in ("ET", "WT"):
        volumes[f"vol_pred_{region}_ml"] = [0.138, 0.0]
        volumes[f"vol_ref_{region}_ml"] = [0.162, 0.162]
    volumes.to_csv(tmp_path / "neurovision_test.csv", index=False)
    return _config(
        stage="measure",
        out_dir=str(tmp_path / "out"),
        cohorts={"test": str(data_dir)},
        models={"neurovision": {"test": str(eval_dir)}},
        volume_table=str(tmp_path / "{model}_{cohort}.csv"),
        masks_for_recount={"model": "neurovision", "cohorts": ["test"], "cases": 1},
    )


def test_measure_rows_masks_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _fake_cohort(tmp_path)
    mod.run(cfg)
    out = tmp_path / "out"
    keys = ["case_id", "region"]
    reference = pd.read_csv(out / "measured" / "reference" / "test.csv").set_index(keys)
    model = pd.read_csv(out / "measured" / "neurovision" / "test.csv").set_index(keys)

    row = reference.loc[("caseA", "ET")]
    assert (row["long_mm"], row["perpendicular_mm"], row["product_mm2"]) == (17, 11, 187)
    assert (row["slice_index"], row["first_to_last_mm"], row["spd_mm2"]) == (3, 5, 187)
    assert bool(row["measurable"]) and row["n_measurable"] == 1
    assert row["long_ends"] == "4 12 3;20 12 3"
    assert row["perpendicular_ends"] == "12 7 3;12 17 3"
    row = model.loc[("caseA", "WT")]
    assert (row["long_mm"], row["perpendicular_mm"], row["spd_mm2"]) == (13, 11, 143)

    empty = model.loc[("caseB", "ET")]
    assert (empty["long_mm"], empty["perpendicular_mm"], empty["spd_mm2"]) == (0, 0, 0)
    assert empty["slice_index"] == -1 and not empty["measurable"]
    assert pd.isna(empty["long_ends"])  # written as an empty string

    masks = sorted(p.name for p in (out / "masks" / "neurovision" / "test").iterdir())
    assert masks == ["caseA.npz"]
    saved = np.load(out / "masks" / "neurovision" / "test" / "caseA.npz")["classes"]
    assert saved.dtype == np.uint8
    np.testing.assert_array_equal(saved, _cross(6, 18))

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a finished table must not be measured again")

    monkeypatch.setattr(mod, "_replayed_mask", refuse)
    monkeypatch.setattr(mod, "_load_case", refuse)
    mod.run(cfg)


def test_measuring_with_lines_that_stay_inside_says_what_the_other_rule_did(tmp_path: Path) -> None:
    cfg = _fake_cohort(tmp_path)
    cfg.stay_inside = True
    mod.run(cfg)
    keys = ["case_id", "region"]
    model = pd.read_csv(tmp_path / "out/measured/neurovision/test.csv").set_index(keys)
    assert not model.loc[("caseA", "ET"), "ends_leave"]  # both arms of a cross lie in the cross
    assert pd.isna(model.loc[("caseB", "ET"), "ends_leave"])  # nothing drawn, no pair

    # Two pieces side by side on most slices: the longest line jumps the gap of five voxels.
    classes = np.zeros(SHAPE, dtype=np.uint8)
    classes[2:9, 4:16, 3:9] = 3
    classes[14:21, 4:16, 3:9] = 3
    classes[2:21, 9, 2] = 1  # joined by a bridge of the core one slice lower
    row = mod._rows("c", classes, (1.0, 1.0, 1.0), ["ET"], stay_inside=True)[0]
    assert row["ends_leave"] is True
    assert (
        row["long_mm"] < mod._rows("c", classes, (1, 1, 1), ["ET"], stay_inside=False)[0]["long_mm"]
    )


def test_measure_refuses_a_wrong_dice(tmp_path: Path) -> None:
    cfg = _fake_cohort(tmp_path)
    path = tmp_path / "eval" / "per_case_metrics.csv"
    metrics = pd.read_csv(path)
    metrics.loc[0, "dice_TC"] = 0.5
    metrics.to_csv(path, index=False)
    with pytest.raises(ValueError, match="neurovision test caseA: replayed Dice of TC"):
        mod.run(cfg)
    assert not (tmp_path / "out" / "measured" / "neurovision" / "test.csv").exists()


def test_measure_refuses_a_wrong_volume(tmp_path: Path) -> None:
    cfg = _fake_cohort(tmp_path)
    path = tmp_path / "neurovision_test.csv"
    volumes = pd.read_csv(path)
    volumes.loc[0, "vol_pred_WT_ml"] = 0.139  # one voxel more than the mask
    volumes.to_csv(path, index=False)
    with pytest.raises(ValueError, match="neurovision test caseA: the replayed WT has 138"):
        mod.run(cfg)


def test_measure_refuses_slices_that_are_not_axial(tmp_path: Path) -> None:
    cfg = _fake_cohort(tmp_path)
    meta = {"affine": np.eye(4)[[0, 2, 1, 3]].tolist(), "spacing": [1, 1, 1]}
    (tmp_path / "data" / "caseA" / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="foot-to-head"):
        mod.run(cfg)


# ---------------------------------------------------------------------------
# 2. Ranges by hand
# ---------------------------------------------------------------------------


def test_nineteen_errors_give_the_smallest_and_the_largest() -> None:
    errors = np.array([3, -7, 0, 1, 2, -1, -2, 9, 4, -4, 5, -5, 6, -6, 7, 8, -3, 0, 1], float)
    pred = np.full(19, 30.0)
    fit = mod.fit_widest({"a": (pred, pred + errors)}, [["a"]], 0.9, "mm")
    assert (fit.q_lo, fit.q_hi, fit.n) == (-7.0, 9.0, 19)


def test_proportional_scale_and_its_inverse() -> None:
    assert mod.to_scale(np.array([9.0]), "proportional")[0] == pytest.approx(np.log(10.0))
    lower, upper = mod.ranges(np.array([9.0]), -np.log(2.0), np.log(2.0), "proportional")
    assert lower[0] == pytest.approx(4.0)  # (9 + 1) / 2 - 1
    assert upper[0] == pytest.approx(19.0)  # (9 + 1) * 2 - 1


def test_lower_end_is_cut_at_zero() -> None:
    lower, upper = mod.ranges(np.array([2.0]), -5.0, 3.0, "mm")
    assert (lower[0], upper[0]) == (0.0, 5.0)
    lower, upper = mod.ranges(np.array([2.0]), -np.inf, np.inf, "proportional")
    assert (lower[0], upper[0]) == (0.0, np.inf)


def test_misses_are_counted_by_side() -> None:
    pred = np.full(5, 20.0)
    ref = np.array([1.0, 14.0, 20.0, 26.0, 40.0])  # the range is 15 to 26
    above, below, width = mod.score(pred, ref, -5.0, 6.0, "mm")
    assert above.tolist() == [False, False, False, False, True]  # 26 is on the end: inside
    assert below.tolist() == [True, True, False, False, False]
    assert width.tolist() == [11.0] * 5


# ---------------------------------------------------------------------------
# 3. The choice of scale
# ---------------------------------------------------------------------------


def _sizes(seed: int) -> tuple[np.random.Generator, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng, np.exp(rng.uniform(np.log(10), np.log(200), 200))


def test_errors_that_grow_with_size_choose_proportional() -> None:
    rng, pred = _sizes(0)
    ref = pred * np.exp(rng.normal(0, 0.2, pred.size))
    choice = mod.choose_scale({d: (pred, ref) for d in mod.DIAMETERS}, 0.9, 200, 42)
    assert (choice["scale"], choice["fell_back"]) == ("proportional", False)
    long = choice["numbers"]["proportional"]["long"]
    assert long["mean_coverage"] >= 0.9 - 2 * long["mcse"]


def test_constant_errors_choose_mm() -> None:
    rng, pred = _sizes(1)
    ref = pred + rng.uniform(-3, 3, pred.size)
    choice = mod.choose_scale({d: (pred, ref) for d in mod.DIAMETERS}, 0.9, 200, 42)
    assert (choice["scale"], choice["fell_back"]) == ("mm", False)
    numbers = choice["numbers"]
    assert numbers["mm"]["long"]["mean_median_width_mm"] < 6.0
    assert numbers["proportional"]["long"]["mean_median_width_mm"] > 6.0


def test_nothing_qualifies_falls_back_to_mm(monkeypatch: pytest.MonkeyPatch) -> None:
    # A range of zero width covers almost nothing, whatever the scale.
    monkeypatch.setattr(mod, "ratio_quantiles", lambda errors, level: (np.zeros(len(errors)),) * 2)
    rng, pred = _sizes(2)
    ref = pred * np.exp(rng.normal(0, 0.2, pred.size))
    choice = mod.choose_scale({d: (pred, ref) for d in mod.DIAMETERS}, 0.9, 20, 42)
    assert (choice["scale"], choice["fell_back"]) == ("mm", True)


# ---------------------------------------------------------------------------
# 4. The three fits
# ---------------------------------------------------------------------------


def _patients(errors: dict[str, tuple[float, float]]) -> dict[str, tuple]:
    """19 patients per cohort, errors spread from the first to the second value."""
    pred = np.full(19, 30.0)
    return {c: (pred, pred + np.linspace(lo, hi, 19)) for c, (lo, hi) in errors.items()}


def test_fits_take_the_widest_side_and_in_fit_rows_carry_no_counts() -> None:
    patients = _patients(
        {
            "val": (-1, 2),
            "test": (-5, 5),
            "ssa": (-2, 1),
            "ped": (20, 30),
            "lockbox_ssa35": (-1, 4),
            "lockbox_ucsf": (-3, 1),
        }
    )
    rows = pd.DataFrame(mod.coverage_rows(patients, _config(), 0.9, "mm"))
    rows = rows.set_index(["fit", "cohort"])

    def sides(fit: str, cohort: str) -> tuple[float, float, int]:
        row = rows.loc[(fit, cohort)]
        return row["q_lo"], row["q_hi"], row["n_fit"]

    assert sides("F1", "test") == (-1, 2, 19)
    assert sides("F2", "ssa") == (-3, 2, 38)  # brats and ucsf
    assert sides("F2", "test") == (-3, 4, 57)  # africa (pooled, 38) and ucsf
    assert sides("F3", "test") == (-3, 4, 76)  # all three sources
    assert ("F2", "val") not in rows.index

    in_fit = rows[rows["verdict"] == "in fit"]
    assert sorted(in_fit.loc["F1"].index) == ["val"]
    assert sorted(in_fit.loc["F3"].index) == ["lockbox_ssa35", "lockbox_ucsf", "ssa", "val"]
    counts = ["n_missed", "miss_share", "cp_lo", "cp_hi", "n_ref_above", "n_ref_below"]
    assert in_fit[counts].isna().all().all()

    ped = rows.loc[("F1", "ped")]
    assert (ped["n_missed"], ped["n_ref_above"], ped["n_ref_below"]) == (19, 19, 0)
    assert (ped["verdict"], ped["median_width_mm"]) == ("VIOLATED", 3.0)


def test_a_target_inside_its_own_source_raises() -> None:
    cfg = _config(leave_one_out={"ssa": ["africa"]})
    patients = _patients(
        {"val": (-1, 1), "ssa": (-1, 1), "lockbox_ssa35": (-1, 1), "lockbox_ucsf": (-1, 1)}
    )
    with pytest.raises(ValueError, match="ssa is a member"):
        mod.coverage_rows(patients, cfg, 0.9, "mm")


# ---------------------------------------------------------------------------
# 5 and 6. Product against volume, agreement
# ---------------------------------------------------------------------------


def test_product_against_volume_by_hand() -> None:
    # patient 3 has an empty prediction; 5 and 6 sit exactly on a cut-off somewhere
    spd_model = np.array([130.0, 70.0, 0.0, 135.0, 125.0, 80.0])
    vol_model = np.array([10.0, 14.0, 0.0, 10.0, 15.0, 10.0 / 1.4])
    row = mod.product_volume_row(
        spd_model, np.full(6, 100.0), vol_model, np.full(6, 10.0), 1.25, 1.40
    )
    assert (row["n"], row["product_off"], row["volume_off"]) == (6, 4, 2)
    assert row["product_share"] == pytest.approx(4 / 6)
    assert row["product_ci_lo"] < 4 / 6 < row["product_ci_hi"]
    assert (row["only_product"], row["only_volume"]) == (3, 1)
    assert row["mcnemar_p"] == pytest.approx(0.625)  # 2 * (1 + 4) / 16
    assert (row["product_high"], row["product_low"]) == (2, 2)
    assert (row["volume_high"], row["volume_low"]) == (1, 1)


def test_agreement_by_hand() -> None:
    # Reference long diameter 20 mm: "elsewhere" means midpoints more than 10 mm apart.
    ends = "0 0 5;0 20 5"
    pair = pd.DataFrame(
        {
            "measurable_model": [True, True, True, True, False],
            "measurable_ref": [True, True, True, False, False],
            "long_mm_model": [22.0, 14.0, 20.0, 15.0, 0.0],
            "long_mm_ref": [20.0, 20.0, 20.0, 0.0, 0.0],
            "perpendicular_mm_model": [13.0, 13.0, 16.0, 11.0, 0.0],
            "perpendicular_mm_ref": [12.0, 12.0, 12.0, 0.0, 0.0],
            "long_ends_model": [ends, "10 0 5;10 20 5", "0 0 16;0 20 16", ends, np.nan],
            "long_ends_ref": [ends, ends, ends, np.nan, np.nan],
        }
    )
    row = mod.agreement_row(pair, 5.0)
    assert (row["n"], row["both"], row["model_only"], row["reference_only"]) == (5, 3, 1, 0)
    assert (row["neither"], row["agree_share"]) == (1, 0.8)
    assert row["agree_ci_lo"] < 0.8 < row["agree_ci_hi"]
    assert row["long_median_abs_error_mm"] == 2.0  # errors +2, -6, 0
    assert row["long_p90_abs_error_mm"] == pytest.approx(5.2)
    assert row["long_median_error_mm"] == 0.0
    assert row["long_share_within_5mm"] == pytest.approx(2 / 3)
    assert row["perpendicular_median_error_mm"] == 1.0  # errors 1, 1, 4
    assert row["perpendicular_p90_abs_error_mm"] == pytest.approx(3.4)
    assert row["perpendicular_share_within_5mm"] == 1.0
    assert row["elsewhere"] == 1  # midpoints 0, 10 (not more than 10) and 11 mm apart


# ---------------------------------------------------------------------------
# 7. A whole read stage: decisions, expectations, strict JSON, overwrite
# ---------------------------------------------------------------------------


def _fake_run(
    tmp_path: Path,
    n: int,
    shift: dict[str, float],
    unmeasurable_on_test: int,
    product_off_on_test: int,
) -> DictConfig:
    """Writes measured and volume tables: reference = model + (-1, 0 or 1) + the cohort's shift."""
    cfg = _config(
        stage="read",
        out_dir=str(tmp_path / "out"),
        n_resplits=20,
        volume_table=str(tmp_path / "{model}_{cohort}.csv"),
    )
    size = np.linspace(20, 40, n)
    noise = np.resize([-1.0, 0.0, 1.0], n)
    cases = [f"case{i:03d}" for i in range(n)]
    for cohort in cfg.cohorts:
        for source in ["reference", *cfg.models]:
            is_reference = source == "reference"
            long = size + (noise + shift.get(cohort, 0.0) if is_reference else 0.0)
            spd = np.full(n, 100.0)
            measurable = np.ones(n, dtype=bool)
            if cohort == "test" and is_reference:
                measurable[:unmeasurable_on_test] = False
            if cohort == "test" and not is_reference:
                spd[n - product_off_on_test :] = 200.0
            table = pd.concat(
                pd.DataFrame(
                    {
                        "case_id": cases,
                        "region": region,
                        "long_mm": long,
                        "perpendicular_mm": long - 5,
                        "measurable": measurable,
                        "spd_mm2": spd,
                        "long_ends": "0 0 0;0 20 0",
                    }
                )
                for region in cfg.regions
            )
            folder = tmp_path / "out" / "measured" / source
            folder.mkdir(parents=True, exist_ok=True)
            table.to_csv(folder / f"{cohort}.csv", index=False)
        for model in cfg.models:
            volumes = pd.DataFrame({"case_id": cases, "vol_pred_ET_ml": 1.0, "vol_ref_ET_ml": 1.0})
            volumes.to_csv(tmp_path / f"{model}_{cohort}.csv", index=False)
    return cfg


def _strict_json(path: Path) -> dict:
    def refuse(token: str) -> None:
        raise ValueError(f"not strict JSON: {token}")

    return json.loads(path.read_text(), parse_constant=refuse)


def test_decisions_and_expectations_under_shift(tmp_path: Path) -> None:
    shift = {"ssa": 8.0, "ped": 8.0, "lockbox_ssa35": 8.0}
    cfg = _fake_run(tmp_path, 40, shift, unmeasurable_on_test=3, product_off_on_test=2)
    mod.run(cfg)
    summary = _strict_json(tmp_path / "out" / "summary.json")

    assert summary["decision"]["show_pair"]["met"] is False
    assert summary["decision"]["show_pair"]["value"]["long"]["ssa"] == 8.0
    assert summary["decision"]["print_range"]["met"] is False
    assert summary["decision"]["print_range"]["value"]["long"]["ssa"] == "VIOLATED"
    met = [e["met"] for e in summary["expectations"]]
    assert met == [False, False, True, True, True]
    assert summary["expectations"][0]["value"] == pytest.approx(37 / 40)
    # 3 models x 2 diameters x (ssa, ped, lockbox_ssa35 under F1; ped is rescued under F2)
    assert summary["expectations"][3]["value"] == {"F1": 18, "F2": 12}
    assert summary["expectations"][4]["value"]["nnunet_gatea"] == {
        "product_off": 2,
        "volume_off": 0,
    }
    assert summary["label"] == "exploratory"
    assert len(summary["inputs_sha256"]) == 6 * 4 + 6 * 3  # measured and volume tables

    out = tmp_path / "out"
    coverage = pd.read_csv(out / "coverage.csv")
    assert coverage.loc[coverage["chosen"], "scale"].unique() == [summary["scale_choice"]["scale"]]
    per_case = pd.read_csv(out / "per_case.csv")
    assert list(per_case.columns[:2]) == ["source", "cohort"]
    assert len(per_case) == 4 * 6 * 2 * 40


def test_both_rules_side_by_side(tmp_path: Path) -> None:
    cfg = _fake_run(tmp_path, 40, {}, unmeasurable_on_test=0, product_off_on_test=0)
    mod.run(cfg)
    other = tmp_path / "ends"
    (tmp_path / "out").rename(other)

    cfg = _fake_run(tmp_path, 40, {"ssa": 1.0}, unmeasurable_on_test=0, product_off_on_test=0)
    cfg.stay_inside, cfg.compare_with = True, str(other)
    leaving = {"reference": 7, "neurovision": 10}  # of 40 patients on BraTS test
    for path in (tmp_path / "out/measured").glob("*/*.csv"):
        table = pd.read_csv(path)
        k = leaving.get(path.parent.name, 0) if path.stem == "test" else 0
        table["ends_leave"] = table["case_id"].str[4:].astype(int) < k
        table.to_csv(path, index=False)
    mod.run(cfg)

    rules = pd.read_csv(tmp_path / "out" / "rules.csv").set_index(["model", "cohort", "region"])
    assert len(rules) == 3 * 6 * 2
    test, ssa = rules.loc[("neurovision", "test", "ET")], rules.loc[("neurovision", "ssa", "ET")]
    assert (test["model_n"], test["model_leave"], test["reference_leave"]) == (40, 10, 7)
    assert test["reference_leave_share"] == pytest.approx(7 / 40)
    # Errors -1, 0, 1 become 0, 1, 2 in SSA: the median absolute error stays 1.
    assert (ssa["long_ends_mm"], ssa["long_inside_mm"]) == (1.0, 1.0)
    summary = _strict_json(tmp_path / "out" / "summary.json")
    assert summary["stay_inside"] is True
    assert [(e["number"], e["met"]) for e in summary["expectations"]] == [
        (8, True),
        (9, False),  # the reference has 7 of 40, less than one in five
        (10, True),
    ]
    assert len(summary["part_1_statements_under_this_rule"]) == 5
    assert _strict_json(tmp_path / "out" / "fits.json")["stay_inside"] is True


def test_decisions_without_shift_infinite_quantiles_and_overwrite(tmp_path: Path) -> None:
    # 12 patients are too few for a two-sided 90% range, so the quantiles are infinite.
    cfg = _fake_run(tmp_path, 12, {}, unmeasurable_on_test=0, product_off_on_test=0)
    mod.run(cfg)
    summary = _strict_json(tmp_path / "out" / "summary.json")

    assert summary["decision"]["show_pair"]["met"] is True
    assert summary["decision"]["print_range"]["met"] is True
    assert [e["met"] for e in summary["expectations"]] == [True, True, False, False, False]
    assert summary["scale_choice"]["numbers"]["mm"]["long"]["mean_median_width_mm"] == "inf"
    fit = _strict_json(tmp_path / "out" / "fits.json")["fits"]["ET"]["long"]["0.9"]
    assert (fit["q_lo"], fit["q_hi"], fit["n"]) == ("-inf", "inf", 48)

    with pytest.raises(ValueError, match="overwrite"):
        mod.run(cfg)
    cfg.overwrite = True
    mod.run(cfg)


# ---------------------------------------------------------------------------
# 8. The same patient, another image (Amendment 1)
# ---------------------------------------------------------------------------


def _bar(length: int, slices: int) -> np.ndarray:
    """`length` x 12 voxels of enhancing tumour on `slices` slices."""
    classes = np.zeros((40, 24, 14), dtype=np.uint8)
    classes[2 : 2 + length, 6:18, 2 : 2 + slices] = 3
    return classes


def _fake_shard(folder: Path, masks: dict[str, np.ndarray], dice: float = 0.9) -> None:
    (folder / "masks").mkdir(parents=True)
    for case_id, classes in masks.items():
        np.savez_compressed(folder / "masks" / f"{case_id}.npz", shown=classes, raw=classes)
    table = pd.DataFrame({"case_id": list(masks)})
    table.assign(dice_ET=dice, dice_TC=dice, dice_WT=dice).to_csv(
        folder / "per_case.csv", index=False
    )


def test_a_changed_image_counts_as_growth_by_hand(tmp_path: Path) -> None:
    cfg = _config(stage="images", out_dir=str(tmp_path / "out"))
    cfg.image_change.dir, cfg.image_change.published = str(tmp_path / "new"), str(tmp_path / "old")
    small = np.zeros((40, 24, 14), dtype=np.uint8)
    small[2:6, 2:6, 2:9] = 3  # never measurable, so never counted
    clean = {"a": _bar(16, 6), "b": _bar(16, 6), "c": _bar(16, 6), "d": small}
    conditions = {
        "none/level0": clean,
        # Twice the slices: the volume doubles, the diameters stay. One patient grows in the slice.
        "thick_slice/level4": {
            "a": _bar(16, 12),
            "b": _bar(16, 12),
            "c": _bar(34, 6),
            "d": _bar(30, 12),
        },
        "rician/level4": clean,
        "bias/level4": {**clean, "a": np.zeros_like(small)},  # the lesion is gone: no growth
    }
    for name, masks in conditions.items():
        _fake_shard(tmp_path / "new" / name, masks)
        _fake_shard(tmp_path / "old" / name, masks, dice=0.902)
    mod.run(cfg)
    table = pd.read_csv(tmp_path / "out" / "image_change.csv").set_index("kind")
    thick = table.loc["thick_slice"]
    assert (thick["n"], thick["product_moved"], thick["volume_moved"]) == (3, 1, 3)
    assert (thick["only_product"], thick["only_volume"], thick["lesion_lost"]) == (0, 2, 0)
    assert thick["mcnemar_p"] == pytest.approx(0.5)  # 2 discordant pairs, both on one side
    assert thick["product_ratio_median"] == 1.0 and thick["volume_ratio_median"] == 2.0
    bias = table.loc["bias"]
    assert (bias["product_moved"], bias["volume_moved"], bias["lesion_lost"]) == (0, 0, 1)
    summary = _strict_json(tmp_path / "out" / "image_change.json")
    assert [e["met"] for e in summary["expectations"]] == [True, True]
    assert summary["to_name_in_the_tool"] == {
        "product": ["thick_slice"],
        "volume": ["thick_slice"],
    }


def test_a_changed_image_run_must_match_the_published_dice(tmp_path: Path) -> None:
    masks = {"a": _bar(16, 6)}
    _fake_shard(tmp_path / "new", masks)
    _fake_shard(tmp_path / "old", masks, dice=0.904)
    with pytest.raises(ValueError, match="away from the published run"):
        mod._measure_condition(tmp_path / "new", tmp_path / "old", 0.003)
