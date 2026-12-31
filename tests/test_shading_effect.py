"""Tests for scripts/shading_effect.py: hand-computed cases, and runs on a fake cohort."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from neurovision.uncertainty.conformal import CaseLossCurve
from tests.script_loader import load_script

mod = load_script("shading_effect")
conformal = load_script("conformal")

GRID = (0.05, 0.1, 0.5, 0.9)
IDS = [f"S{i}" for i in range(10)]
MODELS = ("neurovision", "nnunet_gatea")
COHORTS = ("ssa", "ped", "lockbox_ssa35", "ucsf")
REGIONS = ("WT", "TC", "ET")
CUTS = {"WT": (0.5, 0.6), "TC": (0.5, 0.6)}  # (refuse below, caution below)


def _curve(case_id: str, region: str, missed: int) -> CaseLossCurve:
    """A reference of 100 voxels of which `missed` are missed at every threshold."""
    return CaseLossCurve(case_id, region, 100, GRID, (missed,) * 4, (100,) * 4)


def _write(
    folder: Path,
    dice: list[float],
    predicted: list[float],
    missed: int,
    repaired: bool | None,
) -> None:
    """One scored condition in the real file formats (`repaired=None`: a published folder)."""
    folder.mkdir(parents=True)
    rows = {"case_id": IDS, "predicted_dice_WT": predicted, "predicted_dice_TC": 0.9}
    rows |= {f"dice_{r}": dice for r in REGIONS}
    pd.DataFrame(rows).to_csv(folder / "per_case.csv", index=False)
    curves = {r: [_curve(i, r, missed) for i in IDS] for r in REGIONS}
    conformal._write_curves_npz(curves, GRID, folder / "curves.npz")
    meta = {} if repaired is None else {"brightness_repaired": repaired}
    (folder / "shard_meta.json").write_text(json.dumps(meta))


def _strength(folder: Path, conditions: dict[tuple[str, int], list[float]]) -> None:
    folder.mkdir(parents=True)
    rows = [
        {"case_id": case_id, "kind": kind, "level": level, "strength": value}
        for (kind, level), values in conditions.items()
        for case_id, value in zip(IDS, values, strict=True)
    ]
    pd.DataFrame(rows).to_csv(folder / "strength.csv", index=False)


def _cohort(root: Path) -> DictConfig:
    """Ten scans everywhere.

    Shaded and not repaired: scans 0-5 are bad (Dice 0.5) and the gate refuses scan 0, so there
    are 5 silent failures. Repaired: only scan 1 stays bad. Clean: Dice 0.9, repaired 0.899.
    Clean validation strengths are 0.1 nine times and 0.2 once, so the threshold is 0.182.
    """
    good, bad = [0.9] * 10, [0.5] * 6 + [0.9] * 4
    sure, unsure = [0.9] * 10, [0.1] + [0.9] * 9
    repaired_shaded = [0.9, 0.5] + [0.9] * 8
    clean_strength = [0.1] * 9 + [0.2]
    shaded_strength = [0.5] * 10
    level2_strength = [0.3] * 4 + [0.15] * 6

    scored = root / "scored"
    for run, is_repaired, clean, shaded in (
        ("val_as_is", False, good, bad),
        ("val_repaired", True, [0.899] * 10, repaired_shaded),
    ):
        _write(scored / run / "neurovision/none/level0", clean, sure, 0, is_repaired)
        pred = sure if is_repaired else unsure
        _write(scored / run / "neurovision/bias/level4", shaded, pred, 0, is_repaired)
    for model in MODELS:
        published, ours = root / "published" / model, scored / "test_repaired" / model
        _write(published / "none/level0", good, sure, 0, None)
        _write(ours / "none/level0", [0.899] * 10, sure, 0, True)
        for level in (2, 3, 4) if model == "neurovision" else (4,):
            _write(published / f"bias/level{level}", bad, unsure, 50, None)
            _write(ours / f"bias/level{level}", repaired_shaded, sure, 0, True)
    # The model trained with such faults: scans 0-1 are bad at level 2, 0-2 at levels 3 and 4.
    trained = "neurovision_heavy_aug"
    pd.DataFrame({"case_id": IDS} | {f"dice_{r}": good for r in REGIONS}).to_csv(
        root / "trained.csv", index=False
    )
    for level, n_bad in ((2, 2), (3, 3), (4, 3)):
        dice = [0.5] * n_bad + [0.9] * (10 - n_bad)
        _write(scored / f"test_trained/{trained}/bias/level{level}", dice, sure, 15, False)
    for cohort in COHORTS:
        folder = scored / f"{cohort}_repaired/neurovision/none/level0"
        _write(folder, [0.81] * 10, sure, 0, True)

    fields = root / "fields"
    _strength(fields / "val", {("none", 0): clean_strength, ("bias", 4): shaded_strength})
    _strength(
        fields / "test",
        {
            ("none", 0): clean_strength,
            ("bias", 2): level2_strength,
            ("bias", 3): shaded_strength,
            ("bias", 4): shaded_strength,
        },
    )
    for cohort in COHORTS:
        _strength(fields / cohort, {("none", 0): [0.3] * 3 + [0.1] * 7})

    gate_names = {c: c for c in COHORTS} | {"ucsf": "lockbox_ucsf"}
    predicted = []
    for cohort in COHORTS:
        metrics = {"case_id": IDS} | {f"dice_{r}": 0.8 for r in REGIONS}
        pd.DataFrame(metrics).to_csv(root / f"{cohort}.csv", index=False)
        predicted += [
            {
                "cohort": gate_names[cohort],
                "case_id": i,
                "predicted_dice_WT": 0.9,
                "predicted_dice_TC": 0.9,
            }
            for i in IDS
        ]
    pd.DataFrame(predicted).to_csv(root / "predicted.csv", index=False)

    fits = [
        {
            "model": m, "region": r, "alpha": a, "guarantee": g, "grid": "extended",
            "empty": "zero" if r == "ET" else "exclude", "threshold": 0.5, "feasible": True,
        }
        for m in (*MODELS, trained)
        for r in REGIONS for a in (0.05, 0.1, 0.2) for g in ("crc", "rcps")
    ]  # fmt: skip
    pd.DataFrame(fits).to_csv(root / "fits.csv", index=False)
    cells = [
        {
            "model": m, "kind": "bias", "level_index": 4, "quantity": "realised_risk",
            "region": r, "alpha": a, "method": "crc_v2", "value": 0.5, "verdict": "VIOLATED",
        }
        for m in MODELS for r in ("WT", "TC") for a in (0.05, 0.1, 0.2)
    ]  # fmt: skip
    pd.DataFrame(cells).to_csv(root / "descriptive.csv", index=False)
    gate = {
        "predicted_dice": {r: list(c) for r, c in CUTS.items()},
        "conformal_band": {"WT": [0.9, 0.95], "TC": [0.9, 0.95]},
        "ood_score": [0.1, 0.3],
        "calibration_n": 10,
        "caution_quantile": 0.1,
        "refuse_quantile": 0.02,
    }
    (root / "gate.json").write_text(json.dumps(gate))

    cfg = OmegaConf.load(mod.REPO_ROOT / "configs/analysis/shading_effect.yaml")
    cfg.merge_with(
        {
            "out_dir": str(root / "out"),
            "scored_root": str(scored),
            "fields_root": str(fields),
            "n_boot": 100,
            "published_test": {m: str(root / "published" / m) for m in MODELS},
            "cohorts": {c: {"metrics": str(root / f"{c}.csv")} for c in COHORTS},
            "predicted_dice": str(root / "predicted.csv"),
            "published_bound": str(root / "descriptive.csv"),
            "conformal_fits": {m: str(root / "fits.csv") for m in MODELS},
            "trained": {
                "clean_metrics": str(root / "trained.csv"),
                "conformal_fits": str(root / "fits.csv"),
            },
            "gate_thresholds": str(root / "gate.json"),
        }
    )
    return cfg


def _strict(text: str) -> dict:
    def refuse(token: str) -> None:
        raise AssertionError(f"the JSON file holds {token}")

    return json.loads(text, parse_constant=refuse)


def test_option_picks_rows_and_curves_per_scan() -> None:
    ids = pd.Index(["a", "b", "c", "d"], name="case_id")

    def scored(dice: list[float], missed: int) -> object:
        curves = {"WT": [_curve(i, "WT", missed + n) for n, i in enumerate(ids)]}
        return mod.Scored(pd.DataFrame({"dice_WT": dice}, index=ids), curves)

    strength = pd.Series([0.1, 0.3, 0.2, 0.9], index=ids)
    pair = mod.Pair(scored([0.1, 0.2, 0.3, 0.4], 10), scored([0.5, 0.6, 0.7, 0.8], 50), strength)
    expected = {
        "nothing": ([0.1, 0.2, 0.3, 0.4], [10, 11, 12, 13]),
        "all": ([0.5, 0.6, 0.7, 0.8], [50, 51, 52, 53]),
        # 0.2 is not above the threshold of 0.2
        "flagged": ([0.1, 0.6, 0.3, 0.8], [10, 51, 12, 53]),
    }
    for option, (dice, missed) in expected.items():
        got = mod.option_scored(option, pair, 0.2)
        assert got.table.index.tolist() == ["a", "b", "c", "d"]
        assert got.table["dice_WT"].tolist() == dice
        assert [c.fn_voxels[0] for c in got.curves["WT"]] == missed
        assert [c.case_id for c in got.curves["WT"]] == ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="unknown option"):
        mod.option_scored("some", pair, 0.2)


def test_silent_failures_by_hand() -> None:
    table = pd.DataFrame(
        {
            # usable; core unusable and accepted; unusable but refused; cautioned and unusable;
            # exactly 0.7 is usable
            "dice_WT": [0.9, 0.9, 0.2, 0.6, 0.7],
            "dice_TC": [0.9, 0.69, 0.2, 0.9, 0.7],
            "predicted_dice_WT": [0.9, 0.9, 0.9, 0.55, 0.9],
            "predicted_dice_TC": [0.9, 0.9, 0.4, 0.9, 0.9],
        }
    )
    flags = mod.scan_flags(table, CUTS)
    assert flags["refused"].tolist() == [False, False, True, False, False]
    assert flags["unusable"].tolist() == [False, True, True, True, False]
    assert flags["silent"].tolist() == [False, True, False, True, False]


def test_choice_by_hand() -> None:
    def table(rows: list[tuple[str, bool, int, int]]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=["option", "eligible", "silent_sum", "repaired"])

    # The best option is not eligible.
    rows = [("nothing", True, 9, 0), ("flagged", True, 5, 4), ("all", False, 1, 20)]
    assert mod.choose_option(table(rows)) == "flagged"
    # Tie in silent failures: the one that repairs fewer scans.
    rows = [("nothing", True, 9, 0), ("flagged", True, 3, 30), ("all", True, 3, 20)]
    assert mod.choose_option(table(rows)) == "all"
    rows = [("nothing", True, 3, 0), ("flagged", True, 3, 4), ("all", True, 3, 20)]
    assert mod.choose_option(table(rows)) == "nothing"


def test_eligibility_bound_and_nothing_always_eligible() -> None:
    ids = pd.Index(["a", "b"], name="case_id")

    def pair(before: float, after: float) -> object:
        def scored(dice: float) -> object:
            columns = {f"dice_{r}": dice for r in REGIONS}
            columns |= {"predicted_dice_WT": 0.9, "predicted_dice_TC": 0.9}
            return mod.Scored(pd.DataFrame(columns, index=ids), {})

        return mod.Pair(scored(before), scored(after), pd.Series([1.0, 1.0], index=ids))

    for loss, eligible in ((0.005, True), (0.0051, False)):
        pairs = {mod.CLEAN: pair(0.9, 0.9 - loss), mod.BIAS4: pair(0.5, 0.9)}
        table = mod.validation_table(pairs, 0.5, CUTS, REGIONS).set_index("option")
        assert table["eligible"].tolist() == [True, eligible, eligible]
        assert table["silent_sum"].tolist() == [2, 0, 0]
        assert table["repaired"].tolist() == [0, 4, 4]
        assert table.loc["all", "diff_ET"] == pytest.approx(-loss)


def test_tool_rule_all_three_outcomes() -> None:
    fine = [-0.009, 0.0, 0.0]
    elsewhere = [-0.01, 0.02]  # falling by exactly 0.01 is not "more than 0.01"
    yes = mod.tool_rule("flagged", 35, fine, elsewhere, 0.0)
    assert yes["action"] == "use the option"
    # (a) holds, (b) or (c) does not
    assert mod.tool_rule("all", 35, [-0.01, 0, 0], elsewhere, 0)["action"].startswith("check only")
    assert mod.tool_rule("all", 0, fine, [-0.011], 0)["action"].startswith("check only")
    # (a) fails: it depends on how often the check fires
    assert mod.tool_rule("flagged", 36, fine, elsewhere, 0.8)["action"].startswith("check only")
    assert mod.tool_rule("flagged", 36, fine, elsewhere, 0.79)["action"] == "nothing changes"
    nothing = mod.tool_rule("nothing", 0, fine, elsewhere, 0.5)
    assert nothing["silent_at_most_35_at_level4"] is False
    assert nothing["action"] == "nothing changes"


def test_whole_run_on_a_fake_cohort(tmp_path: Path) -> None:
    cfg = _cohort(tmp_path)
    mod.run(cfg)
    out = tmp_path / "out"
    choice = _strict((out / "choice.json").read_text())
    assert choice["threshold"] == pytest.approx(0.1 + 0.82 * 0.1)
    # `all` and `flagged` both leave one silent failure; `flagged` repairs 1 + 10 scans, not 20.
    assert choice["chosen"] == "flagged"
    assert [r["silent_sum"] for r in choice["table"]] == [5, 1, 1]
    assert [r["repaired"] for r in choice["table"]] == [0, 11, 20]
    assert len(choice["input_sha256"]) == 6
    with pytest.raises(ValueError, match="already holds a choice"):
        mod.run(cfg)

    cfg.stage = "test"
    mod.run(cfg)
    summary = _strict((out / "summary.json").read_text())
    assert summary["choice"] == choice
    assert summary["answers"]["q1_cells"]["nothing"] == {
        "cells": 12, "violated": 12, "mean_at_or_below": 0,
    }  # fmt: skip
    assert summary["answers"]["q1_cells"]["flagged"] == {
        "cells": 12, "violated": 0, "mean_at_or_below": 12,
    }  # fmt: skip

    silent = pd.read_csv(out / "silent.csv").set_index(["level", "option"])
    assert silent.loc[(4, "nothing"), ["refused", "unusable", "silent"]].tolist() == [1, 6, 5]
    assert silent.loc[(4, "flagged"), "silent"] == 1
    # Level 2: scans 0-3 are flagged, so 1, 4 and 5 stay silent; 2 and 3 differ: p = 2 x 0.25.
    assert silent.loc[(2, "flagged"), "silent"] == 3
    assert silent.loc[(2, "flagged"), "mcnemar_p"] == pytest.approx(0.5)

    price = pd.read_csv(out / "price.csv").set_index(["cohort", "model", "region", "option"])
    assert price.loc[("test", "nnunet_gatea", "WT", "all"), "diff_mean"] == pytest.approx(-0.001)
    assert price.loc[("test", "neurovision", "WT", "flagged"), "diff_mean"] == pytest.approx(-1e-4)
    assert price.loc[("ucsf", "neurovision", "TC", "flagged"), "diff_mean"] == pytest.approx(0.003)

    check = pd.read_csv(out / "check.csv").set_index(["cohort", "level"])
    assert check.loc[("test", 2), "flagged_share"] == pytest.approx(0.4)
    assert check.loc[("test", 2), ["silent", "silent_flagged"]].tolist() == [5, 3]
    assert check.loc[("test", 4), ["flagged", "silent_flagged"]].tolist() == [10, 5]
    assert len(check) == 8

    assert summary["tool_rule"]["action"] == "use the option"
    # One silent failure of ten is not "below 10%".
    assert [e["met"] for e in summary["expectations"]] == [True, False, True, True, True]
    assert summary["expectations"][1]["value"] == pytest.approx(0.1)

    # Amendment 1. Deployed: scans 0-5 bad at every shaded level; option: scan 1 at levels 3 and 4,
    # scans 1, 4 and 5 at level 2. 15 of 100 voxels missed: above 0.05 and 0.10, not above 0.20.
    five = summary["answers"]["q5_trained"]
    counts = [[r["deployed"], r["trained"], r["option"]] for r in five["masks"]]
    assert counts == [[0, 0, 0], [6, 2, 3], [6, 3, 1], [6, 3, 1]]
    assert five["masks"][3]["p_against_deployed"] == pytest.approx(0.25)  # 3 against 0
    assert (five["cells"], five["violated"], five["mean_at_or_below"]) == (6, 4, 2)
    assert five["training_is_a_way"] is True
    assert [e["met"] for e in five["expectations"]] == [True, True, True]

    bound = pd.read_csv(out / "bound.csv")
    assert set(bound["guarantee"]) == {"crc", "rcps"}
    accuracy = pd.read_csv(out / "accuracy.csv")
    for table in (bound, silent.reset_index(), price.reset_index(), accuracy):
        assert (table["chosen"] == (table["option"] == "flagged")).all()
    with pytest.raises(ValueError, match="finished reading"):
        mod.run(cfg)


def test_reading_needs_the_choice(tmp_path: Path) -> None:
    cfg = _cohort(tmp_path)
    cfg.stage = "test"
    with pytest.raises(FileNotFoundError, match="run stage=val first"):
        mod.run(cfg)
    assert not (tmp_path / "out").exists()


def test_published_cell_that_is_not_reproduced(tmp_path: Path) -> None:
    cfg = _cohort(tmp_path)
    mod.run(cfg)
    cells = pd.read_csv(tmp_path / "descriptive.csv")
    cells.loc[3, "value"] = 0.500002
    cells.to_csv(tmp_path / "descriptive.csv", index=False)
    cfg.stage = "test"
    with pytest.raises(ValueError, match="not reproduced"):
        mod.run(cfg)
    assert not (tmp_path / "out" / "bound.csv").exists()


@pytest.mark.parametrize(("run", "claims"), [("val_as_is", True), ("val_repaired", False)])
def test_wrong_brightness_repaired(tmp_path: Path, run: str, claims: bool) -> None:
    cfg = _cohort(tmp_path)
    meta = tmp_path / "scored" / run / "neurovision/bias/level4/shard_meta.json"
    meta.write_text(json.dumps({"brightness_repaired": claims}))
    with pytest.raises(ValueError, match="brightness_repaired"):
        mod.run(cfg)


@pytest.mark.parametrize(
    ("table", "match"),
    [
        ("scored/val_repaired/neurovision/none/level0/per_case.csv", "without and with repair"),
        ("fields/val/strength.csv", "strength.csv differ"),
    ],
)
def test_different_case_ids(tmp_path: Path, table: str, match: str) -> None:
    cfg = _cohort(tmp_path)
    path = tmp_path / table
    rows = pd.read_csv(path)
    rows.loc[0, "case_id"] = "S99"
    rows.to_csv(path, index=False)
    if path.name == "per_case.csv":  # the curves must hold the new id too
        curves = {r: [_curve(i, r, 0) for i in rows["case_id"]] for r in REGIONS}
        conformal._write_curves_npz(curves, GRID, path.with_name("curves.npz"))
    with pytest.raises(ValueError, match=match):
        mod.run(cfg)


def test_published_cohort_tables_must_name_the_same_cases(tmp_path: Path) -> None:
    cfg = _cohort(tmp_path)
    predicted = pd.read_csv(tmp_path / "predicted.csv")
    predicted.iloc[1:].to_csv(tmp_path / "predicted.csv", index=False)
    with pytest.raises(ValueError, match="ssa: the case ids"):
        mod.load_reading(cfg)
