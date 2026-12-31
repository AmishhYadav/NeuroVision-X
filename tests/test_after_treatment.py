"""Tests for scripts/after_treatment.py: hand-computed numbers on tiny tables, and one whole run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from neurovision.uncertainty.conformal import CaseLossCurve
from neurovision.uncertainty.volume_interval import RatioFit, weighted_error_fit
from tests.script_loader import load_script

mod = load_script("after_treatment")
conformal = load_script("conformal")


def test_patient_means_gives_every_patient_one_vote() -> None:
    out = mod.patient_means([1.0, 0.0, np.nan, 0.5, np.nan], ["a", "a", "a", "b", "c"])
    assert out.to_dict() == {"a": 0.5, "b": 0.5}  # c has nothing to say


def test_bootstrap_interval_and_p() -> None:
    est = mod.bootstrap(pd.Series([0.2] * 5), 200, 0)
    assert (est.mean, est.ci_lo, est.ci_hi, est.n_patients) == (
        pytest.approx(0.2), pytest.approx(0.2), pytest.approx(0.2), 5,
    )  # fmt: skip
    assert mod.bootstrap_p(est.draws) == pytest.approx(2 / 201)
    assert mod.bootstrap_p(np.array([-1.0, 1.0, 1.0, 1.0])) == pytest.approx(4 / 5)
    assert mod.bootstrap_p(np.zeros(10)) == 1.0
    assert np.isnan(mod.bootstrap(pd.Series(dtype=float), 5, 0).mean)


def test_holm_by_hand() -> None:
    assert mod.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert mod.holm([0.5, 0.9, 0.6]) == [1.0, 1.0, 1.0]


def test_verdict_rule_has_the_published_edges() -> None:
    assert mod.verdict(0.11, 0.2, 0.1) == "VIOLATED"
    assert mod.verdict(0.05, 0.1, 0.1) == "HOLDS"
    assert mod.verdict(0.1, 0.2, 0.1) == "INCONCLUSIVE"


# --- a tiny cohort ---------------------------------------------------------------------------

GRID = (0.1, 0.5, 0.9)


def _visits() -> pd.DataFrame:
    """Two calibration patients and two test patients, two visits each."""
    rows = []
    for p, split in (("P1", "val"), ("P2", "val"), ("P3", "test"), ("P4", "test")):
        for v in (1, 2):
            rows.append(
                {
                    "id": f"{p}-{v}",
                    "patient": p,
                    "visit": v,
                    "split": split,
                    "voxels_label1": 1000,
                    "voxels_label2": 5000 * v,
                    "voxels_label3": 2000,
                }
            )
    return pd.DataFrame(rows)


def _write_shard(folder: Path, ids: list[str], visits: pd.DataFrame, scale: float) -> None:
    """A model that draws `scale` times the reference and misses 20% of it at threshold 0.5."""
    folder.mkdir(parents=True)
    table, curves = [], {"WT": [], "TC": [], "ET": []}
    for i in ids:
        v = visits.set_index("id").loc[i]
        ref = {
            "WT": v.voxels_label1 + v.voxels_label2 + v.voxels_label3,
            "TC": v.voxels_label1 + v.voxels_label3,
            "ET": v.voxels_label3,
        }
        row = {"case_id": i, "cavity_voxels": 100.0 if i.endswith("1") else 0.0}
        for r, n in ref.items():
            row |= {
                f"dice_{r}": 0.8 if scale == 1.0 else 0.6,
                f"gt_voxels_{r}": float(n),
                f"pred_voxels_{r}": float(n) * scale,
                f"cavity_called_{r}": 25.0,
            }
            curves[r].append(
                CaseLossCurve(i, r, int(n), GRID, (0, int(0.2 * n), int(0.9 * n)), (int(n),) * 3)
            )
        row |= {"predicted_dice_WT": 0.9, "predicted_dice_TC": 0.9 if i.endswith("1") else 0.1}
        table.append(row)
    pd.DataFrame(table).to_csv(folder / "per_case.csv", index=False)
    conformal._write_curves_npz(curves, GRID, folder / "curves.npz")


def _config(tmp_path: Path) -> OmegaConf:
    visits = _visits()
    visits.to_csv(tmp_path / "visits.csv", index=False)
    split = {s: visits.loc[visits["split"] == s, "id"].tolist() for s in ("val", "test")}
    OmegaConf.save(OmegaConf.create(split), tmp_path / "splits.yaml")
    cfg = OmegaConf.load(mod._CONFIG_DIR + "/analysis/after_treatment.yaml")
    fits = [
        {
            "model": m, "region": r, "alpha": a, "guarantee": g, "grid": "extended",
            "empty": "zero" if r == "ET" else "exclude", "threshold": 0.5, "feasible": a > 0.05,
        }
        for m in cfg.today for r in ("WT", "TC", "ET") for a in (0.05, 0.1, 0.2)
        for g in ("crc", "rcps")
    ]  # fmt: skip
    pd.DataFrame(fits).to_csv(tmp_path / "fits.csv", index=False)
    half = [  # at half the level: nothing at 0.05, the strict threshold 0.1 at 0.10 and 0.20
        {"model": m, "cohort": c, "region": r, "alpha": a, "factor": f,
         "threshold_median": np.nan if a == 0.05 else 0.1}
        for m in cfg.today for c in ("test", "ssa") for r in ("WT", "TC", "ET")
        for a in (0.05, 0.1, 0.2) for f in (0.5, 0.75)
    ]  # fmt: skip
    pd.DataFrame(half).to_csv(tmp_path / "half.csv", index=False)
    cfg.margin.published = str(tmp_path / "half.csv")
    (tmp_path / "gate.json").write_text(
        json.dumps({"predicted_dice": {"WT": [0.7, 0.8], "TC": [0.5, 0.7]}})
    )
    cfg.out_dir, cfg.scored_root = str(tmp_path / "out"), str(tmp_path / "scored")
    cfg.visits, cfg.splits = str(tmp_path / "visits.csv"), str(tmp_path / "splits.yaml")
    cfg.conformal_fits = {m: str(tmp_path / "fits.csv") for m in cfg.today}
    cfg.gate_thresholds = str(tmp_path / "gate.json")
    cfg.before.old_table = str(tmp_path / "old.csv")
    _write_shard(tmp_path / "brats", split["test"], visits, 1.0)
    cfg.by_size.brats_curves = {m: str(tmp_path / "brats" / "curves.npz") for m in cfg.today}
    cfg.n_boot = 200
    for model, scale in ((cfg.today[0], 0.5), (cfg.old_model, 0.5), (cfg.new_model, 1.0)):
        for cohort, s in (("mu_val", "val"), ("mu_test", "test")):
            _write_shard(
                tmp_path / "scored" / cohort / model / "none" / "level0", split[s], visits, scale
            )
    pd.DataFrame(columns=["cohort", "cand", "case", "dice_ET", "dice_TC", "dice_WT"]).to_csv(
        tmp_path / "old.csv", index=False
    )
    return cfg


def test_whole_run_on_a_tiny_cohort(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    summary = mod.run(cfg)
    out = tmp_path / "out"
    assert summary["not_scored_yet"] == ["baseline_unet3d"]

    accuracy = pd.read_csv(out / "accuracy.csv")
    row = accuracy[(accuracy["model"] == "neurovision") & (accuracy["part"] == "test")]
    assert set(row["dice_mean"].round(6)) == {0.6} and set(row["n_visits"]) == {4}
    assert set(row["median_relative_volume_error"].round(6)) == {0.5}

    bound = pd.read_csv(out / "bound.csv")
    assert (bound.loc[bound["alpha"] == 0.05, "verdict"] == "infeasible").all()
    # A miss rate of 0.2 for every patient: above 0.10, and not above 0.20.
    assert set(bound.loc[bound["alpha"] == 0.1, "verdict"]) == {"VIOLATED"}
    assert set(bound.loc[bound["alpha"] == 0.2, "verdict"]) == {"HOLDS"}

    # Half the level: the strict threshold misses nothing here; at 0.05 there is none.
    half = pd.read_csv(out / "margin.csv")
    assert (
        len(half) == 2 * 3 * 3
        and set(half["factor"]) == {0.5}
        and set(half["guarantee"]) == {"crc"}
    )
    assert (half.loc[half["alpha"] == 0.05, "verdict"] == "infeasible").all()
    judged = half[half["alpha"] > 0.05]
    assert set(judged["verdict"]) == {"HOLDS"} and set(judged["miss_mean"]) == {0.0}
    # Violated as published only at 0.10, so only that level can be repaired.
    assert half.loc[half["repaired"], "alpha"].unique().tolist() == [0.1]
    assert half["repaired"].sum() == 2 * 3 and set(judged["published_verdict"]) == {
        "VIOLATED",
        "HOLDS",
    }

    # ET is 2 cm3 in every scan: one size group is filled, 20% missed there, on both cohorts.
    size = pd.read_csv(out / "by_size.csv")
    size = size[(size["model"] == "neurovision") & (size["region"] == "ET")]
    assert size["n_scans"].tolist() == [0, 8, 0, 0, 0, 4, 0, 0]
    filled = size[size["n_scans"] > 0]
    assert filled["cohort"].tolist() == ["after treatment", "BraTS test"]
    assert set(filled["miss_mean"].round(6)) == {0.2}

    gate = pd.read_csv(out / "gate.csv").set_index("model").loc["neurovision"]
    # Every second visit is refused (TC below 0.5); all are unusable (Dice 0.6 < 0.7).
    assert (gate["refused_mean"], gate["silent_failure_mean"]) == (0.5, 0.5)

    cavity = pd.read_csv(out / "cavity.csv").set_index("model").loc["neurovision"]
    assert (cavity["n_visits_with_cavity"], cavity["WT_mean"]) == (4, 0.25)

    paired = pd.read_csv(out / "paired.csv")
    assert set(paired["diff_mean"].round(6)) == {0.2} and set(paired["n_patients"]) == {2}

    # The new model is exact, so every interval has no width and always covers... with only two
    # calibration patients the promise of 0.90 cannot be made and both sides stay open.
    single = pd.read_csv(out / "single_interval.csv")
    assert set(single["coverage_mean"]) == {1.0} and np.isinf(single["q_hi"]).all()
    change = pd.read_csv(out / "change.csv")
    assert set(change["n_pairs"]) == {2} and set(change["n_ref_rise"]) == {0, 2}

    fits = json.loads((out / "tool_fits.json").read_text())
    assert (fits["prior_treatment"], fits["checkpoint_sha256"]) == ("yes", None)
    assert set(fits["change"]) == set(fits["single"]) == {"WT", "TC", "ET"}
    for region in ("WT", "TC", "ET"):  # two calibration patients: open ends, and valid JSON
        assert RatioFit.from_dict(fits["change"][region]).q_hi == np.inf
        assert RatioFit.from_dict(fits["single"][region]).n == 2

    with pytest.raises(FileExistsError):
        mod.run(cfg)


def test_margin_fits_take_one_model_one_factor_and_keep_the_promised_level() -> None:
    rows = [
        {"model": m, "cohort": c, "region": "ET", "alpha": a, "factor": f, "threshold_median": t}
        for m, c, a, f, t in (
            ("a", "test", 0.1, 0.5, 0.2),
            ("a", "test", 0.2, 0.5, np.nan),  # no threshold at half of this level
            ("a", "test", 0.1, 0.75, 0.3),
            ("a", "ped", 0.1, 0.5, 0.2),  # the same threshold again, for another cohort
            ("b", "test", 0.1, 0.5, 0.4),
        )
    ]
    fits = mod.margin_fits(pd.DataFrame(rows), "a", 0.5, {"ET": "zero"})
    assert fits["alpha"].tolist() == [0.1, 0.2] and fits["feasible"].tolist() == [True, False]
    assert fits["threshold"].tolist()[0] == 0.2 and set(fits["empty"]) == {"zero"}


def test_size_rows_by_hand() -> None:
    def curve(name: str, voxels: int, missed: int) -> CaseLossCurve:
        return CaseLossCurve(name, "ET", voxels, GRID, (0, missed, voxels), (voxels,) * 3)

    fits = pd.DataFrame(
        [{"region": "ET", "alpha": 0.1, "guarantee": "crc", "empty": "zero", "threshold": 0.5}]
    )
    curves = [
        curve("a1", 500, 500),  # patient a, small: all missed, then nothing missed
        curve("a2", 500, 0),
        curve("b1", 400, 200),  # patient b, small: half missed
        curve("c1", 1000, 250),  # exactly 1 cm3 belongs to the second group
        curve("d1", 0, 0),  # no tumour: in no group
    ]
    args = (["a", "a", "b", "c", "d"], fits, 0.1, {"ET": "zero"}, [0.0, 1.0, 5.0], 50, 0)
    rows = mod.size_rows({"ET": curves}, *args)
    small, middle, large = rows
    assert (small["n_scans"], small["n_patients"]) == (3, 2)
    assert small["miss_mean"] == pytest.approx(0.5)  # patients 0.5 and 0.5, not scans 1, 0, 0.5
    assert small["nothing_found_share"] == pytest.approx(0.25)  # patient a: one visit of two
    assert (middle["n_scans"], middle["miss_mean"]) == (1, pytest.approx(0.25))
    assert (large["n_scans"], large["n_patients"], large["to_cm3"]) == (0, 0, np.inf)
    with pytest.raises(ValueError, match="0 frozen fits"):
        mod.size_rows({"ET": curves}, *args[:2], 0.2, *args[3:])


def test_reference_volumes_must_match_the_masks(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    visits = pd.read_csv(tmp_path / "visits.csv").set_index("id")
    folder = tmp_path / "scored/mu_test/neurovision/none/level0"
    mod.load_scored(folder, visits, ["WT", "TC", "ET"])
    with pytest.raises(ValueError, match="reference WT differs"):
        mod.load_scored(folder, visits.assign(voxels_label2=1), ["WT", "TC", "ET"])
    with pytest.raises(ValueError, match="unknown or repeated"):
        mod.load_scored(folder, visits.drop(index="P3-1"), ["WT"])
    assert cfg.level == 0.9


# --- change ----------------------------------------------------------------------------------


def test_reference_may_lose_a_few_voxels_outside_the_image_but_never_gain(tmp_path: Path) -> None:
    visits = _visits()
    _write_shard(tmp_path / "s", ["P3-1", "P3-2"], visits, 1.0)
    table = pd.read_csv(tmp_path / "s" / "per_case.csv")
    index = visits.set_index("id")
    for change, slack, fails in (
        (-8, 0.001, False),
        (-9, 0.001, True),
        (-8, 0.0, True),
        (1, 0.001, True),
    ):
        moved = table.copy()
        moved.loc[0, "gt_voxels_WT"] += change  # 8,000 voxels in the authors' mask
        moved.to_csv(tmp_path / "s" / "per_case.csv", index=False)
        if fails:
            with pytest.raises(ValueError, match="reference WT differs"):
                mod.load_scored(tmp_path / "s", index, ["WT"], slack)
        else:
            mod.load_scored(tmp_path / "s", index, ["WT"], slack)


def test_visit_pairs_are_neighbours_in_visit_order() -> None:
    visits = pd.DataFrame(
        {"visit": [10, 2, 1, 1], "patient": ["a", "a", "a", "b"]}, index=["a10", "a2", "a1", "b1"]
    )
    table = pd.DataFrame(
        {
            "patient": visits["patient"],
            "pred_voxels_ET": [4500.0, 1500.0, 500.0, 0.0],
            "gt_voxels_ET": [500.0, 500.0, 500.0, 0.0],
        }
    )
    pairs = mod.visit_pairs(table, visits, "ET")
    assert pairs[["first", "second"]].to_numpy().tolist() == [["a1", "a2"], ["a2", "a10"]]
    np.testing.assert_allclose(np.exp(pairs["change_pred"]), [2.0, 2.5])  # (1.5+0.5)/(0.5+0.5)
    np.testing.assert_allclose(pairs["change_ref"], 0.0)


def test_call_edges() -> None:
    changes = np.log([1.40, 1.39, 1.0, 0.36, 0.35])
    assert mod.call(changes, 1.40, 0.35).tolist() == [1, 0, 0, 0, -1]


def test_combined_limits_add_both_errors() -> None:
    assert mod.combined_limits(RatioFit(q_lo=-0.2, q_hi=0.5, level=0.9, n=9)) == (-0.7, 0.7)


def test_change_row_by_hand() -> None:
    # 40 calibration patients whose measured change is always 0.1 too small.
    fit = pd.DataFrame({"patient": range(40), "change_pred": 0.0, "change_ref": 0.1})
    pairs = pd.DataFrame(
        {
            "patient": ["a", "a", "b"],
            "change_pred": [0.0, 1.0, -2.0],
            "change_ref": [0.1, 1.1, -1.5],
        }
    )
    single = RatioFit(q_lo=-0.3, q_hi=0.3, level=0.9, n=40)
    row = mod.change_row(fit, pairs, single, single, 0.9, 1.4, 0.35, 100, 0)
    assert (row["q_lo"], row["q_hi"]) == (pytest.approx(0.1), pytest.approx(0.1))
    # Patient a is right in both pairs, patient b is not: one patient, one vote.
    assert row["direct_coverage_mean"] == 0.5
    assert row["direct_width_factor"] == pytest.approx(1.0)
    assert row["combined_width_factor"] == pytest.approx(np.exp(1.2))
    assert (row["n_ref_rise"], row["n_pred_rise"], row["n_both_rise"]) == (1, 1, 1)
    assert (row["n_ref_fall"], row["n_pred_fall"], row["n_both_fall"]) == (1, 1, 1)
    assert (row["n_decided"], row["n_decided_right"]) == (3, 3)


def test_weighted_error_fit_ignores_how_often_a_patient_came() -> None:
    errors = np.arange(40, dtype=float)
    once = weighted_error_fit(errors, np.arange(40), 0.9)
    # Patient 39 comes ten times: nothing may change.
    many = weighted_error_fit(
        np.r_[errors, np.full(9, 39.0)], np.r_[np.arange(40), np.full(9, 39)], 0.9
    )
    assert (once.q_lo, once.q_hi) == (many.q_lo, many.q_hi) == (1.0, 38.0)
