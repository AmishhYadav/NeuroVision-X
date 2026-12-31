"""Tests for scripts/warsaw_apply.py: every guard, the decision rules by hand, two tiny runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from neurovision.uncertainty.conformal import CaseLossCurve
from neurovision.uncertainty.volume_interval import BandFit
from tests.script_loader import load_script

mod = load_script("warsaw_apply")
conformal = load_script("conformal")

DOI = "10.5281/zenodo.123"
GRID = (0.1, 0.5, 0.9)
REGIONS = ["WT", "TC", "ET"]
MODELS = ["neurovision", "baseline_unet3d", "nnunet_gatea", "nnunet_prepost"]
SHA = {m: f"{i}a" * 32 for i, m in enumerate(MODELS)}
CUT = 0.16890640656153352

BEFORE = [f"WAW-000{p}-0" for p in (1, 2, 3, 4)]
AFTER = ["WAW-0001-1", "WAW-0001-2", "WAW-0002-1", "WAW-0002-2", "WAW-0003-1"]
LEFT_OUT, DUPLICATE = "WAW-0009-0", "WAW-0010-0"


# --- the rules by hand -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("misses", "expected"),
    [(7, "HOLDS"), (8, "INCONCLUSIVE"), (23, "INCONCLUSIVE"), (24, "VIOLATED")],
)
def test_volume_range_verdict_edges_of_152_patients(misses: int, expected: str) -> None:
    inside = np.arange(152) >= misses
    row = mod.miss_row(inside, np.full(152, 1.5), 0.1)
    assert (row["n_misses"], row["n_patients"], row["verdict"]) == (misses, 152, expected)
    assert row["miss_share"] == pytest.approx(misses / 152)
    assert row["median_width_factor"] == 1.5


def test_printed_range_is_the_band_widened_to_hold_the_reported_volume() -> None:
    # Small mask (threshold 0.9) 4 cm3, large mask (0.1) 6 cm3, q = 0: the band is 4 to 6 cm3.
    curve = CaseLossCurve("a", "WT", 5000, GRID, (0, 0, 0), (6000, 5000, 4000))
    fits = {
        "thresholds": {"small_mask": 0.9, "large_mask": 0.1},
        "fits": {"WT": {"0.90": {"band": {"F3": BandFit(0.0, 0.9, 9).to_dict()}}}},
    }
    table = pd.DataFrame({"pred_voxels_WT": [7000.0], "gt_voxels_WT": [6500.0]}, index=["a"])
    out = mod.printed_ranges(mod.Scored(table, {"WT": [curve]}), fits, 0.9, "F3", ["WT"])
    assert (out.at["a", "lo_WT"], out.at["a", "hi_WT"]) == (pytest.approx(4), pytest.approx(7))
    assert bool(out.at["a", "in_range_WT"])  # only because of the widening
    fits["thresholds"]["large_mask"] = 0.2
    with pytest.raises(ValueError, match="not on the curves' grid"):
        mod.printed_ranges(mod.Scored(table, {"WT": [curve]}), fits, 0.9, "F3", ["WT"])


def test_gate_flags_refuse_on_missing_numbers_and_empty_masks() -> None:
    nan = float("nan")
    table = pd.DataFrame(
        {
            "dice_WT": [0.7, 0.69, 0.9, 0.9, 0.9],
            "dice_TC": [0.9, 0.9, 0.69, 0.9, 0.9],
            "predicted_dice_WT": [0.7, 0.9, nan, 0.69, 0.9],
            "predicted_dice_TC": [0.5, 0.9, 0.9, 0.9, 0.9],
            "ent_mean_fg_mean": [CUT, 0.17, nan, 0.1, 0.1],
            "pred_voxels_WT": [1.0, 1.0, 1.0, 1.0, 0.0],
        }
    )
    flags = mod.gate_flags(table, {"WT": (0.7, 0.8), "TC": (0.5, 0.6)}, CUT, 0.7)
    assert flags["unusable"].tolist() == [False, True, True, False, False]
    assert flags["refused_D"].tolist() == [False, False, True, True, False]
    assert flags["refused_E"].tolist() == [False, True, True, False, True]


def test_mcnemar_uses_only_the_disagreements() -> None:
    yes, no = np.ones(6, dtype=bool), np.zeros(6, dtype=bool)
    assert mod.mcnemar_p(yes, no) == pytest.approx(2 * 0.5**6)
    assert mod.mcnemar_p(yes, yes) == 1.0


def _flags(bad: tuple[int, int, int], good: tuple[int, int, int]) -> pd.DataFrame:
    """`(patients, refused by D, refused by E)` of the unusable and of the usable."""
    rows = []
    for unusable, (n, d, e) in ((True, bad), (False, good)):
        rows += [{"unusable": unusable, "refused_D": i < d, "refused_E": i < e} for i in range(n)]
    return pd.DataFrame(rows)


def test_gate_e_replaces_d_by_catching_more() -> None:
    rows, decision = mod.compare_gates(_flags((10, 0, 6), (20, 0, 2)), 0.10)
    assert decision["replace"] and decision["clauses_fired"] == ["i"]
    assert decision["p_unusable"] == pytest.approx(0.03125)
    e = rows[1]
    assert (e["n_unusable_refused"], e["n_usable_refused"], e["n_refused"]) == (6, 2, 8)
    assert (e["unusable_refused_share"], e["usable_refused_share"]) == (0.6, 0.1)
    # One more usable mask refused (15%) is over the limit.
    assert not mod.compare_gates(_flags((10, 0, 6), (20, 0, 3)), 0.10)[1]["replace"]


def test_gate_e_replaces_d_by_refusing_fewer_good_masks() -> None:
    _, decision = mod.compare_gates(_flags((4, 2, 2), (20, 6, 0)), 0.10)
    assert decision["replace"] and decision["gate"] == "E" and decision["clauses_fired"] == ["ii"]
    assert decision["p_usable"] == pytest.approx(0.03125)


def test_gate_d_stays_otherwise() -> None:
    # Five more catches: p = 0.0625, not below 0.05.
    _, decision = mod.compare_gates(_flags((10, 0, 5), (20, 0, 0)), 0.10)
    assert not decision["replace"] and decision["gate"] == "D" and decision["clauses_fired"] == []


@pytest.mark.parametrize("bad, good", [((0, 0, 0), (20, 6, 0)), ((10, 0, 6), (0, 0, 0))])
def test_gates_with_one_kind_of_patient_missing(bad: tuple, good: tuple) -> None:
    rows, decision = mod.compare_gates(_flags(bad, good), 0.10)
    assert not decision["replace"]
    empty = "unusable" if bad[0] == 0 else "usable"
    assert np.isnan(rows[0][f"{empty}_refused_share"])


def _nv_nn() -> tuple[pd.DataFrame, pd.DataFrame]:
    nv = pd.DataFrame(
        {"pred_voxels_TC": [0.0, 0.0, 10.0], "patient": ["a", "b", "c"]}, index=["a", "b", "c"]
    )
    nn = nv.copy()
    for region in REGIONS:
        nn[f"dice_{region}"] = 0.8
        nn[f"pred_voxels_{region}"] = 500.0
        nn[f"gt_voxels_{region}"] = [0.0, 700.0, 700.0]
    return nv, nn


def test_veto_clears_tc_and_et_where_neurovision_draws_no_core() -> None:
    nv, nn = _nv_nn()
    veto = mod.veto_table(nv, nn, REGIONS)
    for region in ("TC", "ET"):
        # Empty reference: 1. Non-empty reference: 0. NV drew a core: nnU-Net's mask stays.
        assert veto[f"dice_{region}"].tolist() == [1.0, 0.0, 0.8]
        assert veto[f"pred_voxels_{region}"].tolist() == [0.0, 0.0, 500.0]
    assert veto["dice_WT"].tolist() == [0.8] * 3 and veto["pred_voxels_WT"].tolist() == [500.0] * 3
    assert nn["dice_TC"].tolist() == [0.8] * 3  # the input is not changed


def test_the_higher_mean_wins_and_a_tie_goes_to_fewer_networks() -> None:
    assert mod.choose_model({}, 0.002) == "neurovision"
    assert mod.choose_model({"VETO": 0.9}, 0.002) == "VETO"
    assert mod.choose_model({"VETO": 0.902, "nnunet_prepost": 0.9}, 0.002) == "nnunet_prepost"
    assert mod.choose_model({"VETO": 0.9021, "nnunet_prepost": 0.9}, 0.002) == "VETO"
    assert mod.choose_model({"VETO": 0.9, "nnunet_prepost": 0.95}, 0.002) == "nnunet_prepost"


def _model_table(wt: float, tc: float, et: float) -> pd.DataFrame:
    ids = [f"p{i}" for i in range(5)]
    return pd.DataFrame({"dice_WT": wt, "dice_TC": tc, "dice_ET": et, "patient": ids}, index=ids)


def test_a_candidate_may_lose_one_hundredth_in_a_region_and_no_more() -> None:
    nv = _model_table(0.8, 0.8, 0.8)
    for loss, qualifies in ((0.01, True), (0.011, False)):
        candidate = _model_table(0.8 - loss, 0.9, 0.8)
        rows, decision = mod.compare_models(
            nv, {"VETO": candidate}, REGIONS, None, 0.01, 0.002, 100, 0
        )
        assert rows[1]["qualifies"] is qualifies
        assert rows[1]["diff_mean"] == pytest.approx((0.1 - loss) / 3)
        assert decision["decision"] == ("VETO" if qualifies else "neurovision")


def test_prepost_also_needs_the_earlier_rule() -> None:
    nv, better = _model_table(0.8, 0.8, 0.8), _model_table(0.9, 0.9, 0.9)
    for passed, expected in (
        (True, "nnunet_prepost"),
        (False, "neurovision"),
        (None, "neurovision"),
    ):
        _, decision = mod.compare_models(
            nv, {"nnunet_prepost": better}, REGIONS, passed, 0.01, 0.002, 100, 0
        )
        assert decision["decision"] == expected


def test_coverage_verdict_edges() -> None:
    assert mod.coverage_verdict(0.8, 0.899, 0.9) == "VIOLATED"
    assert mod.coverage_verdict(0.8, 0.9, 0.9) == "INCONCLUSIVE"
    assert mod.coverage_verdict(0.9, 1.0, 0.9) == "HOLDS"
    assert mod.coverage_verdict(0.899, 1.0, 0.9) == "INCONCLUSIVE"


def _tool_fits() -> dict:
    fit = {"q_lo": -0.1, "q_hi": 0.1, "level": 0.9, "n": 40}
    return {
        "level": 0.9,
        "checkpoint_sha256": SHA["nnunet_prepost"],
        "single": {r: fit for r in REGIONS},
        "change": {r: fit for r in REGIONS},
    }


def test_single_and_change_ranges_by_hand() -> None:
    ids = ["a1", "a2", "b1", "b2"]
    table = pd.DataFrame({"patient": ["a", "a", "b", "b"]}, index=ids)
    table["pred_voxels_WT"] = [1000.0, 3000.0, 1000.0, 1000.0]
    table["gt_voxels_WT"] = [1000.0, 3000.0, 1000.0, 3000.0]
    rows, flags = mod.single_ranges(table, _tool_fits(), ["WT"], 0.9, 100, 0)
    # Only b2 is missed: patient a 1.0, patient b 0.5.
    assert flags["in_range_WT"].tolist() == [True, True, True, False]
    assert rows[0]["coverage_mean"] == 0.75
    assert rows[0]["median_width_factor"] == pytest.approx(np.exp(0.2))

    visits = pd.DataFrame({"visit": [1, 2, 1, 2]}, index=ids)
    rows, pairs = mod.change_ranges(table, visits, _tool_fits(), ["WT"], 0.9, 100, 0)
    # a: measured and true change agree. b: measured 0, true ln(3.5 / 1.5) = 0.85.
    assert pairs["in_range"].tolist() == [True, False]
    np.testing.assert_allclose(pairs["upper"] - pairs["lower"], 0.2)
    row = rows[0]
    assert (row["n_pairs"], row["n_patients"], row["coverage_mean"]) == (2, 2, 0.5)
    assert row["width_factor"] == pytest.approx(np.exp(0.2))
    assert row["combined_width_factor"] == pytest.approx(np.exp(0.4))


def test_day_groups_and_false_cores() -> None:
    days = [0, 3, 3.5, 30, 31, float("nan")]
    assert [mod.day_group(d) for d in days] == [
        "0-3",
        "0-3",
        "4-30",
        "4-30",
        "over 30",
        "unknown",
    ]
    table = pd.DataFrame(
        {"gt_voxels_TC": [0, 0, 0, 9], "pred_voxels_TC": [0.0, 1000.0, 3000.0, 9.0]}
    )
    row = mod.false_core_rows({"m": table})[0]
    assert (row["n_without_core"], row["n_drawn"], row["median_drawn_cm3"]) == (3, 2, 2.0)


def test_predictions_are_null_without_answers() -> None:
    out = mod.predictions({})
    assert [p["n"] for p in out] == list(range(1, 9))
    assert [p["held"] for p in out] == [None] * 8


def test_predictions_read_the_answers() -> None:
    cells = [{"region": "TC", "verdict": "VIOLATED"}, {"region": "WT", "verdict": "HOLDS"}]
    b3 = {r: {"width_factor": 1.2, "combined_width_factor": 1.5, "verdict": "HOLDS"} for r in "AB"}
    b3["WT"] = {"width_factor": 1.2, "combined_width_factor": 1.5, "verdict": "VIOLATED"}
    answers = {"A1": cells, "B1": {"ET": {"diff_mean": 0.05}}, "B3": b3}
    held = [p["held"] for p in mod.predictions(answers)]
    # "more than 0.05" is strict, and a violated WT change range breaks prediction 8.
    assert held == [True, None, None, None, None, False, None, False]
    for answer, expected in (("CARRIES OVER", True), ("NOT DECIDED", False), ("FAILS", False)):
        assert mod.predictions({"A5": {"answer": answer}})[4]["held"] is expected


def test_margin_reads_a_threshold_at_twice_its_level() -> None:
    def cell(alpha, mean, lo, hi, region="WT", guarantee="crc"):
        names = ("model", "region", "alpha", "guarantee", "miss_mean", "miss_ci_lo", "miss_ci_hi")
        return dict(zip(names, ("m", region, alpha, guarantee, mean, lo, hi), strict=True))

    rows = [
        cell(0.05, 0.09, 0.06, 0.12),  # above its own level, below twice it: interval too wide
        cell(0.10, 0.15, 0.12, 0.18, region="TC"),  # inside twice its level
        cell(0.10, 0.90, 0.80, 0.95, guarantee="rcps"),  # not read
        cell(0.20, 0.90, 0.80, 0.95),  # not one of the levels
        cell(0.10, 0.90, 0.80, 0.95, region="ET"),  # not a main region
    ]
    cells = mod.margin_cells(pd.DataFrame(rows), [0.05, 0.10], 2.0)
    assert cells["promised"].tolist() == [0.1, 0.2]
    assert cells["verdict"].tolist() == ["INCONCLUSIVE", "HOLDS"]
    assert mod.margin_answer(cells) == "CARRIES OVER"

    above = pd.DataFrame([rows[1], cell(0.05, 0.11, 0.08, 0.14)])
    assert mod.margin_answer(mod.margin_cells(above, [0.05, 0.10], 2.0)) == "NOT DECIDED"
    broken = pd.DataFrame([rows[1], cell(0.05, 0.14, 0.11, 0.17)])
    assert mod.margin_answer(mod.margin_cells(broken, [0.05, 0.10], 2.0)) == "FAILS"
    nan = float("nan")
    absent = mod.margin_cells(pd.DataFrame([rows[1], cell(0.05, nan, nan, nan)]), [0.05, 0.1], 2.0)
    assert absent["verdict"].tolist() == ["HOLDS", "infeasible"]
    assert mod.margin_answer(absent) == "NOT DECIDED"


# --- a tiny cohort ---------------------------------------------------------------------------


def _exams() -> pd.DataFrame:
    """Four patients before surgery (and two examinations that must not count), three after."""
    rows = []
    for i in [*BEFORE, LEFT_OUT, DUPLICATE]:
        rows.append((i, "before", int(i[4:8]), 0, np.nan, 4, 1000, 5000, 2000))
    for i in AFTER:
        exam = int(i[-1])
        days = np.nan if i == "WAW-0003-1" else {1: 2.0, 2: 100.0}[exam]
        labels = (1000, 5000, 1000) if exam == 1 else (1000, 8000, 3000)
        rows.append((i, "after", int(i[4:8]), exam, days, 4, *labels))
    columns = "id part patient exam days_since_surgery who_grade".split()
    return pd.DataFrame(rows, columns=columns + [f"voxels_label{v}" for v in (1, 2, 3)])


def _references(exam: pd.Series) -> dict[str, int]:
    return {
        "WT": int(exam.voxels_label1 + exam.voxels_label2 + exam.voxels_label3),
        "TC": int(exam.voxels_label1 + exam.voxels_label3),
        "ET": int(exam.voxels_label3),
    }


def _score(folder: Path, references: dict[str, dict[str, int]], model: str) -> None:
    """Writes one scored folder.

    Every model misses 5% of WT and 20% of TC and ET at threshold 0.5; the masks at 0.9 and 0.1
    are 0.8 and 1.2 times the reference. The new model doubles the reported ET volume.
    """
    dice = {"neurovision": 0.8, "baseline_unet3d": 0.75, "nnunet_gatea": 0.9}.get(model, 0.97)
    table, curves = [], {r: [] for r in REGIONS}
    for case, reference in references.items():
        row = {"case_id": case, "cavity_voxels": 100.0 if case.endswith("1") else 0.0}
        hard = case == "WAW-0004-0" and model == "neurovision"
        for region, n in reference.items():
            scale = 2.0 if (model == "nnunet_prepost" and region == "ET") else 1.0
            row |= {
                f"dice_{region}": 0.5 if hard and region == "TC" else dice,
                f"gt_voxels_{region}": float(n),
                f"pred_voxels_{region}": float(n) * scale,
                f"cavity_called_{region}": 25.0,
            }
            missed = int((0.05 if region == "WT" else 0.2) * n)
            curves[region].append(
                CaseLossCurve(
                    case, region, n, GRID, (0, missed, n), (int(1.2 * n), n, int(0.8 * n))
                )
            )
        row |= {
            "predicted_dice_WT": 0.9,
            "predicted_dice_TC": 0.9,
            "ent_mean_fg_mean": 0.3 if case == "WAW-0004-0" else 0.1,
        }
        table.append(row)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(folder / "per_case.csv", index=False)
    conformal._write_curves_npz(curves, GRID, folder / "curves.npz")
    (folder / "shard_meta.json").write_text(json.dumps({"checkpoint_sha256": SHA[model]}))


def _frozen_files(tmp_path: Path, cfg: DictConfig) -> None:
    """Thresholds, range fits and the manifest; points the config at them."""
    fits = [
        {
            "model": m, "region": r, "alpha": a, "guarantee": g, "grid": "extended",
            "empty": "zero" if r == "ET" else "exclude", "threshold": 0.5, "feasible": True,
        }
        for m in MODELS[:3] for r in REGIONS for a in (0.05, 0.1, 0.2) for g in ("crc", "rcps")
    ]  # fmt: skip
    pd.DataFrame(fits).to_csv(tmp_path / "fits.csv", index=False)
    cuts = {"predicted_dice": {"WT": [0.7, 0.8], "TC": [0.5, 0.7]}}
    (tmp_path / "gate.json").write_text(json.dumps(cuts))
    band = {k: {"band": {"F3": BandFit(0.0, 0.9, 40).to_dict()}} for k in ("0.80", "0.90", "0.95")}
    volume = {
        "thresholds": {"small_mask": 0.9, "large_mask": 0.1},
        "fits": {r: band for r in REGIONS},
    }
    (tmp_path / "volume.json").write_text(json.dumps(volume))
    (tmp_path / "tool.json").write_text(json.dumps(_tool_fits()))
    lines = [f"{SHA[m]}  outputs/{m}.pt\n" for m in MODELS]
    (tmp_path / "manifest.sha256").write_text("".join(lines))
    cfg.checkpoints = {m: f"outputs/{m}.pt" for m in MODELS}
    cfg.conformal_fits = {m: str(tmp_path / "fits.csv") for m in MODELS[:3]}
    cfg.gate_thresholds = str(tmp_path / "gate.json")
    cfg.volume_fits = str(tmp_path / "volume.json")
    cfg.tool_fits = str(tmp_path / "tool.json")
    cfg.checkpoint_manifest = str(tmp_path / "manifest.sha256")
    cfg.out_dir, cfg.scored_root = str(tmp_path / "out"), str(tmp_path / "scored")
    cfg.n_boot = 200


def _sealed(tmp_path: Path) -> DictConfig:
    cfg = OmegaConf.load(mod._CONFIG_DIR + "/analysis/warsaw_apply.yaml")
    _frozen_files(tmp_path, cfg)
    exams = _exams()
    exams.to_csv(tmp_path / "exams.csv", index=False)
    splits = {"train": [], "val": [*BEFORE, LEFT_OUT, DUPLICATE], "test": AFTER}
    OmegaConf.save(OmegaConf.create(splits), tmp_path / "splits.yaml")
    report = {
        "registration_id": DOI,
        "prepared": {},
        "left_out": [{"id": LEFT_OUT, "part": "before", "reason": "constant image"}],
    }
    (tmp_path / "prep.json").write_text(json.dumps(report))
    references = {e.id: _references(e) for e in exams.itertuples()}
    for part, ids in (("warsaw_before", [*BEFORE, DUPLICATE]), ("warsaw_after", AFTER)):
        for model in MODELS:  # the scoring pass also scores the duplicate
            _score(
                tmp_path / "scored" / part / model / "none" / "level0",
                {i: references[i] for i in ids},
                model,
            )
    cfg.registration_id, cfg.prep_summary = DOI, str(tmp_path / "prep.json")
    cfg.excluded = {DUPLICATE: "duplicate of a BraTS case"}
    cfg.prepost_passed_earlier_rule = True
    for part in ("before", "after"):
        cfg.parts[part].table = str(tmp_path / "exams.csv")
        cfg.parts[part].split_file = str(tmp_path / "splits.yaml")
    return cfg


def test_whole_sealed_run_on_a_tiny_cohort(tmp_path: Path) -> None:
    summary = mod.run(_sealed(tmp_path))
    out = tmp_path / "out"
    assert json.loads((out / "summary.json").read_text()) == json.loads(json.dumps(summary))
    assert summary["not_answered"] == [] and "rehearsal_ok" not in summary
    assert summary["counts"]["before"] == {
        "n_split": 6,
        "n_left_out": 1,
        "n_excluded": 1,
        "n_examinations": 4,
        "n_patients": 4,
    }
    assert summary["counts"]["after"]["n_patients"] == 3
    assert [r["id"] for r in summary["left_out"]] == [LEFT_OUT]
    answers = summary["answers"]

    cells = {(c["model"], c["region"]): c["verdict"] for c in answers["A1"]}
    assert len(cells) == 6
    assert {v for (_, r), v in cells.items() if r == "WT"} == {"HOLDS"}  # misses 5%
    assert {v for (_, r), v in cells.items() if r == "TC"} == {"VIOLATED"}  # misses 20%
    bound = pd.read_csv(out / "a1_bound.csv")
    assert len(bound) == 54 and bound["decides"].sum() == 6

    # Four patients, all inside: the exact upper limit is 0.60, far above 0.10.
    assert answers["A2"]["WT"]["n_misses"] == 0
    assert answers["A2"]["WT"]["ci_hi"] == pytest.approx(1 - 0.025 ** (1 / 4))
    assert answers["A2"]["WT"]["verdict"] == "INCONCLUSIVE"
    ranges = pd.read_csv(out / "a2_volume_range.csv")
    assert ranges["level"].tolist() == [0.9] * 3 + [0.8] * 3 + [0.95] * 3
    assert ranges["decides"].tolist() == [True] * 3 + [False] * 6

    # One unusable mask; only gate E sees it: a single disagreement cannot be significant.
    d, e = answers["A3"]["gates"]
    assert (d["n_unusable"], d["n_unusable_refused"], e["n_unusable_refused"]) == (1, 0, 1)
    assert answers["A3"]["p_unusable"] == 1.0 and not answers["A3"]["replace"]

    # Both qualify (every patient gains); the new model's 0.97 beats VETO's 0.90.
    assert answers["A4"]["decision"] == "nnunet_prepost"
    assert answers["A4"]["candidates"]["VETO"]["qualifies"]
    assert answers["A4"]["candidates"]["VETO"]["mean_dice"] == pytest.approx(0.9)

    assert answers["B1"]["ET"]["diff_mean"] == pytest.approx(0.07)
    assert answers["B1"]["ET"]["p_holm"] == pytest.approx(3 * 2 / 201)
    assert answers["B2"]["WT"]["verdict"] == "HOLDS"
    assert answers["B2"]["ET"]["verdict"] == "VIOLATED"  # twice the true volume
    assert answers["B3"]["WT"]["coverage_mean"] == 1.0
    assert answers["B3"]["WT"]["n_pairs"] == 2
    held = [p["held"] for p in summary["predictions"]]
    # A5: TC misses 20% at every threshold, more than twice 0.05, so the margin fails.
    assert answers["A5"]["answer"] == "FAILS" and len(answers["A5"]["cells"]) == 12
    assert held == [True, False, False, True, False, True, True, True]

    per_case = pd.read_csv(out / "per_case.csv").set_index("case_id")
    assert list(per_case.index) == BEFORE  # neither the left-out nor the duplicate
    assert per_case["unusable"].tolist() == [False, False, False, True]
    assert per_case["refused_E"].tolist() == [False, False, False, True]
    assert per_case["in_range_TC"].all()
    after = pd.read_csv(out / "per_case_after.csv")
    assert not after["in_range_ET"].any() and after["in_range_WT"].all()
    assert len(pd.read_csv(out / "b3_pairs.csv")) == 6  # two pairs, three regions
    assert set(pd.read_csv(out / "after_cavity.csv")["WT_mean"]) == {0.25}
    assert len(pd.read_csv(out / "after_gate.csv")) == 3
    groups = pd.read_csv(out / "subgroups.csv")
    one = groups[(groups["model"] == "neurovision") & (groups["region"] == "WT")]
    counted = one.set_index("group")[["n_examinations", "n_patients"]]
    assert counted.loc["0-3"].tolist() == [2, 2] and counted.loc["unknown"].tolist() == [1, 1]
    assert counted.loc["over 30"].tolist() == [2, 2] and counted.loc["4"].tolist() == [4, 4]
    # The range is described by group too, for the model whose range the tool would print.
    new = groups[(groups["model"] == "nnunet_prepost") & (groups["part"] == "after")]
    shares = new.set_index(["group", "region"])["in_range_share"]
    assert shares["0-3", "WT"] == 1.0 and shares["over 30", "ET"] == 0.0
    assert set(groups.dropna(subset="in_range_share")["model"]) == {"neurovision", "nnunet_prepost"}
    accuracy = pd.read_csv(out / "accuracy.csv")
    assert set(accuracy[accuracy["model"] == "VETO"]["part"]) == {"before"}


def test_a_sealed_run_needs_the_doi_of_the_deposit(tmp_path: Path) -> None:
    cfg = _sealed(tmp_path)
    for bad in (None, "10.5281/zenodo.abc", "doi:10.5281/zenodo.1", "10.5281/zenodo.1 "):
        cfg.registration_id = bad
        with pytest.raises(ValueError, match="sealed"):
            mod.run(cfg)
    cfg.registration_id = "10.5281/zenodo.999"
    with pytest.raises(ValueError, match="preparation report carries"):
        mod.run(cfg)
    cfg.registration_id, cfg.prep_summary = DOI, None
    with pytest.raises(ValueError, match="needs the preparation report"):
        mod.run(cfg)
    assert not (tmp_path / "out").exists()


def test_the_earlier_rule_must_be_answered(tmp_path: Path) -> None:
    cfg = _sealed(tmp_path)
    cfg.prepost_passed_earlier_rule = None
    with pytest.raises(ValueError, match="is null"):
        mod.run(cfg)
    cfg.prepost_passed_earlier_rule = "false"  # a string would count as true
    with pytest.raises(ValueError, match="true, false or null"):
        mod.run(cfg)


def test_a_sealed_run_happens_once(tmp_path: Path) -> None:
    cfg = _sealed(tmp_path)
    cfg.overwrite = True
    with pytest.raises(ValueError, match="never overwritten"):
        mod.run(cfg)
    cfg.overwrite = False
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "summary.json").write_text("{}")
    with pytest.raises(FileExistsError):
        mod.run(cfg)
    assert (tmp_path / "out" / "summary.json").read_text() == "{}"


def test_exactly_the_named_examinations_must_be_scored(tmp_path: Path) -> None:
    cfg = _sealed(tmp_path)
    path = tmp_path / "scored/warsaw_after/nnunet_gatea/none/level0/per_case.csv"
    table = pd.read_csv(path)
    table.iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing \\['WAW-0001-1'\\]"):
        mod.run(cfg)
    table.to_csv(path, index=False)
    cfg.excluded = {}  # now the scored duplicate is one too many -- and it is in the split
    with pytest.raises(ValueError, match="not the expected examinations"):
        mod.run(_without_from_split(cfg, tmp_path, DUPLICATE))
    cfg.excluded = {"WAW-9999-0": "typo"}
    with pytest.raises(ValueError, match="excluded but not in the split"):
        mod.run(cfg)


def _without_from_split(cfg: DictConfig, tmp_path: Path, case: str) -> DictConfig:
    splits = OmegaConf.load(tmp_path / "splits.yaml")
    splits.val = [c for c in splits.val if c != case]
    OmegaConf.save(splits, tmp_path / "other_splits.yaml")
    other = cfg.copy()
    other.parts.before.split_file = str(tmp_path / "other_splits.yaml")
    return other


def test_a_left_out_id_must_be_in_the_split(tmp_path: Path) -> None:
    cfg = _sealed(tmp_path)
    report = json.loads((tmp_path / "prep.json").read_text())
    report["left_out"][0]["part"] = "after"  # an id of the other part
    (tmp_path / "prep.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="left out by preparation but not in the split"):
        mod.run(cfg)


def test_reference_counts_must_match_the_exam_table(tmp_path: Path) -> None:
    cfg = _sealed(tmp_path)
    exams = pd.read_csv(tmp_path / "exams.csv")
    exams["voxels_label2"] += 100  # more than 0.1% of a region lost
    exams.to_csv(tmp_path / "exams.csv", index=False)
    with pytest.raises(ValueError, match="reference WT differs"):
        mod.run(cfg)
    cfg.parts.before.table = None
    with pytest.raises(ValueError, match="needs an exam table"):
        mod.run(cfg)


def test_a_sealed_run_needs_every_model_and_the_frozen_ranges(tmp_path: Path) -> None:
    cfg = _sealed(tmp_path)
    cfg.parts.after.folders = {"nnunet_prepost": str(tmp_path / "nowhere")}
    with pytest.raises(FileNotFoundError, match="nnunet_prepost was not scored"):
        mod.run(cfg)
    cfg.parts.after.folders = {}
    for sha in (None, "ab", SHA["nnunet_gatea"]):  # the last one is frozen, but another model
        fits = _tool_fits() | {"checkpoint_sha256": sha}
        (tmp_path / "tool.json").write_text(json.dumps(fits))
        with pytest.raises(ValueError, match="not nnunet_prepost's"):
            mod.run(cfg)
    (tmp_path / "tool.json").write_text(json.dumps(_tool_fits() | {"level": 0.8}))
    with pytest.raises(ValueError, match="level 0.8"):
        mod.run(cfg)
    (tmp_path / "tool.json").unlink()
    with pytest.raises(FileNotFoundError, match="frozen ranges"):
        mod.run(cfg)


def test_scores_must_come_from_the_frozen_weights(tmp_path: Path) -> None:
    cfg = _sealed(tmp_path)
    meta = tmp_path / "scored/warsaw_before/neurovision/none/level0/shard_meta.json"
    for content in ({}, {"checkpoint_sha256": SHA["baseline_unet3d"]}):
        meta.write_text(json.dumps(content))
        with pytest.raises(ValueError, match="not the frozen ones"):
            mod.run(cfg)
    cfg.checkpoints.nnunet_prepost = "outputs/not_backed_up.pth"
    with pytest.raises(ValueError, match="no line for the weights of \\['nnunet_prepost'\\]"):
        mod.run(cfg)
    assert not (tmp_path / "out").exists()


def test_the_manifest_already_holds_the_three_published_models() -> None:
    cfg = OmegaConf.load(mod._CONFIG_DIR + "/analysis/warsaw_apply.yaml")
    listed = (mod.REPO_ROOT / cfg.checkpoint_manifest).read_text()
    for model in mod.PUBLISHED:
        assert f"  {cfg.checkpoints[model]}\n" in listed, model


# --- the rehearsal ---------------------------------------------------------------------------

CASES = ["B-1", "B-2", "B-3"]


def _compose_rehearsal() -> DictConfig:
    with initialize_config_dir(version_base="1.3", config_dir=mod._CONFIG_DIR):
        cfg = compose(config_name="analysis/warsaw_rehearsal")
    OmegaConf.set_struct(cfg, False)
    return cfg


def test_the_rehearsal_inherits_every_frozen_value() -> None:
    sealed = OmegaConf.load(mod._CONFIG_DIR + "/analysis/warsaw_apply.yaml")
    rehearsal = _compose_rehearsal()
    for key in (
        "seed", "n_boot", "regions", "usable_dice", "alphas", "deciding_alpha", "empty",
        "conformal_fits", "level", "volume_fits", "volume_fit_name", "tool_fits",
        "gate_thresholds", "entropy_cut", "usable_refused_max", "no_harm_margin",
        "tie_margin", "reference_slack", "described_levels", "checkpoints",
    ):  # fmt: skip
        assert rehearsal[key] == sealed[key], key
    assert rehearsal.rehearsal and rehearsal.out_dir == "outputs/warsaw_rehearsal"
    assert rehearsal.parts.before.table is None
    assert sealed.entropy_cut == CUT and sealed.excluded == {}
    assert sealed.registration_id is None and sealed.prepost_passed_earlier_rule is None


def _rehearsal(tmp_path: Path) -> DictConfig:
    """BraTS-like 'before' without a table, MU-like 'after'; the new model is not scored yet."""
    cfg = _compose_rehearsal()
    _frozen_files(tmp_path, cfg)
    (tmp_path / "tool.json").unlink()
    reference = {"WT": 8000, "TC": 3000, "ET": 2000}
    for model in MODELS[:3]:
        folder = tmp_path / "scored/brats_test" / model / "none/level0"
        _score(folder, {c: reference for c in CASES}, model)
        cfg.parts.before.folders[model] = str(folder)
    visits = pd.DataFrame(
        {
            "id": ["MU-1", "MU-2"],
            "patient": ["a", "a"],
            "visit": [1, 2],
            "grade": [4, 4],
            "days_from_diagnosis": [2, 100],
            "voxels_label1": 1000,
            "voxels_label2": 5000,
            "voxels_label3": 2000,
        }
    )
    visits.to_csv(tmp_path / "visits.csv", index=False)
    for model in MODELS[:3]:
        _score(
            tmp_path / "scored/mu_test" / model / "none/level0",
            {i: reference for i in visits["id"]},
            model,
        )
    OmegaConf.save(OmegaConf.create({"test": CASES}), tmp_path / "splits.yaml")
    OmegaConf.save(OmegaConf.create({"test": ["MU-1", "MU-2"]}), tmp_path / "mu.yaml")
    cfg.parts.before.split_file = str(tmp_path / "splits.yaml")
    cfg.parts.after.split_file = str(tmp_path / "mu.yaml")
    cfg.parts.after.table = str(tmp_path / "visits.csv")

    realised = [
        {
            "model": m, "cohort": "test", "region": r, "alpha": a, "guarantee": g,
            "grid": "extended", "empty": "zero" if r == "ET" else "exclude",
            "mean_miss_rate": 0.05 if r == "WT" else 0.2,
        }
        for m in MODELS[:3] for r in REGIONS for a in (0.05, 0.1, 0.2) for g in ("crc", "rcps")
    ]  # fmt: skip
    pd.DataFrame(realised).to_csv(tmp_path / "realised.csv", index=False)
    gate = {
        "cohort": "test", "rule": "deployed", "target": "T-Dice", "n_refused": 1,
        "n_unusable": 0, "n_unusable_refused": 0, "n_usable_refused": 0,
    }  # fmt: skip
    pd.DataFrame([gate]).to_csv(tmp_path / "gate.csv", index=False)
    published = [
        {"cohort": "test", "cand": c, "dice_WT": d, "dice_TC": d, "dice_ET": d}
        for c, d in (("NV", 0.8), ("NN", 0.9), ("VETO", 0.9))
    ]
    pd.DataFrame(published).to_csv(tmp_path / "summary_models.csv", index=False)
    cfg.rehearsal_check.realised = [str(tmp_path / "realised.csv")]
    cfg.rehearsal_check.gate_table = str(tmp_path / "gate.csv")
    cfg.rehearsal_check.model_summary = str(tmp_path / "summary_models.csv")
    return cfg


def test_whole_rehearsal_on_a_tiny_cohort(tmp_path: Path) -> None:
    cfg = _rehearsal(tmp_path)
    summary = mod.run(cfg)
    out = tmp_path / "out"
    assert summary["not_answered"] == ["A4:nnunet_prepost", "B1", "B2", "B3"]
    assert summary["answers"]["A4"]["decision"] == "VETO"
    assert [p["held"] for p in summary["predictions"]][5:] == [None, None, None]
    assert summary["registration_id"] is None and summary["counts"]["before"]["n_patients"] == 3

    check = pd.read_csv(out / "rehearsal_check.csv")
    assert len(check) == 54 + 4 + 9
    # The one difference: gate D refused nobody, the planted published row says one (allowed 1).
    gate = check.set_index("what").loc["gate D n_refused"]
    assert (gate["difference"], bool(gate["ok"])) == (-1.0, True)
    assert check["ok"].all() and summary["rehearsal_ok"] is True
    assert not (out / "per_case_after.csv").exists() and (out / "after_bound.csv").exists()

    with pytest.raises(FileExistsError):
        mod.run(cfg)
    published = pd.read_csv(tmp_path / "summary_models.csv")
    published.loc[published["cand"] == "NN", "dice_ET"] = 0.903  # allowed 0.002
    published.to_csv(tmp_path / "summary_models.csv", index=False)
    cfg.overwrite = True
    assert mod.run(cfg)["rehearsal_ok"] is False
    check = pd.read_csv(out / "rehearsal_check.csv")
    assert check.loc[~check["ok"], "what"].tolist() == ["mean Dice NN ET"]


def test_a_rehearsal_never_reads_the_sealed_cohort(tmp_path: Path) -> None:
    cfg = _rehearsal(tmp_path)
    folder = tmp_path / "scored/mu_test/neurovision/none/level0"
    table = pd.read_csv(folder / "per_case.csv")
    table.loc[0, "case_id"] = "WAW-0001-1"
    table.to_csv(folder / "per_case.csv", index=False)
    with pytest.raises(ValueError, match="never read the sealed cohort"):
        mod.run(cfg)
    assert not (tmp_path / "out").exists()


def test_a_rehearsal_without_a_model_skips_its_questions(tmp_path: Path) -> None:
    cfg = _rehearsal(tmp_path)
    cfg.parts.before.folders["neurovision"] = str(tmp_path / "nowhere")
    summary = mod.run(cfg)
    assert summary["not_answered"] == ["A1", "A5", "A2", "A3", "A4", "B1", "B2", "B3"]
    assert [p["held"] for p in summary["predictions"]] == [None] * 8
    assert not (tmp_path / "out" / "per_case.csv").exists()
