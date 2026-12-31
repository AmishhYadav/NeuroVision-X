"""Tests for scripts/other_disease.py: hand-computed cases, and one run on a fake cohort."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from neurovision.uncertainty.conformal import CaseLossCurve
from tests.script_loader import load_script

mod = load_script("other_disease")
conformal = load_script("conformal")

GRID = (0.05, 0.1, 0.5, 0.9)
IDS = [f"M{i:02d}" for i in range(12)]
MODELS = ("neurovision", "baseline_unet3d", "nnunet_gatea")


def _curve(case_id: str, region: str, n: int) -> CaseLossCurve:
    """Misses nothing at 0.05, a quarter at 0.1, half at 0.5 and everything at 0.9."""
    return CaseLossCurve(
        case_id, region, n, GRID, (0, n // 4, n // 2, n), (2 * n, n, n // 2, n // 4)
    )


def _masks() -> tuple[np.ndarray, np.ndarray]:
    """Reference with two lesions (16 and 8 voxels of core) and 8 voxels of oedema."""
    label = np.zeros((10, 10, 10), np.uint8)
    label[0:2, 0:2, 0:2] = 3
    label[0:2, 0:2, 2:4] = 1
    label[0:2, 0:2, 4:6] = 2
    label[6:8, 6:8, 6:8] = 3
    without_first = label.copy()
    without_first[0:2, 0:2, 0:4] = 0
    return label, without_first


def _cohort(root: Path) -> DictConfig:
    """12 patients in the real file formats. Odd patients lose their first, larger lesion."""
    label, without_first = _masks()
    cfg = OmegaConf.load(mod.REPO_ROOT / "configs/analysis/other_disease.yaml")
    voxels = {"WT": 32, "TC": 24, "ET": 16}
    left = {"WT": 16, "TC": 8, "ET": 8}  # what is drawn in the odd patients
    manifest = []
    for m, model in enumerate(MODELS):
        folder = root / "scored" / model / "none" / "level0"
        (folder / "masks").mkdir(parents=True)
        rows = []
        for i, case_id in enumerate(IDS):
            shown = without_first if i % 2 else label
            np.savez_compressed(folder / "masks" / f"{case_id}.npz", shown=shown, raw=label)
            row = {"case_id": case_id, "ent_mean_fg_mean": 0.5 if i == 3 else 0.1}
            for region, n in voxels.items():
                drawn = left[region] if i % 2 else n
                row |= {
                    f"dice_{region}": 2 * drawn / (n + drawn),  # everything drawn is right
                    f"gt_voxels_{region}": float(n),
                    f"pred_voxels_{region}": float(drawn),
                }
            # The first two patients are refused by the gate.
            row |= {"predicted_dice_WT": 0.1 if i < 2 else 0.9, "predicted_dice_TC": 0.9}
            rows.append(row)
        pd.DataFrame(rows).to_csv(folder / "per_case.csv", index=False)
        curves = {r: [_curve(i, r, n) for i in IDS] for r, n in voxels.items()}
        conformal._write_curves_npz(curves, GRID, folder / "curves.npz")
        (folder / "shard_meta.json").write_text(json.dumps({"checkpoint_sha256": str(m) * 64}))
        manifest.append(f"{str(m) * 64}  {cfg.checkpoints[model]}")
    (root / "manifest.sha256").write_text("\n".join(manifest) + "\n")

    (root / "labels").mkdir()
    for case_id in IDS:
        np.savez_compressed(root / "labels" / f"{case_id}.npz", label=label, bbox=np.zeros((3, 2)))
    pd.DataFrame({"id": [*IDS, "M99"], "reason": [""] * 12 + ["wrong grid"], "fit": 0.9}).to_csv(
        root / "prepared.csv", index=False
    )
    pd.DataFrame(
        {
            "id": [*IDS, "M99"],
            "enhancing_lesions": 2,
            "enhancing_ml": 0.016,
            "necrosis_ml": 0.008,
            "oedema_ml": 0.008,
        }
    ).to_csv(root / "patients.csv", index=False)

    brats = {
        r: [_curve(f"B{i}", r, n) for i, n in enumerate([40, 40, 2000, 2000])]
        for r in ("WT", "TC", "ET")
    }
    conformal._write_curves_npz(brats, GRID, root / "brats.npz")
    fits = [
        {
            "model": m, "region": r, "alpha": a, "guarantee": g, "grid": "extended",
            "empty": "zero" if r == "ET" else "exclude", "threshold": t, "feasible": True,
        }
        for m in MODELS for r in voxels for a, t in ((0.05, 0.05), (0.1, 0.1), (0.2, 0.5))
        for g in ("crc", "rcps")
    ]  # fmt: skip
    pd.DataFrame(fits).to_csv(root / "fits.csv", index=False)
    band = {"0.90": {"band": {"F3": {"q": 0.0, "level": 0.9, "n": 10}}}}
    volume = {"thresholds": {"small_mask": 0.9, "large_mask": 0.1}, "fits": {}}
    volume["fits"] = dict.fromkeys(voxels, band)
    (root / "volume.json").write_text(json.dumps(volume))
    gate = {
        "predicted_dice": {"WT": [0.5, 0.6], "TC": [0.5, 0.6]},
        "conformal_band": {"WT": [0.9, 0.95], "TC": [0.9, 0.95]},
        "ood_score": [0.1, 0.3],
        "calibration_n": 10,
        "caution_quantile": 0.1,
        "refuse_quantile": 0.02,
    }
    (root / "gate.json").write_text(json.dumps(gate))

    paths = {
        "out_dir": "out",
        "scored_root": "scored",
        "labels": "labels",
        "prepared": "prepared.csv",
        "patients": "patients.csv",
        "volume_fits": "volume.json",
        "gate_thresholds": "gate.json",
        "checkpoint_manifest": "manifest.sha256",
    }
    cfg.merge_with({k: str(root / v) for k, v in paths.items()})
    cfg.merge_with(
        {
            "n_boot": 100,
            "conformal_fits": {m: str(root / "fits.csv") for m in MODELS},
            "brats_test": {m: str(root / "brats.npz") for m in MODELS},
        }
    )
    return cfg


def _strict(text: str) -> dict:
    def refuse(token: str) -> None:
        raise AssertionError(f"summary.json holds {token}")

    return json.loads(text, parse_constant=refuse)


def test_whole_run_on_a_fake_cohort(tmp_path: Path) -> None:
    cfg = _cohort(tmp_path)
    mod.run(cfg)
    out = tmp_path / "out"
    summary = _strict((out / "summary.json").read_text())

    bound = pd.read_csv(out / "bound.csv")
    deciding = bound[bound["decides"]]
    assert len(deciding) == 6
    assert deciding["miss_mean"].tolist() == pytest.approx([0.25] * 6)
    assert set(deciding["verdict"]) == {"VIOLATED"}
    # Half the level: the threshold fitted at 0.05 misses nothing, judged at 0.10.
    margin = pd.read_csv(out / "margin.csv")
    assert margin.loc[np.isclose(margin["promised"], 0.1), "kept"].all()
    # The threshold fitted at 0.10 misses a quarter, more than the 0.20 it is judged at.
    assert not margin.loc[np.isclose(margin["promised"], 0.2), "kept"].any()
    alarm = pd.read_csv(out / "alarm.csv")
    assert alarm["alarm_share"].tolist() == [0.0] * 6
    assert alarm["threshold"].tolist() == [0.05] * 6

    gate = pd.read_csv(out / "gate.csv").set_index("model").loc["neurovision"]
    assert (gate["refused"], gate["unusable"], gate["silent"]) == (2, 6, 5)
    assert gate["silent_share_of_accepted"] == pytest.approx(0.5)
    assert (gate["entropy_refused"], gate["entropy_silent"]) == (1, 5)
    assert summary["tool_rule"]["action"] == "refuse"

    groups = pd.read_csv(out / "lesion_groups.csv").set_index("group")
    everything = groups.loc["all"]
    assert (everything["n_lesions"], everything["n_patients"]) == (24, 12)
    assert everything["found_share"] == pytest.approx(18 / 24)
    assert everything["found_raw_share"] == 1.0
    assert summary["counts"]["lesions"] == summary["counts"]["lesions_in_archive_table"] == 24
    assert summary["counts"]["share_of_patients_with_a_false_piece"] == 0.0

    per_case = pd.read_csv(out / "per_case.csv")
    ours = per_case[per_case["model"] == "neurovision"].set_index("case_id")
    assert len(per_case) == 36
    assert ours.loc["M01", ["gate", "n_lesions", "n_found"]].tolist() == ["refuse", 2, 1]
    assert ours.loc["M02", "gate"] == "proceed"
    assert ours.loc["M00", "ref_cm3_WT"] == pytest.approx(0.032)
    assert per_case.loc[per_case["model"] == "nnunet_gatea", "gate"].isna().all()

    volume = pd.read_csv(out / "volume_range.csv").set_index("region")
    assert volume.loc["WT", ["n_misses", "answer"]].tolist() == [0, "not decided"]
    paired = pd.read_csv(out / "paired.csv")
    assert paired["diff_mean"].tolist() == [0.0] * 3
    for name in ("by_size", "size_share", "false_pieces", "accuracy", "lesions"):
        assert len(pd.read_csv(out / f"{name}.csv"))

    assert [p["number"] for p in summary["predictions"]] == list(range(1, 8))
    assert all(isinstance(p["held"], bool) for p in summary["predictions"])
    assert summary["left_out"] == [{"id": "M99", "reason": "wrong grid"}]
    assert summary["label"] == "exploratory"
    assert summary["answers"]["q6_lesions"]["added_when_the_script_was_written"] == [
        "in_any_tumour"
    ]


def test_size_reweighting_by_hand() -> None:
    edges = [0, 1, 5, 20]
    # Metastases: three under 1 cm3, one of 2 cm3, one over 20 (no BraTS case that large).
    mets = np.array([0.5, 0.5, 0.5, 2.0, 30.0]), np.array([0.6, 0.6, 0.6, 0.2, 0.9])
    # BraTS: one under 1, three of 2 cm3, one of 10 (no metastasis that size), one empty.
    brats = np.array([0.5, 2, 2, 2, 10.0, 0.0]), np.array([0.2, 0.0, 0.0, 0.0, 1.0, np.nan])
    row = mod.size_share(*mets, *brats, edges)
    assert row["observed"] == pytest.approx(0.5)  # (3 x 0.6 + 0.2) / 4
    assert row["brats"] == pytest.approx(0.05)  # 0.2 / 4
    assert row["reweighted"] == pytest.approx(0.3)  # 1/4 x 0.6 + 3/4 x 0.2
    assert row["explained"] == pytest.approx(0.2 / 0.45)
    assert (row["n_mets"], row["n_brats"], row["smallest_group_mets"]) == (4, 4, 1)
    assert row["groups_used"] == "0 1"
    no_excess = mod.size_share(mets[0], np.zeros(5), *brats, edges)
    assert np.isnan(no_excess["explained"])


def test_group_means_equal_those_of_size_rows() -> None:
    sizes = [500, 900, 2000, 6000, 25000, 30000, 0]
    curves = [_curve(f"C{i}", "WT", n) for i, n in enumerate(sizes)]
    fits = pd.DataFrame(
        [{"region": "WT", "alpha": 0.1, "guarantee": "crc", "empty": "exclude", "threshold": 0.5}]
    )
    edges = [0.0, 1.0, 5.0, 20.0]
    rows = mod.size_rows(
        {"WT": curves}, [c.case_id for c in curves], fits, 0.1, {"WT": "exclude"}, edges, 20, 0
    )
    size = np.array(sizes) / 1000
    means, counts = mod.group_means(size, mod.miss_at(curves, 0.5, "exclude"), edges)
    assert means.tolist() == pytest.approx([r["miss_mean"] for r in rows])
    assert counts.tolist() == [r["n_scans"] for r in rows] == [2, 1, 1, 2]


def test_lesion_finding() -> None:
    label = np.zeros((12, 12, 12), np.uint8)
    for i in range(3):
        label[i, i, i] = 3  # touching only at corners: one lesion of 3 voxels
    label[0, 0, 10:12] = 3  # 2 voxels: not a lesion
    label[5, 0, 0:4] = 1
    label[7, 0, 0:4] = 3
    label[9, 0, 0:4] = 3
    label[11, 0, 0:4] = 3
    shown = np.zeros_like(label)
    shown[5, 0, 0:2] = 3  # half of the second lesion
    shown[7, 0, 0] = 1  # one voxel of the third
    shown[11, 0, 0:4] = 2  # the fifth is called oedema
    shown[0, 0, 10] = 3  # touches the 2-voxel reference piece: not a false piece
    shown[5, 8, 8] = shown[5, 9, 9] = 1  # one false piece of 2 voxels
    raw = shown.copy()
    raw[9, 0, 0] = 3  # the fourth is drawn, then removed as too small

    lesions = pd.DataFrame(mod.find_lesions(label, shown, raw, 3))
    assert lesions["voxels"].tolist() == [3, 4, 4, 4, 4]
    assert lesions["diameter_mm"].iloc[0] == pytest.approx(2 * (9 / (4 * np.pi)) ** (1 / 3))
    assert lesions["found"].tolist() == [False, True, True, False, False]
    assert lesions["found_raw"].tolist() == [False, True, True, True, False]
    assert lesions["half_covered"].tolist() == [False, True, False, False, False]
    assert lesions["in_any_tumour"].tolist() == [False, True, True, False, True]
    assert mod.false_pieces(label, shown) == (1, 2)


def _lesions(rows: list[tuple[str, float, bool]]) -> pd.DataFrame:
    flags = ("found_raw", "half_covered", "in_any_tumour")
    return pd.DataFrame(
        [
            {"case_id": c, "diameter_mm": d, "found": f, **dict.fromkeys(flags, f)}
            for c, d, f in rows
        ]
    )


def test_group_intervals_resample_patients() -> None:
    one = _lesions([("a", 3.0, True), ("a", 3.0, False)])
    groups = mod.lesion_groups(one, ["a", "b", "c"], [0, 5, 10], 200, 0).set_index("group")
    assert list(groups.index) == ["under 5 mm", "5 to under 10 mm", "10 mm and more", "all"]
    small = groups.loc["under 5 mm"]
    # Draws without patient a have no lesion and are dropped; all others give one half.
    assert small[["found_share", "found_ci_lo", "found_ci_hi"]].tolist() == [0.5, 0.5, 0.5]
    assert (small["n_lesions"], small["n_patients"]) == (2, 1)
    assert np.isnan(groups.loc["10 mm and more", "found_share"])

    two = _lesions([("a", 12.0, True)] * 3 + [("b", 12.0, False)])
    large = mod.lesion_groups(two, ["a", "b"], [0, 5, 10], 500, 0).set_index("group")
    large = large.loc["10 mm and more"]
    # Lesions are pooled (3 of 4), but a draw of patients can be all a or all b.
    assert large[["found_share", "found_ci_lo", "found_ci_hi"]].tolist() == [0.75, 0.0, 1.0]


def test_alarm_share_at_both_ends() -> None:
    assert mod.alarm_share(np.ones(12), 10, 1000, 0.10, 21, 10.0, 42) == 1.0
    assert mod.alarm_share(np.zeros(12), 10, 1000, 0.10, 21, 10.0, 42) == 0.0
    with pytest.raises(ValueError, match="must be outlined"):
        mod.alarm_share(np.zeros(9), 10, 10, 0.10, 21, 10.0, 42)


def test_check_same_patients_in_every_model(tmp_path: Path) -> None:
    cfg = _cohort(tmp_path)
    path = tmp_path / "scored/nnunet_gatea/none/level0/per_case.csv"
    pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="not the kept patients"):
        mod.load_inputs(cfg)


def test_check_reference_volumes_against_the_archive(tmp_path: Path) -> None:
    cfg = _cohort(tmp_path)
    table = pd.read_csv(tmp_path / "patients.csv")
    table.loc[0, "enhancing_ml"] = 0.026
    table.to_csv(tmp_path / "patients.csv", index=False)
    with pytest.raises(ValueError, match="differs from the masks"):
        mod.load_inputs(cfg)


def test_masks_in_another_frame_are_refused(tmp_path: Path) -> None:
    cfg = _cohort(tmp_path)
    label, _ = _masks()
    np.savez_compressed(tmp_path / "labels" / "M04.npz", label=label[::-1])
    with pytest.raises(ValueError, match="M04: reference and mask are not in the same frame"):
        mod.run(cfg)


def test_check_frozen_weights(tmp_path: Path) -> None:
    cfg = _cohort(tmp_path)
    meta = tmp_path / "scored/baseline_unet3d/none/level0/shard_meta.json"
    meta.write_text(json.dumps({"checkpoint_sha256": "f" * 64}))
    with pytest.raises(ValueError, match="not the frozen ones"):
        mod.load_inputs(cfg)


def test_check_a_finished_run_is_not_overwritten(tmp_path: Path) -> None:
    cfg = _cohort(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="already holds"):
        mod.load_inputs(cfg)
    cfg.overwrite = True
    assert len(mod.load_inputs(cfg)[0]) == 3


def test_tool_rule_in_both_directions() -> None:
    yes = mod.tool_rule("INCONCLUSIVE", 1, 10)  # exactly 10% is allowed
    assert yes["action"] == "accept with a caution"
    assert yes["unusable_among_accepted"] == pytest.approx(0.1)
    assert mod.tool_rule("VIOLATED", 0, 10)["action"] == "refuse"
    assert mod.tool_rule("HOLDS", 2, 10)["action"] == "refuse"
    assert mod.tool_rule("HOLDS", 0, 0)["action"] == "refuse"  # nothing accepted


def _held(good: bool) -> list[bool]:
    """Predictions on tables that sit just on the holding or the failing side of every limit."""
    violated = ["VIOLATED"] * (5 if good else 4)
    bound = pd.DataFrame({"decides": True, "verdict": violated + ["HOLDS"] * (6 - len(violated))})
    share = pd.DataFrame(
        {"model": ["neurovision"], "region": ["TC"], "explained": [0.51 if good else 0.5]}
    )
    kept = [True] * (3 if good else 4)
    margin = pd.DataFrame({"promised": 0.1, "kept": kept + [False] * (6 - len(kept))})
    alarm = pd.DataFrame(
        {"model": list(MODELS), "region": "TC", "alarm_share": [0.8, 0.9, 1.0 if good else 0.79]}
    )
    volume = pd.DataFrame({"region": ["WT"], "answer": ["fails" if good else "not decided"]})
    gate = pd.DataFrame(
        {
            "model": ["neurovision"],
            "refused_share": [0.24 if good else 0.25],
            "silent_share": [0.16],
        }
    )
    groups = pd.DataFrame({"found_share": [0.24 if good else 0.25, 0.5, 0.9, 0.6]})
    rows = mod.predictions(bound, share, margin, alarm, volume, gate, groups, 0.1)
    return [r["held"] for r in rows]


def test_predictions_hold_and_fail() -> None:
    assert _held(True) == [True] * 7
    assert _held(False) == [False] * 7
