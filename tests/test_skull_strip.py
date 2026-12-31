"""Tests for scripts/skull_strip_{study,score}.py: tiny arrays, no HD-BET."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from tests.script_loader import load_script

study = load_script("skull_strip_study")
score = load_script("skull_strip_score")


def _box(shape: tuple[int, ...], *spans: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    out[tuple(slice(a, b) for a, b in spans)] = True
    return out


# --- study script ---------------------------------------------------------------------------


def test_masks_survive_the_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    masks = {"B1": rng.random((5, 7, 3)) > 0.5, "B6": rng.random((5, 7, 3)) > 0.2}
    study.save_masks(tmp_path / "m.npz", masks)
    back = study.load_masks(tmp_path / "m.npz")
    assert set(back) == set(masks)
    for name, mask in masks.items():
        np.testing.assert_array_equal(back[name], mask)


def test_write_case_masks_the_images_and_keeps_the_label(tmp_path: Path) -> None:
    shape = (12, 12, 12)
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])  # the benchmark orientation
    rng = np.random.default_rng(1)
    case_dir = tmp_path / "caseX"
    case_dir.mkdir()
    for sequence in study.SEQUENCES:
        data = rng.uniform(1, 2, shape).astype(np.float32)
        nib.save(nib.Nifti1Image(data, affine), str(case_dir / f"{sequence}.nii.gz"))
    label = np.zeros(shape, dtype=np.uint8)
    label[4:6, 4:6, 4:6] = 3
    nib.save(nib.Nifti1Image(label, affine), str(case_dir / "carried_label.nii.gz"))
    study.write_case(case_dir, _box(shape, (2, 10), (2, 10), (2, 10)), tmp_path / "out")
    image = np.load(tmp_path / "out" / "caseX" / "image.npy")
    assert image.shape == (4, 8, 8, 8)  # cropped to the brain mask
    assert int((np.load(tmp_path / "out" / "caseX" / "label.npy") == 3).sum()) == 8


def test_read_studies_pads_the_rsna_number(tmp_path: Path) -> None:
    path = tmp_path / "p.csv"
    path.write_text("case_id,rsna_id\nBraTS2021_00009,9\nBraTS2021_00002,00002\n")
    assert study.read_studies(path) == [("BraTS2021_00002", "00002"), ("BraTS2021_00009", "00009")]


# --- scoring ---------------------------------------------------------------------------------


def test_halves_are_disjoint_fixed_and_complete() -> None:
    ids = [f"c{i:02d}" for i in range(90)]
    a, b = score.halves(ids)
    assert len(a) == len(b) == 45 and set(a) | set(b) == set(ids) and not set(a) & set(b)
    assert score.halves(list(reversed(ids))) == (a, b)


def test_measures_by_hand() -> None:
    shape = (10, 10, 10)
    reference_brain = _box(shape, (0, 10), (0, 10), (0, 5))
    brain = _box(shape, (0, 10), (0, 10), (1, 10))  # misses layer 0, adds layers 5 to 9
    label = np.zeros(shape, dtype=np.uint8)
    label[0:2, 0:2, 0:4] = 2  # 16 voxels, 4 of them in layer 0
    label[0, 0, 0:2] = 3  # 2 voxels, 1 in layer 0
    inner = _box(shape, (3, 7), (3, 7), (0, 4))  # 64 voxels, 16 in layer 0
    m = score.mask_measures(brain, label, reference_brain, inner)
    assert m["lost_WT"] == 4 / 16 and m["lost_ET"] == 1 / 2 and m["lost_TC"] == 1 / 2
    # Layers 5 and 6 are within 2 mm of the benchmark brain; 7, 8, 9 are extra: 3 of 9 layers.
    assert m["extra"] == pytest.approx(3 / 9)
    assert m["brain_dice"] == pytest.approx(2 * 400 / (900 + 500))
    assert m["inner_missing"] == 16 / 64


def _half_a(bitten: dict[str, int], extra: dict[str, float]) -> pd.DataFrame:
    rows = []
    for name, k in bitten.items():
        for i in range(50):
            rows.append({"candidate": name, "lost_WT": 0.5 if i < k else 0.0, "extra": extra[name]})
    return pd.DataFrame(rows)


def test_choice_prefers_fewer_passes_within_two_points() -> None:
    extra = dict.fromkeys(score.PASS_COUNT, 0.01)
    extra["B5"] = 0.005
    # Of 50: B6 bites 1 (2%), B4 and B5 2 (4%, within 2 points), B3 3 (6%, outside).
    bitten = {"B1": 13, "B2": 9, "B3": 3, "B4": 2, "B5": 2, "B6": 1, "B7": 4}
    result = score.choose(_half_a(bitten, extra))
    assert result["eligible"] == ["B4", "B5", "B6"]
    assert result["chosen"] == "B5"  # two passes like B4, less extra tissue


def test_amended_choice_keeps_the_brain_and_skips_what_needs_a_graphics_card() -> None:
    def rows(name: str, bitten: int, brain_dice: float) -> list[dict]:
        lost = [0.5] * bitten + [0.0] * (100 - bitten)
        return [{"candidate": name, "lost_WT": v, "brain_dice": brain_dice} for v in lost]

    table = pd.DataFrame(
        rows("B3", 0, 0.70) + rows("B6", 2, 0.90) + rows("T5", 1, 0.88) + rows("B8", 0, 0.99)
        + rows("T1", 3, 0.95) + rows("S0", 0, 0.98)
    )  # fmt: skip
    out = score.choose_amended(table)
    # B3 bites least but loses brain; T1 has the best brain but bites 3 points more often.
    assert (out["chosen"], out["eligible"]) == ("B6", ["B3", "B6", "T5"])
    assert out["candidates"]["B8"]["mean_brain_dice"] == pytest.approx(0.99)  # reported
    assert out["candidates"]["S0"]["mean_brain_dice"] == pytest.approx(0.98)  # no head can use it


def test_candidates_that_feed_hd_bet_the_same_way_share_one_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake(files: dict, methods: list, device: str, *, to_template: bool, mirroring: bool):
        calls.append((tuple(methods), to_template, mirroring))
        return {m: np.full(1, to_template) for m in methods}

    monkeypatch.setattr(study, "brain_masks", fake)
    out = study.candidate_masks({}, ["T1", "B1", "T6", "B8"], "cpu")
    assert list(out) == ["T1", "B1", "T6", "B8"]
    assert calls == [
        (("t1ce",), False, False),
        (("t1ce_five_networks",), False, True),
        (("t1ce", "all_sequences"), True, False),
    ]
    assert [bool(out[n][0]) for n in out] == [True, False, True, False]


def test_alarm_is_set_on_clean_studies_of_half_a_only() -> None:
    table = pd.DataFrame(
        {
            "case_id": ["a1", "a2", "a3", "b1", "b2", "b3"],
            "candidate": "B1",
            "lost_WT": [0.0, 0.05, 0.6, 0.5, 0.4, 0.0],
            "inner_missing": [0.01, 0.03, 0.40, 0.20, 0.02, 0.05],
        }
    )
    out = score.alarm(table, ["a1", "a2", "a3"])
    assert out["threshold"] == 0.03 and out["n_clean_half_a"] == 2
    assert out["B1"] == {"bitten": 2, "caught": 1, "false_flags": 1, "fired": 2, "n": 3}


def test_paired_test_and_share() -> None:
    first = np.array([True] * 8 + [False] * 4)
    second = np.array([False] * 7 + [True] + [False] * 4)
    out = score.paired(first, second)
    assert (out["only_first"], out["only_second"]) == (7, 0)
    assert out["p"] == pytest.approx(2 * 0.5**7)
    assert score.paired(first, first)["p"] == 1.0
    assert score.share(first)["share"] == pytest.approx(8 / 12)


def test_volume_measures_by_hand() -> None:
    none = {"q_lo": 0.0, "q_hi": 0.0, "level": 0.9, "n": 1}
    wide = {"q_lo": -1.0, "q_hi": 1.0, "level": 0.9, "n": 1}
    band = {"q": 0.0, "level": 0.9, "n": 1}
    fits = {
        r: {"0.90": {"ratio": {"F1": wide if r == "WT" else none}, "band": {"F3": band}}}
        for r in score.REGIONS
    }
    scored = pd.DataFrame({"case_id": ["x", "y"]})
    bench = pd.DataFrame({"case_id": ["y", "x"]})
    for r in score.REGIONS:
        scored[f"pred_voxels_{r}"] = [50_000.0, 100.0]
        scored[f"dice_{r}"] = [0.9, 0.1]
        bench[f"vol_pred_{r}_ml"] = [0.2, 100.0]
        bench[f"vol_ref_{r}_ml"] = [0.1, 90.0]
    curves = {r: {"x": (40.0, 95.0), "y": (0.0, 0.05)} for r in score.REGIONS}
    out = score.volume_measures(scored, bench, curves, fits).set_index("case_id")
    assert out.loc["x", "ratio_WT"] == 0.5 and np.isnan(out.loc["y", "ratio_WT"])
    assert out["in_f1_WT"].tolist() == [True, True] and out["in_f1_ET"].tolist() == [False, True]
    assert out["in_f3_TC"].tolist() == [True, False]
    summary = score.summarise_volumes(out.reset_index())
    assert summary["lost_over_30pct_WT"]["k"] == 1 and summary["lost_over_30pct_WT"]["n"] == 1


def test_offset_check_by_hand() -> None:
    ids = ["a", "b", "c", "d"]
    bench = pd.DataFrame({"case_id": ids, **{f"dice_{r}": 0.9 for r in score.REGIONS}})
    scored = pd.DataFrame({"case_id": ids, "dice_WT": [0.9, 0.8, 0.7, 0.6], "dice_TC": [0.9] * 4})
    scored["dice_ET"] = [0.6, 0.7, 0.8, 0.9]
    scored.loc[0, "dice_TC"] = 0.8
    offsets = pd.DataFrame(
        {
            "case_id": ids[::-1],
            "shift_mm": [8.0, 4.0, 2.0, 1.0],
            "rotation_deg": [1.0, 2.0, 3.0, 9.0],
        }
    )
    out = score.offset_check(scored, bench, offsets)
    assert out["n"] == 4 and out["shift_mm"]["median"] == 3.0 and out["rotation_deg"]["max"] == 9.0
    # Shift 1, 2, 4, 8 mm for a, b, c, d: the whole tumour gets worse with it, the ring better.
    assert out["shift_mm"]["WT"]["rho"] == pytest.approx(-1.0)
    assert out["shift_mm"]["ET"]["rho"] == pytest.approx(1.0)
    assert out["shift_mm"]["WT"]["mean_change_near_half"] == pytest.approx(-0.05)
    assert out["shift_mm"]["WT"]["mean_change_far_half"] == pytest.approx(-0.25)
