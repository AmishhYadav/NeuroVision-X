"""Tests for the reading kit: what the page gets, that it stays blinded, and the counting."""

from __future__ import annotations

import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from neurovision.reader_kit import build
from neurovision.reader_kit.score import (
    compare_diameters,
    read_answers,
    score,
    unblind,
    weighted_kappa,
)

SHAPE = (12, 14, 6)  # x, y, z


def _save(path: Path, volume: np.ndarray, codes: str = "LPS") -> Path:
    affine = np.diag([-1.0 if c in "LP" else 1.0 for c in codes] + [1.0])
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(volume, affine), path)
    return path


def _case(root: Path, name: str, tool_size: int) -> dict[str, str]:
    """A block of head; the tool draws `tool_size` voxels in x, the reference always 2."""
    head = np.zeros(SHAPE, dtype=np.float32)
    head[2:10, 2:12, 1:5] = np.arange(8, dtype=np.float32)[:, None, None] + 100.0
    for sequence in build.SEQUENCES:
        _save(root / name / f"{sequence}.nii.gz", head)
    masks = {}
    for who, size in (("tool", tool_size), ("reference", 2)):
        mask = np.zeros(SHAPE, dtype=np.uint8)
        mask[4 : 4 + size, 5:8, 2:4] = 3
        masks[who] = str(_save(root / name / f"{who}.nii.gz", mask))
    return {"case_id": name, "images": str(root / name), **masks}


def _js(path: Path):
    return json.loads(re.sub(r"^[^=]+= ", "", path.read_text()).rstrip().rstrip(";"))


@pytest.mark.parametrize("codes", ["LPS", "RAS", "LAS"])
def test_every_file_is_shown_nose_up_with_the_right_side_on_the_left(tmp_path, codes) -> None:
    volume = np.zeros((4, 5, 3), dtype=np.float32)
    right = 0 if codes[0] == "L" else -1  # the axis runs towards L, so its start is the right side
    front = 0 if codes[1] == "P" else -1
    volume[right, front, -1] = 1.0  # right, front, top
    shown = build.load_axial(_save(tmp_path / "v.nii.gz", volume, codes))
    assert shown.shape == (3, 5, 4)
    assert np.argwhere(shown).tolist() == [[2, 0, 0]]


@pytest.mark.parametrize("codes", ["LPS", "RAS", "SLP"])
def test_lengths_are_measured_in_the_plane_the_page_shows(tmp_path, codes) -> None:
    size = {"L": 0.5, "R": 0.5, "P": 0.5, "A": 0.5, "S": 3.0}
    axis = {"L": 0, "R": 0, "P": 1, "A": 1, "S": 2}
    affine = np.zeros((4, 4))
    affine[3, 3] = 1.0
    for column, code in enumerate(codes):
        affine[axis[code], column] = -size[code] if code in "LP" else size[code]
    # A bar of 21 voxels from left to right, 11 from front to back, on 4 slices.
    extent = [{0: 21, 1: 11, 2: 4}[axis[code]] for code in codes]
    volume = np.zeros([n + 2 for n in extent], dtype=np.uint8)
    volume[tuple(slice(1, 1 + n) for n in extent)] = 3
    path = tmp_path / "v.nii.gz"
    nib.save(nib.Nifti1Image(volume, affine), path)

    assert build.axial_spacing(path) == pytest.approx((3.0, 0.5, 0.5))
    long_mm, across_mm = build.diameters(path)
    assert long_mm == pytest.approx(0.5 * (np.hypot(20, 10) + 1))  # the diagonal of the bar
    assert 0 < across_mm < long_mm

    affine[:, codes.index(next(c for c in codes if c in "PA"))] *= 2.0
    nib.save(nib.Nifti1Image(volume, affine), path)
    with pytest.raises(ValueError, match="not square"):
        build.axial_spacing(path)


def test_the_page_finds_every_slice_in_the_picture() -> None:
    volume = np.arange(5, dtype=np.uint8)[:, None, None] * np.ones((5, 2, 3), dtype=np.uint8)
    picture = build.mosaic(volume, columns=2)
    assert picture.shape == (6, 6)
    for index in range(5):
        top, left = divmod(index, 2)
        assert (picture[top * 2 : top * 2 + 2, left * 3 : left * 3 + 3] == index).all()
    assert (picture[4:, 3:] == 0).all()


def test_an_outline_runs_around_the_marked_pixels() -> None:
    mask = np.zeros((3, 10, 12), dtype=bool)
    mask[1, 2:5, 6:9] = True  # rows 2 to 4, columns 6 to 8
    mask[2, 0, 0] = True  # one pixel in the corner
    empty, square, corner = build.outlines(mask)
    assert empty == []
    x, y = np.array(square[0][::2]) / 10, np.array(square[0][1::2]) / 10
    assert (x.min(), x.max()) == pytest.approx((5.5, 8.5), abs=0.11)
    assert (y.min(), y.max()) == pytest.approx((1.5, 4.5), abs=0.11)
    assert len(corner) == 1  # it neither vanishes nor stays open at the border
    assert corner[0][:2] == corner[0][-2:]


def test_the_box_ignores_noise_in_the_air_but_never_cuts_an_outline() -> None:
    gray = np.zeros((1, 20, 30, 30), dtype=np.uint8)
    gray[0, 5:15, 8:22, 8:22] = 120
    gray[0, 0, 0, 0] = 255  # one bright voxel in the air
    masks = np.zeros((1, 20, 30, 30), dtype=bool)
    masks[0, 10, 10, 26] = True
    box = build.visible_box(gray, masks, margin=1)
    assert box == (slice(4, 16), slice(7, 23), slice(7, 28))
    with pytest.raises(ValueError, match="show anything"):
        build.visible_box(np.zeros_like(gray), np.zeros_like(masks))


def test_the_letters_are_balanced_and_repeatable() -> None:
    letters = build.assign_letters(51, seed=3)
    assert abs(letters.count("A") - letters.count("B")) == 1
    assert letters == build.assign_letters(51, seed=3) != build.assign_letters(51, seed=4)


def test_the_reader_gets_no_name_and_no_key(tmp_path) -> None:
    cases = pd.DataFrame([_case(tmp_path / "in", f"PATIENT_{i}", 3 + i) for i in range(4)])
    out = tmp_path / "out"
    key = build.build_kit(cases.assign(verdict="PROCEED"), out, title="T", credit="C", seed=1)

    assert sorted(p.name for p in out.iterdir()) == ["key.csv", "kit"]
    for file in (out / "kit").rglob("*"):
        assert "PATIENT" not in str(file.relative_to(out))
        if file.suffix in (".js", ".html"):
            text = file.read_text()
            assert "PATIENT" not in text and "tool_is" not in text and "PROCEED" not in text
    listed = _js(out / "kit/cases.js")
    assert listed["kit"] == key["kit"].iloc[0] == pd.read_csv(out / "key.csv", dtype=str)["kit"][0]
    assert [c["id"] for c in listed["cases"]] == ["01", "02", "03", "04"]
    assert sorted(key["case_id"]) == sorted(cases["case_id"])
    assert sorted(key["tool_is"]) == ["A", "A", "B", "B"]
    assert all(c["mm"] == 1.0 for c in listed["cases"])
    # The reference is 2 x 3 voxels in the slice, the tool 3 to 6 x 3.
    assert key["reference_long_mm"].tolist() == pytest.approx([np.sqrt(1 + 4) + 1] * 4)
    widths = [3 + int(name[-1]) for name in key["case_id"]]
    assert key["tool_long_mm"].tolist() == pytest.approx([np.hypot(w - 1, 2) + 1 for w in widths])

    # The key is right: the wider outline is the tool's, and by as much as it was drawn wider.
    for row in key.itertuples():
        drawn = _js(out / "kit/cases" / row.case / "outlines.js")
        width = {}
        for letter in "AB":
            line = next(lines[0] for lines in drawn[letter]["ET"] if lines)
            width[letter] = (max(line[::2]) - min(line[::2])) / 10
        other = "B" if row.tool_is == "A" else "A"
        assert width[row.tool_is] == pytest.approx(3 + int(row.case_id[-1]), abs=0.11)
        assert width[other] == pytest.approx(2, abs=0.11)

    with pytest.raises(FileExistsError):
        build.build_kit(cases, out, title="T", credit="C", seed=1)


def test_the_page_needs_no_network() -> None:
    text = build.PAGE.read_text()
    assert "http" not in text and "@import" not in text and "//cdn" not in text


def test_a_missing_file_is_named(tmp_path) -> None:
    row = _case(tmp_path, "P", 3)
    Path(row["reference"]).unlink()
    pd.DataFrame([row]).to_csv(tmp_path / "list.csv", index=False)
    with pytest.raises(FileNotFoundError, match="P: .*reference"):
        build.read_case_list(tmp_path / "list.csv")


KEY = pd.DataFrame(
    {
        "kit": "k",
        "case": ["01", "02", "03", "04"],
        "tool_is": ["A", "B", "A", "B"],
        "case_id": ["w", "x", "y", "z"],
        "verdict": ["PROCEED", "REFUSE", "PROCEED_WITH_CAUTION", "PROCEED"],
        "tool_long_mm": [30.0, 20.0, 0.0, 12.0],
        "tool_across_mm": [20.0, 10.0, 0.0, 10.0],
        "reference_long_mm": [33.0, 20.0, 15.0, 0.0],
        "reference_across_mm": [20.0, 10.0, 11.0, 0.0],
    }
)


def _answers(
    path: Path,
    reader: str,
    ratings: list,
    prefer: list,
    computer: list,
    lines: list | None = None,
) -> Path:
    n = len(ratings)
    lines = lines or [(30.0, 20.0)] * n
    table = pd.DataFrame(
        {
            "kit": "k",
            "reader": reader,
            "years": 9,
            "case": KEY["case"][:n],
            "rating_A": [r[0] for r in ratings],
            "rating_B": [r[1] for r in ratings],
            "prefer": prefer,
            "computer": computer,
            "measured": ["lines" if pair else "none" for pair in lines],
            "long_mm": [pair[0] if pair else np.nan for pair in lines],
            "across_mm": [pair[1] if pair else np.nan for pair in lines],
            "seconds_measure": 40,
            **{f"{p}_{x}": np.nan for p in ("missed", "healthy", "core") for x in "AB"},
            "seconds": 100,
            "comment": "",
        }
    )
    table.loc[0, "missed_A"] = 1
    table.to_csv(path, index=False)
    return path


def test_counting_by_hand(tmp_path) -> None:
    # The tool is A, B, A, B. Its ratings: 3, 4, 1, 2. The reference: 1, 2, 2, 3.
    ratings = [(3, 1), (2, 4), (1, 2), (3, 2)]
    lines = [(33.0, 25.0), (20.0, 10.0), None, (15.0, 10.0)]
    path = _answers(
        tmp_path / "r1.csv",
        "R1",
        ratings,
        ["B", "A", "A", "same"],
        ["A", "A", "unsure", "B"],
        lines,
    )
    rows = unblind(read_answers([path], KEY), KEY)
    assert rows["rating_tool"].tolist() == [3, 4, 1, 2]
    assert rows["rating_reference"].tolist() == [1, 2, 2, 3]
    assert rows["prefers"].tolist() == ["reference", "reference", "tool", "same"]
    assert rows["guess"].tolist() == ["right", "wrong", "unsure", "right"]
    assert rows["missed_tool"].tolist() == [1, 0, 0, 0]
    assert rows["missed_reference"].sum() == 0

    result = score(rows, n_boot=500)
    one = result["readers"]["R1"]
    assert (one["accepted"]["tool"]["k"], one["accepted"]["reference"]["k"]) == (2, 3)
    assert one["prefers"] == {"tool": 1, "reference": 2, "same": 1}
    # Rejected: 01 (PROCEED) and 02 (REFUSE). Accepted: 03 (caution) and 04 (PROCEED).
    assert one["gate"]["rejected_and_warned"]["k"] == 1
    assert one["gate"]["accepted_and_warned"]["k"] == 1
    # Against the tool: 33 x 25 and 30 x 20, 20 x 10 twice, none twice, 15 x 10 and 12 x 10.
    against = one["diameters_against"]["tool"]
    assert (against["cases"], against["both"]) == (4, 3)
    assert (against["only_first"], against["only_second"]) == (0, 0)
    assert against["median_apart_long_mm"] == pytest.approx(3.0)  # 3, 0, 3
    assert against["median_apart_across_mm"] == pytest.approx(0.0)  # 5, 0, 0
    # 825 against 600 is 1.375 times as much; 150 against 120 is 1.25 times, not more than 25%.
    assert (against["product_off"]["k"], against["product_off"]["n"]) == (1, 3)
    # The reference has a tumour in the third case and none in the fourth.
    reference = one["diameters_against"]["reference"]
    assert (reference["both"], reference["only_first"], reference["only_second"]) == (2, 1, 1)
    assert result["all_readers"]["tool_minus_reference"]["mean"] == pytest.approx(-0.25)
    assert result["all_readers"]["tool_over_reference"]["mean"] == pytest.approx(-0.25)
    assert result["agreement"] == []


def test_two_readers_and_an_unfinished_case(tmp_path) -> None:
    first = _answers(tmp_path / "1.csv", "R1", [(1, 1), (2, 3)], ["same", "A"], ["unsure"] * 2)
    second = _answers(tmp_path / "2.csv", "R2", [(4, 1), (2, 3)], ["B", None], ["A", "B"])
    rows = unblind(read_answers([first, second], KEY), KEY)
    assert len(rows) == 3  # R2 left the preference of case 02 open
    result = score(rows, n_boot=200)
    # Case 01: the difference is 0 for R1 and -1 for R2; case 02: -1 for R1 alone.
    assert result["all_readers"]["tool_minus_reference"]["mean"] == pytest.approx(-0.75)
    assert result["agreement"][0]["cases"] == 1
    assert result["agreement"][0]["tool"]["same_side"] == 0.0
    assert result["agreement"][0]["diameters"]["median_apart_long_mm"] == 0.0


def test_answers_that_do_not_fit_are_refused(tmp_path) -> None:
    good = _answers(tmp_path / "a.csv", "R1", [(1, 1)], ["A"], ["A"])
    with pytest.raises(ValueError, match="two answers"):
        read_answers([good, good], KEY)
    with pytest.raises(ValueError, match="kit"):
        read_answers([good], KEY.assign(kit="other"))
    bad = _answers(tmp_path / "b.csv", "R2", [(5, 1)], ["A"], ["A"])
    with pytest.raises(ValueError, match="rating_A"):
        read_answers([bad], KEY)
    for lines in [(10.0, 12.0)], [(10.0, np.nan)]:
        wrong = _answers(tmp_path / "c.csv", "R3", [(1, 1)], ["A"], ["A"], lines)
        with pytest.raises(ValueError, match="two diameters"):
            read_answers([wrong], KEY)


def test_two_measurements_with_nothing_in_common() -> None:
    out = compare_diameters(np.array([[0.0, 0.0], [12.0, 9.0]]), np.zeros((2, 2)))
    assert out == {"cases": 2, "only_first": 1, "only_second": 0, "both": 0}


def test_weighted_kappa() -> None:
    a = np.array([1, 2, 3, 4])
    assert weighted_kappa(a, a) == pytest.approx(1.0)
    # Observed distance: 1, 0, 1 and 0 steps. By chance, b is 2 or 4 with equal probability, so the
    # mean distance is ((1 + 0 + 1 + 2) / 4 + (3 + 2 + 1 + 0) / 4) / 2 = 1.25 steps.
    b = np.array([2, 2, 4, 4])
    observed = (1 + 0 + 1 + 0) / 4 / 3
    assert weighted_kappa(a, b) == pytest.approx(1 - observed / (1.25 / 3))
    assert np.isnan(weighted_kappa(np.array([1, 1]), np.array([1, 1])))
