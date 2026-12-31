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
from neurovision.reader_kit.score import read_answers, score, unblind, weighted_kappa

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
    }
)


def _answers(path: Path, reader: str, ratings: list, prefer: list, computer: list) -> Path:
    n = len(ratings)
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
    path = _answers(
        tmp_path / "r1.csv", "R1", ratings, ["B", "A", "A", "same"], ["A", "A", "unsure", "B"]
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


def test_answers_that_do_not_fit_are_refused(tmp_path) -> None:
    good = _answers(tmp_path / "a.csv", "R1", [(1, 1)], ["A"], ["A"])
    with pytest.raises(ValueError, match="two answers"):
        read_answers([good, good], KEY)
    with pytest.raises(ValueError, match="kit"):
        read_answers([good], KEY.assign(kit="other"))
    bad = _answers(tmp_path / "b.csv", "R2", [(5, 1)], ["A"], ["A"])
    with pytest.raises(ValueError, match="rating_A"):
        read_answers([bad], KEY)


def test_weighted_kappa() -> None:
    a = np.array([1, 2, 3, 4])
    assert weighted_kappa(a, a) == pytest.approx(1.0)
    # Observed distance: 1, 0, 1 and 0 steps. By chance, b is 2 or 4 with equal probability, so the
    # mean distance is ((1 + 0 + 1 + 2) / 4 + (3 + 2 + 1 + 0) / 4) / 2 = 1.25 steps.
    b = np.array([2, 2, 4, 4])
    observed = (1 + 0 + 1 + 0) / 4 / 3
    assert weighted_kappa(a, b) == pytest.approx(1 - observed / (1.25 / 3))
    assert np.isnan(weighted_kappa(np.array([1, 1]), np.array([1, 1])))
