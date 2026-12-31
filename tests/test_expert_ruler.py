"""Tests for scripts/expert_ruler.py: synthetic ratings, masks and a zip, answers worked by hand."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import struct
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from tests.script_loader import load_script

mod = load_script("expert_ruler")

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "analysis" / "expert_ruler.yaml"
HD_MEMBER = "HD-GLIO-AUTO-segmentation/native/segmentation_CT1_origspace.nii.gz"


def _config(tmp_path: Path, **overrides: object) -> DictConfig:
    cfg = OmegaConf.load(CONFIG)
    cfg.out_dir = str(tmp_path / "out")
    cfg.ratings_csv = str(tmp_path / "ratings.csv")
    cfg.masks_dir = str(tmp_path / "masks")
    cfg.manifest = str(tmp_path / "manifest.txt")
    cfg.n_resamples = 100
    for key, value in overrides.items():
        cfg[key] = value  # assignment replaces a whole block instead of merging into it
    return cfg


def _ratings_text(rows: list[tuple[str, str, str, str]]) -> str:
    """A ratings file of `(patient, visit, rating, rationale)` rows, six columns by position."""
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["Patient", "Date", "Days", "Non-measurable", "Rating", "Rationale"])
    for patient, visit, rating, rationale in rows:
        writer.writerow([patient, visit, "", "", rating, rationale])
    return "﻿" + text.getvalue()  # the real file starts with a byte-order mark


def _expected(visits: int, pairs: int, complete: int, patients: int) -> dict[str, int]:
    return {
        "visits_with_pairs": visits,
        "pairs": pairs,
        "complete_response": complete,
        "patients": patients,
    }


# ---------------------------------------------------------------------------
# 1. The ratings file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "pairs"),
    [
        ("12mm x 13mm", [(13, 12)]),
        ("10 x 16 mm", [(16, 10)]),
        ("15mm x 29m", [(29, 15)]),
        ("18 mmx 25mm", [(25, 18)]),
        ("22mm x 40 mm", [(40, 22)]),
        ("New: 11.5mm x 19.5mm, 13mm x 17mm", [(19.5, 11.5), (17, 13)]),
        ("CRET, 3 x larger than before", []),
    ],
)
def test_written_pairs(text: str, pairs: list[tuple[float, float]]) -> None:
    assert mod.written_pairs(text) == pairs


def test_visit_order() -> None:
    names = ["week-100", "week-061-1", "week-007", "week-061", "week-061-2"]
    ordered = ["week-007", "week-061", "week-061-1", "week-061-2", "week-100"]
    assert sorted(names, key=mod.visit_order) == ordered
    assert mod.visit_order("week-061-1") == (61, 1)
    with pytest.raises(ValueError, match="not a visit name"):
        mod.visit_order("week-6b")


def test_ratings_kinds_order_and_wrong_counts(tmp_path: Path) -> None:
    path = tmp_path / "ratings.csv"
    path.write_text(
        _ratings_text(
            [
                ("Patient-002", "week-010", " CR ", "nothing left"),
                ("Patient-001", "week-100", "Post-Op ", "CRET"),
                ("Patient-001", "week-020", "CR", "12mm x 13mm"),  # written pairs: not a CR
                ("Patient-001", "week-003", "Post-Op", "partial resection"),
                ("Patient-002", "week-002", "PD", "20 x 30 mm, 11 x 12mm"),
            ]
        ),
        encoding="utf-8",
    )
    ratings = mod.load_ratings(path, _expected(2, 3, 1, 2))
    assert ratings[["patient", "visit", "kind"]].values.tolist() == [
        ["Patient-001", "week-003", "other"],
        ["Patient-001", "week-020", "written"],
        ["Patient-001", "week-100", "cret"],
        ["Patient-002", "week-002", "written"],
        ["Patient-002", "week-010", "complete_response"],
    ]
    with pytest.raises(ValueError) as error:
        mod.load_ratings(path, _expected(2, 4, 1, 2))
    assert "'pairs': 4" in str(error.value) and "'pairs': 3" in str(error.value)


def test_a_visit_named_twice_is_left_out(tmp_path: Path) -> None:
    path = tmp_path / "ratings.csv"
    path.write_text(
        _ratings_text(
            [
                ("Patient-001", "week-005", "Post-Op", "CRET"),  # two examinations in one week,
                ("Patient-001", "week-005", "PD", "12mm x 13mm"),  # one image folder
                ("Patient-001", "week-009", "PD", "14mm x 15mm"),
            ]
        ),
        encoding="utf-8",
    )
    ratings = mod.load_ratings(path, _expected(2, 2, 0, 1))  # the file is still counted in full
    assert ratings["kind"].tolist() == ["ambiguous", "ambiguous", "written"]
    assert mod._names(ratings[ratings["kind"] == "ambiguous"]) == ["Patient-001/week-005"]


def test_expert_largest_pair_and_sum_of_three() -> None:
    ratings = pd.DataFrame(
        {
            "patient": ["a"],
            "visit": ["week-001"],
            "kind": ["written"],
            # products 100, 300 (first), 300, 50: the first of the tie gives the pair
            "pairs": [[(10.0, 10.0), (30.0, 10.0), (20.0, 15.0), (10.0, 5.0)]],
        }
    )
    row = mod._expert_table(ratings, ["a"]).iloc[0]
    assert (row["expert_long"], row["expert_short"]) == (30, 10)
    assert (row["expert_spd"], row["n_written"], row["half"]) == (700, 4, "choice")


# ---------------------------------------------------------------------------
# 2. Masks: slice axis, labels
# ---------------------------------------------------------------------------


def _affine(world_axes: tuple[int, int, int], spacing: tuple[float, ...]) -> np.ndarray:
    """An affine in which array axis `i` runs along world axis `world_axes[i]`."""
    affine = np.eye(4)
    affine[:3, :3] = 0.0
    for array_axis, world_axis in enumerate(world_axes):
        affine[world_axis, array_axis] = spacing[array_axis]
    return affine


@pytest.mark.parametrize(
    ("world_axes", "spacing", "axis"),
    [
        ((1, 2, 0), (1.0, 1.0, 1.0), 1),  # isotropic, stored as sagittal: still head-foot
        ((0, 1, 2), (0.9, 6.0, 0.9), 1),  # 6 mm coronal: as acquired
        ((1, 0, 2), (0.9, 0.9, 6.0), 2),  # 6 mm axial
        ((2, 1, 0), (1.0, 1.0, 2.0), 2),  # exactly twice as long counts as thick
        ((2, 1, 0), (1.0, 1.0, 1.9), 0),  # not yet thick: head-foot
    ],
)
def test_slice_axis(world_axes: tuple, spacing: tuple, axis: int) -> None:
    assert mod.slice_axis_of(_affine(world_axes, spacing), spacing, 2.0) == axis


def test_label_mapping_of_both_programs_and_an_unknown_code() -> None:
    programs = OmegaConf.load(CONFIG).programs
    data = np.array([0.0, 1.0, 2.0])
    hd = mod.classes_of(data, programs.hdglio.labels, Path("m.nii.gz"))
    assert hd.tolist() == [0, 2, 3] and hd.dtype == np.uint8
    codes = np.array([0, 1, 2, 3])
    deep = mod.classes_of(codes, programs.deepbratumia.labels, Path("m.nii.gz"))
    assert deep.tolist() == [0, 3, 1, 2]
    with pytest.raises(ValueError, match=r"m.nii.gz: unknown label codes \[3\]"):
        mod.classes_of(codes, programs.hdglio.labels, Path("m.nii.gz"))


def _cross(code: int) -> np.ndarray:
    """A plus sign on 6 slices: arms of 17 voxels along axis 0 and 11 along axis 1."""
    data = np.zeros((24, 24, 8), dtype=np.uint8)
    data[4:21, 12, 1:7] = code
    data[12, 7:18, 1:7] = code
    return data


def _ring(code: int) -> np.ndarray:
    """A square ring, 16 voxels wide and 2 thick, around an empty cavity."""
    data = np.zeros((24, 24, 8), dtype=np.uint8)
    data[2:18, 2:18, 1:7] = code
    data[4:16, 4:16, 1:7] = 0
    return data


def _save(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)


def test_measure_both_rules_resume_and_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path, stage="measure")
    _save(tmp_path / "masks" / "hdglio" / "Patient-001_week-000-1.nii.gz", _cross(2))
    _save(tmp_path / "masks" / "deepbratumia" / "Patient-001_week-000-1.nii.gz", _ring(1))
    mod.run(cfg)

    path = tmp_path / "out" / "measured" / "hdglio.csv"
    table = pd.read_csv(path).set_index("rule")
    row = table.loc["ends"]
    assert (row["patient"], row["visit"]) == ("Patient-001", "week-000-1")
    assert (row["long_mm"], row["short_mm"], row["spd_mm2"]) == (17, 11, 187)
    assert (row["slice_axis"], row["slice_index"], row["n_measurable"]) == (2, 1, 1)
    assert (row["et_voxels"], row["slice_mm"], row["in_plane_mm"]) == (162, 1, 1)
    assert bool(row["measurable"]) and not bool(row["thick"])

    ring = pd.read_csv(tmp_path / "out" / "measured" / "deepbratumia.csv").set_index("rule")
    assert ring.loc["ends", "long_mm"] == pytest.approx(np.hypot(15, 15) + 1)  # the diagonal
    assert ring.loc["inside", "long_mm"] < 18  # cannot cross the cavity: about one side

    real = mod.measure_mask
    seen: list[str] = []

    def spy(file: Path, *args: object) -> list[dict]:
        seen.append(file.name)
        return real(file, *args)

    monkeypatch.setattr(mod, "measure_mask", spy)
    _save(tmp_path / "masks" / "hdglio" / "Patient-002_week-004.nii.gz", np.zeros((8, 8, 4)))
    mod.run(cfg)
    assert seen == ["Patient-002_week-004.nii.gz"]  # finished masks are not measured again
    table = pd.read_csv(path)
    assert len(table) == 4
    empty = table[table["patient"] == "Patient-002"].iloc[0]
    assert (empty["long_mm"], empty["short_mm"], empty["slice_index"]) == (0, 0, -1)
    assert empty["spd_mm2"] == 0 and not empty["measurable"]

    seen.clear()
    cfg.overwrite = True
    mod.run(cfg)
    assert len(seen) == 3 and len(pd.read_csv(path)) == 4


def test_measure_refuses_an_unknown_label(tmp_path: Path) -> None:
    cfg = _config(tmp_path, stage="measure")
    _save(tmp_path / "masks" / "hdglio" / "Patient-009_week-000.nii.gz", _cross(7))
    with pytest.raises(ValueError, match="Patient-009_week-000.nii.gz: unknown label"):
        mod.run(cfg)


# ---------------------------------------------------------------------------
# 3. The numbers
# ---------------------------------------------------------------------------


def test_lins_concordance_by_hand() -> None:
    x, y = np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])
    # variances 2/3 and 8/3, covariance 4/3, means 2 and 4: (8/3) / (2/3 + 8/3 + 4)
    assert mod.concordance(x, y) == pytest.approx(4 / 11)
    assert mod.concordance(x, x) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("earlier", "later", "name"),
    [
        (100, 125, "growth"),
        (100, 124, "neither"),
        (100, 50, "shrinkage"),
        (100, 51, "neither"),
        (100, 0, "shrinkage"),
        (0, 1, "growth"),
        (0, 0, "neither"),
    ],
)
def test_change_classes(earlier: float, later: float, name: str) -> None:
    assert mod.change_class(earlier, later) == name


def test_halves_are_disjoint_stable_and_sized() -> None:
    names = [f"Patient-{i:03d}" for i in range(91)]
    choice, confirm = mod.split_halves(names, 42)
    assert (len(choice), len(confirm)) == (46, 45)
    assert set(choice) | set(confirm) == set(names) and not set(choice) & set(confirm)
    assert mod.split_halves(names[::-1] + names, 42) == (choice, confirm)
    order = np.random.default_rng(42).permutation(91)
    assert choice == sorted(names[i] for i in order[:46])


def test_interval_resamples_patients_not_visits() -> None:
    patients = np.array(["a"] * 4 + ["b"])
    values = np.array([0.0, 0.0, 0.0, 0.0, 10.0])
    low, high = mod.patient_interval(patients, lambda i: np.array([values[i].mean()]), 500, 42)
    # Drawing patient b twice (one time in four) gives a mean of 10, which visits almost never do.
    assert (low[0], high[0]) == (0.0, 10.0)


def test_errors_by_hand() -> None:
    rows = pd.DataFrame(
        {
            "patient": ["a", "a", "b"],
            "expert_long": [20.0, 30.0, 40.0],
            "expert_short": [10.0, 20.0, 30.0],
            "expert_spd": [200.0, 600.0, 1200.0],
            "long_mm": [23.0, 24.0, 0.0],  # errors +3, -6, -40
            "short_mm": [15.0, 21.0, 0.0],  # errors +5, +1, -30
            "spd_mm2": [300.0, 540.0, 0.0],  # 50%, 10%, 100%
            "measurable": [True, True, False],
        }
    )
    row = mod.error_row(rows, 5.0, 50, 42)
    assert (row["n_visits"], row["n_patients"]) == (3, 2)
    assert (row["long_median_error_mm"], row["long_median_abs_error_mm"]) == (-6, 6)
    assert (row["short_median_error_mm"], row["short_median_abs_error_mm"]) == (1, 5)
    assert row["mean_abs"] == 5.5
    assert row["long_share_within"] == pytest.approx(1 / 3)
    assert row["short_share_within"] == pytest.approx(2 / 3)  # exactly 5 mm is within
    assert row["spd_median_abs_diff_percent"] == 50
    assert row["share_measurable"] == pytest.approx(2 / 3)
    assert row["spd_concordance"] == pytest.approx(
        mod.concordance(rows["spd_mm2"].to_numpy(), rows["expert_spd"].to_numpy())
    )
    assert row["long_median_abs_error_mm_lo"] <= 6 <= row["long_median_abs_error_mm_hi"]
    assert mod.error_row(rows.iloc[:0], 5.0, 50, 42)["n_visits"] == 0


def test_change_and_nothing_by_hand() -> None:
    rows = pd.DataFrame(
        {
            "patient": ["a", "a", "a", "b", "b"],
            "expert_spd": [100.0, 200.0, 90.0, 400.0, 420.0],  # growth, shrinkage; neither
            "spd_mm2": [100.0, 210.0, 200.0, 0.0, 50.0],  # growth, neither; growth
        }
    )
    row = mod.change_row(rows, 50, 42)
    assert (row["n_pairs"], row["n_patients"], row["n_same_class"]) == (3, 2, 1)
    assert row["share_same_class"] == pytest.approx(1 / 3)
    assert row["expert_growth_mask_growth"] == 1
    assert row["expert_shrinkage_mask_neither"] == 1
    assert row["expert_neither_mask_growth"] == 1
    assert sum(v for k, v in row.items() if k.startswith("expert_")) == 3
    # changes: expert 100, -110, 20 (ranks 3, 1, 2); mask 110, -10, 50 (ranks 3, 1, 2)
    assert row["spearman"] == pytest.approx(1.0)

    found = pd.DataFrame(
        {"patient": ["a", "a", "b", "c"], "measurable": [True, False, True, False]}
    )
    row = mod.nothing_row(found, 50, 42)
    assert (row["n_visits"], row["n_patients"], row["n_measurable"]) == (4, 3, 2)
    assert row["share_measurable"] == 0.5


def _errors(values: dict[tuple[str, str, str], float]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"program": p, "rule": r, "group": g, "mean_abs": v} for (p, r, g), v in values.items()]
    )


def _cells(choice: dict[str, tuple], confirm: dict[str, tuple]) -> pd.DataFrame:
    """`{program: (ends, inside)}` per half."""
    values = {}
    for half, table in (("choice", choice), ("confirm", confirm)):
        for program, (ends, inside) in table.items():
            values[(program, "ends", half)] = ends
            values[(program, "inside", half)] = inside
    return _errors(values)


def test_rule_choice_and_confirmation() -> None:
    programs = ["p", "q"]
    # Means: choice ends 5, inside 4 (inside wins although q alone prefers ends).
    errors = _cells({"p": (7, 3), "q": (3, 5)}, {"p": (5, 6), "q": (5, 6)})
    result = mod.choose_rule(errors, programs)
    assert (result["chosen"], result["confirmed"]) == ("inside", False)
    assert result["mean_abs"]["choice"] == {"ends": 5.0, "inside": 4.0}
    assert result["mean_abs"]["confirm"] == {"ends": 5.0, "inside": 6.0}

    tie = _cells({"p": (4, 4), "q": (4, 4)}, {"p": (4, 4), "q": (4, 4)})
    result = mod.choose_rule(tie, programs)
    assert (result["chosen"], result["confirmed"]) == ("ends", True)

    with pytest.raises(ValueError, match="measured visit"):
        mod.choose_rule(_cells({"p": (np.nan, 4)}, {"p": (4, 4)}), ["p"])


# ---------------------------------------------------------------------------
# 4. A whole read stage
# ---------------------------------------------------------------------------


def _fake_study(tmp_path: Path) -> DictConfig:
    """4 patients, expert 20 x 10 then 30 x 20; masks are +8/+2 (ends) and +1/-1 (inside)."""
    patients = [f"Patient-{i}" for i in range(1, 5)]
    ratings = [(p, "week-000", "SD", "20mm x 10mm") for p in patients]
    ratings += [(p, "week-012", "PD", "30 x 20 mm") for p in patients]
    ratings += [
        ("Patient-1", "week-024", "CR", ""),
        ("Patient-2", "week-024", "Post-Op", "CRET"),
        ("Patient-3", "week-024", "PD", "new lesion"),
    ]
    (tmp_path / "ratings.csv").write_text(_ratings_text(ratings), encoding="utf-8")

    def row(patient: str, visit: str, rule: str, long: float, short: float) -> dict:
        values = dict.fromkeys(mod.COLUMNS, 0)
        values |= {"patient": patient, "visit": visit, "rule": rule, "thick": False}
        values |= {"long_mm": long, "short_mm": short, "spd_mm2": long * short}
        return values | {"measurable": long >= 10}

    off = {"ends": (8, 2), "inside": (1, -1)}
    folder = tmp_path / "out" / "measured"
    folder.mkdir(parents=True)
    for program in ("hdglio", "deepbratumia", "ours"):
        rows = []
        for rule in mod.RULES:
            # "ours" has the two rules the other way round; counting it would flip the choice.
            key = rule if program != "ours" else {"ends": "inside", "inside": "ends"}[rule]
            dl, ds = off[key] if program != "ours" or key == "inside" else (40, 40)
            for p in patients:
                rows.append(row(p, "week-000", rule, 20 + dl, 10 + ds))
                rows.append(row(p, "week-012", rule, 30 + dl, 20 + ds))
            drawn = 0 if program == "deepbratumia" else 15
            rows.append(row("Patient-1", "week-024", rule, drawn, drawn))
            if program == "hdglio":
                rows.append(row("Patient-2", "week-024", rule, 0, 0))
        pd.DataFrame(rows, columns=mod.COLUMNS).to_csv(folder / f"{program}.csv", index=False)

    cfg = _config(tmp_path, stage="read", expected=_expected(8, 8, 1, 4))
    cfg.programs.ours = {"member": None, "labels": {0: 0, 1: 3}}
    return cfg


def test_read_files_decisions_and_overwrite(tmp_path: Path) -> None:
    cfg = _fake_study(tmp_path)
    mod.run(cfg)
    out = tmp_path / "out"

    def refuse(token: str) -> None:
        raise ValueError(f"not strict JSON: {token}")

    summary = json.loads((out / "summary.json").read_text(), parse_constant=refuse)
    assert (summary["choice"]["chosen"], summary["choice"]["confirmed"]) == ("inside", True)
    assert summary["choice"]["mean_abs"]["confirm"] == {"ends": 5.0, "inside": 1.0}
    assert summary["choice_programs"] == ["hdglio", "deepbratumia"]
    assert [e["met"] for e in summary["expectations"]] == [True, True, True, False, False]
    assert summary["expectations"][4]["value"] == {"hdglio": 1.0, "deepbratumia": 0.0}
    assert summary["counts"]["choice_half_patients"] == 2
    assert summary["counts"]["cret"] == 1
    assert summary["visits_without_mask"]["hdglio"] == []
    assert summary["visits_without_mask"]["deepbratumia"] == ["Patient-2/week-024"]

    errors = pd.read_csv(out / "errors.csv").set_index(["program", "rule", "group"])
    assert len(errors) == 3 * 2 * 3
    row = errors.loc[("hdglio", "inside", "all")]
    assert (row["n_visits"], row["n_patients"]) == (8, 4)
    assert (row["long_median_error_mm"], row["short_median_error_mm"]) == (1, -1)
    # 21 x 9 against 200 is 5.5% off, 31 x 19 against 600 is 1.83%; four visits of each
    percent = (100 * 11 / 200 + 100 * 11 / 600) / 2
    assert row["spd_median_abs_diff_percent"] == pytest.approx(percent)
    assert errors.loc[("hdglio", "inside", "choice"), "n_visits"] == 4

    visits = pd.read_csv(out / "visits.csv")
    assert len(visits) == 3 * 2 * 8
    first = visits.iloc[0]
    assert (first["expert_long"], first["expert_spd"], first["long_mm"]) == (20, 200, 28)

    change = pd.read_csv(out / "change.csv").set_index(["program", "rule"])
    assert change.loc[("hdglio", "inside"), "n_pairs"] == 4
    assert change.loc[("hdglio", "inside"), "share_same_class"] == 1.0

    nothing = pd.read_csv(out / "nothing.csv").set_index(["program", "rule", "kind"])
    assert nothing.loc[("hdglio", "inside", "complete_response"), "share_measurable"] == 1.0
    assert nothing.loc[("hdglio", "inside", "cret"), "share_measurable"] == 0.0
    assert nothing.loc[("deepbratumia", "inside", "cret"), "n_visits"] == 0

    with pytest.raises(ValueError, match="overwrite"):
        mod.run(cfg)
    cfg.overwrite = True
    mod.run(cfg)


def test_read_needs_every_program_measured(tmp_path: Path) -> None:
    cfg = _fake_study(tmp_path)
    (tmp_path / "out" / "measured" / "ours.csv").unlink()
    with pytest.raises(ValueError, match="run stage=measure first"):
        mod.run(cfg)


# ---------------------------------------------------------------------------
# 5. Fetching from a remote zip
# ---------------------------------------------------------------------------


def _fake_zip(members: dict[str, tuple[bytes, int, bytes]]) -> bytes:
    """A zip of `{name: (content, compression, extra field of the header)}` in memory."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, (content, compression, extra) in members.items():
            info = zipfile.ZipInfo(name)
            info.compress_type, info.extra = compression, extra
            archive.writestr(info, content)
    return buffer.getvalue()


def _serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, archive: bytes
) -> tuple[DictConfig, list[str]]:
    """Replaces the network with `archive` and a two-visit ratings file."""
    ratings = _ratings_text(
        [
            ("Patient-1", "week-000", "PD", "20mm x 10mm"),
            ("Patient-1", "week-012", "CR", ""),
            ("Patient-1", "week-024", "SD", "stable"),  # not used: never fetched
        ]
    ).encode("utf-8")
    cfg = _config(
        tmp_path,
        stage="fetch",
        zip_url="zip",
        ratings_url="ratings",
        zip_bytes=len(archive),
        expected=_expected(1, 1, 1, 1),
    )
    cfg.programs.ours = {"member": None, "labels": {0: 0}}
    calls: list[str] = []

    def read_range(url: str, start: int, stop: int) -> bytes:
        calls.append(url)
        return (ratings if url == "ratings" else archive)[start:stop]

    monkeypatch.setattr(mod, "read_range", read_range)
    return cfg, calls


def test_fetch_takes_what_is_used_and_skips_what_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    deflated, stored = b"abc" * 500, b"second visit"
    long_extra = struct.pack("<HH", 0xCAFE, 3000) + bytes(3000)  # longer than the slack
    archive = _fake_zip(
        {
            f"Imaging/Patient-1/week-000/{HD_MEMBER}": (deflated, zipfile.ZIP_DEFLATED, b""),
            f"Imaging/Patient-1/week-012/{HD_MEMBER}": (stored, zipfile.ZIP_STORED, long_extra),
            f"Imaging/Patient-1/week-024/{HD_MEMBER}": (b"unused", zipfile.ZIP_STORED, b""),
        }
    )
    cfg, calls = _serve(tmp_path, monkeypatch, archive)
    with caplog.at_level(logging.INFO):
        mod.run(cfg)
    folder = tmp_path / "masks" / "hdglio"
    files = sorted(p.name for p in folder.iterdir())
    assert files == ["Patient-1_week-000.nii.gz", "Patient-1_week-012.nii.gz"]
    assert (folder / files[0]).read_bytes() == deflated
    assert (folder / files[1]).read_bytes() == stored
    assert "2 do not exist in the zip" in caplog.text  # both visits of deepbratumia
    assert not (tmp_path / "masks" / "ours").exists()
    assert (tmp_path / "ratings.csv").is_file()
    assert (tmp_path / "manifest.txt").read_text().splitlines() == [
        f"{hashlib.sha256(deflated).hexdigest()}  hdglio/{files[0]}",
        f"{hashlib.sha256(stored).hexdigest()}  hdglio/{files[1]}",
    ]

    first_run = len(calls)
    calls.clear()
    mod.run(cfg)
    assert "ratings" not in calls
    # Only the central directory is read again: no member requests (two, plus one retry).
    assert len(calls) == first_run - 1 - 3


def test_fetch_refuses_a_wrong_crc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = f"Imaging/Patient-1/week-000/{HD_MEMBER}"
    archive = _fake_zip({name: (b"the mask itself", zipfile.ZIP_STORED, b"")})
    damaged = archive.replace(b"the mask itself", b"the mask itselF")
    cfg, _ = _serve(tmp_path, monkeypatch, damaged)
    with pytest.raises(ValueError, match="CRC32"):
        mod.run(cfg)
    assert not list((tmp_path / "masks").rglob("*.nii.gz"))


class _Response:
    def __init__(self, status: int, body: bytes) -> None:
        self.status, self.body = status, body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def test_read_range_asks_for_a_range_and_insists_on_206(monkeypatch: pytest.MonkeyPatch) -> None:
    asked, pauses, answers = [], [], [_Response(200, b"whole file"), _Response(206, b"part")]

    def urlopen(request: object, timeout: float) -> _Response:
        asked.append((request.get_header("Range"), timeout))
        return answers.pop(0) if answers else _Response(200, b"")

    monkeypatch.setattr(mod.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(mod.time, "sleep", pauses.append)
    assert mod.read_range("https://example.invalid/x", 10, 20) == b"part"
    assert asked == [("bytes=10-19", 60)] * 2

    pauses.clear()
    with pytest.raises(OSError, match="expected 206"):
        mod.read_range("https://example.invalid/x", 0, 5)
    assert len(pauses) == 3 and pauses == sorted(pauses) and len(set(pauses)) == 3
