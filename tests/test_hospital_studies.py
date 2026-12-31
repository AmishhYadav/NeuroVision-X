"""Tests for scripts/hospital_studies.py: no network, no DICOM, no HD-BET."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neurovision.data.brain_mask import signal_outside_ml
from tests.script_loader import load_script

hospital = load_script("hospital_studies")

_MANIFEST = """split,case_id,patient,series_date,number,description,images,mb,series,folder
test,CASE_B,P2,2008-01-01,3,t1 axial,2,1.0,1.2.3,folder-b
val,CASE_C,P3,2008-01-01,3,t1 axial,2,1.0,1.2.4,folder-c
test,CASE_A,P1,2008-01-01,4,Axial T2 tse,3,1.0,1.2.5,folder-a1
test,CASE_A,P1,2008-01-01,5,flair,1,1.0,1.2.6,folder-a2
"""


def test_examinations_of_one_split_sorted_by_patient(tmp_path: Path) -> None:
    path = tmp_path / "m.csv"
    path.write_text(_MANIFEST)
    found = hospital.read_examinations(path, "test")
    assert list(found) == ["CASE_A", "CASE_B"]
    assert [r["folder"] for r in found["CASE_A"]] == ["folder-a1", "folder-a2"]


def test_the_real_manifest_has_the_protocols_patients() -> None:
    manifest = hospital.REPO_ROOT / "docs/data_manifests/upenn_dicom_series.csv"
    val, test = (hospital.read_examinations(manifest, s) for s in ("val", "test"))
    assert (len(val), len(test)) == (64, 52) and not set(val) & set(test)
    for series in [*val.values(), *test.values()]:  # one patient, one examination
        assert len({(r["patient"], r["series_date"]) for r in series}) == 1


def test_a_long_listing_is_read_to_its_end(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = {
        "first": "<Key>f/1.dcm</Key><NextContinuationToken>a+b=</NextContinuationToken>",
        "second": "<Key>f/2.dcm</Key>",
    }
    asked: list[str] = []

    def _fake(url: str) -> bytes:
        asked.append(url)
        return pages["second" if "continuation-token" in url else "first"].encode()

    monkeypatch.setattr(hospital, "_get", _fake)
    assert hospital.list_files("f") == ["f/1.dcm", "f/2.dcm"]
    assert asked[1].endswith("continuation-token=a%2Bb%3D")  # a raw + would be read as a space


def test_folders_do_not_give_the_sequence_away(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hospital, "list_files", lambda folder: [f"{folder}/x", f"{folder}/y"])
    monkeypatch.setattr(hospital, "_get", lambda url: url.encode())
    series = [{"folder": "one", "images": "2"}, {"folder": "two", "images": "2"}]
    assert hospital.fetch_examination(series, tmp_path) == 4
    files = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*.dcm"))
    assert files == [f"series_{a}/0000{b}.dcm" for a in (1, 2) for b in (0, 1)]
    assert (tmp_path / "series_2/00001.dcm").read_bytes().endswith(b"/two/y")
    series[1]["images"] = "3"
    with pytest.raises(RuntimeError, match="2 files, 3 expected"):
        hospital.fetch_examination(series, tmp_path / "again")


def test_likeness_finds_the_same_picture() -> None:
    rng = np.random.default_rng(0)
    reference = {name: rng.normal(size=(6, 6, 6)) for name in hospital.CHANNELS}
    brain = np.zeros((6, 6, 6), dtype=bool)
    brain[1:5, 1:5, 1:5] = True
    # Another scale and offset, and something else outside the brain: still the same picture.
    tool = {n: np.where(brain, 3 * v + 7, 1e3) for n, v in reference.items()}
    tool["t2"], tool["flair"] = tool["flair"], tool["t2"]  # two series mixed up
    table = hospital.likeness(tool, reference, brain)
    best = {name: max(row, key=row.get) for name, row in table.items()}
    assert best == {"t1": "t1", "t1ce": "t1ce", "t2": "flair", "flair": "t2"}
    assert table["t1"]["t1"] == pytest.approx(1.0)
    flat = hospital.likeness({"t1": np.ones((6, 6, 6))}, reference, brain)
    assert all(np.isnan(v) for v in flat["t1"].values())


def test_signal_outside_the_brain_by_hand() -> None:
    brain = np.zeros((30, 30, 30), dtype=bool)
    brain[10:20, 10:20, 10:20] = True
    bare = np.where(brain, 100.0, 0.0)
    assert signal_outside_ml(bare, brain) == 0.0
    head = bare.copy()
    head[0:2] = 40.0  # 2 x 30 x 30 = 1,800 voxels, 9 mm away
    head[24, 15, 15] = 40.0  # 5 mm from the brain's last layer (19): inside the margin
    head[29, 15, 15] = 4.0  # below 5% of the median brain voxel
    assert signal_outside_ml(head, brain) == pytest.approx(1.8)
    assert signal_outside_ml(np.zeros_like(head), brain) == 0.0
    with pytest.raises(ValueError, match="atlas brain is"):
        signal_outside_ml(head[:5], brain)


# --- scoring ---------------------------------------------------------------------------------

score = load_script("hospital_studies_score")


def _likeness(**swap: str) -> dict[str, dict[str, float]]:
    """0.9 on the diagonal; `swap` says which benchmark image a tool series really looks like."""
    names = hospital.CHANNELS
    return {n: {m: 0.9 if m == swap.get(n, n) else 0.2 for m in names} for n in names}


def _info(**kw: object) -> dict:
    return {"case_id": "c", "n_series": 6, "missing": [], "likeness": _likeness(), **kw}


def test_sequence_verdicts() -> None:
    assert score.sequence_row(_info())["verdict"] == "right"
    row = score.sequence_row(_info(likeness=_likeness(t2="flair")))
    assert (row["verdict"], row["wrong"]) == ("wrong", "t2")
    missing = _info(missing=["t1"], likeness={})
    assert score.sequence_row(missing)["verdict"] == "missed"
    assert score.sequence_row(missing, absent=["t1"])["verdict"] == "right"
    unclear = _likeness()
    unclear["t1"]["t1"] = float("nan")
    assert score.sequence_row(_info(likeness=unclear))["verdict"] == "wrong"


def test_the_mask_rule_on_made_up_numbers() -> None:
    def rows(name: str, lost: list[float], dice: float) -> list[dict]:
        return [{"candidate": name, "lost_WT": v, "brain_dice": dice} for v in lost]

    fine, bad = [0.01] * 100, [0.5] * 3 + [0.01] * 97
    table = pd.DataFrame(
        rows("B1", fine, 0.960)
        + rows("B2", bad, 0.990)  # 3 points above the lowest: out, however good the overlap
        + rows("B4", fine, 0.964)
        + rows("B6", fine, 0.950)
        + rows("B8", fine, 0.999)  # needs a graphics card: never chosen
    )
    choice = score.choose_mask(table)
    assert choice["near_lowest"] == ["B1", "B4", "B6"]
    assert choice["level_with_best"] == ["B1", "B4"]  # 0.004 apart
    assert choice["chosen"] == "B1"  # one pass instead of two
    table.loc[table["candidate"] == "B4", "brain_dice"] = 0.970
    assert score.choose_mask(table)["chosen"] == "B4"


def test_skull_limit_is_halfway_on_a_log_scale() -> None:
    limit = score.skull_limit([0.0, 100.0], [1600.0, 2500.0])
    assert limit["limit_ml"] == pytest.approx(400.0)
    with pytest.raises(ValueError, match="heads start at"):
        score.skull_limit([100.0], [90.0])


def test_gate_reading_and_benchmark_change() -> None:
    cuts = score.Thresholds.from_dict(
        {
            "predicted_dice": {"WT": [0.7, 0.8], "TC": [0.5, 0.6]},
            "conformal_band": {},
            "ood_score": [0, 0],
            "calibration_n": 1,
            "caution_quantile": 0.1,
            "refuse_quantile": 0.02,
        }
    )
    scored = pd.DataFrame(
        {
            "case_id": ["a", "b", "c", "d"],
            "predicted_dice_WT": [0.9, 0.75, 0.6, 0.9],  # proceed, caution, refuse, proceed
            "predicted_dice_TC": [0.9, 0.9, 0.9, 0.9],
            "dice_WT": [0.9, 0.9, 0.5, 0.9],
            "dice_TC": [0.7, 0.9, 0.9, 0.69],  # d is accepted and unusable
            "dice_ET": [1.0, 1.0, 1.0, 1.0],
        }
    )
    assert score.gate_reading(scored, cuts) == {
        "n": 4, "refused": 1, "caution": 1, "unusable": 2, "silent": 1, "usable_accepted": 2,
    }  # fmt: skip
    bench = scored[["case_id", "dice_WT", "dice_TC", "dice_ET"]].copy()
    bench["dice_WT"] = [1.0, 1.0, 1.0, 1.0]
    change = score.against_benchmark(scored, bench)
    assert change["mean_change_WT"] == pytest.approx(-0.2)
    assert change["median_change_WT"] == pytest.approx(-0.1)
    with pytest.raises(ValueError, match="every scored patient"):
        score.against_benchmark(scored, bench.iloc[:2])
