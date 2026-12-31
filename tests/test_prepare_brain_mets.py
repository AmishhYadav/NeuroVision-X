"""Tests for scripts/prepare_brain_mets.py on tiny synthetic patients. No patient data."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from tests.script_loader import load_script

mets = load_script("prepare_brain_mets")

GRID = (12, 14, 8)
RAS = np.array([[1, 0, 0, 0], [0, 1, 0, 239], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
PATIENT = "BraTS-MET-00001-000"


def _brain() -> np.ndarray:
    """A head that is wide in front and narrow at the back, stored left, back, up."""
    brain = np.zeros(GRID, dtype=bool)
    brain[2:10, 2:6, 2:6] = True
    brain[4:8, 6:11, 2:6] = True
    return brain


def _write_patient(folder: Path, patient: str = PATIENT, *, turned: bool = True) -> None:
    """Five files as the archive stores them: right, front, up, with a header that says so."""
    (folder / patient).mkdir(parents=True)
    brain = _brain()
    label = np.zeros(GRID, dtype=np.uint16)
    label[4, 4, 3:5] = 1  # 2 voxels of necrosis
    label[5, 4, 3:6] = 3  # 3 of enhancing tumour
    label[6, 4, 2:6] = 2  # 4 of oedema
    number = sum(map(ord, patient))
    rng = np.random.default_rng(number)
    arrays = {
        name: np.where(brain, rng.integers(1, 900, GRID), 0).astype(np.int16)
        for name in ("t1", "t1ce", "t2", "flair")
    }
    arrays["seg"] = label
    for name, array in arrays.items():
        stored = array[::-1, ::-1] if turned else array[::-1]
        path = folder / patient / f"{patient}-{mets.FILES[name]}.nii"
        nib.save(nib.Nifti1Image(stored, RAS), path)


def _table(path: Path, patients: list[str], **changes: str) -> Path:
    row = {"primary": "breast", "enhancing_ml": "0.003", "necrosis_ml": "0.002"}
    row |= {"oedema_ml": "0.004", **changes}
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["id", *row])
        writer.writeheader()
        writer.writerows({"id": patient, **row} for patient in patients)
    return path


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(mets, "GRID", GRID)
    monkeypatch.setattr(mets, "N_REFERENCE", 2)
    monkeypatch.setattr(mets, "average_brain", lambda root: mets_average(root, 2))
    for number in (1, 2):
        case = tmp_path / "brats" / f"BraTS2021_0000{number}"
        case.mkdir(parents=True)
        np.save(case / "image.npy", np.repeat(_brain()[None, 2:10, 2:11, 2:6], 4, 0) * 1.0)
        meta = {"bbox": [[2, 10], [2, 11], [2, 6]], "original_shape": list(GRID)}
        (case / "meta.json").write_text(json.dumps(meta))
    _write_patient(tmp_path / "a")
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    _table(tmp_path / "table.csv", [PATIENT])
    return tmp_path


mets_average = mets.average_brain


def _run(world: Path) -> dict:
    args = ["--copies", str(world / "a"), str(world / "b")]
    args += ["--reference-prep", str(world / "brats"), "--table", str(world / "table.csv")]
    args += ["--prep-out", str(world / "prep"), "--report-dir", str(world / "report")]
    return mets.run(mets.parse_args(args))


def test_a_good_patient_is_turned_and_written(world: Path) -> None:
    summary = _run(world)
    assert (summary["prepared"], summary["left_out"]) == (1, [])
    assert summary["files_compared"] == 5 and summary["volumes_compared"] == 3
    assert summary["lowest_fit"] == 1.0 and summary["highest_fit_mirrored"] < 0.95
    label = np.load(world / "prep" / PATIENT / "label.npy")
    # Counted in the crop, whose corner is voxel (2, 2, 2) of the turned volume.
    assert label[2, 2, 1:3].tolist() == [1, 1] and label[3, 2, 1:4].tolist() == [3, 3, 3]
    assert (label == 2).sum() == 4
    small = np.load(world / "report" / "labels" / f"{PATIENT}.npz")
    np.testing.assert_array_equal(small["label"], label)
    assert small["bbox"].tolist() == [[2, 10], [2, 11], [2, 6]]
    assert yaml.safe_load((world / "report" / "splits.yaml").read_text())["test"] == [PATIENT]
    assert len((world / "report" / "sha256.txt").read_text().splitlines()) == 5


def test_the_average_brain_is_what_half_of_the_cases_share(world: Path) -> None:
    np.testing.assert_array_equal(mets_average(world / "brats", 2), _brain())
    with pytest.raises(ValueError, match="2 prepared BraTS cases, 3"):
        mets_average(world / "brats", 3)


def test_two_copies_that_differ_stop_the_run(world: Path) -> None:
    path = world / "b" / PATIENT / f"{PATIENT}-t2w.nii"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="the copies differ in .*t2w"):
        _run(world)


def test_a_volume_that_differs_from_the_archives_table_stops_the_run(world: Path) -> None:
    _table(world / "table.csv", [PATIENT], oedema_ml="0.005")
    with pytest.raises(ValueError, match="oedema_ml is 4 voxels in the mask, 5"):
        _run(world)


def test_a_head_stored_the_wrong_way_round_is_left_out(world: Path) -> None:
    for name in "ab":
        shutil.rmtree(world / name)
    _write_patient(world / "a", turned=False)
    shutil.copytree(world / "a", world / "b")
    summary = _run(world)
    assert summary["prepared"] == 0
    assert "front and back" in summary["left_out"][0]["reason"]


def test_a_second_patient_with_the_same_scan_is_left_out(world: Path) -> None:
    twin = PATIENT.replace("00001", "00002")
    for name in "ab":
        shutil.copytree(world / name / PATIENT, world / name / twin)
        for path in list((world / name / twin).iterdir()):
            path.rename(path.with_name(path.name.replace("00001", "00002")))
    _table(world / "table.csv", [PATIENT, twin])
    summary = _run(world)
    assert summary["prepared"] == 1
    assert summary["left_out"][0]["reason"] == f"the same T1CE file as {PATIENT}"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda im: {**im, "t2": nib.Nifti1Image(np.ones((3, 3, 3)), RAS)}, "grid is not"),
        (lambda im: {**im, "seg": _moved(im["seg"])}, "different grids"),
        (lambda im: {**im, "t1": _filled(im["t1"], np.nan)}, "not numbers"),
        (lambda im: {**im, "flair": _filled(im["flair"], 7)}, "of the box is empty"),
        (lambda im: {**im, "flair": _filled(im["flair"], 0)}, "1.00 of the box is empty"),
        (lambda im: {k: _stretched(v) for k, v in im.items()}, "not 1 mm"),
    ],
)
def test_geometry_problems_are_named(world: Path, change, match: str) -> None:
    images = {n: nib.load(p) for n, p in mets.patient_files(world / "a", PATIENT).items()}
    assert mets.geometry_problem(images) == ""
    assert match in mets.geometry_problem(change(images))


def _moved(image: nib.Nifti1Image) -> nib.Nifti1Image:
    affine = image.affine.copy()
    affine[0, 3] += 1
    return nib.Nifti1Image(np.asanyarray(image.dataobj), affine)


def _stretched(image: nib.Nifti1Image) -> nib.Nifti1Image:
    return nib.Nifti1Image(np.asanyarray(image.dataobj), np.diag([1, 1, 2, 1]).astype(float))


def _filled(image: nib.Nifti1Image, value: float) -> nib.Nifti1Image:
    return nib.Nifti1Image(np.full(GRID, value, dtype=np.float32), image.affine)


def test_one_copy_alone_and_a_missing_file_are_refused(world: Path) -> None:
    with pytest.raises(SystemExit):
        mets.parse_args(["--copies", "a", "--reference-prep", "b", "--prep-out", "c",
                         "--report-dir", "d"])  # fmt: skip
    (world / "b" / PATIENT / f"{PATIENT}-t1n.nii").unlink()
    with pytest.raises(FileNotFoundError, match="t1n"):
        _run(world)
