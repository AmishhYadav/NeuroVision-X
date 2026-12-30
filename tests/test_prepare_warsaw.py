"""Tests for scripts/prepare_warsaw.py on tiny synthetic archives. No patient data."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from tests.script_loader import load_script

warsaw = load_script("prepare_warsaw")

SHAPE = (10, 9, 8)
AFFINE = np.array([[-1, 0, 0, 0], [0, -1, 0, 239], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
DOI = "10.5281/zenodo.123456"


def _nifti(folder: Path, name: str, data: np.ndarray) -> bytes:
    path = folder / name
    nib.save(nib.Nifti1Image(data, AFFINE), str(path))
    return path.read_bytes()


def _cohort(tmp_path: Path, monkeypatch) -> list[str]:
    """Two examinations before and one after surgery; returns the command line."""
    monkeypatch.setattr(warsaw._MU, "EXPECTED_SHAPE", SHAPE)
    archives, scratch = tmp_path / "archives", tmp_path / "scratch"
    archives.mkdir()
    scratch.mkdir()
    rng = np.random.default_rng(0)
    rows, exams = [], [("before", "7", 0), ("before", "12", 0), ("after", "7", 1)]
    zips = {}
    for part, (images, _, masks) in warsaw._ARCHIVES.items():
        zips[part] = [zipfile.ZipFile(archives / n, "w") for n in (images, masks)]
    for part, patient, exam in exams:
        image = np.zeros(SHAPE, dtype=np.float32)
        image[2:6, 2:6, 2:6] = rng.uniform(1, 2, (4, 4, 4))
        mask = np.zeros(SHAPE, dtype=np.uint8)
        mask[3, 3:5, 3:5] = 2
        mask[4, 3, 3] = 3
        if part == "after":
            mask[4, 4, 4] = 4
        root = f"{warsaw._ARCHIVES[part][1]}/{patient}/{patient}_{exam}"
        for sequence in warsaw._MU.SEQUENCES:
            data = _nifti(scratch, "x.nii.gz", image * (1 + len(sequence)))
            zips[part][0].writestr(f"{root}_{sequence}.nii.gz", data)
        # One real file of the cohort is an uncompressed NIfTI named .nii.gz.nii.
        suffix = ".nii.gz.nii" if part == "after" else ".nii.gz"
        member = f"masks/{patient}/{patient}_{exam}_tumor_mask{suffix}"
        zips[part][1].writestr(member, _nifti(scratch, f"m{suffix}", mask))
        counts = {f"voxels_label{v}": int((mask == v).sum()) for v in (1, 2, 3, 4)}
        case = f"WAW-{int(patient):04d}-{exam}"
        rows.append(
            {"id": case, "part": part, "patient": patient, "exam": exam, **counts, "file": member}
        )
    for pair in zips.values():
        for archive in pair:
            archive.close()
    with open(tmp_path / "exams.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  1  {p.name}  md5:0"
        for p in sorted(archives.iterdir())
    ]
    (tmp_path / "hashes.txt").write_text("# comment\n" + "\n".join(lines) + "\n")
    named = {
        "archives": archives,
        "prep-out": tmp_path / "prep",
        "report-dir": tmp_path / "report",
        "exams": tmp_path / "exams.csv",
        "hashes": tmp_path / "hashes.txt",
    }
    return [text for key, value in named.items() for text in (f"--{key}", str(value))]


@pytest.mark.parametrize("doi", [[], ["--registration-id", "soon"]])
def test_nothing_happens_without_the_deposit(tmp_path: Path, monkeypatch, doi) -> None:
    command = _cohort(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="sealed"):
        warsaw.run(warsaw.parse_args([*command, *doi]))
    assert not (tmp_path / "prep").exists()


def test_every_examination_is_written_in_our_format(tmp_path: Path, monkeypatch) -> None:
    command = [*_cohort(tmp_path, monkeypatch), "--registration-id", DOI]
    summary = warsaw.run(warsaw.parse_args(command))
    assert summary["prepared"] == {"before": 2, "after": 1} and summary["left_out"] == []
    assert summary["registration_id"] == DOI
    after = tmp_path / "prep" / "WAW-0007-1"
    label, cavity = np.load(after / "label.npy"), np.load(after / "cavity.npy")
    assert np.load(after / "image.npy").shape[0] == 4
    assert {int(v): int((label == v).sum()) for v in np.unique(label) if v} == {2: 4, 3: 1}
    assert int(cavity.sum()) == 1 and not label[cavity > 0].any()
    assert json.loads((tmp_path / "report" / "summary.json").read_text())["n"] == 3

    # Finished examinations are not redone.
    before = (after / "image.npy").stat().st_mtime_ns
    warsaw.run(warsaw.parse_args(command))
    assert (after / "image.npy").stat().st_mtime_ns == before


def test_a_changed_archive_stops_the_run_and_a_wrong_count_leaves_one_out(
    tmp_path: Path, monkeypatch
) -> None:
    command = [*_cohort(tmp_path, monkeypatch), "--registration-id", DOI]
    text = (tmp_path / "exams.csv").read_text()
    (tmp_path / "exams.csv").write_text(
        text.replace("WAW-0012-0,before,12,0,0,4", "WAW-0012-0,before,12,0,0,5")
    )
    summary = warsaw.run(warsaw.parse_args(command))
    assert [r["id"] for r in summary["left_out"]] == ["WAW-0012-0"]
    assert "differ from the committed table" in summary["left_out"][0]["reason"]
    assert not (tmp_path / "prep" / "WAW-0012-0").exists()

    with (tmp_path / "archives" / "3_1_preop_masks.zip").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        warsaw.run(warsaw.parse_args(command))


def test_the_committed_table_and_manifest_fit_each_other() -> None:
    hashes = warsaw.read_hashes(warsaw.DEFAULT_HASHES)
    needed = {name for a, _, b in warsaw._ARCHIVES.values() for name in (a, b)}
    assert needed <= set(hashes) and all(len(h) == 64 for h in hashes.values())
    with open(warsaw.DEFAULT_EXAMS, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert (len(rows), len({r["id"] for r in rows})) == (312, 312)
