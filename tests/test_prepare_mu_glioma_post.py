"""Tests for scripts/prepare_mu_glioma_post.py.

Everything here is synthetic: tiny NIfTI volumes, hand-written xlsx files (an
xlsx is a zip of XML) and a fake URL opener, so nothing touches the network or
the real cohort. The only real files read are the two committed inputs (the
hash manifest and the split yaml).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import urllib.error
import zipfile
from email.message import Message
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from neurovision.utils.io import read_yaml, write_yaml
from tests.script_loader import load_script

mu = load_script("prepare_mu_glioma_post")

SHAPE = (8, 8, 6)
AFFINE = ((-1, 0, 0, 0), (0, -1, 0, 7), (0, 0, 1, 0), (0, 0, 0, 1))


# --- helpers ----------------------------------------------------------------


def _save_nifti(path: Path, data: np.ndarray, affine=AFFINE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, np.asarray(affine, dtype=float)), str(path))


def _image() -> np.ndarray:
    """Zeros except a 4x4x4 "brain" block at [2:6, 2:6, 1:5] (83% zeros)."""
    data = np.zeros(SHAPE, dtype=np.float32)
    data[2:6, 2:6, 1:5] = np.arange(1, 65, dtype=np.float32).reshape(4, 4, 4)
    return data


def _mask() -> np.ndarray:
    """One voxel of each label in the block, plus one cavity voxel outside it."""
    data = np.zeros(SHAPE, dtype=np.uint16)
    data[2, 2, 1] = 1
    data[3, 2, 1] = 2
    data[4, 2, 1] = 3
    data[5, 2, 1] = 4
    data[0, 0, 0] = 4
    return data


def _relative(patient: str, number: int, role: str) -> str:
    stem = f"PatientID_{patient}_Timepoint_{number}_{role}.nii.gz"
    return f"MU-Glioma-Post/PatientID_{patient}/Timepoint_{number}/{stem}"


def _make_visit(root: Path, patient: str = "0001", number: int = 1) -> dict[str, Path]:
    files = {}
    for role in mu.ROLES:
        files[role] = root / _relative(patient, number, role)
        _save_nifti(files[role], _mask() if role == mu.MASK else _image())
    return files


def _entry(root: Path, relative: str):
    data = (root / relative).read_bytes()
    return mu.ManifestEntry(relative, hashlib.sha256(data).hexdigest(), len(data))


def _column(index: int) -> str:
    return chr(ord("A") + index)


def _write_xlsx(path: Path, sheets: dict[str, list[list]]) -> None:
    """A minimal xlsx: text goes through sharedStrings, None leaves the cell out.

    The sheet XML files are numbered in REVERSE order, so only a reader that
    follows the workbook's relationship ids gets the sheets right.
    """
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    shared: list[str] = []
    parts, names, relations = {}, [], []
    for index, (name, rows) in enumerate(sheets.items()):
        file_number = len(sheets) - index
        xml_rows = []
        for r, row in enumerate(rows, start=1):
            cells = []
            for c, value in enumerate(row):
                ref = f"{_column(c)}{r}"
                if value is None:
                    continue
                if isinstance(value, str):
                    shared.append(value)
                    cells.append(f'<c r="{ref}" t="s"><v>{len(shared) - 1}</v></c>')
                else:
                    cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            xml_rows.append(f'<row r="{r}">{"".join(cells)}</row>')
        parts[f"xl/worksheets/sheet{file_number}.xml"] = (
            f'<worksheet xmlns="{ns}"><sheetData>{"".join(xml_rows)}</sheetData></worksheet>'
        )
        names.append(f'<sheet name="{name}" sheetId="{index + 1}" r:id="rId{index + 1}"/>')
        relations.append(
            f'<Relationship Id="rId{index + 1}" Target="worksheets/sheet{file_number}.xml"/>'
        )
    parts["xl/workbook.xml"] = (
        f'<workbook xmlns="{ns}" xmlns:r="{rel_ns}"><sheets>{"".join(names)}</sheets></workbook>'
    )
    parts["xl/_rels/workbook.xml.rels"] = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(relations)}</Relationships>'
    )
    items = "".join(f"<si><t>{text}</t></si>" for text in shared)
    parts["xl/sharedStrings.xml"] = f'<sst xmlns="{ns}">{items}</sst>'
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in parts.items():
            archive.writestr(name, text)


def _volume_sheets(rows_by_label: dict[int, list[tuple[str, int]]]) -> dict[str, list[list]]:
    header = ["Patient ID", "Label Id", "Label Name", "Number Of Voxels"]
    return {
        f"sheet for label {label}": [header]
        + [[patient, label, "x", voxels] for patient, voxels in rows_by_label.get(label, [])]
        for label in mu.LABELS
    }


def _clinical_sheets(rows: list[list]) -> dict[str, list[list]]:
    header = [
        "Patient_ID",
        "Age at diagnosis",
        "Grade of Primary Brain Tumor",
        "Primary Diagnosis",
        "Grade of Previous brain tumor",
        "Number of Days from Diagnosis to 2nd MRI (Timepoint_2) ",
        "Number of Days from Diagnosis to 1st MRI (Timepoint_1) ",
    ]
    return {"Data Dictionary": [["ignored"]], "MU Glioma Post": [header, *rows]}


# --- manifest and split -----------------------------------------------------

_SHA = "a" * 64


def test_parse_manifest_reads_entries_and_skips_comments(tmp_path: Path):
    manifest = tmp_path / "m.txt"
    manifest.write_text(f"# a comment\n{_SHA}  12  MU-Glioma-Post/x.nii.gz\n\n")
    assert mu.parse_manifest(manifest) == [mu.ManifestEntry("MU-Glioma-Post/x.nii.gz", _SHA, 12)]


@pytest.mark.parametrize(
    "line",
    [
        f"{_SHA}  1  /etc/passwd",
        f"{_SHA}  1  ../outside",
        f"{_SHA}  1  a/../../outside",
        "abc  1  short_hash",
        f"{_SHA}  many  bytes_not_a_number",
    ],
)
def test_parse_manifest_refuses_unsafe_or_malformed_lines(tmp_path: Path, line: str):
    manifest = tmp_path / "m.txt"
    manifest.write_text(line + "\n")
    with pytest.raises(ValueError, match="manifest line 1"):
        mu.parse_manifest(manifest)


def test_collect_visits_reports_the_missing_role():
    entries = [mu.ManifestEntry(_relative("0007", 2, role), _SHA, 1) for role in mu.ROLES[:-1]]
    (visit,) = mu.collect_visits(entries)
    assert visit.id == "MU-0007-2"
    assert visit.missing == ["tumorMask"]


def test_patient_split_reproduces_the_committed_yaml():
    visits = mu.collect_visits(mu.parse_manifest(mu.DEFAULT_MANIFEST))
    complete = [v.id for v in visits if not v.missing]
    assert (len(visits), len(complete)) == (596, 594)
    split = mu.patient_split(complete)
    committed = read_yaml(mu.DEFAULT_SPLITS)
    assert split == {name: committed[name] for name in ("train", "val", "test")}
    patients = {name: {i.split("-")[1] for i in ids} for name, ids in split.items()}
    assert [len(patients[n]) for n in ("train", "val", "test")] == [123, 40, 40]
    mu.check_splits(split, committed)  # must not raise


def test_check_splits_raises_when_one_visit_moved():
    computed = {"train": ["MU-0001-1"], "val": ["MU-0002-1"], "test": []}
    moved = {"train": [], "val": ["MU-0002-1", "MU-0001-1"], "test": []}
    with pytest.raises(ValueError, match="differs from the split rule"):
        mu.check_splits(computed, moved)


# --- label conventions ------------------------------------------------------


def test_nnunet_remap_swaps_only_labels_one_and_two():
    mask = np.array([0, 1, 2, 3, 4], dtype=np.uint16)
    out = mu.remap_to_nnunet(mask)
    assert out.tolist() == [0, 2, 1, 3, 4]
    assert out.dtype == np.uint8


def test_mask_without_cavity_sets_only_label_four_to_zero():
    mask = np.array([0, 1, 2, 3, 4], dtype=np.uint8)
    assert mu.mask_without_cavity(mask).tolist() == [0, 1, 2, 3, 0]
    assert mask.tolist() == [0, 1, 2, 3, 4]  # the input is not modified


def test_dataset_json_content_and_painting_order_recovers_the_label_map():
    info = mu.build_dataset_json(7)
    assert info == {
        "channel_names": {"0": "T1", "1": "T1ce", "2": "T2", "3": "Flair"},
        "labels": {
            "background": 0,
            "whole tumor": [1, 2, 3],
            "tumor core": [2, 3],
            "enhancing tumor": [3],
            "resection cavity": [4],
        },
        "numTraining": 7,
        "file_ending": ".nii.gz",
        "regions_class_order": [1, 2, 3, 4],
        "name": "Dataset902_NeuroVisionXPrePost",
    }
    # Paint perfect region predictions in order, as nnU-Net does after inference.
    truth = np.array([0, 1, 2, 3, 4])
    regions = [labels for name, labels in info["labels"].items() if name != "background"]
    painted = np.zeros_like(truth)
    for region, value in zip(regions, info["regions_class_order"]):
        painted[np.isin(truth, region)] = value
    assert painted.tolist() == truth.tolist()


# --- spreadsheets -----------------------------------------------------------


def test_read_xlsx_follows_relations_shared_strings_and_missing_cells(tmp_path: Path):
    path = tmp_path / "t.xlsx"
    _write_xlsx(path, {"first": [["name", "gap", "n"], ["x", None, 6510]], "second": [["y"]]})
    sheets = mu.read_xlsx(path)
    assert list(sheets) == ["first", "second"]
    assert sheets["first"] == [{"A": "name", "B": "gap", "C": "n"}, {"A": "x", "C": "6510"}]
    assert sheets["second"] == [{"A": "y"}]


def test_read_xlsx_refuses_a_document_type_declaration(tmp_path: Path):
    path = tmp_path / "bad.xlsx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/_rels/workbook.xml.rels", '<!DOCTYPE a [<!ENTITY b "c">]><a/>')
    with pytest.raises(ValueError, match="DTD"):
        mu.read_xlsx(path)


def test_volume_table_matching_counts_a_match_and_a_mismatch(tmp_path: Path):
    path = tmp_path / "v.xlsx"
    _write_xlsx(
        path,
        _volume_sheets(
            {
                1: [("PatientID_0003", 10), ("PatientID_0003", 20)],
                2: [("PatientID_0003-Post-treatment_2", 30)],
                3: [("PatientID_0004", 40)],  # right number, wrong patient
            }
        ),
    )
    table = mu.read_volume_table(path)
    assert table == {1: {"0003": {10, 20}}, 2: {"0003": {30}}, 3: {"0004": {40}}, 4: {}}
    rows = mu.match_volumes({"MU-0003-1": {1: 20, 2: 30, 3: 40, 4: 0}}, table)
    # Label 4 has no voxels, so there is nothing to look up.
    assert [(r["label"], r["voxels"], r["matched"]) for r in rows] == [
        (1, 20, True),
        (2, 30, True),
        (3, 40, False),
    ]


def test_read_clinical_matches_days_by_timepoint_and_handles_na(tmp_path: Path):
    path = tmp_path / "c.xlsx"
    _write_xlsx(
        path,
        _clinical_sheets([["PatientID_0003", 53, "4", "GBM", "Grade 2", "NA", 70], [None]]),
    )
    clinical = mu.read_clinical(path)
    assert clinical == {
        "0003": {"days": {2: None, 1: 70}, "age": "53", "grade": "4", "diagnosis": "GBM"}
    }


# --- download ---------------------------------------------------------------

_PAYLOAD = b"some bytes"
_GOOD = mu.ManifestEntry("f.bin", hashlib.sha256(_PAYLOAD).hexdigest(), len(_PAYLOAD))
_URL = "https://example.invalid/f.bin"


class _Opener:
    """Returns the queued responses in order; bytes are served, errors raised."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return io.BytesIO(response)


def _http_error(code: int, **headers: str) -> urllib.error.HTTPError:
    message = Message()
    for name, value in headers.items():
        message[name.replace("_", "-")] = value
    return urllib.error.HTTPError("u", code, "error", message, None)


def test_download_wrong_hash_is_retried_then_raises(tmp_path: Path):
    opener = _Opener(*[b"SOME BYTES"] * 6)  # right size, wrong content
    waits: list[float] = []
    with pytest.raises(RuntimeError, match="after 6 attempts"):
        mu.download_file(_URL, tmp_path / "f.bin", _GOOD, opener=opener, sleep=waits.append)
    assert waits == [5, 10, 20, 40, 80]
    assert list(tmp_path.iterdir()) == []  # neither the file nor the .part remains


def test_download_skips_a_file_that_already_has_the_right_hash(tmp_path: Path):
    (tmp_path / "f.bin").write_bytes(_PAYLOAD)
    opener = _Opener()
    assert mu.download_file(_URL, tmp_path / "f.bin", _GOOD, opener=opener) is False
    assert opener.requests == []


def test_download_refetches_a_corrupt_file_after_429_honouring_retry_after(tmp_path: Path):
    (tmp_path / "f.bin").write_bytes(b"XXXXXXXXXX")
    opener = _Opener(_http_error(429, Retry_After="30"), _PAYLOAD)
    waits: list[float] = []
    fetched = mu.download_file(_URL, tmp_path / "f.bin", _GOOD, opener=opener, sleep=waits.append)
    assert fetched is True
    assert (tmp_path / "f.bin").read_bytes() == _PAYLOAD
    assert waits == [30]
    assert opener.requests[0].get_header("User-agent") == "python-urllib"


def test_download_does_not_retry_a_404(tmp_path: Path):
    opener = _Opener(_http_error(404))
    with pytest.raises(urllib.error.HTTPError):
        mu.download_file(_URL, tmp_path / "f.bin", _GOOD, opener=opener, sleep=lambda _: None)
    assert len(opener.requests) == 1


def test_skip_download_refuses_a_missing_file(tmp_path: Path):
    with pytest.raises(RuntimeError, match="missing or has a wrong hash"):
        mu.download_all([_GOOD], tmp_path, "u", workers=1, skip_download=True)


# --- geometry checks --------------------------------------------------------


def test_check_visit_passes_a_good_visit_and_counts_labels(tmp_path: Path):
    reason, counts = mu.check_visit(_make_visit(tmp_path), SHAPE, AFFINE)
    assert reason == ""
    assert counts == {1: 1, 2: 1, 3: 1, 4: 2}


def _nan_image() -> np.ndarray:
    data = _image()
    data[2, 2, 1] = np.nan
    return data


@pytest.mark.parametrize(
    ("role", "data", "affine", "expected"),
    [
        ("brain_t2w", np.zeros((8, 8, 5), np.float32), AFFINE, "shape"),
        ("brain_t2w", _image(), np.eye(4), "affine"),
        ("tumorMask", (_mask() * 2), AFFINE, "outside 0..4"),
        ("tumorMask", _mask().astype(np.float32) * 0.5, AFFINE, "outside 0..4"),
        ("brain_t1c", _image() + 1, AFFINE, "exactly 0"),
        ("brain_t1c", np.zeros(SHAPE, np.float32), AFFINE, "constant"),
        ("brain_t1n", _nan_image(), AFFINE, "NaN"),
    ],
)
def test_check_visit_names_the_failure(tmp_path: Path, role, data, affine, expected):
    files = _make_visit(tmp_path)
    _save_nifti(files[role], data, affine)
    reason, _ = mu.check_visit(files, SHAPE, AFFINE)
    assert reason.startswith(role)
    assert expected in reason


def test_check_visit_reports_an_unreadable_file_instead_of_raising(tmp_path: Path):
    files = _make_visit(tmp_path)
    files["brain_t1n"].write_bytes(b"not a nifti")
    reason, counts = mu.check_visit(files, SHAPE, AFFINE)
    assert reason.startswith("unreadable")
    assert counts == {1: 1, 2: 1, 3: 1, 4: 2}  # the mask was read first


# --- writing outputs --------------------------------------------------------


def test_our_format_drops_cavity_from_label_and_saves_it_apart(tmp_path: Path, monkeypatch):
    files = _make_visit(tmp_path / "raw")
    out = tmp_path / "preprocessed"
    lost = mu.write_our_format("MU-0001-1", files, out)

    label = np.load(out / "MU-0001-1" / "label.npy")
    cavity = np.load(out / "MU-0001-1" / "cavity.npy")
    image = np.load(out / "MU-0001-1" / "image.npy")
    assert image.shape == (4, 4, 4, 4)
    assert label.shape == cavity.shape == (4, 4, 4)
    assert label[:, 0, 0].tolist() == [1, 2, 3, 0]
    assert cavity[:, 0, 0].tolist() == [0, 0, 0, 1]
    assert cavity.sum() == 1 and cavity.dtype == np.uint8
    assert lost == 1  # the cavity voxel at (0, 0, 0) is outside the brain box

    # A finished visit is not preprocessed again, and reports the same loss.
    def _must_not_run(*args, **kwargs):
        raise AssertionError("preprocess_case ran on a finished visit")

    monkeypatch.setattr(mu, "preprocess_case", _must_not_run)
    assert mu.write_our_format("MU-0001-1", files, out) == 1


def test_nnunet_case_links_images_and_remaps_the_label(tmp_path: Path):
    files = _make_visit(tmp_path / "raw")
    dataset = tmp_path / "Dataset"
    mu.write_nnunet_case("MU-0001-1", files, dataset)
    mu.write_nnunet_case("MU-0001-1", files, dataset)  # a second run is harmless

    for channel, sequence in enumerate(["brain_t1n", "brain_t1c", "brain_t2w", "brain_t2f"]):
        link = dataset / "imagesTr" / f"MU-0001-1_{channel:04d}.nii.gz"
        assert link.is_symlink()
        assert Path(os.readlink(link)) == files[sequence].resolve()
    label = nib.load(str(dataset / "labelsTr" / "MU-0001-1.nii.gz"))
    data = np.asanyarray(label.dataobj)
    assert data.dtype == np.uint8
    assert np.allclose(label.affine, AFFINE)
    assert data[2:6, 2, 1].tolist() == [2, 1, 3, 4]
    assert data[0, 0, 0] == 4
    assert sorted(p.name for p in dataset.iterdir()) == ["imagesTr", "labelsTr"]


# --- end to end -------------------------------------------------------------


def _fake_cohort(tmp_path: Path, monkeypatch) -> list[str]:
    """Three patients, one visit each, one per split. Returns the command line."""
    monkeypatch.setattr(mu, "EXPECTED_SHAPE", SHAPE)
    monkeypatch.setattr(mu, "EXPECTED_AFFINE", AFFINE)
    monkeypatch.setattr(mu, "patient_split", partial(mu.patient_split, n_test=1, n_val=1))
    monkeypatch.setattr(mu, "setup_logging", lambda: None)  # leave pytest's logging alone

    raw = tmp_path / "raw"
    patients = ["0001", "0002", "0003"]
    relatives = []
    for patient in patients:
        _make_visit(raw, patient)
        relatives += [_relative(patient, 1, role) for role in mu.ROLES]
    _write_xlsx(
        raw / mu._VOLUME_FILE,
        _volume_sheets({1: [(f"PatientID_{p}", 1) for p in patients]}),
    )
    _write_xlsx(
        raw / mu._CLINICAL_FILE,
        _clinical_sheets([[f"PatientID_{p}", 50, "4", "GBM", None, "NA", 12] for p in patients]),
    )
    relatives += [mu._VOLUME_FILE, mu._CLINICAL_FILE]
    lines = [f"{e.sha256}  {e.size}  {e.path}" for e in (_entry(raw, r) for r in relatives)]
    (tmp_path / "manifest.txt").write_text("\n".join(lines) + "\n")
    write_yaml(mu.patient_split([f"MU-{p}-1" for p in patients]), tmp_path / "splits.yaml")

    paths = {
        "--manifest": "manifest.txt",
        "--splits": "splits.yaml",
        "--download-root": "raw",
        "--prep-out": "prep",
        "--nnunet-raw-out": "nnunet",
        "--report-dir": "report",
        "--summary-json": "summary.json",
    }
    argv = ["--skip-download", "--prep-workers", "1"]
    for flag, name in paths.items():
        argv += [flag, str(tmp_path / name)]
    return argv


def test_main_end_to_end_on_three_tiny_patients(tmp_path: Path, monkeypatch, capsys):
    argv = _fake_cohort(tmp_path, monkeypatch)
    assert mu.main(argv) == 0
    assert "NVX_MU_PREP: OK train=1 val=1 test=1 excluded=0" in capsys.readouterr().out

    split = read_yaml(tmp_path / "splits.yaml")
    held_out = sorted(split["val"] + split["test"])
    assert sorted(p.name for p in (tmp_path / "prep" / "preprocessed").iterdir()) == held_out
    assert (tmp_path / "prep" / "splits.yaml").read_bytes() == (
        tmp_path / "splits.yaml"
    ).read_bytes()
    dataset = tmp_path / "nnunet" / "Dataset902_NeuroVisionXPrePost"
    assert json.loads((dataset / "dataset.json").read_text())["numTraining"] == 1
    assert [p.name for p in (dataset / "labelsTr").iterdir()] == [f"{split['train'][0]}.nii.gz"]

    with (tmp_path / "report" / "visits.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r["id"] for r in rows] == ["MU-0001-1", "MU-0002-1", "MU-0003-1"]
    assert rows[0]["days_from_diagnosis"] == "12"
    assert [rows[0][f"voxels_label{k}"] for k in (1, 2, 3, 4)] == ["1", "1", "1", "2"]

    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["prepared_cases"] == held_out
    # The table lists label 1 only: 3 matches, and labels 2, 3, 4 unmatched.
    assert summary["volume_table"]["1"] == {"matched": 3, "unmatched": 0}
    assert summary["volume_table"]["4"] == {"matched": 0, "unmatched": 3}


def test_main_fails_and_keeps_the_report_when_too_many_visits_fail(
    tmp_path: Path, monkeypatch, capsys
):
    argv = _fake_cohort(tmp_path, monkeypatch)
    monkeypatch.setattr(mu, "MAX_FAILED_VISITS", 0)
    monkeypatch.setattr(mu, "EXPECTED_SHAPE", (9, 9, 9))  # every visit now fails
    assert mu.main(argv) == 1
    assert "NVX_MU_PREP: FAIL 3 visits failed" in capsys.readouterr().out
    report = json.loads((tmp_path / "report" / "prepare_summary.json").read_text())
    assert report["status"] == "FAIL"
    assert report["n_excluded"] == 3
    assert "shape" in report["excluded"]["MU-0001-1"]
    assert not list((tmp_path / "prep" / "preprocessed").iterdir())


def test_main_fails_when_the_committed_split_was_edited(tmp_path: Path, monkeypatch, capsys):
    argv = _fake_cohort(tmp_path, monkeypatch)
    split = read_yaml(tmp_path / "splits.yaml")
    split["train"], split["test"] = split["test"], split["train"]
    write_yaml(split, tmp_path / "splits.yaml")
    assert mu.main(argv) == 1
    assert "NVX_MU_PREP: FAIL committed split" in capsys.readouterr().out
