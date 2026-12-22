"""Tests for scripts/make_test_uploads.py on tiny synthetic DICOMs (no real data)."""

from __future__ import annotations

import copy
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf
from scripts import make_test_uploads as mtu


def _make_slices(n: int = 4, rows: int = 6, cols: int = 5, seed: int = 0) -> list:
    """A tiny uint16 axial series with a zero background and a bright blob."""
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ImplicitVRLittleEndian, generate_uid

    rng = np.random.default_rng(seed)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    out = []
    for k in range(n):
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ImplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        sop = generate_uid()
        meta.MediaStorageSOPInstanceUID = sop
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = sop
        ds.StudyInstanceUID = study
        ds.SeriesInstanceUID = series
        ds.FrameOfReferenceUID = frame
        ds.PatientName = "00263"
        ds.SeriesDescription = "T1wCE"
        ds.Rows, ds.Columns = rows, cols
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelSpacing = [1.0, 1.0]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [-3.0, -2.0, float(k)]
        plane = np.zeros((rows, cols), dtype=np.uint16)
        plane[1:5, 1:4] = rng.integers(100, 1000, size=(4, 3))
        ds.PixelData = plane.tobytes()
        out.append(ds)
    del pydicom
    return out


def _header(ds, name="1_clear_case", age=57, folder="T1wCE", desc="AX T1 POST GAD"):
    mtu.rewrite_header(
        ds,
        name=name,
        age_years=age,
        seed=42,
        series_key=folder,
        description=desc,
        contrast=folder == "T1wCE",
    )


def test_training_split_id_is_refused(tmp_path: Path) -> None:
    splits = tmp_path / "splits.yaml"
    OmegaConf.save({"train": ["BraTS2021_00001"], "test": ["BraTS2021_00002"]}, splits)
    mtu.check_in_test_split("00002", splits)  # fine
    with pytest.raises(ValueError, match="not in the test split"):
        mtu.check_in_test_split("00001", splits)


def test_mirror_geometry_negates_world_x_only() -> None:
    slices = _make_slices(n=1)
    ds = slices[0]
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))  # random rotation (orthonormal columns)
    row_dir, col_dir = q[:, 0], q[:, 1]
    ds.ImageOrientationPatient = [*row_dir, *col_dir]
    ds.ImagePositionPatient = [4.0, -7.0, 2.5]
    ds.PixelSpacing = [0.8, 1.2]  # [row spacing, column spacing]

    def world(d, row: int, col: int) -> np.ndarray:
        iop = np.array(d.ImageOrientationPatient, dtype=float)
        dy, dx = (float(v) for v in d.PixelSpacing)
        return (
            np.array(d.ImagePositionPatient, dtype=float) + col * dx * iop[:3] + row * dy * iop[3:]
        )

    before = world(ds, 3, 2)
    mtu.mirror_geometry(ds)
    after = world(ds, 3, 2)
    np.testing.assert_allclose(after, before * np.array([-1, 1, 1]), atol=1e-9)
    mtu.mirror_geometry(ds)
    np.testing.assert_allclose(world(ds, 3, 2), before, atol=1e-9)


def test_zero_noise_and_bias_leave_pixel_bytes_alone() -> None:
    slices = _make_slices()
    before = [bytes(s.PixelData) for s in slices]
    mtu.augment_volume(slices, noise_frac=0, bias_strength=0, rng=np.random.default_rng(0))
    assert [bytes(s.PixelData) for s in slices] == before


def test_augmentation_keeps_background_dtype_and_is_deterministic() -> None:
    def run(name: str) -> list[bytes]:
        slices = _make_slices()
        rng = np.random.default_rng(mtu._digest(42, name, "T1wCE"))
        mtu.augment_volume(slices, noise_frac=0.05, bias_strength=0.15, rng=rng)
        return [bytes(s.PixelData) for s in slices]

    a, b, other = run("x"), run("x"), run("y")
    assert a == b
    assert a != other
    original = _make_slices()
    for new_bytes, old in zip(a, original):
        new = np.frombuffer(new_bytes, dtype=np.uint16).reshape(6, 5)
        old_arr = np.frombuffer(old.PixelData, dtype=np.uint16).reshape(6, 5)
        assert len(new_bytes) == len(old.PixelData)  # dtype and shape kept
        assert (new[old_arr == 0] == 0).all()  # background stays exactly 0
        assert (new != old_arr).any()


def test_uids_are_new_unique_and_reproducible() -> None:
    old = _make_slices(n=3)  # one fixed "source study"; each run starts from a copy of it

    def run() -> list:
        slices = copy.deepcopy(old)
        for ds in slices:
            _header(ds)
        return slices

    first, second = run(), run()
    sops = [d.SOPInstanceUID for d in first]
    assert len(set(sops)) == 3
    assert sops == [d.SOPInstanceUID for d in second]
    assert not set(sops) & {d.SOPInstanceUID for d in old}
    assert len({d.SeriesInstanceUID for d in first}) == 1
    assert len({d.StudyInstanceUID for d in first}) == 1
    assert first[0].file_meta.MediaStorageSOPInstanceUID == first[0].SOPInstanceUID
    assert first[0].SeriesInstanceUID != first[0].StudyInstanceUID
    # A different folder (series) gets a different series UID.
    other = _make_slices(n=1)
    _header(other[0], folder="FLAIR", desc="AX FLAIR")
    assert other[0].SeriesInstanceUID != first[0].SeriesInstanceUID
    assert first[0].ContrastBolusAgent == "Gadolinium"
    assert first[0].PatientName == "NVX^1_CLEAR_CASE"
    assert first[0].PatientID == "NVX-1_clear_case"


@pytest.mark.parametrize("age,expected", [(9, "009Y"), (57, "057Y"), (None, None)])
def test_age_formatting(age, expected) -> None:
    ds = _make_slices(n=1)[0]
    ds.PatientAge = "099Y"  # must be replaced or removed
    _header(ds, age=age)
    if expected is None:
        assert "PatientAge" not in ds
    else:
        assert ds.PatientAge == expected


def test_drop_removes_folder_and_zip_rereads(tmp_path: Path) -> None:
    pydicom = pytest.importorskip("pydicom")
    # Build a source zip with two folders.
    src = tmp_path / "00002.zip"
    with zipfile.ZipFile(src, "w") as zf:
        for folder in ("FLAIR", "T1wCE"):
            for i, ds in enumerate(_make_slices(n=2), start=1):
                buf = io.BytesIO()
                ds.save_as(buf)
                zf.writestr(f"00002/{folder}/Image-{i}.dcm", buf.getvalue())
    series = mtu.read_study(src, drop=["FLAIR"])
    assert list(series) == ["T1wCE"]
    for ds in series["T1wCE"]:
        _header(ds)
    out = tmp_path / "out" / "6_missing_flair.zip"
    assert mtu.write_zip(series, "6_missing_flair", out) == 2
    with zipfile.ZipFile(out) as zf:
        names = sorted(zf.namelist())
        assert names == [
            "6_missing_flair/ax_t1_post_gad/IM0001.dcm",
            "6_missing_flair/ax_t1_post_gad/IM0002.dcm",
        ]
        ds = pydicom.dcmread(io.BytesIO(zf.read(names[0])))
        assert ds.SeriesDescription == "AX T1 POST GAD"
    assert not list(out.parent.glob("*.tmp"))


def _label() -> tuple[np.ndarray, list[list[int]]]:
    label = np.zeros((10, 8, 6), dtype=np.int16)
    # 30 whole-tumour voxels at cropped axis-0 index 0..: bbox start 120 -> LEFT (> 119.5).
    label[0:3, 0:2, 0:5] = 2  # 30 voxels of oedema
    label[0, 0, 0:2] = 1  # 2 necrotic  (replaces oedema voxels)
    label[1, 0, 0:3] = 3  # 3 enhancing (replaces oedema voxels)
    return label, [[120, 130], [0, 8], [0, 6]]


def test_answer_key_volumes_and_side() -> None:
    label, bbox = _label()
    key = mtu.answer_key(label, bbox, mirror=False)
    assert key["whole_cm3"] == pytest.approx(0.030)
    assert key["core_cm3"] == pytest.approx(0.005)  # 2 necrotic + 3 enhancing
    assert key["enhancing_cm3"] == pytest.approx(0.003)
    assert key["side"] == "left"
    assert key["side_pct"] == pytest.approx(100.0)
    assert mtu.answer_key(label, bbox, mirror=True)["side"] == "right"
    # Same tumour, crop starting further left of the midline: it is on the patient's right.
    assert mtu.answer_key(label, [[100, 110], [0, 8], [0, 6]], mirror=False)["side"] == "right"


def test_readme_mentions_steps_and_warning() -> None:
    label, bbox = _label()
    row = {
        "file": "1_a.zip",
        "what": "w",
        "expect": "Green  PROCEED",
        **mtu.answer_key(label, bbox, False),
    }
    text = mtu.build_readme([row, {"file": "7.zip", "what": "t", "expect": "no DICOM"}])
    assert "http://localhost:8000/clinical" in text
    assert "local" in text.lower() or "this computer" in text.lower()
    assert "| 1_a.zip |" in text and "Green PROCEED" in text
