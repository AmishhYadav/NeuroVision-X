"""Tests for neurovision.reporting.dicom_sr.

As in `tests/test_dicom_seg.py`: the pure parts (rows, rounding, codes) run in
the main `.venv`; the parts that build a DICOM object are guarded with
`pytest.importorskip("highdicom")` and run in `.venv-clinical`.

Everything here is synthetic: no real patient data.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from neurovision.reporting import clinical_block as cb
from neurovision.reporting.dicom_seg import (
    _EXPECTED_FIELDS,
    SECOND_MODEL_NAME,
    model_name_for,
    series_description_for,
)
from neurovision.reporting.dicom_sr import (
    VolumeRow,
    algorithm_version,
    finding_type_code,
    measurement_rows,
    row_evaluations,
    write_measurement_report,
    written_values,
)
from neurovision.utils.io import read_yaml
from tests.test_dicom_seg import _compose_config, _make_source_datasets

_CLINICAL_YAML = Path(__file__).resolve().parent.parent / "configs" / "clinical" / "default.yaml"
_NO_RANGE_TEXT = "No error range is given for this volume"
_UNCERTAINTY = {"upper": "371886008", "lower": "371885007"}
_RANGES = {"WT": (40000.0, 52000.0), "TC": (18000.0, 25500.0), "ET": (9000.0, 12000.4)}
_VOLUMES = {"WT": 45678.0, "TC": 21000.6, "ET": 10000.0}
_REASON = "The volume range is switched off in this installation."


def _cfg() -> Any:
    """`cfg.clinical.dicom_seg` / `.dicom_sr` with the committed values, without hydra."""
    raw = read_yaml(_CLINICAL_YAML)
    return SimpleNamespace(
        clinical=SimpleNamespace(
            dicom_seg=SimpleNamespace(**raw["dicom_seg"]),
            dicom_sr=SimpleNamespace(**raw["dicom_sr"]),
        )
    )


def _intervals(level: float = 0.9) -> cb.VolumeIntervals:
    return cb.VolumeIntervals(
        ranges=_RANGES,
        level=level,
        method="band",
        fit="F3",
        n_patients=250,
        sources=("brats", "ssa"),
    )


def _block(
    *,
    verdict: str = "proceed",
    ranged: bool = True,
    volumes: dict[str, float] | None = None,
    cavity_mm3: float | None = None,
    model: str = "neurovision",
    level: float = 0.9,
    checkpoint: str = "5915e58080b7" + "0" * 52,
) -> dict[str, Any]:
    reasons = []
    if verdict != "proceed":
        reasons = [{"signal": "s", "decision": verdict, "message": "Patient age is not known."}]
    return cb.build_clinical_block(
        study={},
        gate={"decision": verdict, "reasons": reasons},
        volumes=cb.volumes_part(
            _VOLUMES if volumes is None else volumes,
            _intervals(level) if ranged else None,
            None if ranged else _REASON,
            cavity_mm3,
        ),
        segmentation_object={},
        software={
            "model": model,
            "code_revision": "0123456789abcdef0123",
            "code_modified": True,
            "checkpoint_sha256": checkpoint,
        },
    )


# --- pure: rows, rounding, codes ----------------------------------------------


def test_measurement_rows_by_hand() -> None:
    rows = measurement_rows(_block(cavity_mm3=1500.0))

    assert [row.key for row in rows] == ["WT", "TC", "ET", "cavity"]
    assert rows[0] == VolumeRow("WT", "Whole tumour (WT)", 45.678, 40.0, 52.0)
    assert rows[2].upper_cm3 == pytest.approx(12.0004)
    assert rows[3] == VolumeRow("cavity", "Resection cavity (not tumour)", 1.5, None, None)


def test_measurement_rows_without_ranges_or_cavity() -> None:
    rows = measurement_rows(_block(ranged=False))

    assert [row.key for row in rows] == ["WT", "TC", "ET"]
    assert all(row.lower_cm3 is None and row.upper_cm3 is None for row in rows)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("range_mm3", [46000.0, 52000.0]),  # does not contain the volume
        ("range_mm3", [40000.0, 45000.0]),
        ("range_mm3", [-1.0, 52000.0]),
        ("range_mm3", [40000.0, float("inf")]),
        ("range_mm3", [40000.0]),
        ("mm3", -1.0),
        ("mm3", float("nan")),
        ("mm3", None),  # what `json_safe` writes for NaN
    ],
)
def test_measurement_rows_refuses_unusable_numbers(field: str, value: object) -> None:
    block = _block()
    block["volumes"]["regions"]["WT"][field] = value

    with pytest.raises(ValueError):
        measurement_rows(block)


def test_measurement_rows_refuses_a_negative_cavity() -> None:
    with pytest.raises(ValueError):
        measurement_rows(_block(cavity_mm3=-1.0))


def test_written_values_by_hand() -> None:
    row = VolumeRow("WT", "w", 45.67849, 40.00051, 52.0)
    assert written_values(row) == (45.678, 6.322, 5.677)
    assert written_values(VolumeRow("WT", "w", 1.0)) == (1.0, None, None)


def test_written_uncertainties_are_never_negative() -> None:
    """Around every half step of the 3rd decimal, with the range closed on the volume."""
    for step in range(2000):
        value = step * 0.0001 + 0.00005
        for row in (
            VolumeRow("WT", "w", value, value, value),
            VolumeRow("WT", "w", value, value - 0.00001, value + 0.00001),
        ):
            _, upper, lower = written_values(row)
            assert upper >= 0 and lower >= 0, value


def test_row_without_a_range_says_so() -> None:
    pairs = row_evaluations(VolumeRow("WT", "w", 1.0), None, "proceed")

    assert [value[2] for _, value in pairs] == [_NO_RANGE_TEXT, "Passed"]


def test_row_with_a_range_says_what_the_range_is() -> None:
    row = VolumeRow("WT", "w", 1.0, 0.5, 2.0)
    (name, value), (check, verdict) = row_evaluations(row, 0.9, "proceed_with_caution")

    assert name[2] == "90% range: holds the expert volume"
    assert value[2] == "In 9 of 10 patients like those used to set it"
    assert (check[2], verdict[2]) == (
        "Automatic quality check",
        "Passed with caution, check by eye",
    )


@pytest.mark.parametrize("verdict", ["refuse", "", "PROCEED"])
def test_other_verdicts_are_refused(verdict: str) -> None:
    for model in ("neurovision", "nnunet_prepost"):
        with pytest.raises(ValueError):
            row_evaluations(VolumeRow("WT", "w", 1.0), None, verdict, model)


def test_a_mask_nothing_has_judged_is_never_called_passed() -> None:
    row = VolumeRow("WT", "w", 1.0)
    for verdict in ("proceed", "proceed_with_caution"):
        _, (_, value) = row_evaluations(row, None, verdict, "nnunet_prepost")
        assert value[2] == "No automatic check of this mask, check by eye"


@pytest.mark.parametrize("level", [None, 0.0, 1.0])
def test_a_range_needs_a_level(level: float | None) -> None:
    with pytest.raises(ValueError):
        row_evaluations(VolumeRow("WT", "w", 1.0, 0.5, 2.0), level, "proceed")


@pytest.mark.parametrize("level", [0.5, 0.9, 0.905, 0.95, 0.999])
def test_every_code_meaning_fits_64_characters(level: float) -> None:
    rows = [VolumeRow(key, "x", 1.0, 0.5, 2.0) for key in ("WT", "TC", "ET")]
    rows.append(VolumeRow("cavity", "x", 1.0))
    for row in rows:
        assert len(finding_type_code(row.key)[2]) <= 64
        for verdict in ("proceed", "proceed_with_caution"):
            for name, value in row_evaluations(row, level, verdict):
                assert len(name[2]) <= 64 and len(value[2]) <= 64
                assert len(name[0]) <= 16 and len(value[0]) <= 16  # CodeValue is SH


def test_finding_types() -> None:
    codes = [finding_type_code(key) for key in ("WT", "TC", "ET")]
    assert {scheme for _, scheme, _ in codes} == {"99NVX"}
    assert len({value for value, _, _ in codes}) == 3  # a program can tell the three apart
    assert finding_type_code("cavity")[2] == "Resection cavity (not tumour)"


@pytest.mark.parametrize("verdict", ["proceed", "proceed_with_caution"])
def test_series_description_is_research_only_and_fits(verdict: str) -> None:
    text = series_description_for(_cfg().clinical.dicom_sr, verdict)

    assert "RESEARCH ONLY" in text and len(text) <= 64
    assert text.startswith("CAUTION - ") == (verdict == "proceed_with_caution")


def test_algorithm_version_and_model_name() -> None:
    software = _block()["software"]
    assert algorithm_version(software) == "0123456789ab-modified, weights 5915e58080b7"
    assert algorithm_version({}) == "unknown code revision, weights unknown"

    seg_cfg = _cfg().clinical.dicom_seg
    assert model_name_for(seg_cfg, "neurovision") == seg_cfg.manufacturer_model_name
    assert model_name_for(seg_cfg, "nnunet_prepost") == SECOND_MODEL_NAME


def test_config_block_is_reachable_at_the_composed_path(tmp_path: Path) -> None:
    cfg = _compose_config(tmp_path)

    assert cfg.clinical.dicom_sr.enabled is True
    assert cfg.clinical.dicom_sr.series_number != cfg.clinical.dicom_seg.series_number


# --- the written object (.venv-clinical) --------------------------------------


def _sources(n_slices: int = 2) -> list[Any]:
    """Synthetic source headers; skips the test where pydicom is not installed."""
    pytest.importorskip("highdicom")
    return _make_source_datasets(n_slices=n_slices)


def _stub_segmentation(path: Path, source: Any) -> str:
    """A file that stands for the written segmentation: its class, its series, the same study.

    A real one needs `write_dicom_seg`, whose first import takes over a second.
    """
    seg = copy.deepcopy(source)
    seg.SOPClassUID = "1.2.840.10008.5.1.4.1.1.66.4"  # Segmentation Storage
    seg.file_meta.MediaStorageSOPClassUID = seg.SOPClassUID
    seg.SOPInstanceUID = seg.file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5"
    seg.SeriesInstanceUID = "1.2.3.4"
    seg.save_as(str(path), enforce_file_format=True)
    return seg.SOPInstanceUID


def _write(
    tmp_path: Path, block: dict[str, Any], sources: list[Any] | None = None, **kwargs: Any
) -> Any:
    pytest.importorskip("highdicom")
    import pydicom

    sources = _make_source_datasets(n_slices=2) if sources is None else sources
    out = write_measurement_report(_cfg(), block, sources, tmp_path / "sr" / "a.dcm", **kwargs)
    return pydicom.dcmread(str(out))


def _walk(item: Any) -> Iterator[Any]:
    """Every content item under `item`, itself included."""
    yield item
    for child in item.get("ContentSequence", []):
        yield from _walk(child)


def _code(item: Any) -> str:
    return item.ConceptNameCodeSequence[0].CodeValue


def _groups(document: Any) -> list[Any]:
    return [i for i in _walk(document) if i.ValueType == "CONTAINER" and _code(i) == "125007"]


def _comments(document: Any) -> list[str]:
    return [i.TextValue for i in _walk(document) if i.ValueType == "TEXT" and _code(i) == "121106"]


def _codes_of(group: Any) -> dict[str, str]:
    """Concept name code -> meaning of the coded value, for the CODE items of a group."""
    return {
        _code(i): i.ConceptCodeSequence[0].CodeMeaning
        for i in _walk(group)
        if i.ValueType == "CODE"
    }


def _numbers(group: Any) -> dict[str, float]:
    """`value`, `upper`, `lower` of a group's measurement, checking the unit."""
    out: dict[str, float] = {}
    for item in _walk(group):
        if item.ValueType != "NUM":
            continue
        measured = item.MeasuredValueSequence[0]
        assert measured.MeasurementUnitsCodeSequence[0].CodeValue == "cm3"
        names = {"118565006": "value", **{v: k for k, v in _UNCERTAINTY.items()}}
        out[names[_code(item)]] = float(measured.NumericValue)
    return out


def test_values_read_back_equal_the_reports_numbers(tmp_path: Path) -> None:
    block = _block()
    groups = _groups(_write(tmp_path, block))

    assert len(groups) == 3
    for region, group in zip(("WT", "TC", "ET"), groups):
        entry = block["volumes"]["regions"][region]
        got = _numbers(group)
        assert got["value"] == pytest.approx(entry["mm3"] / 1000, abs=0.001)
        assert got["value"] - got["lower"] == pytest.approx(entry["range_mm3"][0] / 1000, abs=0.001)
        assert got["value"] + got["upper"] == pytest.approx(entry["range_mm3"][1] / 1000, abs=0.001)
        assert _codes_of(group)["VOLRANGE"] == "In 9 of 10 patients like those used to set it"


def test_without_a_range_the_object_says_so_and_holds_no_uncertainty(tmp_path: Path) -> None:
    document = _write(tmp_path, _block(ranged=False, cavity_mm3=1500.0))

    groups = _groups(document)
    assert len(groups) == 4
    for group in groups:
        assert set(_numbers(group)) == {"value"}
        assert _codes_of(group)["VOLRANGE"] == _NO_RANGE_TEXT
    assert _codes_of(groups[3])["121071"] == "Resection cavity (not tumour)"
    assert _numbers(groups[3])["value"] == pytest.approx(1.5)
    assert any(_REASON in text for text in _comments(document))


@pytest.mark.parametrize(
    ("verdict", "words"),
    [("proceed", "Passed"), ("proceed_with_caution", "Passed with caution, check by eye")],
)
def test_verdict_in_every_group_and_series_description(
    tmp_path: Path, verdict: str, words: str
) -> None:
    document = _write(tmp_path, _block(verdict=verdict, cavity_mm3=10.0))

    assert [_codes_of(group)["QCHECK"] for group in _groups(document)] == [words] * 4
    assert document.SeriesDescription.startswith("CAUTION - ") == (verdict != "proceed")
    assert len(document.SeriesDescription) <= 64
    reasons = [c for c in _comments(document) if "Patient age is not known." in c]
    assert len(reasons) == (verdict != "proceed")


def test_flags_say_unverified_and_no_person_is_named(tmp_path: Path) -> None:
    sources = _sources()
    document = _write(tmp_path, _block(), sources)

    assert document.Modality == "SR"
    assert document.CompletionFlag == "COMPLETE"
    assert document.PreliminaryFlag == "PRELIMINARY"
    assert document.VerificationFlag == "UNVERIFIED"
    assert "VerifyingObserverSequence" not in document
    assert document.SeriesInstanceUID != sources[0].SeriesInstanceUID
    assert document.SeriesNumber == _cfg().clinical.dicom_sr.series_number
    observers = [
        i.ConceptCodeSequence[0].CodeMeaning for i in _walk(document) if _code(i) == "121005"
    ]
    assert observers == ["Device"]
    assert any("not a diagnostic device" in text for text in _comments(document))


def test_evidence_patient_and_study(tmp_path: Path) -> None:
    sources = _sources()
    seg_uid = _stub_segmentation(tmp_path / "seg.dcm", sources[0])
    document = _write(tmp_path, _block(), sources, seg_path=tmp_path / "seg.dcm")

    evidence = {
        instance.ReferencedSOPInstanceUID
        for study in document.CurrentRequestedProcedureEvidenceSequence
        for series in study.ReferencedSeriesSequence
        for instance in series.ReferencedSOPSequence
    }
    referenced = {
        i.ReferencedSOPSequence[0].ReferencedSOPInstanceUID
        for i in _walk(document)
        if i.ValueType in ("IMAGE", "COMPOSITE")
    }
    assert referenced == {ds.SOPInstanceUID for ds in sources}
    assert evidence == referenced | {seg_uid}
    assert document.StudyInstanceUID == sources[0].StudyInstanceUID
    assert document.PatientID == sources[0].PatientID
    assert document.PatientName == sources[0].PatientName


def test_a_missing_segmentation_file_is_left_out(tmp_path: Path) -> None:
    document = _write(tmp_path, _block(), seg_path=tmp_path / "nothing.dcm")

    series = document.CurrentRequestedProcedureEvidenceSequence[0].ReferencedSeriesSequence
    assert len(series) == 1
    assert not any("segmentation object" in text for text in _comments(document))


def test_anonymised_source_files(tmp_path: Path) -> None:
    sources = _sources()
    for ds in sources:
        for name in (*_EXPECTED_FIELDS, "FrameOfReferenceUID"):
            if name in ds:
                delattr(ds, name)

    document = _write(tmp_path, _block(), sources)

    assert document.PatientID == ""
    assert document.StudyInstanceUID == sources[0].StudyInstanceUID
    assert not any(name in ds for ds in sources for name in _EXPECTED_FIELDS)  # input untouched


def test_one_multi_frame_source(tmp_path: Path) -> None:
    sources = _sources(n_slices=1)
    sources[0].SOPClassUID = "1.2.840.10008.5.1.4.1.1.4.1"  # Enhanced MR Image Storage
    sources[0].NumberOfFrames = 40

    document = _write(tmp_path, _block(), sources)

    assert len(_groups(document)) == 3


def test_all_written_code_meanings_fit_64_characters(tmp_path: Path) -> None:
    block = _block(verdict="proceed_with_caution", level=0.905, cavity_mm3=1.0)
    document = _write(tmp_path, block)

    meanings = [str(e.value) for e in document.iterall() if e.keyword == "CodeMeaning"]
    assert len(meanings) > 20
    assert max(len(m) for m in meanings) <= 64
    assert len(document.SeriesDescription) <= 64


def test_tracking_uids_are_deterministic(tmp_path: Path) -> None:
    sources = _sources()

    def _uids(block: dict[str, Any], name: str) -> list[str]:
        document = _write(tmp_path / name, block, sources)
        return [str(i.UID) for i in _walk(document) if _code(i) == "112040"]

    first = _uids(_block(), "a")
    assert len(set(first)) == 3
    assert _uids(_block(), "b") == first
    assert not set(_uids(_block(checkpoint="f" * 64), "c")) & set(first)


def test_second_model_is_named(tmp_path: Path) -> None:
    document = _write(tmp_path, _block(model="nnunet_prepost", ranged=False))

    assert document.ManufacturerModelName == SECOND_MODEL_NAME
    names = [i.TextValue for i in _walk(document) if _code(i) == "111001"]
    assert names == [SECOND_MODEL_NAME] * 3
    checks = {_codes_of(group)["QCHECK"] for group in _groups(document)}
    assert checks == {"No automatic check of this mask, check by eye"}
    assert not any("Passed" in text for text in _comments(document))


def test_a_zero_volume_is_not_read_as_no_tumour(tmp_path: Path) -> None:
    document = _write(tmp_path, _block(ranged=False, volumes={"WT": 0.0, "TC": 0.0, "ET": 0.0}))

    assert any("does not show that nothing is there" in text for text in _comments(document))


def test_the_note_about_a_small_core_goes_with_the_volumes(tmp_path: Path) -> None:
    block = _block()
    block["volumes"]["note"] = "The core is very small (at most 1 cm³). Check it."
    comments = _comments(_write(tmp_path, block))
    assert "The core is very small (at most 1 cm3). Check it." in comments


@pytest.mark.parametrize("problem", ["verdict", "description", "range", "sources"])
def test_refusals_write_nothing(tmp_path: Path, problem: str) -> None:
    cfg, block, sources = _cfg(), _block(), _sources()
    if problem == "verdict":
        block["gate"]["decision"] = "refuse"
    elif problem == "description":
        cfg.clinical.dicom_sr.series_description = "x" * 65
    elif problem == "range":
        block["volumes"]["regions"]["ET"]["range_mm3"] = [20000.0, 30000.0]
    else:
        sources = []

    with pytest.raises(ValueError):
        write_measurement_report(cfg, block, sources, tmp_path / "sr" / "a.dcm")

    assert not (tmp_path / "sr").exists()


def test_a_failed_save_leaves_no_file_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("highdicom")
    import pydicom

    def _fail(self: Any, path: str, **kwargs: Any) -> None:
        Path(path).write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(pydicom.Dataset, "save_as", _fail)

    with pytest.raises(OSError):
        _write(tmp_path, _block())

    assert list((tmp_path / "sr").iterdir()) == []
