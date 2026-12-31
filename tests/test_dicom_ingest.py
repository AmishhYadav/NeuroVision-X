"""Tests for neurovision.data.dicom_ingest.

The pure-logic tests (rule table, `assign_roles`) use only the plain
`SeriesHeader` dataclass and run in the project's main `.venv` -- no
`pydicom` involved. The I/O-layer tests are guarded with
`pytest.importorskip("pydicom")`, following the idiom already used in
`tests/test_lesionwise_metrics.py`, so they skip cleanly in `.venv` and only
run in `.venv-clinical`.

Everything here is synthetic: no real patient data, no real BraTS data.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from neurovision.data import dicom_ingest
from neurovision.data.dicom_ingest import (
    AMBIGUITY_MARGIN,
    ROLES,
    IngestResult,
    RoleAssignment,
    SeriesHeader,
    SeriesOutcome,
    assign_roles,
    classify_series,
    convert_series,
    ingest_study,
    normalise_tokens,
    parse_patient_age,
    parse_study_date,
    read_series_headers,
    resolve_dcm2niix,
    resolve_study_identity,
)


def _header(
    series_uid: str = "1.2.3",
    series_number: int | None = 1,
    series_description: str = "",
    protocol_name: str = "",
    sequence_name: str = "",
    scanning_sequence: tuple[str, ...] = (),
    sequence_variant: tuple[str, ...] = (),
    scan_options: tuple[str, ...] = (),
    image_type: tuple[str, ...] = ("ORIGINAL", "PRIMARY"),
    echo_time: float | None = None,
    repetition_time: float | None = None,
    inversion_time: float | None = None,
    contrast_agent: str = "",
    n_instances: int = 20,
    patient_age: str | None = None,
    patient_id: str | None = None,
    study_uid: str | None = None,
    study_date: str | None = None,
) -> SeriesHeader:
    """Build a `SeriesHeader` with sensible defaults, overriding what a test cares about."""
    return SeriesHeader(
        series_uid=series_uid,
        series_number=series_number,
        series_description=series_description,
        protocol_name=protocol_name,
        sequence_name=sequence_name,
        scanning_sequence=scanning_sequence,
        sequence_variant=sequence_variant,
        scan_options=scan_options,
        image_type=image_type,
        echo_time=echo_time,
        repetition_time=repetition_time,
        inversion_time=inversion_time,
        contrast_agent=contrast_agent,
        n_instances=n_instances,
        patient_age=patient_age,
        patient_id=patient_id,
        study_uid=study_uid,
        study_date=study_date,
    )


# ---------------------------------------------------------------------------
# 1. normalise_tokens
# ---------------------------------------------------------------------------


def test_normalise_tokens_splits_on_non_alphanumerics() -> None:
    tokens = normalise_tokens("AX T1 POST +C")
    assert "t1" in tokens
    assert "c" in tokens
    assert "post" in tokens

    # "T1CE" has no separator inside it -- it must survive as ONE token,
    # never decompose into "t1" and "ce" (the substring trap CLAUDE.md warns
    # about: a naive rule would read "t1" out of "t1ce" via `in`).
    t1ce_tokens = normalise_tokens("T1CE")
    assert t1ce_tokens == ("t1ce",)
    assert "t1" not in t1ce_tokens


# ---------------------------------------------------------------------------
# 2. T1CE is never classified as plain T1.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "description",
    [
        "AX T1 POST GD",
        "T1 +C",
        "T1CE",
        "T1 C+",
        "t1_ce_ax",
        "MPRAGE POST",
    ],
)
def test_t1ce_is_not_classified_as_t1(description: str) -> None:
    header = _header(series_description=description)
    assignment = classify_series(header)
    assert assignment.role == "t1ce", (description, assignment)


# ---------------------------------------------------------------------------
# 3. "T2 FLAIR" is FLAIR, never T2.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "description",
    ["AX T2 FLAIR", "T2-FLAIR", "FLAIR", "dark fluid"],
)
def test_t2_flair_is_flair_not_t2(description: str) -> None:
    header = _header(series_description=description)
    assignment = classify_series(header)
    assert assignment.role == "flair", (description, assignment)


# ---------------------------------------------------------------------------
# 4. Plain T1 and T2 classify correctly.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "expected_role"),
    [
        ("AX T1", "t1"),
        ("MPRAGE", "t1"),
        ("AX T2", "t2"),
        ("T2 TSE", "t2"),
    ],
)
def test_plain_t1_and_t2_classify_correctly(description: str, expected_role: str) -> None:
    header = _header(series_description=description)
    assignment = classify_series(header)
    assert assignment.role == expected_role, (description, assignment)


# ---------------------------------------------------------------------------
# 5. contrast_agent field alone promotes T1 -> T1CE.
# ---------------------------------------------------------------------------


def test_contrast_agent_field_alone_promotes_t1_to_t1ce() -> None:
    plain = _header(series_description="AX T1", contrast_agent="")
    contrast = _header(series_description="AX T1", contrast_agent="Gadovist")

    assert classify_series(plain).role == "t1"
    assert classify_series(contrast).role == "t1ce"


# ---------------------------------------------------------------------------
# 6. Geometry-only classification -- empty description, TE/TR/TI alone.
# ---------------------------------------------------------------------------


def test_geometry_only_classification() -> None:
    t1_geometry = _header(echo_time=8.0, repetition_time=500.0)
    t2_geometry = _header(echo_time=100.0, repetition_time=3000.0)
    flair_geometry = _header(inversion_time=1800.0, scanning_sequence=("IR",))

    assert classify_series(t1_geometry).role == "t1"
    assert classify_series(t2_geometry).role == "t2"
    assert classify_series(flair_geometry).role == "flair"


# ---------------------------------------------------------------------------
# 7. Localizers and derived series are rejected.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "header",
    [
        _header(image_type=("ORIGINAL", "PRIMARY", "LOCALIZER")),
        _header(image_type=("DERIVED", "SECONDARY")),
        _header(series_description="AX LOCALIZER"),
        _header(series_description="Scout"),
        _header(series_description="Calibration scan"),
    ],
)
def test_localizer_and_derived_are_rejected(header: SeriesHeader) -> None:
    assignment = classify_series(header)
    assert assignment.role is None


# ---------------------------------------------------------------------------
# 8. Diffusion and perfusion series are rejected.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "description",
    ["AX DWI", "ADC MAP", "DTI TRACE", "PERFUSION DSC", "ASL", "SWI", "MRA", "TOF", "BOLD fMRI"],
)
def test_diffusion_and_perfusion_are_rejected(description: str) -> None:
    header = _header(series_description=description)
    assignment = classify_series(header)
    assert assignment.role is None, (description, assignment)


# ---------------------------------------------------------------------------
# 9. Too few instances is rejected (assign_roles level -- it needs the
#    min_instances threshold, which classify_series alone does not know).
# ---------------------------------------------------------------------------


def test_too_few_instances_is_rejected() -> None:
    header = _header(series_description="AX T1", n_instances=2)
    role_headers, assignments, rejected, _warnings = assign_roles([header], min_instances=8)

    assert role_headers == {}
    assert rejected == ((header.series_uid, "too few instances (2 < 8)"),)
    assert assignments[header.series_uid].role is None


# ---------------------------------------------------------------------------
# 10. assign_roles picks one series per role.
# ---------------------------------------------------------------------------


def test_assign_roles_picks_one_series_per_role() -> None:
    headers = [
        _header(series_uid="uid-t1", series_description="AX T1"),
        _header(series_uid="uid-t1ce", series_description="AX T1 POST GD"),
        _header(series_uid="uid-t2", series_description="AX T2"),
        _header(series_uid="uid-flair", series_description="AX T2 FLAIR"),
    ]

    role_headers, assignments, rejected, warnings = assign_roles(headers, min_instances=8)

    assert set(role_headers) == set(ROLES)
    assert role_headers["t1"].series_uid == "uid-t1"
    assert role_headers["t1ce"].series_uid == "uid-t1ce"
    assert role_headers["t2"].series_uid == "uid-t2"
    assert role_headers["flair"].series_uid == "uid-flair"
    assert rejected == ()
    assert len(assignments) == 4


# ---------------------------------------------------------------------------
# 11. The tie-break is deterministic and independent of input order.
# ---------------------------------------------------------------------------


def test_assign_roles_tie_break_is_deterministic() -> None:
    # Identical descriptions -> identical scores -> identical n_instances,
    # so the documented tie-break falls through to "lowest series_number".
    low_number = _header(
        series_uid="uid-b", series_description="AX T1", series_number=2, n_instances=20
    )
    high_number = _header(
        series_uid="uid-a", series_description="AX T1", series_number=9, n_instances=20
    )

    forward = assign_roles([low_number, high_number], min_instances=8)
    reversed_order = assign_roles([high_number, low_number], min_instances=8)

    assert forward[0]["t1"].series_uid == "uid-b"
    # Unchanged when the input list is reversed -- this is what actually
    # proves the tie-break does not depend on input order.
    assert reversed_order[0]["t1"].series_uid == "uid-b"


# ---------------------------------------------------------------------------
# 12. Missing roles are reported, not raised.
# ---------------------------------------------------------------------------


def test_assign_roles_reports_missing_roles_without_raising() -> None:
    headers = [
        _header(series_uid="uid-t1", series_description="AX T1"),
        _header(series_uid="uid-t2", series_description="AX T2"),
    ]

    role_headers, _assignments, _rejected, _warnings = assign_roles(headers, min_instances=8)

    assert set(role_headers) == {"t1", "t2"}
    missing_roles = tuple(role for role in ROLES if role not in role_headers)
    assert missing_roles == ("t1ce", "flair")


# ---------------------------------------------------------------------------
# 13. Empty input does not raise.
# ---------------------------------------------------------------------------


def test_assign_roles_empty_input_does_not_raise() -> None:
    role_headers, assignments, rejected, warnings = assign_roles([], min_instances=8)

    assert role_headers == {}
    assert assignments == {}
    assert rejected == ()
    assert warnings != ()


# ---------------------------------------------------------------------------
# 14. Overrides take precedence and warn when they displace a winner.
# ---------------------------------------------------------------------------


def test_overrides_take_precedence_and_warn() -> None:
    headers = [
        _header(series_uid="uid-t1-auto", series_description="AX T1"),
        _header(series_uid="uid-t1-manual", series_description="AX LOCALIZER"),  # rejected
    ]

    role_headers, _assignments, _rejected, warnings = assign_roles(
        headers, min_instances=8, overrides={"uid-t1-manual": "t1"}
    )

    assert role_headers["t1"].series_uid == "uid-t1-manual"
    assert any("displaced" in w and "uid-t1-auto" in w for w in warnings)


# ---------------------------------------------------------------------------
# 15. Overrides reject an unknown uid or an unknown role.
# ---------------------------------------------------------------------------


def test_overrides_reject_unknown_uid_and_unknown_role() -> None:
    headers = [_header(series_uid="uid-t1", series_description="AX T1")]

    with pytest.raises(ValueError, match="unknown series_uid"):
        assign_roles(headers, min_instances=8, overrides={"does-not-exist": "t1"})

    with pytest.raises(ValueError, match="unknown role"):
        assign_roles(headers, min_instances=8, overrides={"uid-t1": "not_a_role"})


# ---------------------------------------------------------------------------
# 16. An ambiguous series is reported, not guessed.
# ---------------------------------------------------------------------------


def test_ambiguous_series_is_reported_not_guessed() -> None:
    # A contrived description carrying both a T1 token and a T2 token gives
    # two roles the exact same non-zero score -- margin 0.0, well under
    # AMBIGUITY_MARGIN, so classify_series must refuse to guess.
    header = _header(series_description="T1 T2")
    assignment = classify_series(header)

    assert assignment.role is None
    assert assignment.outcome is SeriesOutcome.AMBIGUOUS
    assert "t1" in assignment.reasons[0] and "t2" in assignment.reasons[0]
    assert assignment.score > 0.0


def _timed(description: str, te: float, tr: float, ti: float | None = None, **kw: object):
    return classify_series(
        _header(
            series_description=description,
            echo_time=te,
            repetition_time=tr,
            inversion_time=ti,
            **kw,
        )
    )


@pytest.mark.parametrize("description", ["Axial T2 tse: Processed_CaPTk", "AX T2", "T2W_TSE"])
def test_an_ordinary_t2_with_a_long_repetition_time_is_t2(description: str) -> None:
    """TE 85 / TR 5340 is a normal T2. Its timing also fits FLAIR, which once cancelled the name."""
    assignment = _timed(description, 85.0, 5340.0, scanning_sequence=("SE",))
    assert assignment.role == "t2"
    # The same timing with an inversion time, or the word itself, is still FLAIR.
    assert _timed(description, 85.0, 9000.0, 2500.0, scanning_sequence=("SE", "IR")).role == "flair"
    assert _timed("t2_Flair_axial", 141.0, 9420.0).role == "flair"
    assert _timed("NAV.t2Flair_axial", 141.0, 9420.0).role == "flair"


def test_long_timing_without_any_name_is_not_guessed() -> None:
    """It could be a T2, or a FLAIR whose inversion time was not written down."""
    assert _timed("AXIAL BRAIN", 100.0, 9000.0).outcome is SeriesOutcome.AMBIGUOUS
    assert _timed("AXIAL BRAIN", 100.0, 3000.0).role == "t2"  # too short a TR for FLAIR


@pytest.mark.parametrize(
    "kw",
    [
        {"scanning_sequence": ("EP",)},
        {"scanning_sequence": ("EP", "SE")},
        {"image_type": ("ORIGINAL", "PRIMARY", "DIFFUSION", "NONE")},
        {"image_type": ("ORIGINAL", "PRIMARY", "PERFUSION", "NONE")},
    ],
)
def test_diffusion_and_perfusion_are_refused_whatever_they_are_called(kw: dict) -> None:
    """A diffusion scan has the timing of a T2; only its sequence type gives it away."""
    assert _timed("AXIAL T2 30 DIR", 86.0, 5000.0, **kw).outcome is SeriesOutcome.REJECTED


def test_ambiguity_margin_is_a_positive_constant() -> None:
    # Sanity check on the constant itself, since several tests above rely
    # on it being strictly between the "support" weight and the "token"
    # weight.
    assert AMBIGUITY_MARGIN > 0.0


# ---------------------------------------------------------------------------
# 16b. `outcome is ASSIGNED` iff `role is not None` -- the invariant the
#      SeriesOutcome enum exists to preserve, across every path that can
#      produce a None role plus the one path that assigns a role.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "image_type"),
    [
        # Rejected outright: a localiser image type.
        ("AX LOCALIZER", ("ORIGINAL", "PRIMARY", "LOCALIZER")),
        # Ambiguous: T1 and T2 tokens score identically.
        ("T1 T2", ("ORIGINAL", "PRIMARY")),
        # No evidence at all: nothing in the rule table matches.
        ("", ("ORIGINAL", "PRIMARY")),
        # Cleanly assigned: an unambiguous T1 description.
        ("AX T1", ("ORIGINAL", "PRIMARY")),
    ],
)
def test_outcome_is_assigned_iff_role_is_not_none(
    description: str, image_type: tuple[str, ...]
) -> None:
    header = _header(series_description=description, image_type=image_type)
    assignment = classify_series(header)

    assert (assignment.outcome is SeriesOutcome.ASSIGNED) == (assignment.role is not None)


# ---------------------------------------------------------------------------
# 16c. The manifest records the outcome for every series, not just the role.
#      Mirrors test_ingest_study_writes_a_manifest below, but exercises the
#      manifest-building helper directly with synthetic RoleAssignment
#      values, so it runs even without pydicom or a real dcm2niix binary.
# ---------------------------------------------------------------------------


def test_manifest_records_the_outcome(tmp_path: Path) -> None:
    from neurovision.data.dicom_ingest import _build_manifest

    assignments = {
        "uid-assigned": RoleAssignment(
            role="t1",
            score=3.0,
            reasons=("description token(s) ['t1'] indicate T1-weighted",),
            outcome=SeriesOutcome.ASSIGNED,
        ),
        "uid-rejected": RoleAssignment(
            role=None,
            score=0.0,
            reasons=("image_type contains ['LOCALIZER']",),
            outcome=SeriesOutcome.REJECTED,
        ),
        "uid-ambiguous": RoleAssignment(
            role=None,
            score=3.0,
            reasons=("t1 vs t2; margin 0.00 < 1.5",),
            outcome=SeriesOutcome.AMBIGUOUS,
        ),
        "uid-no-evidence": RoleAssignment(
            role=None,
            score=0.0,
            reasons=("no rule matched any of ROLES",),
            outcome=SeriesOutcome.NO_EVIDENCE,
        ),
    }

    manifest = _build_manifest(
        study_dir=tmp_path / "study",
        out_dir=tmp_path / "out",
        paths={"t1": tmp_path / "out" / "t1.nii.gz"},
        missing_roles=("t1ce", "t2", "flair"),
        assignments=assignments,
        rejected=(("uid-rejected", "image_type contains ['LOCALIZER']"),),
        warnings=(),
    )

    assert manifest["series"]["uid-assigned"]["outcome"] == "assigned"
    assert manifest["series"]["uid-rejected"]["outcome"] == "rejected"
    assert manifest["series"]["uid-ambiguous"]["outcome"] == "ambiguous"
    assert manifest["series"]["uid-no-evidence"]["outcome"] == "no_evidence"
    # The outcome is serialised as its plain string value, not as `repr`
    # (which would leak "SeriesOutcome.REJECTED" into the audit trail).
    for entry in manifest["series"].values():
        assert isinstance(entry["outcome"], str)
        assert "SeriesOutcome" not in entry["outcome"]
    # `_build_manifest` was called with no `patient_age_years` argument
    # above (additivity: every existing call site keeps working), so the
    # manifest must still carry the key, just set to None.
    assert manifest["patient_age_years"] is None


# ---------------------------------------------------------------------------
# 16d. parse_patient_age: the DICOM AS value representation, nnnD|W|M|Y.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("061Y", 61.0),
        ("006M", 0.5),
        ("010W", 10 * 7 / 365.25),
        ("003D", 3 / 365.25),
        (" 045Y ", 45.0),  # surrounding whitespace tolerated
        ("000Y", 0.0),  # zero is a valid age, not malformed
        ("", None),  # empty
        (None, None),  # tag absent
        ("61", None),  # too short, not 4 chars
        ("xxxY", None),  # non-digit count
        ("061Z", None),  # unknown unit
    ],
)
def test_parse_patient_age(value: str | None, expected: float | None) -> None:
    result = parse_patient_age(value)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 16e. _resolve_patient_age: reconciling age across the series assigned to
#      each role. Pure logic -- no pydicom needed -- since it only reads
#      the already-parsed `SeriesHeader.patient_age` raw strings.
# ---------------------------------------------------------------------------


def test_resolve_patient_age_agrees_across_roles() -> None:
    from neurovision.data.dicom_ingest import _resolve_patient_age

    role_headers = {
        "t1": _header(series_uid="uid-t1", patient_age="061Y"),
        "t1ce": _header(series_uid="uid-t1ce", patient_age="061Y"),
    }

    age, warning = _resolve_patient_age(role_headers)

    assert age == pytest.approx(61.0)
    assert warning is None


def test_resolve_patient_age_conflict_returns_none_and_warns() -> None:
    from neurovision.data.dicom_ingest import _resolve_patient_age

    role_headers = {
        "t1": _header(series_uid="uid-t1", patient_age="061Y"),
        "t1ce": _header(series_uid="uid-t1ce", patient_age="045Y"),
    }

    age, warning = _resolve_patient_age(role_headers)

    assert age is None
    assert warning is not None
    assert "61" in warning and "45" in warning


def test_resolve_patient_age_absent_returns_none_without_warning() -> None:
    from neurovision.data.dicom_ingest import _resolve_patient_age

    role_headers = {
        "t1": _header(series_uid="uid-t1", patient_age=None),
        "t1ce": _header(series_uid="uid-t1ce", patient_age=""),  # malformed, not absent
    }

    age, warning = _resolve_patient_age(role_headers)

    assert age is None
    assert warning is None


# ---------------------------------------------------------------------------
# Round-trip sanity on the dataclasses (cheap, but catches an API drift).
# ---------------------------------------------------------------------------


def test_role_assignment_and_ingest_result_are_frozen_dataclasses() -> None:
    assignment = RoleAssignment(
        role="t1", score=3.0, reasons=("x",), outcome=SeriesOutcome.ASSIGNED
    )
    with pytest.raises(AttributeError):
        assignment.role = "t2"  # type: ignore[misc]

    # Existing construction, with no `patient_age_years` argument, must
    # keep working unchanged -- additivity is the whole point of giving it
    # a default.
    result = IngestResult(
        paths={},
        assignments={},
        missing_roles=ROLES,
        rejected=(),
        warnings=(),
    )
    with pytest.raises(AttributeError):
        result.missing_roles = ()  # type: ignore[misc]
    assert result.patient_age_years is None


# ---------------------------------------------------------------------------
# I/O layer -- each test below starts with its own `pytest.importorskip`, so
# ONLY these tests skip in `.venv` (no pydicom) while every pure-logic test
# above still runs. A module-level `importorskip` would skip the whole file,
# which is exactly the "guarded test that skips everywhere" CLAUDE.md warns
# against -- it would also (wrongly) skip every test above this point.
# ---------------------------------------------------------------------------


# A fixed StudyInstanceUID shared by every synthetic file this module
# writes -- realistic enough (one study, several series) without needing
# every test to plumb a study UID through.
_SYNTHETIC_STUDY_UID = "1.2.840.99999.1"


def _write_synthetic_dicom(
    path: Path,
    *,
    series_uid: str,
    series_number: int,
    series_description: str,
    echo_time: float | None = None,
    repetition_time: float | None = None,
    patient_age: str | None = None,
    instance_number: int = 1,
    patient_id: str | None = None,
    study_date: str | None = None,
) -> None:
    """Write a minimal DICOM file that `pydicom` AND `dcm2niix` both accept.

    `dcm2niix` (unlike a bare `pydicom.dcmread`) refuses a file that has no
    pixel data or image geometry -- "No valid DICOM images were found" --
    so this needs a real, if tiny, image: a 4x4 uint16 slice, MR modality,
    and enough geometry (position/orientation/spacing) for dcm2niix to
    stack multiple instances into one volume.
    """
    import numpy as np
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = generate_uid()
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.StudyInstanceUID = _SYNTHETIC_STUDY_UID
    ds.SeriesInstanceUID = series_uid
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SeriesNumber = series_number
    ds.InstanceNumber = instance_number
    ds.SeriesDescription = series_description
    ds.Modality = "MR"
    if echo_time is not None:
        ds.EchoTime = echo_time
    if repetition_time is not None:
        ds.RepetitionTime = repetition_time
    if patient_age is not None:
        ds.PatientAge = patient_age
    if patient_id is not None:
        ds.PatientID = patient_id
    if study_date is not None:
        ds.StudyDate = study_date

    # Minimal image geometry: a 4x4 single-slice image, one per instance,
    # stacked along Z by InstanceNumber.
    ds.Rows = 4
    ds.Columns = 4
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelSpacing = [1.0, 1.0]
    ds.SliceThickness = 1.0
    ds.ImagePositionPatient = [0.0, 0.0, float(instance_number)]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    pixels = np.full((4, 4), fill_value=instance_number, dtype=np.uint16)
    ds.PixelData = pixels.tobytes()

    # Transfer syntax already comes from file_meta above; setting the two
    # legacy is_little_endian/is_implicit_VR attributes as well is
    # deprecated in recent pydicom and unneeded.
    ds.save_as(str(path), enforce_file_format=True)


# ---------------------------------------------------------------------------
# 17. read_series_headers groups instances by SeriesInstanceUID.
# ---------------------------------------------------------------------------


def test_read_series_headers_groups_by_series_uid(tmp_path: Path) -> None:
    pytest.importorskip("pydicom")
    from neurovision.data.dicom_ingest import read_series_headers

    t1_uid = "1.2.3.1"
    t2_uid = "1.2.3.2"

    for i in range(3):
        _write_synthetic_dicom(
            tmp_path / f"t1_{i:03d}.dcm",
            series_uid=t1_uid,
            series_number=1,
            series_description="AX T1",
            echo_time=8.0,
            repetition_time=500.0,
            patient_age="061Y",
            instance_number=i + 1,
        )
    for i in range(5):
        _write_synthetic_dicom(
            tmp_path / f"t2_{i:03d}.dcm",
            series_uid=t2_uid,
            series_number=2,
            series_description="AX T2",
            echo_time=100.0,
            repetition_time=3000.0,
            instance_number=i + 1,
        )

    headers = read_series_headers(tmp_path)
    headers_by_uid = {h.series_uid: h for h in headers}

    assert set(headers_by_uid) == {t1_uid, t2_uid}
    assert headers_by_uid[t1_uid].n_instances == 3
    assert headers_by_uid[t2_uid].n_instances == 5
    assert headers_by_uid[t1_uid].series_description == "AX T1"
    assert headers_by_uid[t1_uid].echo_time == pytest.approx(8.0)
    # PatientAge is read as the raw AS string; parsing to years is
    # `parse_patient_age`'s job, not this function's.
    assert headers_by_uid[t1_uid].patient_age == "061Y"
    # Absent tag -> None, never an empty string.
    assert headers_by_uid[t2_uid].patient_age is None


# ---------------------------------------------------------------------------
# 17b. The full pre-conversion pipeline (headers -> roles -> age) surfaces a
#      conflicting age as a warning, without needing a real dcm2niix binary.
# ---------------------------------------------------------------------------


def test_read_headers_to_resolved_age_conflict(tmp_path: Path) -> None:
    pytest.importorskip("pydicom")
    from neurovision.data.dicom_ingest import _resolve_patient_age, read_series_headers

    t1_uid = "1.2.3.20"
    t1ce_uid = "1.2.3.21"

    _write_synthetic_dicom(
        tmp_path / "t1_000.dcm",
        series_uid=t1_uid,
        series_number=1,
        series_description="AX T1",
        echo_time=8.0,
        repetition_time=500.0,
        patient_age="061Y",
    )
    _write_synthetic_dicom(
        tmp_path / "t1ce_000.dcm",
        series_uid=t1ce_uid,
        series_number=2,
        series_description="AX T1 POST GD",
        patient_age="045Y",
    )

    headers = read_series_headers(tmp_path)
    role_headers, _assignments, _rejected, _warnings = assign_roles(headers, min_instances=1)

    age, warning = _resolve_patient_age(role_headers)

    assert age is None
    assert warning is not None
    assert "61" in warning and "45" in warning


# ---------------------------------------------------------------------------
# 18. resolve_dcm2niix raises an actionable error when the binary is absent.
#     Does not need pydicom, but lives here since it is the I/O layer.
# ---------------------------------------------------------------------------


def test_resolve_dcm2niix_raises_when_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name, path=None: None)

    with pytest.raises(FileNotFoundError, match="requirements-clinical.txt"):
        resolve_dcm2niix(None)


# ---------------------------------------------------------------------------
# 19. ingest_study writes a manifest. Needs the real dcm2niix binary, so it
#     is additionally skipped when that binary is not resolvable on PATH.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("dcm2niix") is None, reason="dcm2niix binary not on PATH")
def test_ingest_study_writes_a_manifest(tmp_path: Path) -> None:
    pytest.importorskip("pydicom")
    from types import SimpleNamespace

    study_dir = tmp_path / "study"
    study_dir.mkdir()
    out_dir = tmp_path / "out"

    t1_uid = "1.2.3.10"
    for i in range(10):
        _write_synthetic_dicom(
            study_dir / f"t1_{i:03d}.dcm",
            series_uid=t1_uid,
            series_number=1,
            series_description="AX T1",
            echo_time=8.0,
            repetition_time=500.0,
            patient_age="061Y",
            instance_number=i + 1,
        )

    # `ingest_study` only ever reads attributes off `cfg`, so a plain
    # SimpleNamespace stands in for a real Hydra `DictConfig` here without
    # needing omegaconf installed in `.venv-clinical`.
    ingest_cfg = SimpleNamespace(dcm2niix_path=None, min_instances=8, role_overrides={})
    cfg = SimpleNamespace(clinical=SimpleNamespace(ingest=ingest_cfg))

    result = ingest_study(cfg, study_dir, out_dir)

    assert "t1" in result.paths
    assert result.paths["t1"].is_file()
    # Consistent (here, single-series) age surfaces on the result...
    assert result.patient_age_years == pytest.approx(61.0)
    manifest_path = out_dir / "ingest_manifest.json"
    assert manifest_path.is_file()

    import json

    manifest = json.loads(manifest_path.read_text())
    assert manifest["roles_written"]["t1"] == str(result.paths["t1"])
    assert t1_uid in manifest["series"]
    assert manifest["series"][t1_uid]["role"] == "t1"
    assert manifest["series"][t1_uid]["outcome"] == "assigned"
    assert set(manifest["missing_roles"]) == {"t1ce", "t2", "flair"}
    # ...and on the manifest written to disk.
    assert manifest["patient_age_years"] == pytest.approx(61.0)


# ---------------------------------------------------------------------------
# 20. resolve_dcm2niix also looks beside the running interpreter.
# ---------------------------------------------------------------------------


def _fake_binary(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / "dcm2niix"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    return binary


def test_resolve_dcm2niix_finds_binary_beside_interpreter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = _fake_binary(tmp_path / "venv_bin")
    python = tmp_path / "venv_bin" / "python"
    python.write_text("")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", str(python))

    assert resolve_dcm2niix(None) == binary


def test_resolve_dcm2niix_path_hit_wins_over_interpreter_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    on_path = _fake_binary(tmp_path / "on_path")
    _fake_binary(tmp_path / "venv_bin")
    python = tmp_path / "venv_bin" / "python"
    python.write_text("")
    monkeypatch.setenv("PATH", str(tmp_path / "on_path"))
    monkeypatch.setattr(sys, "executable", str(python))

    assert resolve_dcm2niix(None) == on_path


def test_resolve_dcm2niix_error_names_both_places(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "empty" / "python"))

    with pytest.raises(FileNotFoundError, match="PATH") as excinfo:
        resolve_dcm2niix(None)
    assert str(tmp_path / "empty") in str(excinfo.value)


def test_resolve_dcm2niix_uses_symlink_own_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    real_python = base / "python3"
    real_python.write_text("")
    binary = _fake_binary(tmp_path / "venv_bin")
    link = tmp_path / "venv_bin" / "python"
    link.symlink_to(real_python)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", str(link))

    assert resolve_dcm2niix(None) == binary


# ---------------------------------------------------------------------------
# 21. Whole-token post-contrast names are recognised as t1ce.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "description",
    ["t1wce", "t1c", "t1wc", "t1gd", "t1wgd", "t1post", "T1wCE", "AX T1wCE"],
)
def test_single_token_contrast_names_classify_as_t1ce(description: str) -> None:
    result = classify_series(_header(series_description=description))

    assert result.role == "t1ce"
    assert any("names the role directly" in r for r in result.reasons)


@pytest.mark.parametrize(
    ("description", "role"),
    [("T1w", "t1"), ("T2w", "t2"), ("FLAIR", "flair"), ("T1", "t1")],
)
def test_plain_names_are_not_swallowed_by_t1ce_tokens(description: str, role: str) -> None:
    assert classify_series(_header(series_description=description)).role == role


def test_t1wce_study_assigns_all_four_roles() -> None:
    headers = [
        _header(series_uid="u-flair", series_description="FLAIR"),
        _header(series_uid="u-t1", series_description="T1w"),
        _header(series_uid="u-t1ce", series_description="T1wCE"),
        _header(series_uid="u-t2", series_description="T2w"),
    ]

    role_headers, _, rejected, _ = assign_roles(headers, min_instances=8)

    assert {r: h.series_uid for r, h in role_headers.items()} == {
        "t1": "u-t1",
        "t1ce": "u-t1ce",
        "t2": "u-t2",
        "flair": "u-flair",
    }
    assert rejected == ()


# ---------------------------------------------------------------------------
# One patient, one examination
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("20260110", "2026-01-10"),
        (" 20240229 ", "2024-02-29"),
        ("20260229", None),  # not a leap year
        ("2026011", None),
        ("2026.01.10", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_study_date(value: str | None, expected: str | None) -> None:
    assert parse_study_date(value) == expected


def _four_roles(**per_role: dict) -> dict[str, SeriesHeader]:
    """One header per role, each with the same identity unless a role overrides it."""
    base = {"patient_id": "A123", "study_uid": "9.1", "study_date": "2026-01-10"}
    return {
        role: _header(series_uid=f"1.{role}", **(base | per_role.get(role, {}))) for role in ROLES
    }


def test_identity_of_one_examination() -> None:
    identity = resolve_study_identity(_four_roles())
    assert (identity.patient_id, identity.study_uid, identity.study_date) == (
        "A123",
        "9.1",
        "2026-01-10",
    )
    assert identity.conflict is None
    assert identity.warnings == ()


def test_identity_two_days_is_a_conflict() -> None:
    later = {"study_date": "2026-03-02", "study_uid": "9.2"}
    identity = resolve_study_identity(_four_roles(flair=later, t1ce=later))
    assert identity.conflict == (
        "The sequences in this .zip come from different days (2026-01-10: T1, T2; "
        "2026-03-02: FLAIR, T1CE). Upload one examination at a time."
    )
    assert (identity.patient_id, identity.study_uid, identity.study_date) == (None, None, None)


def test_identity_two_patients_is_a_conflict_naming_the_ids() -> None:
    identity = resolve_study_identity(_four_roles(flair={"patient_id": "B456"}))
    assert identity.conflict is not None
    assert "different patients (ID A123: T1, T1CE, T2; ID B456: FLAIR)" in identity.conflict
    assert identity.patient_id is None


def test_identity_patient_ids_are_case_sensitive_but_ignore_blanks_around() -> None:
    assert resolve_study_identity(_four_roles(t1={"patient_id": " A123 "})).conflict is None
    assert resolve_study_identity(_four_roles(t1={"patient_id": "a123"})).conflict is not None


def test_identity_a_second_examination_that_lost_is_still_a_conflict() -> None:
    same = _header(series_uid="2.1", patient_id="A123", study_uid="9.1", study_date="2026-01-10")
    follow_up = _header(
        series_uid="2.2", patient_id="A123", study_uid="9.2", study_date="2026-03-02"
    )
    stranger = _header(series_uid="2.3", patient_id="B456", study_uid="9.3", study_date=None)
    unnamed = _header(series_uid="2.4", patient_id=" ", study_uid="9.4", study_date=None)

    assert resolve_study_identity(_four_roles(), [same, unnamed]).conflict is None
    two_days = resolve_study_identity(_four_roles(), [same, follow_up])
    assert two_days.conflict == (
        "This .zip holds more than one examination (2026-01-10, 2026-03-02). "
        "Upload one examination at a time."
    )
    assert two_days.study_date is None
    two_patients = resolve_study_identity(_four_roles(), [follow_up, stranger])
    assert "more than one patient (ID A123, B456)" in str(two_patients.conflict)


def test_identity_two_study_numbers_on_one_day_only_warns() -> None:
    identity = resolve_study_identity(_four_roles(t2={"study_uid": "9.2"}))
    assert identity.conflict is None
    assert identity.study_uid is None
    assert identity.study_date == "2026-01-10"
    assert len(identity.warnings) == 1
    assert "more than one study number" in identity.warnings[0]


def test_identity_missing_values_warn_and_name_the_roles() -> None:
    blank = {"patient_id": None, "study_date": None}
    identity = resolve_study_identity(_four_roles(t2=blank, flair=blank))
    assert identity.conflict is None
    assert identity.patient_id == "A123"
    assert any("patient ID was found for FLAIR, T2" in w for w in identity.warnings)
    assert any("scan date was found for FLAIR, T2" in w for w in identity.warnings)


def test_identity_with_nothing_recorded_is_silent() -> None:
    nothing = {"patient_id": None, "study_uid": None, "study_date": None}
    identity = resolve_study_identity(_four_roles(**{role: nothing for role in ROLES}))
    assert identity.conflict is None
    assert identity.warnings == ()


def test_identity_ignores_series_that_won_no_role() -> None:
    headers = [
        _header(series_uid="1", series_description="AX T1", patient_id="A123"),
        _header(series_uid="2", series_description="LOCALIZER", patient_id="B456"),
    ]
    role_headers, *_ = assign_roles(headers, min_instances=1)
    assert resolve_study_identity(role_headers).conflict is None


def _ingest_with_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headers: list[SeriesHeader]
) -> tuple[IngestResult, list[str]]:
    """Runs `ingest_study` with the DICOM reading and conversion faked."""
    converted: list[str] = []

    def _convert(study_dir, header, out_path, dcm2niix):
        converted.append(header.series_uid)
        return out_path

    monkeypatch.setattr(dicom_ingest, "resolve_dcm2niix", lambda path: Path("dcm2niix"))
    monkeypatch.setattr(dicom_ingest, "read_series_headers", lambda study_dir: headers)
    monkeypatch.setattr(dicom_ingest, "convert_series", _convert)
    ingest_cfg = SimpleNamespace(dcm2niix_path=None, min_instances=1, role_overrides={})
    cfg = SimpleNamespace(clinical=SimpleNamespace(ingest=ingest_cfg))
    return ingest_study(cfg, tmp_path, tmp_path / "out"), converted


@pytest.mark.parametrize(("second_id", "n_converted"), [("B456", 0), ("A123", 2)])
def test_ingest_study_converts_nothing_on_a_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_id: str, n_converted: int
) -> None:
    headers = [
        _header(series_uid="1", series_description="AX T1", patient_id="A123"),
        _header(series_uid="2", series_description="AX FLAIR", patient_id=second_id),
    ]
    result, converted = _ingest_with_headers(tmp_path, monkeypatch, headers)

    assert len(converted) == n_converted
    assert len(result.paths) == n_converted
    manifest = json.loads((tmp_path / "out" / "ingest_manifest.json").read_text())
    assert manifest["identity"] == result.identity.to_dict()
    assert (manifest["identity"]["conflict"] is None) == bool(n_converted)


def test_ingest_study_adds_identity_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = [
        _header(series_uid="1", series_description="AX T1", patient_id="A123"),
        _header(series_uid="2", series_description="AX FLAIR"),
    ]
    result, _ = _ingest_with_headers(tmp_path, monkeypatch, headers)
    assert result.identity.warnings[0] in result.warnings


def test_read_series_headers_reads_identity_tags(tmp_path: Path) -> None:
    pytest.importorskip("pydicom")
    from neurovision.data.dicom_ingest import read_series_headers

    _write_synthetic_dicom(
        tmp_path / "a.dcm",
        series_uid="1.2.3.1",
        series_number=1,
        series_description="AX T1",
        patient_id=" A123 ",
        study_date="20260110",
    )
    _write_synthetic_dicom(
        tmp_path / "b.dcm",
        series_uid="1.2.3.2",
        series_number=2,
        series_description="AX T2",
        patient_id="  ",
        study_date="20260230",  # no such day
    )
    first, second = read_series_headers(tmp_path)

    assert (first.patient_id, first.study_date) == ("A123", "2026-01-10")
    assert first.study_uid == _SYNTHETIC_STUDY_UID
    assert (second.patient_id, second.study_date) == (None, None)


# ---------------------------------------------------------------------------
# Real pydicom values: multi-valued fields, enhanced files, name collisions
# ---------------------------------------------------------------------------


def test_multi_valued_fields_are_split() -> None:
    pytest.importorskip("pydicom")
    from pydicom.multival import MultiValue

    from neurovision.data.dicom_ingest import _as_str_tuple

    # Regression: MultiValue is neither a list nor a tuple, and once came back as one string.
    assert _as_str_tuple(MultiValue(str, ["SE", "IR"])) == ("SE", "IR")
    assert _as_str_tuple("SE") == ("SE",)
    assert _as_str_tuple(None) == ()


def test_resaved_series_are_not_rejected_for_being_derived() -> None:
    header = _header(series_description="FLAIR ax", image_type=("DERIVED", "SECONDARY"))
    assert classify_series(header).role == "flair"


@pytest.mark.parametrize("value", ["PROJECTION IMAGE", "SUBTRACTION", "ADC", "T1 MAP"])
def test_computed_images_are_rejected(value: str) -> None:
    header = _header(series_description="T1 ax", image_type=("DERIVED", "PRIMARY", value))
    assert classify_series(header).outcome is SeriesOutcome.REJECTED


def test_an_original_beats_a_longer_reformat_of_it() -> None:
    original = _header(
        series_uid="o", series_description="FLAIR ax", image_type=("ORIGINAL",), n_instances=30
    )
    reformat = _header(
        series_uid="r", series_description="FLAIR ax", image_type=("DERIVED",), n_instances=90
    )
    chosen, *_ = assign_roles([reformat, original], min_instances=8)
    assert chosen["flair"].series_uid == "o"


def _write_dicom(path: Path, **fields: object) -> None:
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    dataset = Dataset()
    dataset.file_meta = FileMetaDataset()
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4.1"
    dataset.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    for name, value in fields.items():
        setattr(dataset, name, value)
    dataset.save_as(path, enforce_file_format=True)


def _group(**fields: object):
    from pydicom.dataset import Dataset

    out = Dataset()
    for name, value in fields.items():
        setattr(out, name, value)
    return out


def test_enhanced_file_is_read_like_a_series(tmp_path: Path) -> None:
    pytest.importorskip("pydicom")
    shared = _group(
        MRTimingAndRelatedParametersSequence=[_group(RepetitionTime=9000.0)],
        MRModifierSequence=[_group(InversionRecovery="YES", InversionTimes=[2500.0])],
    )
    frame = _group(MREchoSequence=[_group(EffectiveEchoTime=120.0)])
    _write_dicom(
        tmp_path / "one_file.dcm",
        SeriesInstanceUID="1.2",
        SeriesDescription="axial brain",
        NumberOfFrames=60,
        EchoPulseSequence="SPIN",
        PulseSequenceName="T2TSE",
        ContrastBolusAgentSequence=[_group(CodeMeaning="Gadobutrol")],
        SharedFunctionalGroupsSequence=[shared],
        PerFrameFunctionalGroupsSequence=[frame, frame],
    )
    (header,) = read_series_headers(tmp_path)
    assert header.n_instances == 60
    assert (header.echo_time, header.repetition_time, header.inversion_time) == (120, 9000, 2500)
    assert header.scanning_sequence == ("SE", "IR")
    assert (header.sequence_name, header.contrast_agent) == ("T2TSE", "Gadobutrol")


def test_converted_enhanced_file_keeps_its_timing(tmp_path: Path) -> None:
    pytest.importorskip("pydicom")
    unassigned = _group(EchoTime=12.0, RepetitionTime=500.0, ScanningSequence="SE")
    _write_dicom(
        tmp_path / "converted.dcm",
        SeriesInstanceUID="1.3",
        NumberOfFrames=24,
        SharedFunctionalGroupsSequence=[
            _group(UnassignedSharedConvertedAttributesSequence=[unassigned])
        ],
    )
    (header,) = read_series_headers(tmp_path)
    assert (header.echo_time, header.repetition_time, header.inversion_time) == (12, 500, None)
    assert header.scanning_sequence == ("SE",) and header.contrast_agent == ""


def test_same_file_name_in_two_folders_loses_no_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pydicom")
    for folder in ("a", "b"):
        (tmp_path / "study" / folder).mkdir(parents=True)
        _write_dicom(tmp_path / "study" / folder / "IM0001", SeriesInstanceUID="1.4")
    seen: list[int] = []

    def _fake_dcm2niix(cmd: list[str], **_: object) -> None:
        seen.append(len(list(Path(cmd[-1]).iterdir())))
        out = Path(cmd[cmd.index("-o") + 1])
        nib.save(nib.Nifti1Image(np.zeros((2, 2, 2)), np.eye(4)), str(out / "series.nii.gz"))

    monkeypatch.setattr("neurovision.data.dicom_ingest.subprocess.run", _fake_dcm2niix)
    header = _header(series_uid="1.4")
    convert_series(tmp_path / "study", header, tmp_path / "out.nii.gz", Path("dcm2niix"))
    assert seen == [2]
