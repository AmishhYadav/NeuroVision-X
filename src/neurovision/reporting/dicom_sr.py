"""Writes a case's tumour volumes as a DICOM Structured Report (TID 1500, "Measurement Report").

So a hospital's picture system can store the numbers next to the images. The numbers come from
the report's `clinical` block and nowhere else, so the two cannot disagree. DICOM has fields for
the upper and lower uncertainty of a measurement: they are filled when the tool prints a range,
and the object says so in words when it prints none.

This is a research tool. The object is always written UNVERIFIED and PRELIMINARY, with no human
observer, and only for a study the gate let through.

Same split as `dicom_seg`: everything up to `write_measurement_report` needs no DICOM library and
is tested in the main `.venv`; `highdicom` and `pydicom` exist only in `.venv-clinical` and are
imported inside the functions that need them.

Codes: standard ones (SCT, DCM, LN, UCUM) where pydicom's dictionaries have the concept, otherwise
the private scheme "99NVX", as `dicom_seg` does. The regions are private: whole tumour and tumour
core are unions of several tissue types, and "Neoplasm" on the enhancing part alone would let a
program that reads only codes take its volume for the volume of the tumour.
"""

from __future__ import annotations

import logging
import math
import numbers
import os
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neurovision.reporting.clinical_block import REPORT_REGIONS, _share_in_words
from neurovision.reporting.dicom_seg import (
    PRIMARY_MODEL,
    SEGMENT_DEFINITIONS,
    _with_expected_fields,
    model_name_for,
    revision_text,
    series_description_for,
)
from neurovision.utils.io import ensure_dir

__all__ = [
    "VolumeRow",
    "measurement_rows",
    "written_values",
    "row_evaluations",
    "finding_type_code",
    "algorithm_version",
    "write_measurement_report",
]

logger = logging.getLogger(__name__)

# (code value, coding scheme designator, code meaning)
CodeTriple = tuple[str, str, str]

_PRIVATE = "99NVX"
# DICOM's Long String (LO): code meanings and SeriesDescription.
_MAX_LO_CHARS = 64
_MM3_PER_CM3 = 1000.0
_DECIMALS = 3  # of a cm3, so 1 mm3

_CAVITY = "cavity"
_ROW_LABELS: dict[str, str] = {
    "WT": "Whole tumour (WT)",
    "TC": "Tumour core (TC)",
    "ET": "Enhancing tumour (ET)",
    _CAVITY: "Resection cavity (not tumour)",
}

_FINDING_CATEGORY: CodeTriple = SEGMENT_DEFINITIONS[2].category_code  # the segmentation's own
_FINDING_TYPES: dict[str, CodeTriple] = {
    "WT": ("WT", _PRIVATE, "Whole tumour, including oedema"),
    "TC": ("TC", _PRIVATE, "Tumour core"),
    "ET": ("ET", _PRIVATE, "Enhancing tumour"),
    _CAVITY: ("CAVITY", _PRIVATE, _ROW_LABELS[_CAVITY]),
}

_VERDICT_NAME: CodeTriple = ("QCHECK", _PRIVATE, "Automatic quality check")
# A refused study has no report to export, so there are only these two.
_VERDICT_VALUES: dict[str, CodeTriple] = {
    "proceed": ("QC-PASS", _PRIVATE, "Passed"),
    "proceed_with_caution": ("QC-CAUTION", _PRIVATE, "Passed with caution, check by eye"),
}
# The model that predicts a mask's quality was trained on the primary model's masks. A mask of the
# after-treatment model is never judged, and "passed" would say that it was.
_NOT_JUDGED: CodeTriple = ("QC-NONE", _PRIVATE, "No automatic check of this mask, check by eye")
_NO_RANGE: tuple[CodeTriple, CodeTriple] = (
    ("VOLRANGE", _PRIVATE, "Volume error range"),
    ("RANGE-NONE", _PRIVATE, "No error range is given for this volume"),
)


@dataclass(frozen=True)
class VolumeRow:
    """One measured volume.

    Attributes:
        key: `"WT"`, `"TC"`, `"ET"` or `"cavity"`.
        label: Readable name.
        volume_cm3: The volume, in cm3, not rounded.
        lower_cm3: Lower end of the range, in cm3, or `None` if there is no range.
        upper_cm3: Upper end of the range, in cm3, or `None` if there is no range.
    """

    key: str
    label: str
    volume_cm3: float
    lower_cm3: float | None = None
    upper_cm3: float | None = None


def _cm3(value_mm3: object, name: str) -> float:
    """A volume in cm3, or `ValueError` if it is not a finite number of at least 0."""
    if isinstance(value_mm3, bool) or not isinstance(value_mm3, numbers.Real):
        raise ValueError(f"measurement_rows: the {name} volume is not a number.")
    if not math.isfinite(value_mm3) or value_mm3 < 0:
        raise ValueError(f"measurement_rows: the {name} volume is negative or not finite.")
    return float(value_mm3) / _MM3_PER_CM3


def measurement_rows(clinical_block: Mapping[str, Any]) -> list[VolumeRow]:
    """The volumes of a report's `clinical` block, as rows to write.

    Args:
        clinical_block: `clinical_block.build_clinical_block`'s output, as stored in the report.

    Returns:
        WT, TC, ET in that order, then the resection cavity if the model outlines one. The
        cavity never has a range.

    Raises:
        ValueError: If a value is not a finite number of at least 0, or a range does not have two
            ends or does not contain its volume.
        KeyError: If the block has no volumes for a region.
    """
    volumes = clinical_block["volumes"]
    rows: list[VolumeRow] = []
    for region in REPORT_REGIONS:
        entry = volumes["regions"][region]
        volume = _cm3(entry["mm3"], region)
        limits = entry["range_mm3"]
        if limits is None:
            rows.append(VolumeRow(region, _ROW_LABELS[region], volume))
            continue
        if len(limits) != 2:
            raise ValueError(f"measurement_rows: the {region} range does not have two ends.")
        lower, upper = (_cm3(limit, f"{region} range") for limit in limits)
        if not lower <= volume <= upper:
            raise ValueError(f"measurement_rows: the {region} range does not contain its volume.")
        rows.append(VolumeRow(region, _ROW_LABELS[region], volume, lower, upper))

    cavity = volumes.get("cavity_mm3")
    if cavity is not None:
        rows.append(VolumeRow(_CAVITY, _ROW_LABELS[_CAVITY], _cm3(cavity, _CAVITY)))
    return rows


def written_values(row: VolumeRow) -> tuple[float, float | None, float | None]:
    """The three numbers written for a row, in cm3, to 3 decimals.

    DICOM stores a range as distances from the value. The ends are rounded first and subtracted
    second: rounding keeps their order, so a distance can never come out negative.

    Args:
        row: A row of `measurement_rows`.

    Returns:
        `(value, upper uncertainty, lower uncertainty)`; the last two are `None` without a range.
    """
    value = round(row.volume_cm3, _DECIMALS)
    if row.lower_cm3 is None or row.upper_cm3 is None:
        return value, None, None
    upper = round(round(row.upper_cm3, _DECIMALS) - value, _DECIMALS)
    lower = round(value - round(row.lower_cm3, _DECIMALS), _DECIMALS)
    return value, upper, lower


def finding_type_code(key: str) -> CodeTriple:
    """The finding type of a row.

    Args:
        key: `VolumeRow.key`.

    Returns:
        `(value, designator, meaning)`.
    """
    return _FINDING_TYPES[key]


def _range_codes(level: float) -> tuple[CodeTriple, CodeTriple]:
    """What the two uncertainty numbers mean; DICOM's own fields do not carry the level.

    One sentence, split over the name and the value because each is limited to 64 characters.
    """
    percent = f"{level * 100:g}"
    return (
        ("VOLRANGE", _PRIVATE, f"{percent}% range: holds the expert volume"),
        (
            f"RANGE-{percent}",
            _PRIVATE,
            f"In {_share_in_words(level)} patients like those used to set it",
        ),
    )


def _verdict_code(verdict: str, model: str) -> CodeTriple:
    """The gate's verdict as a code, or "no check" for a model the gate cannot judge."""
    if verdict not in _VERDICT_VALUES:
        raise ValueError(f"No measurement report is written for verdict {verdict!r}.")
    return _VERDICT_VALUES[verdict] if model == PRIMARY_MODEL else _NOT_JUDGED


def row_evaluations(
    row: VolumeRow, level: float | None, verdict: str, model: str = PRIMARY_MODEL
) -> list[tuple[CodeTriple, CodeTriple]]:
    """The qualitative evaluations of one row: what its range is, and the gate's verdict.

    Args:
        row: A row of `measurement_rows`.
        level: The share of patients the range was set to cover, e.g. `0.9`. Read only for a row
            with a range.
        verdict: The gate's verdict.
        model: The model that drew the mask.

    Returns:
        `(name, value)` code pairs.

    Raises:
        ValueError: If the verdict is not one that may be written, a row with a range has no
            level between 0 and 1, or a code is longer than DICOM allows.
    """
    verdict_value = _verdict_code(verdict, model)
    if row.lower_cm3 is None:
        range_pair = _NO_RANGE
    else:
        if level is None or not 0.0 < level < 1.0:
            raise ValueError("A volume has a range but the block gives no usable level for it.")
        range_pair = _range_codes(float(level))
    pairs = [range_pair, (_VERDICT_NAME, verdict_value)]
    for code in (code for pair in pairs for code in pair):
        if len(code[2]) > _MAX_LO_CHARS:
            raise ValueError(f"A code meaning is over {_MAX_LO_CHARS} characters: {code[2]!r}.")
    return pairs


def algorithm_version(software: Mapping[str, Any]) -> str:
    """Code revision and the start of the weights' hash, from the block's `software` part.

    Args:
        software: `clinical_block["software"]`.

    Returns:
        E.g. `"0123456789ab-modified, weights 5915e58080b7"`; "unknown" where not known.
    """
    revision = revision_text(software.get("code_revision"), software.get("code_modified"))
    checkpoint = software.get("checkpoint_sha256")
    return (
        f"{revision or 'unknown code revision'}, "
        f"weights {str(checkpoint)[:12] if checkpoint else 'unknown'}"
    )


def _ascii(text: object) -> str:
    """The text in ASCII on one line: the object may inherit a narrow character set."""
    folded = unicodedata.normalize("NFKD", " ".join(str(text).split()))
    return folded.encode("ascii", "replace").decode("ascii")


def _document_comments(
    clinical_block: Mapping[str, Any],
    rows: Sequence[VolumeRow],
    disclaimer: str,
    has_segmentation: bool,
) -> list[str]:
    """The free-text remarks a reader needs beside the numbers, disclaimer first."""
    gate = clinical_block["gate"]
    volumes = clinical_block["volumes"]
    comments = [disclaimer]
    verdict_value = _verdict_code(gate["decision"], str(clinical_block["software"]["model"]))
    comments.append(f"Automatic quality check: {verdict_value[2]}.")
    comments += [f"Note from the automatic checks: {r['message']}" for r in gate["reasons"]]
    description = volumes["range"]
    if description is None:
        comments.append(
            f"No error range is given for these volumes. {volumes['no_range_reason'] or ''}"
        )
    else:
        comments.append(f"{description['statement']} {description['caveat']}")
    if volumes.get("note"):  # absent in reports written before it existed
        comments.append(volumes["note"])
    if any(row.key != _CAVITY and written_values(row)[0] == 0 for row in rows):
        comments.append(
            "A volume of 0 means that the model outlined nothing. It does not show that "
            "nothing is there."
        )
    if has_segmentation:
        comments.append(
            "These volumes were measured on the model's own voxel grid, as in the report. "
            "Volumes computed from the segmentation object can differ slightly."
        )
    return [_ascii(comment) for comment in comments]


# ---------------------------------------------------------------------------
# .venv-clinical only from here: highdicom and pydicom are imported inside.
# ---------------------------------------------------------------------------


def _measurement(value: float, upper: float | None, lower: float | None) -> Any:
    """A Volume measurement in cm3, with its uncertainty when there is one."""
    import highdicom as hd
    from pydicom.sr.codedict import codes

    properties = None
    if upper is not None:
        properties = hd.sr.MeasurementProperties(
            upper_measurement_uncertainty=upper, lower_measurement_uncertainty=lower
        )
    measurement = hd.sr.Measurement(
        name=codes.SCT.Volume,
        value=value,
        unit=codes.UCUM.CubicCentimeter,
        properties=properties,
    )
    # highdicom labels the two uncertainties "no units", which a reader could take for a
    # fraction. They are cm3, like the value.
    uncertainty_codes = {
        codes.SCT.RangeOfUpperMeasurementUncertainty.value,
        codes.SCT.RangeOfLowerMeasurementUncertainty.value,
    }
    for item in getattr(measurement[0], "ContentSequence", []):
        if item.ConceptNameCodeSequence[0].CodeValue in uncertainty_codes:
            item.MeasuredValueSequence[0].MeasurementUnitsCodeSequence = [
                hd.sr.CodedConcept.from_code(codes.UCUM.CubicCentimeter)
            ]
    return measurement


def write_measurement_report(
    cfg: Any,
    clinical_block: Mapping[str, Any],
    source_datasets: Sequence[Any],
    out_path: Path,
    seg_path: Path | None = None,
) -> Path:
    """Writes the block's volumes as a DICOM Comprehensive 3D SR, or raises and writes nothing.

    Args:
        cfg: The root config (or anything with `cfg.clinical.dicom_sr` and
            `cfg.clinical.dicom_seg`; the device names and the disclaimer are the latter's).
        clinical_block: The report's `clinical` block.
        source_datasets: Headers of the source series the segmentation refers to; one multi-frame
            dataset is also accepted. They give the patient and study, and are named as the
            images the measurements belong to.
        out_path: Destination `.dcm` path; its folder is created if missing. Replaced atomically.
        seg_path: The written DICOM segmentation. Added to the evidence if the file exists.

    Returns:
        `out_path`.

    Raises:
        ValueError: If the gate's verdict is not "proceed" or "proceed_with_caution", there are no
            source datasets, the series description is over 64 characters, or the block's
            volumes are unusable (see `measurement_rows`).
    """
    sr_cfg = cfg.clinical.dicom_sr
    device_cfg = cfg.clinical.dicom_seg
    verdict = clinical_block["gate"]["decision"]
    if verdict not in _VERDICT_VALUES:
        raise ValueError(f"No measurement report is written for verdict {verdict!r}.")
    if not source_datasets:
        raise ValueError("write_measurement_report: source_datasets is empty.")
    series_description = series_description_for(sr_cfg, verdict)
    if len(series_description) > _MAX_LO_CHARS:
        raise ValueError(
            "write_measurement_report: cfg.clinical.dicom_sr's series description is "
            f"{len(series_description)} characters; DICOM allows {_MAX_LO_CHARS}."
        )

    rows = measurement_rows(clinical_block)
    level = (clinical_block["volumes"]["range"] or {}).get("level")
    software = clinical_block["software"]
    model = str(software["model"])
    model_name = model_name_for(device_cfg, model)
    version = algorithm_version(software)
    evaluations = [row_evaluations(row, level, verdict, model) for row in rows]

    import highdicom as hd
    import pydicom
    from pydicom.sr.codedict import codes
    from pydicom.sr.coding import Code
    from pydicom.uid import generate_uid

    sources = _with_expected_fields(source_datasets)
    study_uid = str(sources[0].StudyInstanceUID)
    evidence = list(sources)
    has_segmentation = seg_path is not None and Path(seg_path).is_file()
    if has_segmentation:
        evidence.append(pydicom.dcmread(str(seg_path), stop_before_pixels=True))

    algorithm = hd.sr.AlgorithmIdentification(name=model_name, version=version)
    source_images = [
        hd.sr.SourceImageForMeasurementGroup(
            referenced_sop_class_uid=ds.SOPClassUID,
            referenced_sop_instance_uid=ds.SOPInstanceUID,
        )
        for ds in sources
    ]

    groups = []
    for row, pairs in zip(rows, evaluations):
        # The same study, region and software always give the same UID.
        tracking_uid = generate_uid(
            entropy_srcs=["|".join(("nvx-volume", study_uid, row.key, model, version))]
        )
        groups.append(
            hd.sr.MeasurementsAndQualitativeEvaluations(
                tracking_identifier=hd.sr.TrackingIdentifier(
                    uid=hd.UID(tracking_uid), identifier=row.label
                ),
                finding_category=Code(*_FINDING_CATEGORY),
                finding_type=Code(*finding_type_code(row.key)),
                finding_sites=[hd.sr.FindingSite(anatomic_location=codes.SCT.Brain)],
                algorithm_id=algorithm,
                measurements=[_measurement(*written_values(row))],
                qualitative_evaluations=[
                    hd.sr.QualitativeEvaluation(name=Code(*name), value=Code(*value))
                    for name, value in pairs
                ],
                source_images=source_images,
            )
        )

    manufacturer = str(device_cfg.manufacturer)
    serial_number = str(device_cfg.device_serial_number)
    # A device observer and no person: nobody has read or checked these numbers.
    observer = hd.sr.ObserverContext(
        observer_type=codes.DCM.Device,
        observer_identifying_attributes=hd.sr.DeviceObserverIdentifyingAttributes(
            uid=hd.UID(generate_uid(entropy_srcs=["|".join(("nvx-device", model_name))])),
            name=model_name,
            manufacturer_name=manufacturer,
            model_name=model_name,
            serial_number=serial_number,
        ),
    )
    document = hd.sr.MeasurementReport(
        observation_context=hd.sr.ObservationContext(observer_device_context=observer),
        procedure_reported=codes.LN.BrainMRI,
        imaging_measurements=groups,
        title=codes.DCM.ImagingMeasurementReport,
    )
    # TID 1500 is extensible, and a TEXT item inside the document is what every SR viewer shows;
    # an attribute such as ContentDescription often is not shown.
    for comment in _document_comments(
        clinical_block, rows, str(device_cfg.disclaimer), has_segmentation
    ):
        document[0].ContentSequence.append(
            hd.sr.TextContentItem(
                name=codes.DCM.Comment,
                value=comment,
                relationship_type=hd.sr.RelationshipTypeValues.CONTAINS,
            )
        )

    report = hd.sr.Comprehensive3DSR(
        evidence=evidence,
        content=document[0],
        series_instance_uid=generate_uid(),
        series_number=int(sr_cfg.series_number),
        sop_instance_uid=generate_uid(),
        instance_number=1,
        manufacturer=manufacturer,
        manufacturer_model_name=model_name,
        software_versions=version,
        device_serial_number=serial_number,
        series_description=series_description,
        is_complete=True,
        is_final=False,
        is_verified=False,
    )

    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    descriptor, temporary = tempfile.mkstemp(dir=out_path.parent, prefix=".sr-", suffix=".tmp")
    os.close(descriptor)
    try:
        report.save_as(temporary, enforce_file_format=True)
        os.replace(temporary, out_path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    logger.info("write_measurement_report: wrote %d measurement group(s).", len(rows))
    return out_path
