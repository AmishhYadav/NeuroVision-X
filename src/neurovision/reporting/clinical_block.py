"""The "clinical" block of a report: whose scan, what the gate said, how sure, which software.

A printed report has to carry these facts itself. Without them a result the
gate cautioned about looks the same as a clean one.

Pure functions: the caller reads the files, the clock and the config and passes
plain values in. `report.build_report(clinical=...)` puts the block into the
report and `report.render_markdown` prints it.

The two imports from the rest of the project sit inside functions, because
their packages load scipy and torch and building the other parts needs neither.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "REPORT_REGIONS",
    "VolumeIntervals",
    "build_clinical_block",
    "study_part",
    "gate_part",
    "volume_ranges",
    "volume_intervals",
    "ratio_volume_intervals",
    "no_range_reason",
    "ADULTS_ONLY_REASON",
    "GLIOMA_ONLY_REASON",
    "ADULTS_AGE_UNKNOWN_REASON",
    "small_region_note",
    "volumes_part",
    "segmentation_object_part",
    "software_part",
]

# The order a reader sees the regions in, outermost first. This is not the
# model's channel order.
REPORT_REGIONS: tuple[str, ...] = ("WT", "TC", "ET")

# Gate decisions that can appear as a reason, worst first.
_REASON_RANK: dict[str, int] = {"refuse": 0, "proceed_with_caution": 1}
_DECISIONS: tuple[str, ...] = ("proceed", *_REASON_RANK)

_MM3_PER_CM3 = 1000.0
_NUMBER_WORDS: dict[int, str] = {1: "one", 2: "two", 3: "three"}
ADULTS_ONLY_REASON = "The volume range was fitted on adults."
GLIOMA_ONLY_REASON = "The volume range was fitted on gliomas only."
ADULTS_AGE_UNKNOWN_REASON = (
    "The volume range was fitted on adults, and this patient's age is not known."
)
# The patients behind the after-treatment model's ranges.
_AFTER_TREATMENT_SOURCES = ("MU-Glioma-Post",)


@dataclass(frozen=True)
class VolumeIntervals:
    """The volume ranges of one case, with what a reader needs to judge them.

    Attributes:
        ranges: region -> `(lower_mm3, upper_mm3)`.
        level: The share of patients the range was set to cover, e.g. `0.9`.
        method: How the range was built (`"band"` or `"ratio"`).
        fit: Name of the fit in the fits file, e.g. `"F3"`.
        n_patients: Number of patients the fit was set on.
        sources: Names of the patient sources behind the fit.
        caveat: What the reader must keep in mind, or `None` for the standard
            text about adult scans before treatment.
    """

    ranges: Mapping[str, tuple[float, float]]
    level: float
    method: str
    fit: str
    n_patients: int
    sources: tuple[str, ...]
    caveat: str | None = None


def build_clinical_block(
    *,
    study: Mapping[str, object],
    gate: Mapping[str, object],
    volumes: Mapping[str, object],
    segmentation_object: Mapping[str, object],
    software: Mapping[str, object],
) -> dict[str, object]:
    """Puts the five parts together, in the order they are stored.

    Args:
        study: Output of `study_part`.
        gate: Output of `gate_part`.
        volumes: Output of `volumes_part`.
        segmentation_object: Output of `segmentation_object_part`.
        software: Output of `software_part`.

    Returns:
        The block, keys `study, gate, volumes, segmentation_object, software`.
    """
    return {
        "study": dict(study),
        "gate": dict(gate),
        "volumes": dict(volumes),
        "segmentation_object": dict(segmentation_object),
        "software": dict(software),
    }


def _text_or_none(value: object) -> str | None:
    """A stripped string, or `None` for a missing or blank value."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def study_part(
    *,
    patient_id: str | None,
    study_date: str | None,
    study_uid: str | None,
    dicom_age_years: float | None,
    entered_age_years: float | None,
    prior_treatment: str,
    series: Sequence[Mapping[str, object]],
    diagnosis: str = "unknown",
) -> dict[str, object]:
    """Whose scan this is. Unknown values stay `None`; nothing is filled in.

    Args:
        patient_id: Patient ID from the files.
        study_date: Examination date, `YYYY-MM-DD`.
        study_uid: StudyInstanceUID.
        dicom_age_years: Age read from the files.
        entered_age_years: Age typed in at upload. Used only when the files
            carry none, the same rule the gate follows.
        prior_treatment: `"none"`, `"yes"` or `"unknown"`.
        series: One `{"role", "description", "n_images"}` per series used.
        diagnosis: `"glioma"`, `"other"` or `"unknown"`.

    Returns:
        The `study` part.
    """
    if dicom_age_years is not None:
        age, age_source = float(dicom_age_years), "dicom"
    elif entered_age_years is not None:
        age, age_source = float(entered_age_years), "entered"
    else:
        age, age_source = None, None
    return {
        "patient_id": _text_or_none(patient_id),
        "study_date": _text_or_none(study_date),
        "study_uid": _text_or_none(study_uid),
        "age_years": age,
        "age_source": age_source,
        "prior_treatment": prior_treatment,
        "diagnosis": diagnosis,
        "series": [
            {
                "role": entry.get("role"),
                "description": _text_or_none(entry.get("description")),
                "n_images": entry.get("n_images"),
            }
            for entry in series
        ],
    }


def gate_part(decision_dict: Mapping[str, Any] | None) -> dict[str, object]:
    """The verdict and the reasons for it.

    Args:
        decision_dict: `GateDecision.to_dict()`.

    Returns:
        `{"decision", "reasons": [{"signal", "decision", "message"}]}`. Reasons
        are the enabled signals that did not say "proceed", worst first.

    Raises:
        ValueError: If there is no decision. A report without a verdict must not
            be written as if it had one.
    """
    decision = (decision_dict or {}).get("decision")
    if decision not in _DECISIONS:
        raise ValueError(f"gate_part: there is no gate decision to report (got {decision!r}).")
    reasons = [
        {
            "signal": verdict["signal"],
            "decision": verdict["decision"],
            "message": verdict["message"],
        }
        for verdict in decision_dict.get("verdicts", [])
        if verdict["enabled"] and verdict["decision"] != "proceed"
    ]
    reasons.sort(key=lambda reason: _REASON_RANK[reason["decision"]])  # stable
    return {"decision": decision, "reasons": reasons}


def _band_fit(fits: Mapping[str, Any], region: str, level: float, fit_name: str) -> Mapping:
    """The stored band fit for one region, or `KeyError`."""
    return fits["fits"][region][f"{level:.2f}"]["band"][fit_name]


def volume_ranges(
    logits: np.ndarray,
    reported_mm3: Mapping[str, float],
    voxel_mm3: float,
    fits: Mapping[str, Any],
    level: float,
    fit_name: str,
) -> dict[str, tuple[float, float]]:
    """The volume range of each region, from two thresholds of the model's probabilities.

    Voxels are counted exactly as the fit counted them: `sigmoid(logit) >= t` on
    the raw probabilities, with no post-processing. The thresholds come from
    the fits file.

    Post-processing can remove a small region from the reported mask, so each
    range is then widened, where needed, to contain the reported volume. A range
    that left out the number printed beside it would confuse the reader, and
    widening a range never lowers its coverage.

    Args:
        logits: `(3, D, H, W)` raw model logits, channel order `(ET, TC, WT)`.
        reported_mm3: region -> volume printed in the report, in mm3.
        voxel_mm3: Volume of one voxel, in mm3.
        fits: The parsed `results/volume_interval/fits.json`.
        level: Share of patients the range was set to cover.
        fit_name: Which stored fit to use, e.g. `"F3"`.

    Returns:
        region -> `(lower_mm3, upper_mm3)`, one per entry of `reported_mm3`.

    Raises:
        ValueError: If the fits file uses another method, `logits` has the wrong
            shape or holds NaN, or a range has an open end.
        KeyError: If the fits file holds no fit for a region, level or name.
    """
    from neurovision.anatomy.burden import REGION_ORDER
    from neurovision.uncertainty.volume_interval import BandFit, band_interval

    if fits["method_chosen"] != "band":
        raise ValueError(
            f"volume_ranges: only the band method is built, got {fits['method_chosen']!r}."
        )
    logits = np.asarray(logits)
    if logits.ndim != 4 or logits.shape[0] != len(REGION_ORDER):
        raise ValueError(f"volume_ranges: expected (3, D, H, W) logits, got {logits.shape}.")

    # float64 scalars, so the comparison happens in the precision the fit used.
    thresholds = (
        np.float64(fits["thresholds"]["small_mask"]),
        np.float64(fits["thresholds"]["large_mask"]),
    )
    ranges: dict[str, tuple[float, float]] = {}
    for region, reported in reported_mm3.items():
        # float32 first: the logits are cached as float16.
        values = logits[REGION_ORDER.index(region)].astype(np.float32)
        if np.isnan(values).any():
            # NaN is below every threshold, so it would silently shrink the range.
            raise ValueError(f"volume_ranges: the {region} logits hold NaN.")
        with np.errstate(over="ignore"):  # exp(large) = inf gives probability 0, as it should
            prob = 1.0 / (1.0 + np.exp(-values))
        small_cm3, large_cm3 = (
            np.count_nonzero(prob >= t) * voxel_mm3 / _MM3_PER_CM3 for t in thresholds
        )
        fit = BandFit.from_dict(_band_fit(fits, region, level, fit_name))
        lower, upper = band_interval(small_cm3, large_cm3, fit)
        lower_mm3 = float(lower) * _MM3_PER_CM3
        upper_mm3 = float(upper) * _MM3_PER_CM3
        if not (math.isfinite(lower_mm3) and math.isfinite(upper_mm3)):
            raise ValueError(f"volume_ranges: the {region} range has an open end.")
        ranges[region] = (min(lower_mm3, float(reported)), max(upper_mm3, float(reported)))
    return ranges


def _fit_sources(fits: Mapping[str, Any], fit_name: str, n_patients: int) -> tuple[str, ...]:
    """Which patient sources a named fit was set on, checked against its patient count."""
    all_sources = fits["sources"]
    if fit_name == "F3":  # all sources together
        names = tuple(all_sources)
    elif fit_name == "F1":  # the training cohort's own calibration split
        names = ("brats",)
    else:
        names = (fit_name.removeprefix("source_"),)
    expected = sum(int(all_sources[name]["n"]) for name in names)
    if expected != n_patients:
        raise ValueError(
            f"volume_intervals: fit {fit_name!r} holds {n_patients} patients but its sources "
            f"{names} hold {expected}."
        )
    return names


def volume_intervals(
    logits: np.ndarray,
    reported_mm3: Mapping[str, float],
    voxel_mm3: float,
    fits: Mapping[str, Any],
    level: float,
    fit_name: str,
) -> VolumeIntervals:
    """`volume_ranges` together with the facts about the fit that the report prints.

    Args:
        logits: See `volume_ranges`.
        reported_mm3: See `volume_ranges`.
        voxel_mm3: See `volume_ranges`.
        fits: See `volume_ranges`.
        level: See `volume_ranges`.
        fit_name: See `volume_ranges`.

    Returns:
        The ranges and their description.

    Raises:
        ValueError: See `volume_ranges`; also if the fit's patient count does
            not match its sources.
        KeyError: See `volume_ranges`.
    """
    ranges = volume_ranges(logits, reported_mm3, voxel_mm3, fits, level, fit_name)
    n_patients = min(int(_band_fit(fits, region, level, fit_name)["n"]) for region in ranges)
    return VolumeIntervals(
        ranges=ranges,
        level=level,
        method=str(fits["method_chosen"]),
        fit=fit_name,
        n_patients=n_patients,
        sources=_fit_sources(fits, fit_name, n_patients),
    )


def ratio_volume_intervals(
    reported_mm3: Mapping[str, float], fits: Mapping[str, Any]
) -> VolumeIntervals:
    """The ranges of the after-treatment model: one correction for every patient.

    The range is `ln(v + 0.5) + [q_lo, q_hi]` (`volume_interval.ratio_interval`),
    widened where needed to contain the reported volume, as `volume_ranges` does.

    Args:
        reported_mm3: region -> volume printed in the report, in mm3.
        fits: The parsed `tool_fits.json` of `scripts/after_treatment.py`. The
            caller checks that it belongs to the model and weights in use.

    Returns:
        The ranges and their description.

    Raises:
        ValueError: If the file has another scale or treatment group, has no
            caveat, or a fit is reversed, at another level or open-ended.
        KeyError: If it holds no `single` fit for a region.
    """
    from neurovision.uncertainty.volume_interval import RatioFit, ratio_interval

    if fits["scale"] != "ln(v + 0.5 cm3)" or fits["prior_treatment"] != "yes":
        raise ValueError("ratio_volume_intervals: not a fits file for scans after treatment.")
    level = float(fits["level"])
    caveat = _text_or_none(fits["caveat"])
    if caveat is None or not 0.0 < level < 1.0:
        raise ValueError("ratio_volume_intervals: the fits file has no caveat or a bad level.")

    ranges: dict[str, tuple[float, float]] = {}
    patients: list[int] = []
    for region, reported in reported_mm3.items():
        fit = RatioFit.from_dict(fits["single"][region])
        # An open end means too few patients to bound that side: no range at all.
        if not (math.isfinite(fit.q_lo) and math.isfinite(fit.q_hi) and fit.q_lo <= fit.q_hi):
            raise ValueError(f"ratio_volume_intervals: the {region} range is open or reversed.")
        if fit.level != level or fit.n < 1:
            raise ValueError(f"ratio_volume_intervals: the {region} fit has a bad level or size.")
        lower, upper = ratio_interval(np.float64(reported) / _MM3_PER_CM3, fit)
        ranges[region] = (
            min(float(lower) * _MM3_PER_CM3, float(reported)),
            max(float(upper) * _MM3_PER_CM3, float(reported)),
        )
        patients.append(fit.n)
    return VolumeIntervals(
        ranges=ranges,
        level=level,
        method="ratio",
        fit="after_treatment",
        n_patients=min(patients),
        sources=_AFTER_TREATMENT_SOURCES,
        caveat=caveat,
    )


def no_range_reason(
    enabled: bool,
    prior_treatment: str,
    diagnosis: str,
    age_years: float | None,
    adult_age: float,
) -> str | None:
    """Why this case gets no volume range, or `None` if it may have one.

    The range was fitted on adults with a glioma before treatment, so it is printed
    only when all three are positively known.

    Args:
        enabled: The config switch.
        prior_treatment: `"none"`, `"yes"` or `"unknown"`.
        diagnosis: `"glioma"`, `"other"` or `"unknown"`.
        age_years: The age the gate judged, or `None`.
        adult_age: The youngest age the tool accepts.

    Returns:
        A sentence for the reader, or `None`.
    """
    if not enabled:
        return "The volume range is switched off in this installation."
    if prior_treatment != "none":
        return "The volume range was fitted on scans taken before treatment only."
    if diagnosis != "glioma":
        return GLIOMA_ONLY_REASON
    if age_years is None:
        return ADULTS_AGE_UNKNOWN_REASON
    if age_years < adult_age:
        return ADULTS_ONLY_REASON
    return None


# How often the deployed model's core and enhancing tumour were wrong when it drew very little or
# none: 705 adults before treatment, scripts/small_core.py (note 92). A test compares these counts
# with results/small_core/summary.json.
SMALL_REGION_CM3 = 1.0
SMALL_REGION_COUNTS: dict[str, dict[str, int]] = {
    "TC": {"n_small": 35, "small_false": 17, "n_nothing": 55, "nothing_missed": 8},
    "ET": {"n_small": 48, "small_false": 18, "n_nothing": 72, "nothing_missed": 10},
}
_SMALL_REGION_WORDS = {"TC": "tumour core", "ET": "enhancing tumour"}


def small_region_note(volumes_mm3: Mapping[str, float]) -> str | None:
    """What experience says about a very small, or missing, core or enhancing tumour.

    Only for the deployed model: the counts are its own.

    Args:
        volumes_mm3: region -> reported volume, mm3.

    Returns:
        One note, about the core if that is the small one, otherwise about the enhancing
        tumour; `None` if both are larger.
    """
    for region, words in _SMALL_REGION_WORDS.items():
        counts = SMALL_REGION_COUNTS[region]
        cm3 = float(volumes_mm3[region]) / 1000.0
        if cm3 == 0:
            return (
                f"The tool drew no {words}. In {counts['nothing_missed']} of the "
                f"{counts['n_nothing']} adults in whom it drew none, experts had outlined some. "
                "Look for it on the scan after contrast."
            )
        if cm3 <= SMALL_REGION_CM3:
            return (
                f"The {words} drawn here is very small. In {counts['small_false']} of the "
                f"{counts['n_small']} adults in whom the tool drew at most "
                f"{SMALL_REGION_CM3:g} cm³, experts had outlined none. "
                "Check it on the scan after contrast."
            )
    return None


def _share_in_words(level: float) -> str:
    """`0.9` -> "9 of 10"; `0.95` -> "95 of 100"."""
    tenths = level * 10
    if math.isclose(tenths, round(tenths)):
        return f"{round(tenths)} of 10"
    return f"{round(level * 100)} of 100"


def volumes_part(
    volumes_mm3: Mapping[str, float],
    intervals: VolumeIntervals | None,
    reason: str | None,
    cavity_mm3: float | None = None,
    note: str | None = None,
) -> dict[str, object]:
    """The volumes, each with its range or with the reason there is none.

    Args:
        volumes_mm3: region -> reported volume, mm3.
        intervals: The ranges, or `None`.
        reason: Why there is no range, or `None`.
        cavity_mm3: Volume of the resection cavity (not tumour), or `None` when
            the model that ran does not outline one.
        note: `small_region_note`'s sentence, or `None`.

    Returns:
        The `volumes` part.

    Raises:
        ValueError: Unless exactly one of `intervals` and `reason` is given.
    """
    if (intervals is None) == (reason is None):
        raise ValueError("volumes_part: give either intervals or a reason, not both or neither.")

    regions: dict[str, dict[str, object]] = {}
    for region in REPORT_REGIONS:
        limits = None if intervals is None else intervals.ranges[region]
        regions[region] = {
            "mm3": float(volumes_mm3[region]),
            "range_mm3": None if limits is None else [float(limits[0]), float(limits[1])],
        }

    description: dict[str, object] | None = None
    if intervals is not None:
        n_sources = len(intervals.sources)
        source_words = f"{_NUMBER_WORDS.get(n_sources, n_sources)} source"
        description = {
            "level": intervals.level,
            "method": intervals.method,
            "fit": intervals.fit,
            "n_patients": intervals.n_patients,
            "sources": list(intervals.sources),
            "statement": (
                f"In {_share_in_words(intervals.level)} patients like those used to set it, the "
                "volume outlined by experts lies in this range."
            ),
            "caveat": intervals.caveat
            or (
                f"Set on adult scans before treatment from {source_words}"
                f"{'' if n_sources == 1 else 's'}. It is an average over patients, not a promise "
                "for this one, and it does not cover a scan the pipeline processed badly."
            ),
        }
    return {
        "regions": regions,
        "range": description,
        "no_range_reason": reason,
        "cavity_mm3": None if cavity_mm3 is None else float(cavity_mm3),
        "note": note,
    }


def segmentation_object_part(
    status: str,
    reason: str | None,
    native_volumes_mm3: Mapping[str, float] | None,
) -> dict[str, object]:
    """Whether the DICOM segmentation was written, and the volumes on the scanner's own grid.

    Args:
        status: `"written"` or `"not_written"`.
        reason: Why it was not written, or `None`.
        native_volumes_mm3: region -> volume of the mask resampled to the
            scanner's geometry, or `None` if it was never resampled.

    Returns:
        The `segmentation_object` part.

    Raises:
        ValueError: If `status` is neither of the two.
    """
    if status not in ("written", "not_written"):
        raise ValueError(f"segmentation_object_part: unknown status {status!r}.")
    return {
        "status": status,
        "reason": reason,
        "native_volumes_mm3": None if native_volumes_mm3 is None else dict(native_volumes_mm3),
    }


def software_part(
    *,
    code_revision: str | None,
    code_modified: bool | None,
    model: str,
    checkpoint_sha256: str | None,
    window_overlap: float,
    registration_seed: int | None,
    brain_extraction: str,
    libraries: Mapping[str, str | None],
) -> dict[str, object]:
    """Which software produced the result.

    Args:
        code_revision: Git SHA of the code.
        code_modified: Whether the code differed from that commit.
        model: Name of the model.
        checkpoint_sha256: Digest of the weights file.
        window_overlap: Sliding-window overlap used.
        registration_seed: Seed of the registration, `None` if unseeded.
        brain_extraction: How the skull was removed.
        libraries: name -> version.

    Returns:
        The `software` part.
    """
    return {
        "name": "NeuroVision-X",
        "code_revision": code_revision,
        "code_modified": code_modified,
        "model": model,
        "checkpoint_sha256": checkpoint_sha256,
        "window_overlap": window_overlap,
        "registration_seed": registration_seed,
        "brain_extraction": brain_extraction,
        "libraries": dict(libraries),
    }
