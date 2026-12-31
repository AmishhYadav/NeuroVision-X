"""What changed between two scans of one patient.

Takes the `clinical` block of two reports (see `clinical_block`) and says how
each tumour region's volume differs and, when a fits file from repeated scans
exists, whether the difference is larger than the tool's own measurement error.
It never says what a difference means for the patient.

Percentages are taken on the volume plus half a millilitre (the scale of
`uncertainty.volume_interval`), so a new speck does not read as huge growth and
an empty earlier region still gives a finite number.

Pure functions: the caller reads the files and passes plain values in. The
import of `volume_interval` sits inside functions because its package loads
torch.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any

from neurovision.reporting.clinical_block import REPORT_REGIONS, _share_in_words

if TYPE_CHECKING:
    from neurovision.uncertainty.volume_interval import RatioFit

__all__ = ["NotComparable", "compare_visits", "read_change_fits"]

_FITS_SCALE = "ln(v + 0.5 cm3)"
_FITS_KEYS = {
    "scale",
    "level",
    "prior_treatment",
    "model",
    "checkpoint_sha256",
    "window_overlap",
    "caveat",
    "change",
}
# The analysis script also stores the intervals on a single volume; this module does not read them.
_UNUSED_FITS_KEYS = {"single"}
_FIT_KEYS = {"q_lo", "q_hi", "level", "n"}
# e**100 is no measurement error; far larger values would overflow the percentage.
_MAX_ABS_QUANTILE = 100.0
_MM3_PER_CM3 = 1000.0

_SCALE_NOTE = (
    "Percentages are taken on the volume plus half a millilitre, so that a speck cannot look "
    "like growth."
)
# Said whenever no error range can be given. Measured with the deployed model (note 85); a test
# compares the share with results/volume_interval/two_images.csv.
IMAGE_ALONE_CAUTION = (
    "The images alone can change a volume. In a test with patient and tumour unchanged, slices of "
    "7 mm raised the measured enhancing volume by at least 40% in 1 of 5 patients. Compare the "
    "scans themselves, not only the numbers."
)
_SOFTWARE_KEYS = ("model", "checkpoint_sha256", "window_overlap", "brain_extraction")


class NotComparable(ValueError):
    """The two studies cannot be compared. The message is written for the user."""


@dataclass(frozen=True)
class _Visit:
    """The facts of one study that a comparison needs."""

    job_id: str
    patient_id: str
    day: date
    decision: str
    prior_treatment: str
    diagnosis: str
    # The verdict has no other reason than the standing notice for scans after treatment.
    only_treatment_notice: bool
    volumes_mm3: Mapping[str, float]
    software: Mapping[str, Any]

    def summary(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "patient_id": self.patient_id,
            "study_date": self.day.isoformat(),
            "decision": self.decision,
            "prior_treatment": self.prior_treatment,
        }


def _is_number(value: object) -> bool:
    # bool is a subclass of int, and `true` in a JSON file is not a number.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check(condition: bool, what: str) -> None:
    if not condition:
        raise ValueError(f"change fits: {what}")


def read_change_fits(fits: object) -> dict[str, RatioFit]:
    """Checks a parsed change-fits file and returns its fit for each region.

    Args:
        fits: The parsed JSON (`tool_fits.json` of `scripts/after_treatment.py`).
            Its `change` entries are `RatioFit.to_dict()` of the error
            `true change - measured change` on the log scale. A `null`
            `checkpoint_sha256` is valid and means "for no model yet".

    Returns:
        region -> `RatioFit`.

    Raises:
        ValueError: If anything differs from the expected format.
    """
    from neurovision.uncertainty.volume_interval import RatioFit

    _check(
        isinstance(fits, Mapping) and set(fits) - _UNUSED_FITS_KEYS == _FITS_KEYS,
        "wrong top-level keys",
    )
    _check(fits["scale"] == _FITS_SCALE, f"the scale must be {_FITS_SCALE!r}")
    _check(_is_number(fits["level"]) and 0 < fits["level"] < 1, "level must be between 0 and 1")
    _check(fits["prior_treatment"] in ("none", "yes"), "prior_treatment must be 'none' or 'yes'")
    for key in ("model", "checkpoint_sha256", "caveat"):
        if key == "checkpoint_sha256" and fits[key] is None:
            continue
        _check(isinstance(fits[key], str) and bool(fits[key].strip()), f"{key} must be text")
    _check(_is_number(fits["window_overlap"]), "window_overlap must be a number")

    change = fits["change"]
    _check(
        isinstance(change, Mapping) and set(change) == set(REPORT_REGIONS),
        "change must hold WT, TC and ET",
    )
    out: dict[str, RatioFit] = {}
    for region in REPORT_REGIONS:
        entry = change[region]
        _check(isinstance(entry, Mapping) and set(entry) == _FIT_KEYS, f"{region}: wrong keys")
        for key, open_end in (("q_lo", "-inf"), ("q_hi", "inf")):
            value = entry[key]
            _check(
                value == open_end or (_is_number(value) and abs(value) <= _MAX_ABS_QUANTILE),
                f"{region}: {key} must be a number or {open_end!r}",
            )
        n = entry["n"]
        _check(
            isinstance(n, int) and not isinstance(n, bool) and n > 0,
            f"{region}: n must be a positive whole number",
        )
        _check(entry["level"] == fits["level"], f"{region}: level differs from the file's level")
        fit = RatioFit.from_dict(dict(entry))
        _check(fit.q_lo <= fit.q_hi, f"{region}: q_lo is above q_hi")
        out[region] = fit
    return out


def _read_visit(visit: Mapping[str, Any]) -> _Visit:
    """Pulls the needed facts out of one `{"job_id", "clinical"}` mapping."""
    clinical = visit["clinical"]
    study = clinical.get("study") or {}

    patient_id = str(study.get("patient_id") or "").strip()
    if not patient_id:
        raise NotComparable(
            "One of the two studies has no patient ID, so it cannot be checked that both are "
            "of the same patient."
        )
    try:
        day = date.fromisoformat(str(study.get("study_date") or ""))
    except ValueError:
        raise NotComparable(
            "One of the two studies has no scan date, so it cannot be told which came first."
        ) from None

    regions = (clinical.get("volumes") or {}).get("regions") or {}
    volumes: dict[str, float] = {}
    for region in REPORT_REGIONS:
        mm3 = (regions.get(region) or {}).get("mm3")
        if not _is_number(mm3) or mm3 < 0:
            raise NotComparable("One of the two reports has no volumes to compare.")
        volumes[region] = float(mm3)

    gate = clinical.get("gate") or {}
    signals = {reason.get("signal") for reason in gate.get("reasons") or []}
    prior_treatment = str(study.get("prior_treatment") or "unknown")
    return _Visit(
        job_id=str(visit["job_id"]),
        patient_id=patient_id,
        day=day,
        decision=str(gate.get("decision") or "unknown"),
        prior_treatment=prior_treatment,
        diagnosis=str(study.get("diagnosis") or "unknown"),
        only_treatment_notice=prior_treatment == "yes" and signals == {"prior_treatment"},
        volumes_mm3=volumes,
        software=clinical.get("software") or {},
    )


def _why_no_range(earlier: _Visit, later: _Visit, fits: Mapping[str, Any]) -> str | None:
    """Why these fits do not apply to this pair, or `None` if they do."""
    visits = (earlier, later)
    # Checked on its own: a report whose weights could not be hashed also holds `None`.
    if fits["checkpoint_sha256"] is None:
        return (
            "The error range has not been tied to a particular set of model weights, so no "
            "error range is given."
        )
    if any(
        visit.software.get("model") != fits["model"]
        or visit.software.get("checkpoint_sha256") != fits["checkpoint_sha256"]
        for visit in visits
    ):
        return (
            "The error range was measured with a different model from the one that processed "
            "these scans, so no error range is given."
        )
    for visit in visits:
        overlap = visit.software.get("window_overlap")
        if not _is_number(overlap) or abs(overlap - fits["window_overlap"]) > 1e-9:
            return (
                "The error range was measured with a different processing setting (window "
                "overlap) from the one used for these scans, so no error range is given."
            )
    if any(visit.prior_treatment != fits["prior_treatment"] for visit in visits):
        when = "after" if fits["prior_treatment"] == "yes" else "before"
        return (
            f"The error range was measured on scans taken {when} treatment only, and these two "
            f"are not both recorded as {when} treatment."
        )
    if any(visit.diagnosis != "glioma" for visit in visits):
        return (
            "The error range was measured on gliomas only, and these two scans are not both "
            "recorded as gliomas."
        )
    return None


def _region_change(earlier_mm3: float, later_mm3: float, fit: RatioFit | None) -> dict[str, object]:
    """One region's volumes, change and, if `fit` has both ends, error range."""
    from neurovision.uncertainty.volume_interval import OFFSET_CM3, log_volume

    earlier_cm3, later_cm3 = earlier_mm3 / _MM3_PER_CM3, later_mm3 / _MM3_PER_CM3
    factor = (later_cm3 + OFFSET_CM3) / (earlier_cm3 + OFFSET_CM3)
    range_percent: list[float] | None = None
    reading: str | None = None
    # An open end means too few repeated scans to bound that side: give no range at all.
    if fit is not None and math.isfinite(fit.q_lo) and math.isfinite(fit.q_hi):
        measured = float(log_volume(later_cm3) - log_volume(earlier_cm3))
        low, high = measured + fit.q_lo, measured + fit.q_hi
        range_percent = [100.0 * math.expm1(low), 100.0 * math.expm1(high)]
        reading = "larger" if low > 0 else "smaller" if high < 0 else "within_error"
    return {
        "earlier_mm3": earlier_mm3,
        "later_mm3": later_mm3,
        "change_mm3": later_mm3 - earlier_mm3,
        "change_percent": 100.0 * (factor - 1.0),
        "range_percent": range_percent,
        "reading": reading,
    }


def _cautions(earlier: _Visit, later: _Visit) -> list[str]:
    """The reasons to read the change with care, only those that are true."""
    cautions: list[str] = []
    if earlier.day == later.day:
        cautions.append("Both scans are from the same day.")
    if any(
        earlier.software.get(key) != later.software.get(key)
        for key in (*_SOFTWARE_KEYS, "code_revision")
    ):
        cautions.append(
            "The two studies were processed by different versions of the software, so part of "
            "the difference may come from that."
        )
    flagged = [
        name
        for name, visit in (("earlier", earlier), ("later", later))
        if visit.decision != "proceed" and not visit.only_treatment_notice
    ]
    if flagged:
        which = "both scans" if len(flagged) == 2 else f"the {flagged[0]} scan"
        cautions.append(
            f"The tool's own checks raised a concern about {which}, so read the change with care."
        )
    if earlier.only_treatment_notice or later.only_treatment_notice:
        cautions.append(
            "No automatic check of the mask exists for scans after treatment, so compare the masks "
            "with the images."
        )
    # "unknown" against "yes" also differs, but the sentence would then claim something unknown.
    if {earlier.prior_treatment, later.prior_treatment} == {"none", "yes"}:
        cautions.append(
            "One scan is from before treatment and one from after. Surgery changes what the "
            "tool measures."
        )
    return cautions


def compare_visits(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    fits: Mapping[str, Any] | None,
    no_fits_reason: str,
) -> dict[str, object]:
    """Compares the tumour volumes of two studies of one patient.

    Args:
        first: `{"job_id": str, "clinical": <the report's clinical block>}`.
        second: The same for the other study. The order of the two does not
            matter, except on the same day, where it is kept.
        fits: The parsed change-fits file, or `None`.
        no_fits_reason: Sentence for the reader, used when `fits` is `None`.

    Returns:
        `{"earlier", "later", "days_between", "regions", "error",
        "no_error_reason", "scale_note", "cautions"}`. Exactly one of `error`
        and `no_error_reason` is not `None`.

    Raises:
        NotComparable: If the two studies cannot be compared.
        ValueError: If `fits` is malformed.
    """
    if first["job_id"] == second["job_id"]:
        raise NotComparable("Both choices are the same study. Pick two different scans.")
    visits = [_read_visit(first), _read_visit(second)]
    if visits[0].patient_id != visits[1].patient_id:
        raise NotComparable(
            "The two studies have different patient IDs. Only two scans of one patient can be "
            "compared."
        )
    uids = [(v["clinical"].get("study") or {}).get("study_uid") for v in (first, second)]
    if uids[0] and uids[0] == uids[1]:
        raise NotComparable(
            "Both studies are the same examination, uploaded twice. Pick two different scans."
        )
    earlier, later = sorted(visits, key=lambda visit: visit.day)  # stable on the same day

    region_fits: dict[str, RatioFit] = {}
    reason: str | None = no_fits_reason
    if fits is not None:
        parsed = read_change_fits(fits)
        reason = _why_no_range(earlier, later, fits)
        if reason is None:
            region_fits = parsed

    regions = {
        region: _region_change(
            earlier.volumes_mm3[region], later.volumes_mm3[region], region_fits.get(region)
        )
        for region in REPORT_REGIONS
    }

    error: dict[str, object] | None = None
    used = [region_fits[r].n for r in REPORT_REGIONS if regions[r]["range_percent"] is not None]
    if used:
        error = {
            "level": float(fits["level"]),
            "n_patients": min(used),
            "statement": (
                f"In {_share_in_words(float(fits['level']))} patients like those used to set it, "
                "the change between the two reference outlines lies in this range."
            ),
            "caveat": fits["caveat"],
        }
    elif reason is None:
        reason = "There were too few repeated scans to set both ends of an error range."
    cautions = _cautions(earlier, later)
    if error is None:
        cautions.append(IMAGE_ALONE_CAUTION)

    return {
        "earlier": earlier.summary(),
        "later": later.summary(),
        "days_between": (later.day - earlier.day).days,
        "regions": regions,
        "error": error,
        "no_error_reason": reason,
        "scale_note": _SCALE_NOTE,
        "cautions": cautions,
    }
