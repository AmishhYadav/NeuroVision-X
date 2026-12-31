"""DICOM ingest: turn a real hospital study folder into four named NIfTIs.

Milestone 4, Phase E, task E1. Today `app/backend/jobs.py` accepts four
NIfTI files the caller has already named `t1` / `t1ce` / `t2` / `flair`. A
real hospital study is a folder of DICOM files containing anywhere from four
to thirty series -- localisers, scouts, derived maps, diffusion, perfusion --
and this module works out which four of them are the sequences the model was
trained on, or says it cannot.

**The central design constraint.** `pydicom` and the `dcm2niix` binary live
only in `.venv-clinical` (see `requirements-clinical.txt`); the project's
main test suite runs in `.venv` and must stay green there. So this file is
split cleanly in two:

- The **rule table and role assignment** (`normalise_tokens`,
  `classify_series`, `assign_roles`) operate on a plain `SeriesHeader`
  dataclass and use no DICOM library at all. They are fully tested in the
  main suite with synthetic headers.
- The **I/O layer** (`read_series_headers`, `resolve_dcm2niix`,
  `convert_series`, `ingest_study`) is isolated into a few thin functions.
  Every one of them imports `pydicom` *inside the function body*, never at
  module scope, so importing this module never requires `.venv-clinical`.

**The trap this rule table is built to avoid** (see `CLAUDE.md`'s ten
traps): a short token being a substring of a longer word. `"_t1" in name` is
true for `_t1ce`; a naive T1 rule would misclassify every post-contrast
series. So every description match here goes through `normalise_tokens`,
which splits on non-alphanumeric characters and compares whole tokens via
set membership -- never `in` on a raw string. FLAIR is decided before T2
("T2 FLAIR" is FLAIR, not T2) and T1CE is decided before T1 ("T1 POST GD" is
T1CE, not T1), both by construction of the scoring rules below rather than
by rule ordering, which is what makes them robust to any evaluation order.

**One patient, one examination.** Each role picks its series on its own, so a
.zip holding two patients, or two visits of one patient, could be stitched into
one study nobody ever had. `resolve_study_identity` checks the series that won
a role, and `ingest_study` converts nothing when they disagree.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

from neurovision.utils.io import ensure_dir, write_json

logger = logging.getLogger(__name__)

# Fixed channel order the model expects -- matches
# `neurovision.data.preprocessing`'s `_MODALITY_ROLES` and
# `app/backend/jobs.py`'s upload role names.
ROLES: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")


# ---------------------------------------------------------------------------
# Plain dataclasses -- no DICOM library involved.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeriesHeader:
    """The DICOM fields the rule table reads, and nothing else.

    Attributes:
        series_uid: SeriesInstanceUID (0020,000E).
        series_number: SeriesNumber (0020,0011), or None if absent.
        series_description: (0008,103E), empty string when absent.
        protocol_name: (0018,1030), empty string when absent.
        sequence_name: (0018,0024), empty string when absent.
        scanning_sequence: (0018,0020), e.g. `("SE",)`, `("GR",)`,
            `("IR", "SE")`.
        sequence_variant: (0018,0021).
        scan_options: (0018,0022).
        image_type: (0008,0008).
        echo_time: TE in ms, or None if absent.
        repetition_time: TR in ms, or None if absent.
        inversion_time: TI in ms, or None if absent.
        contrast_agent: (0018,0010), empty string when absent.
        n_instances: Number of images in this series: files, or frames where
            the scanner puts a whole series into one multi-frame file.
        patient_age: PatientAge (0010,1010), the raw 4-character DICOM "AS"
            string (e.g. `"061Y"`), or `None` if absent. Kept raw here --
            `parse_patient_age` does the unit conversion -- so this plain,
            pydicom-free dataclass never needs to know the AS format.
        patient_id: PatientID (0010,0020) without surrounding blanks, or
            `None` if absent or blank.
        study_uid: StudyInstanceUID (0020,000D), or `None`.
        study_date: StudyDate (0008,0020) as `YYYY-MM-DD`, or `None` if
            absent or not a valid date.
    """

    series_uid: str
    series_number: int | None
    series_description: str
    protocol_name: str
    sequence_name: str
    scanning_sequence: tuple[str, ...]
    sequence_variant: tuple[str, ...]
    scan_options: tuple[str, ...]
    image_type: tuple[str, ...]
    echo_time: float | None
    repetition_time: float | None
    inversion_time: float | None
    contrast_agent: str
    n_instances: int
    patient_age: str | None = None
    patient_id: str | None = None
    study_uid: str | None = None
    study_date: str | None = None


class SeriesOutcome(StrEnum):
    """Why `classify_series` (or `assign_roles`) landed where it did.

    This used to be encoded as a string prefix on `reasons[0]` (e.g.
    `"rejected: "`), parsed back out with `str.startswith` -- exactly the
    "a short token is a substring of a longer word" trap CLAUDE.md warns
    about, since a reworded reason string would silently break the parser.
    This enum replaces that: it is the one and only place routing decisions
    are made, and `reasons` is now pure human-readable prose.

    Attributes:
        ASSIGNED: A role was picked; `role` is one of `ROLES`.
        REJECTED: The series was thrown out outright (localiser/scout/
            computed image type, a rejection token, a diffusion/perfusion/
            angio token, or too few instances).
        NO_EVIDENCE: No rule matched any role at all (every score was 0.0).
        AMBIGUOUS: The top two candidate roles scored within
            `AMBIGUITY_MARGIN` of each other, so nothing was guessed.
    """

    ASSIGNED = "assigned"
    REJECTED = "rejected"
    NO_EVIDENCE = "no_evidence"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class RoleAssignment:
    """What the rule table decided for one series.

    Attributes:
        role: One of `ROLES`, or `None` if this series is not one of ours
            (rejected outright, no rule matched, or the top two candidates
            were too close to call).
        score: The winning role's score, or the top score seen if `role` is
            `None` because of ambiguity (0.0 if nothing matched at all).
        reasons: Human-readable strings, one per rule that fired -- this is
            a product requirement, not decoration: the UI has to tell a
            radiographer why a series was picked (or refused).
        outcome: The structural reason `role` is (or is not) set. See
            `SeriesOutcome`. Required (no default) so that every call site
            that builds a `None`-role assignment must state deliberately
            which of the three `None` cases it is -- a default here would
            let a rejected/no-evidence/ambiguous path silently fall back to
            `ASSIGNED`. Invariant: `outcome is SeriesOutcome.ASSIGNED` iff
            `role is not None`.
    """

    role: str | None
    score: float
    reasons: tuple[str, ...]
    outcome: SeriesOutcome


@dataclass(frozen=True)
class StudyIdentity:
    """Who and which examination the series chosen for segmentation belong to.

    Attributes:
        patient_id: The one patient ID on the chosen series, or `None` if
            none carries one, or if there is a conflict.
        study_uid: The one StudyInstanceUID, or `None` if there is none,
            more than one, or a conflict.
        study_date: The one study date (`YYYY-MM-DD`), or `None` if there is
            none, or a conflict.
        conflict: Why these series must not be read together, in words shown
            to a clinician as they are, or `None`.
        warnings: Things that could not be confirmed but do not stop the study.
    """

    patient_id: str | None
    study_uid: str | None
    study_date: str | None
    conflict: str | None
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """This identity as a plain, JSON-serialisable dict."""
        return {**asdict(self), "warnings": list(self.warnings)}


@dataclass(frozen=True)
class IngestResult:
    """The outcome of ingesting one DICOM study.

    Attributes:
        paths: role -> the NIfTI file written for it.
        assignments: series_uid -> what the rule table decided for every
            series seen, including rejected, ambiguous and losing ones.
        missing_roles: Roles in `ROLES` that no series was assigned to.
        rejected: `(series_uid, why)` pairs for series the rule table threw
            out outright (localiser, wrong modality, too few instances).
        warnings: Non-fatal notes -- an ambiguous series, an override that
            displaced an automatic winner, an empty study.
        patient_age_years: Patient age in years, read from `PatientAge` on
            the series assigned to each role (P1.3a: a later gatekeeper
            signal enforces "adult glioma only" intended use with this,
            reported as SCOPING, never detection). `None` when every
            assigned series lacks a readable age, or when the assigned
            series disagree with each other (see `assign_roles`'
            `warnings` for the conflicting values in that case). Has a
            default, so every existing call that builds an `IngestResult`
            without it keeps working unchanged.
        identity: Patient and examination of the chosen series, or `None`
            if it was never worked out. When `identity.conflict` is set,
            nothing was converted and `paths` is empty.
    """

    paths: dict[str, Path]
    assignments: dict[str, RoleAssignment]
    missing_roles: tuple[str, ...]
    rejected: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]
    patient_age_years: float | None = None
    identity: StudyIdentity | None = None


# ---------------------------------------------------------------------------
# The rule table.
# ---------------------------------------------------------------------------

# Rejection vocabulary. Localisers, computed images (maps, subtractions,
# projections) and non-structural (diffusion/perfusion/angio) series are never
# one of our four target roles, whatever their description otherwise looks like.
# The multi-word values are DICOM's own terms for value 3 of an MR ImageType.
# "DERIVED" and "SECONDARY" are NOT in this list: software that anonymises or
# re-saves a study writes them on every image, and all 387 real series this
# project has carry both. `_is_derived` uses them only to prefer an original
# over a copy of it.
_REJECT_IMAGE_TYPES = {
    "LOCALIZER",
    "SCOUT",
    "PROJECTION IMAGE",
    "MIP",
    "MINIP",
    "MODULUS SUBTRACT",
    "PHASE SUBTRACT",
    "SUBTRACTION",
    "SUBTRACT",
    "SUB",
    "DENSITY MAP",
    "DIFFUSION MAP",
    "PHASE MAP",
    "T1 MAP",
    "T2 MAP",
    "VELOCITY MAP",
    "ADC",
    "FA",
    "TRACEW",
    "CBF",
    "CBV",
    "MTT",
    "TTP",
    "DIFFUSION",
    "PERFUSION",
}
_REJECT_TOKENS = frozenset({"localizer", "localiser", "scout", "survey", "calibration", "ref"})
_NONSTRUCTURAL_TOKENS = frozenset(
    {"dwi", "adc", "dti", "trace", "dsc", "dce", "perfusion", "asl", "swi", "mra", "tof", "bold"}
    | {"diff", "diffusion", "perf", "ep2d", "epi", "mddw", "tensor", "fmri", "cbf", "cbv", "mtt"}
)
# DICOM's code for echo-planar imaging in ScanningSequence. Diffusion, perfusion and functional
# scans use it; the four sequences the model was trained on do not. Their timing looks like T2
# (long TE and TR, no inversion), so the name alone must not be what keeps them out.
_ECHO_PLANAR = "EP"

# Role vocabulary. Every entry here is a WHOLE token (see `normalise_tokens`)
# -- never a substring pattern -- which is what keeps "t1ce" from ever being
# read as containing "t1".
# "t2Flair" and "T2wFLAIR" without a separator are one token each, so they need their own entry.
_FLAIR_TOKENS = frozenset({"flair", "t2flair", "t2wflair"})
_T1_TOKENS = frozenset({"t1", "t1w", "mprage", "mpr", "bravo", "tfl", "spgr", "fspgr"})
_T2_TOKENS = frozenset({"t2", "t2w", "tse", "frfse", "fse"})
_CONTRAST_TOKENS = frozenset({"gd", "gad", "gadolinium", "post", "ce", "contrast", "c"})
# "T1CE" with no separator tokenises to ONE token, "t1ce" -- it can never be
# decomposed into "t1" + "ce" by `normalise_tokens`, so it needs its own
# direct rule rather than relying on the T1 + contrast combination below.
# The same holds for every other separator-free post-contrast name in common
# use: "T1wCE" (RSNA-MICCAI / Kaggle), "t1c" (BraTS 2023), "t1gd" (older BraTS
# / TCIA), "t1post", "t1wc", "t1wgd". Each is ONE token, so none can be
# decomposed into T1 + contrast. Matching stays whole-token, never substring.
# All but "t1ce" were added on 2026-12-22, AFTER the real-DICOM validation
# (experiments.md notes 55 and 75), which used explicit role overrides for
# T1wCE and is therefore unaffected.
_T1CE_DIRECT_TOKENS = frozenset({"t1ce", "t1wce", "t1c", "t1wc", "t1gd", "t1wgd", "t1post"})

# --- Rule weights -----------------------------------------------------
# Every rule fires at most once per (header, role) and adds a fixed,
# documented amount to that role's score. `classify_series` reports every
# rule that fired as a human-readable reason and awards the role with the
# highest total. Weights are graded by how specific the evidence is: an
# explicit sequence-name token or a diagnostic TE/TR/TI combination is
# "primary" evidence and can decide a role on its own; TE/TR alone that
# merely leans one way is "support" and is deliberately too weak to decide
# anything by itself (see AMBIGUITY_MARGIN).
W_TOKEN = 3.0  # an explicit, unambiguous sequence-name token
W_TOKEN_T1CE_DIRECT = 5.0  # "t1ce" as a single token names the role outright
W_GEOMETRY_PRIMARY = 3.0  # a TE/TR/TI combination that is diagnostic alone
W_GEOMETRY_T1_SHORT = 2.0  # short TE + short TR: fairly specific to T1, weaker than a token
W_GEOMETRY_SUPPORT = 1.0  # TE/TR that reinforces other evidence but can't decide alone
W_DARK_FLUID = 2.0  # the "dark fluid" phrase, a plain-language name for FLAIR
W_CONTRAST_AGENT_FIELD = 3.0  # a non-empty DICOM contrast-agent field: hard evidence
W_CONTRAST_TOKEN = 2.0  # a post-contrast token in the description

# A role must beat its nearest rival by at least this much to win outright.
# Chosen strictly between W_GEOMETRY_SUPPORT (1.0) and W_TOKEN /
# W_GEOMETRY_PRIMARY (3.0): a lone "support" rule can never by itself put a
# role 1.5 points clear of a zero-scoring rival, so weak geometry-only
# leanings correctly come out ambiguous rather than confidently wrong, while
# a single strong token or primary geometry match always clears the bar.
AMBIGUITY_MARGIN = 1.5

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def normalise_tokens(text: str) -> tuple[str, ...]:
    """Lowercase and split free text into whole alphanumeric tokens.

    Splits on runs of non-alphanumeric characters, so every separator --
    space, underscore, hyphen, plus, slash -- breaks a token, and no rule
    anywhere in this module ever matches a short token with `in` on the raw
    string (see the module docstring for why that is banned here). A word
    with no separator inside it survives as ONE token: `"T1CE"` returns
    `("t1ce",)`, never `("t1", "ce")`.

    Args:
        text: Free-text DICOM field, e.g. a series description.

    Returns:
        Lowercase tokens in order, with empty strings dropped.
    """
    if not text:
        return ()
    return tuple(part for part in _TOKEN_SPLIT_RE.split(text.lower()) if part)


def parse_patient_age(value: str | None) -> float | None:
    """Parse a DICOM `PatientAge` (VR "AS") value into a plain number of years.

    An AS value is exactly 4 characters: a zero-padded 3-digit count
    followed by one unit character, `D` (days), `W` (weeks), `M` (months)
    or `Y` (years) -- e.g. UPENN-style `"061Y"`. Converted to years so ages
    recorded in different units become comparable: `Y -> n`, `M -> n/12`,
    `W -> n*7/365.25`, `D -> n/365.25`.

    `PatientBirthDate` is deliberately never used as a fallback here: a
    de-identification pipeline routinely blanks it (it names the patient),
    so on a real clinical study it is empty far more often than
    `PatientAge` is.

    Args:
        value: The raw `PatientAge` element, or `None` if the tag is
            absent. Tolerates surrounding whitespace and pydicom returning
            it as a plain `str`.

    Returns:
        Age in years, or `None` if `value` is `None`, empty, or not a
        well-formed 4-character AS string (e.g. `"61"`, `"xxxY"`). Never
        raises -- a malformed age must not fail ingest.
    """
    if value is None:
        return None
    text = str(value).strip()
    if len(text) != 4:
        return None

    digits, unit = text[:3], text[3]
    if not digits.isdigit():
        return None

    n = int(digits)  # "000Y" is a valid (if unusual) age of 0.0, not malformed
    if unit == "Y":
        return float(n)
    if unit == "M":
        return n / 12
    if unit == "W":
        return n * 7 / 365.25
    if unit == "D":
        return n / 365.25
    return None


def _resolve_patient_age(
    role_headers: Mapping[str, SeriesHeader],
) -> tuple[float | None, str | None]:
    """Reconcile patient age across the series `assign_roles` picked for each role.

    Only the roles that carry a parseable `PatientAge` contribute; a role
    with a missing or malformed age is simply skipped rather than treated
    as a conflict. If every contributing role agrees, that age wins. If
    two roles disagree, this refuses to guess -- P1.3a's later gatekeeper
    signal must never silently pick one age over another -- and reports a
    warning naming the values instead.

    Args:
        role_headers: role -> the winning `SeriesHeader` for that role, as
            returned by `assign_roles`.

    Returns:
        `(patient_age_years, warning)`. `warning` is `None` unless the
        assigned series disagreed, in which case `patient_age_years` is
        also `None` and `warning` names the conflicting values.
    """
    ages_by_role: dict[str, float] = {}
    for role, header in role_headers.items():
        age = parse_patient_age(header.patient_age)
        if age is not None:
            ages_by_role[role] = age

    if not ages_by_role:
        logger.debug("_resolve_patient_age: no assigned series carried a readable PatientAge.")
        return None, None

    if len(set(ages_by_role.values())) > 1:
        detail = ", ".join(f"{role}={age:.2f}y" for role, age in sorted(ages_by_role.items()))
        warning = (
            f"assigned series disagree on patient age ({detail}); " "patient_age_years set to None"
        )
        return None, warning

    return next(iter(ages_by_role.values())), None


def parse_study_date(value: str | None) -> str | None:
    """Turns a DICOM date (VR "DA", `YYYYMMDD`) into `YYYY-MM-DD`.

    Args:
        value: The raw `StudyDate` element, or `None` if the tag is absent.

    Returns:
        The ISO date, or `None` if `value` is missing, blank or not a real
        calendar date. Never raises.
    """
    text = str(value or "").strip()
    if not re.fullmatch(r"[0-9]{8}", text):
        return None
    try:
        return date(int(text[:4]), int(text[4:6]), int(text[6:])).isoformat()
    except ValueError:
        return None


def _roles_by_value(values: Mapping[str, str | None]) -> dict[str, list[str]]:
    """Groups roles by the value they carry, leaving out roles that carry none."""
    groups: dict[str, list[str]] = {}
    for role, value in values.items():
        if value is not None:
            groups.setdefault(value, []).append(role)
    return dict(sorted(groups.items()))


def _role_names(roles: Sequence[str]) -> str:
    """Roles as a reader writes them, e.g. `"FLAIR, T1CE"`."""
    return ", ".join(role.upper() for role in roles)


def resolve_study_identity(
    role_headers: Mapping[str, SeriesHeader], unused: Sequence[SeriesHeader] = ()
) -> StudyIdentity:
    """Checks that the upload is one examination of one patient.

    Looked at are the series chosen for the four roles and the series that
    would have fitted a role but lost (`unused`). The second group matters
    when a .zip holds two complete examinations: all four winners can then
    come from one of them, and the reader would never learn that the other
    was ignored. A localiser fits no role, so it cannot spoil a study.

    Two patient IDs, or two study dates, are a conflict. Two study UIDs on the
    same date are only a warning, because some scanners split one examination
    that way. A patient ID or date that some series carry and others lack is a
    warning too, since a missing value cannot be checked.

    Args:
        role_headers: role -> the winning `SeriesHeader`, as returned by
            `assign_roles`. May be empty.
        unused: Headers of the series that fit a role but were not chosen.

    Returns:
        The `StudyIdentity`. On a conflict its ID, date and UID are `None`, so
        nothing downstream can label the study with one of the two.
    """
    roles = sorted(role_headers)  # alphabetical, so a message always reads the same
    ids = {role: (role_headers[role].patient_id or "").strip() or None for role in roles}
    dates = {role: role_headers[role].study_date for role in roles}
    id_groups = _roles_by_value(ids)
    date_groups = _roles_by_value(dates)
    uids = sorted({uid for header in role_headers.values() if (uid := header.study_uid)})

    conflict = None
    if len(id_groups) > 1:
        detail = "; ".join(f"ID {key}: {_role_names(value)}" for key, value in id_groups.items())
        conflict = (
            f"The sequences in this .zip belong to different patients ({detail}). "
            "Upload one examination of one patient at a time."
        )
    elif len(date_groups) > 1:
        detail = "; ".join(f"{key}: {_role_names(value)}" for key, value in date_groups.items())
        conflict = (
            f"The sequences in this .zip come from different days ({detail}). "
            "Upload one examination at a time."
        )
    else:
        other_ids = {(h.patient_id or "").strip() for h in unused} - {"", *id_groups}
        other_dates = {h.study_date for h in unused if h.study_date} - set(date_groups)
        if id_groups and other_ids:
            found = ", ".join(sorted({*id_groups, *other_ids}))
            conflict = (
                f"This .zip holds scans of more than one patient (ID {found}). "
                "Upload one examination of one patient at a time."
            )
        elif date_groups and other_dates:
            found = ", ".join(sorted({*date_groups, *other_dates}))
            conflict = (
                f"This .zip holds more than one examination ({found}). "
                "Upload one examination at a time."
            )

    warnings: list[str] = []
    for label, values in (("patient ID", ids), ("scan date", dates)):
        missing = [role for role, value in values.items() if value is None]
        if missing and len(missing) < len(values):
            warnings.append(
                f"No {label} was found for {_role_names(missing)}, so it could not be checked "
                "against the other sequences."
            )
    if len(uids) > 1 and len(date_groups) <= 1:
        warnings.append(
            "The sequences carry more than one study number. Some scanners split one "
            "examination this way; check that they belong together."
        )

    if conflict is not None:
        return StudyIdentity(None, None, None, conflict, tuple(warnings))
    return StudyIdentity(
        patient_id=next(iter(id_groups), None),
        study_uid=uids[0] if len(uids) == 1 else None,
        study_date=next(iter(date_groups), None),
        conflict=None,
        warnings=tuple(warnings),
    )


def _is_derived(header: SeriesHeader) -> bool:
    """Whether a series says it was computed from other images (value 1 of ImageType)."""
    return bool(header.image_type) and str(header.image_type[0]).strip().upper() == "DERIVED"


def _rejection_reason(header: SeriesHeader, tokens: frozenset[str]) -> str | None:
    """Return why a series is outright not one of our four roles, or None."""
    image_types = {str(t).strip().upper() for t in header.image_type}
    hit_types = image_types & _REJECT_IMAGE_TYPES
    if hit_types:
        return f"image_type contains {sorted(hit_types)}"

    hit_reject = tokens & _REJECT_TOKENS
    if hit_reject:
        return f"description token(s) {sorted(hit_reject)} name a non-diagnostic series"

    hit_nonstructural = tokens & _NONSTRUCTURAL_TOKENS
    if hit_nonstructural:
        return (
            f"description token(s) {sorted(hit_nonstructural)} "
            "name a diffusion/perfusion/angio series"
        )

    if _ECHO_PLANAR in {str(v).strip().upper() for v in header.scanning_sequence}:
        return "echo-planar imaging (ScanningSequence EP) is used for diffusion and perfusion"

    return None


def _fits_flair_timing(header: SeriesHeader) -> bool:
    """Long TE and very long TR. An ordinary T2 has them too, so this never decides alone."""
    return (
        header.echo_time is not None
        and header.echo_time >= 80
        and header.repetition_time is not None
        and header.repetition_time >= 4000
    )


def _score_flair(
    header: SeriesHeader, tokens: frozenset[str]
) -> tuple[float, tuple[str, ...], bool]:
    """FLAIR evidence. Decided independently of T2 -- see `_score_t2`.

    Returns:
        Score, reasons, and whether something SPECIFIC to FLAIR was found (its name or its
        inversion time). Only that may cancel T2 evidence: until 2026-12-31 the timing rule
        did as well, and every ordinary T2 with a TR of 4 s or more was reported as missing.
    """
    score = 0.0
    reasons: list[str] = []

    if tokens & _FLAIR_TOKENS:
        score += W_TOKEN
        reasons.append("description contains the token 'flair'")

    if (
        header.inversion_time is not None
        and header.inversion_time > 1500
        and "IR" in header.scanning_sequence
    ):
        score += W_GEOMETRY_PRIMARY
        reasons.append(
            f"inversion-recovery sequence with TI={header.inversion_time:.0f}ms (>1500ms)"
        )

    if {"dark", "fluid"} <= tokens:
        score += W_DARK_FLUID
        reasons.append("description mentions 'dark fluid'")

    specific = score > 0
    if _fits_flair_timing(header):
        score += W_GEOMETRY_SUPPORT
        reasons.append(
            f"long TE={header.echo_time:.0f}ms/TR={header.repetition_time:.0f}ms supports FLAIR"
        )

    return score, tuple(reasons), specific


def _score_t1_weighted(
    header: SeriesHeader, tokens: frozenset[str]
) -> tuple[float, tuple[str, ...]]:
    """'Is this series T1-weighted at all' -- shared by the T1 and T1CE rules."""
    score = 0.0
    reasons: list[str] = []

    matched = tokens & _T1_TOKENS
    if matched:
        score += W_TOKEN
        reasons.append(f"description token(s) {sorted(matched)} indicate T1-weighted")

    if (
        header.echo_time is not None
        and header.echo_time < 30
        and header.repetition_time is not None
        and header.repetition_time < 1000
    ):
        score += W_GEOMETRY_T1_SHORT
        reasons.append(
            f"short TE={header.echo_time:.0f}ms/TR={header.repetition_time:.0f}ms "
            "indicates T1-weighted geometry"
        )

    return score, tuple(reasons)


def _score_contrast(header: SeriesHeader, tokens: frozenset[str]) -> tuple[float, tuple[str, ...]]:
    """Post-contrast evidence -- shared by the T1CE rule and T1's reduction."""
    score = 0.0
    reasons: list[str] = []

    if header.contrast_agent:
        score += W_CONTRAST_AGENT_FIELD
        reasons.append(f"contrast agent field is set: {header.contrast_agent!r}")

    matched = tokens & _CONTRAST_TOKENS
    if matched:
        score += W_CONTRAST_TOKEN
        reasons.append(f"description token(s) {sorted(matched)} indicate post-contrast")

    return score, tuple(reasons)


def _score_t2(
    header: SeriesHeader, tokens: frozenset[str], *, flair_evidence: bool
) -> tuple[float, tuple[str, ...]]:
    """T2 evidence. FLAIR is decided first: no T2 credit once FLAIR evidence exists."""
    if flair_evidence:
        return 0.0, ()

    score = 0.0
    reasons: list[str] = []

    matched = tokens & _T2_TOKENS
    if matched:
        score += W_TOKEN
        reasons.append(f"description token(s) {sorted(matched)} indicate T2-weighted")

    if (
        header.echo_time is not None
        and header.echo_time >= 80
        and header.repetition_time is not None
        and header.repetition_time >= 2000
        and header.inversion_time is None
    ):
        # Without a T2 name, a TR this long could also be a FLAIR whose inversion time was not
        # written down. Then the two are left level, which is reported as ambiguous.
        unsure = not matched and _fits_flair_timing(header)
        score += W_GEOMETRY_SUPPORT if unsure else W_GEOMETRY_PRIMARY
        reasons.append(
            f"long TE={header.echo_time:.0f}ms/TR={header.repetition_time:.0f}ms "
            "without an inversion time indicates T2-weighted"
        )

    return score, tuple(reasons)


def _score_t1(
    t1_evidence: float, t1_evidence_reasons: tuple[str, ...], contrast_evidence: float
) -> tuple[float, tuple[str, ...]]:
    """T1 evidence, reduced to zero once post-contrast evidence exists.

    T1CE is decided first, mirroring FLAIR-before-T2: a series that is both
    T1-weighted and post-contrast is T1CE's territory, not plain T1's.
    """
    if t1_evidence > 0 and contrast_evidence > 0:
        return 0.0, ("post-contrast evidence present; suppressing plain-T1 in favor of T1CE",)
    return t1_evidence, t1_evidence_reasons


def _score_t1ce(
    tokens: frozenset[str],
    t1_evidence: float,
    t1_evidence_reasons: tuple[str, ...],
    contrast_evidence: float,
    contrast_reasons: tuple[str, ...],
) -> tuple[float, tuple[str, ...]]:
    """T1CE evidence: the direct 't1ce' token, or T1-weighted + post-contrast together."""
    score = 0.0
    reasons: list[str] = []

    if tokens & _T1CE_DIRECT_TOKENS:
        score += W_TOKEN_T1CE_DIRECT
        matched = ", ".join(sorted(tokens & _T1CE_DIRECT_TOKENS))
        reasons.append(f"description token '{matched}' names the role directly")

    if t1_evidence > 0 and contrast_evidence > 0:
        score += t1_evidence + contrast_evidence
        reasons.extend(t1_evidence_reasons)
        reasons.extend(contrast_reasons)

    return score, tuple(reasons)


def classify_series(header: SeriesHeader) -> RoleAssignment:
    """Score one DICOM series against the four-role rule table.

    Applies the absolute rejection rules first (an image type that says
    localiser, map, subtraction or projection; a rejection token; a
    diffusion/perfusion/angio token), then scores `t1` / `t1ce` / `t2` / `flair` and
    returns the highest scorer -- or `role=None` if nothing scored at all,
    or if the top two candidates are within `AMBIGUITY_MARGIN` of each
    other, in which case the series is reported as ambiguous rather than
    guessed.

    Args:
        header: The DICOM fields this rule table reads.

    Returns:
        The winning role (or `None`), its score, and the reasons that fired.
    """
    text = " ".join((header.series_description, header.protocol_name, header.sequence_name))
    tokens = frozenset(normalise_tokens(text))

    reject_reason = _rejection_reason(header, tokens)
    if reject_reason is not None:
        return RoleAssignment(
            role=None, score=0.0, reasons=(reject_reason,), outcome=SeriesOutcome.REJECTED
        )

    flair_score, flair_reasons, flair_specific = _score_flair(header, tokens)
    t1_evidence, t1_evidence_reasons = _score_t1_weighted(header, tokens)
    contrast_evidence, contrast_reasons = _score_contrast(header, tokens)
    t2_score, t2_reasons = _score_t2(header, tokens, flair_evidence=flair_specific)
    t1_score, t1_reasons = _score_t1(t1_evidence, t1_evidence_reasons, contrast_evidence)
    t1ce_score, t1ce_reasons = _score_t1ce(
        tokens, t1_evidence, t1_evidence_reasons, contrast_evidence, contrast_reasons
    )

    role_scores: dict[str, float] = {
        "t1": t1_score,
        "t1ce": t1ce_score,
        "t2": t2_score,
        "flair": flair_score,
    }
    role_reasons: dict[str, tuple[str, ...]] = {
        "t1": t1_reasons,
        "t1ce": t1ce_reasons,
        "t2": t2_reasons,
        "flair": flair_reasons,
    }

    # Highest score first; ROLES order breaks an exact score tie so this is
    # fully deterministic regardless of dict iteration order.
    ranked = sorted(role_scores.items(), key=lambda kv: (-kv[1], ROLES.index(kv[0])))
    top_role, top_score = ranked[0]
    second_role, second_score = ranked[1]

    if top_score == 0.0:
        return RoleAssignment(
            role=None,
            score=0.0,
            reasons=(f"no rule matched any of {ROLES}",),
            outcome=SeriesOutcome.NO_EVIDENCE,
        )

    if top_score - second_score < AMBIGUITY_MARGIN:
        ambiguity = (
            f"{top_role} (score={top_score:.2f}) vs "
            f"{second_role} (score={second_score:.2f}); margin "
            f"{top_score - second_score:.2f} < {AMBIGUITY_MARGIN}"
        )
        return RoleAssignment(
            role=None,
            score=top_score,
            reasons=(ambiguity, *role_reasons[top_role], *role_reasons[second_role]),
            outcome=SeriesOutcome.AMBIGUOUS,
        )

    return RoleAssignment(
        role=top_role,
        score=top_score,
        reasons=role_reasons[top_role],
        outcome=SeriesOutcome.ASSIGNED,
    )


def assign_roles(
    headers: Sequence[SeriesHeader],
    *,
    min_instances: int,
    overrides: Mapping[str, str] | None = None,
) -> tuple[
    dict[str, SeriesHeader],
    dict[str, RoleAssignment],
    tuple[tuple[str, str], ...],
    tuple[str, ...],
]:
    """Pick one series per role out of a study's series headers.

    Rejects first (too few instances, then everything `classify_series`
    rejects outright), classifies the survivors, then for each role picks
    the highest-scoring series among those classified into it. Ties break
    by original before derived (a reformatted copy often has more slices than
    the acquisition it came from), then most instances, then lowest series
    number, then lowest series_uid --
    fully deterministic, independent of input order or of dict/set
    iteration order. A series that wins no role stays visible in the
    returned `assignments` dict (the "leftovers") rather than being
    silently dropped.

    `overrides` is applied AFTER automatic assignment and takes precedence.
    Missing roles are never raised on here -- refusing a study for a
    missing sequence is E4's job, not this function's; check the returned
    dict's keys against `ROLES` for what is missing.

    Args:
        headers: One `SeriesHeader` per series in the study. May be empty.
        min_instances: A series with fewer instances than this is rejected
            as a non-diagnostic (localiser/scout) volume.
        overrides: series_uid -> role, from a manual UI correction. Applied
            after the automatic pass and overrides it.

    Returns:
        `(role_to_header, assignments, rejected, warnings)`:
        - `role_to_header`: role -> the winning `SeriesHeader`. Missing keys
          are missing roles.
        - `assignments`: series_uid -> what was decided for every header
          given, including rejected, ambiguous and losing series.
        - `rejected`: `(series_uid, why)` for series thrown out outright.
        - `warnings`: non-fatal notes (ambiguous series, an override that
          displaced an automatic winner, an empty input).

    Raises:
        ValueError: If an override names a `series_uid` not present in
            `headers`, or a role outside `ROLES`.
    """
    assignments: dict[str, RoleAssignment] = {}
    rejected: list[tuple[str, str]] = []
    warnings: list[str] = []
    headers_by_uid: dict[str, SeriesHeader] = {h.series_uid: h for h in headers}

    if not headers:
        warnings.append("no DICOM series provided; nothing to classify")

    survivors: list[SeriesHeader] = []
    for header in headers:
        if header.n_instances < min_instances:
            reason = f"too few instances ({header.n_instances} < {min_instances})"
            assignments[header.series_uid] = RoleAssignment(
                role=None, score=0.0, reasons=(reason,), outcome=SeriesOutcome.REJECTED
            )
            rejected.append((header.series_uid, reason))
            continue

        assignment = classify_series(header)
        assignments[header.series_uid] = assignment
        if assignment.role is None:
            reason = assignment.reasons[0] if assignment.reasons else "unclassified"
            # Route on the structural outcome, never on the text of a
            # reason -- see `SeriesOutcome`'s docstring for why.
            if assignment.outcome is SeriesOutcome.REJECTED:
                rejected.append((header.series_uid, reason))
            else:
                warnings.append(f"series {header.series_uid}: {reason}")
            continue

        survivors.append(header)

    role_winner_uid: dict[str, str] = {}
    for role in ROLES:
        candidates = [h for h in survivors if assignments[h.series_uid].role == role]
        if not candidates:
            continue

        def _sort_key(h: SeriesHeader) -> tuple[float, bool, int, float, str]:
            candidate_score = assignments[h.series_uid].score
            series_number = h.series_number if h.series_number is not None else math.inf
            return (
                -candidate_score,
                _is_derived(h),
                -h.n_instances,
                series_number,
                h.series_uid,
            )

        candidates.sort(key=_sort_key)
        role_winner_uid[role] = candidates[0].series_uid

    if overrides:
        for uid, role in overrides.items():
            if uid not in headers_by_uid:
                raise ValueError(f"assign_roles: override names unknown series_uid {uid!r}")
            if role not in ROLES:
                raise ValueError(
                    f"assign_roles: override names unknown role {role!r}; expected one of {ROLES}"
                )
        for uid, role in overrides.items():
            previous_uid = role_winner_uid.get(role)
            if previous_uid is not None and previous_uid != uid:
                warnings.append(
                    f"override displaced automatic winner for role {role!r}: "
                    f"{previous_uid} -> {uid}"
                )
            role_winner_uid[role] = uid

    role_to_header = {role: headers_by_uid[uid] for role, uid in role_winner_uid.items()}
    return role_to_header, assignments, tuple(rejected), tuple(warnings)


# ---------------------------------------------------------------------------
# I/O layer. Every function below imports pydicom INSIDE its body, so this
# module is importable in the main .venv without pydicom installed at all.
# Only these functions (and their tests, via `pytest.importorskip`) need
# `.venv-clinical`.
# ---------------------------------------------------------------------------

# Generous but bounded: a single series' worth of slices should never take
# this long to convert. Chosen so a hung dcm2niix process cannot silently
# stall an ingest job forever.
_DCM2NIIX_TIMEOUT_S = 300


def _as_str_tuple(value: Any) -> tuple[str, ...]:
    """Coerce a pydicom multi-valued element (or a scalar) to a str tuple.

    pydicom's `MultiValue` is a sequence but neither a list nor a tuple. Until
    2026-12-31 this function tested for those two, so on real files
    `["SE", "IR"]` came back as the single string `"['SE', 'IR']"` and no rule
    that looks for one of its values ever fired.
    """
    if value is None:
        return ()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(str(v) for v in value)
    return (str(value),)


def _safe_float(value: Any) -> float | None:
    """Coerce a pydicom numeric element to a plain float, or None."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    """Coerce a pydicom numeric element to a plain int, or None."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _clean_text(value: Any) -> str | None:
    """A DICOM text element without surrounding blanks, or `None` if empty."""
    return str(value or "").strip() or None


def _enhanced_value(dataset: Any, places: Sequence[tuple[str, str]]) -> Any:
    """A value that enhanced (multi-frame) DICOM keeps inside a functional group.

    Args:
        dataset: The DICOM header.
        places: `(sequence, attribute)` keywords to try, in order, first in the groups shared by
            all frames, then in those of the first frame.

    Returns:
        The first value found, or `None`.
    """
    for groups in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        for group in list(getattr(dataset, groups, None) or [])[:1]:
            for sequence, attribute in places:
                items = getattr(group, sequence, None)
                value = getattr(items[0], attribute, None) if items else None
                if value is not None:
                    return value
    return None


# Files that a hospital archive converted from single slices keep unplaced values here.
_CONVERTED = (
    "UnassignedSharedConvertedAttributesSequence",
    "UnassignedPerFrameConvertedAttributesSequence",
)


def _timing(dataset: Any, attribute: str, sequence: str, enhanced_attribute: str) -> float | None:
    """TE, TR or TI in ms, from a classic or an enhanced header."""
    value = getattr(dataset, attribute, None)
    if value is None:
        value = _enhanced_value(
            dataset, [(sequence, enhanced_attribute), *((c, attribute) for c in _CONVERTED)]
        )
    if value is not None and not isinstance(value, (str, int, float)) and len(value or ()) > 0:
        value = value[0]  # InversionTimes can list several
    return _safe_float(value)


def _scanning_sequence(dataset: Any) -> tuple[str, ...]:
    """ScanningSequence, or the same information in the words of an enhanced header."""
    classic = getattr(dataset, "ScanningSequence", None)
    if classic is None:
        classic = _enhanced_value(dataset, [(c, "ScanningSequence") for c in _CONVERTED])
    if classic is not None:
        return _as_str_tuple(classic)
    pulse = str(getattr(dataset, "EchoPulseSequence", "") or "").upper()
    names = {"SPIN": ("SE",), "GRADIENT": ("GR",), "BOTH": ("SE", "GR")}.get(pulse, ())
    recovery = _enhanced_value(dataset, [("MRModifierSequence", "InversionRecovery")])
    return (*names, "IR") if str(recovery or "").upper() == "YES" else names


def _contrast_agent(dataset: Any) -> str:
    """The contrast agent's name, from either kind of header; empty if there is none."""
    classic = str(getattr(dataset, "ContrastBolusAgent", "") or "")
    items = getattr(dataset, "ContrastBolusAgentSequence", None)
    return classic or (str(getattr(items[0], "CodeMeaning", "") or "") if items else "")


def _n_images(dataset: Any) -> int:
    """How many images one file holds: its frames, or 1."""
    return max(_safe_int(getattr(dataset, "NumberOfFrames", None)) or 1, 1)


def read_series_headers(study_dir: Path) -> list[SeriesHeader]:
    """Read one `SeriesHeader` per DICOM series found under a study folder.

    Walks `study_dir` recursively, reads each file's header only (never
    pixel data -- `stop_before_pixels=True`, since this only needs
    metadata), groups files by SeriesInstanceUID, and takes the header
    fields from the first instance of each series (a clinical series shares
    one protocol across its instances). Files that are not readable DICOM
    (a DICOMDIR index, a stray README) are skipped rather than failing the
    whole study.

    Some scanners write a whole series into one "enhanced" file. Its frames are
    counted as images, and the timing values are read from the functional groups
    where such a file keeps them.

    Args:
        study_dir: Root folder of one DICOM study. May contain nested
            subdirectories, e.g. one per series.

    Returns:
        One `SeriesHeader` per distinct SeriesInstanceUID found, sorted by
        series_uid for a deterministic order.
    """
    import pydicom

    study_dir = Path(study_dir)
    series_datasets: dict[str, list[Any]] = {}
    for path in sorted(study_dir.rglob("*")):
        if not path.is_file():
            continue
        try:
            dataset = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception as exc:  # noqa: BLE001 - a study folder may hold non-DICOM files
            logger.debug("read_series_headers: skipping non-DICOM file %s: %s", path, exc)
            continue

        uid = getattr(dataset, "SeriesInstanceUID", None)
        if not uid:
            logger.debug("read_series_headers: skipping %s: no SeriesInstanceUID.", path)
            continue
        series_datasets.setdefault(str(uid), []).append(dataset)

    headers: list[SeriesHeader] = []
    for uid in sorted(series_datasets):
        datasets = series_datasets[uid]
        first = datasets[0]
        headers.append(
            SeriesHeader(
                series_uid=uid,
                series_number=_safe_int(getattr(first, "SeriesNumber", None)),
                series_description=str(getattr(first, "SeriesDescription", "") or ""),
                protocol_name=str(getattr(first, "ProtocolName", "") or ""),
                sequence_name=str(
                    getattr(first, "SequenceName", "")
                    or getattr(first, "PulseSequenceName", "")
                    or ""
                ),
                scanning_sequence=_scanning_sequence(first),
                sequence_variant=_as_str_tuple(getattr(first, "SequenceVariant", None)),
                scan_options=_as_str_tuple(getattr(first, "ScanOptions", None)),
                image_type=_as_str_tuple(getattr(first, "ImageType", None)),
                echo_time=_timing(first, "EchoTime", "MREchoSequence", "EffectiveEchoTime"),
                repetition_time=_timing(
                    first,
                    "RepetitionTime",
                    "MRTimingAndRelatedParametersSequence",
                    "RepetitionTime",
                ),
                inversion_time=_timing(
                    first, "InversionTime", "MRModifierSequence", "InversionTimes"
                ),
                contrast_agent=_contrast_agent(first),
                n_instances=sum(_n_images(d) for d in datasets),
                patient_age=str(getattr(first, "PatientAge", "") or "") or None,
                patient_id=_clean_text(getattr(first, "PatientID", None)),
                study_uid=_clean_text(getattr(first, "StudyInstanceUID", None)),
                study_date=parse_study_date(getattr(first, "StudyDate", None)),
            )
        )
    return headers


def resolve_dcm2niix(configured_path: str | None) -> Path:
    """Resolve the `dcm2niix` binary from config, or from `PATH`.

    Args:
        configured_path: An explicit path to pin a specific build, or
            `None` to search, in order, `PATH` and then the directory of
            the running interpreter (`sys.executable`'s own directory, not
            its resolved target). The second place is what makes
            `.venv-clinical/bin/uvicorn ...` work without activating the
            venv, when the pip-installed binary sits next to python.

    Returns:
        Path to the resolved `dcm2niix` executable.

    Raises:
        FileNotFoundError: If `configured_path` is set but does not exist,
            or if `configured_path` is `None` and no `dcm2niix` is on
            `PATH` or beside the interpreter. The message names the fix: build `.venv-clinical` from
            `requirements-clinical.txt`.
    """
    if configured_path:
        resolved = Path(configured_path)
        if not resolved.is_file():
            raise FileNotFoundError(
                f"resolve_dcm2niix: configured dcm2niix_path {resolved} does not exist."
            )
        return resolved

    found = shutil.which("dcm2niix")
    if found is None:
        # No .resolve(): in a venv bin/python is a symlink to the base
        # interpreter, and resolving it would leave the venv's bin directory.
        interpreter_dir = Path(sys.executable).parent
        found = shutil.which("dcm2niix", path=str(interpreter_dir))
    if found is None:
        raise FileNotFoundError(
            "resolve_dcm2niix: no 'dcm2niix' binary found on PATH or in the "
            f"interpreter directory ({interpreter_dir}). Build the clinical "
            "environment first: `uv venv --python 3.11 .venv-clinical && "
            ".venv-clinical/bin/pip install -r requirements-clinical.txt -e .`, or set "
            "clinical.ingest.dcm2niix_path explicitly in config."
        )
    return Path(found)


def convert_series(study_dir: Path, header: SeriesHeader, out_path: Path, dcm2niix: Path) -> Path:
    """Convert one DICOM series to a NIfTI file at an exact path.

    `dcm2niix` converts everything in a directory it is pointed at, and a
    real study folder mixes many series together, so this re-reads headers
    to find exactly the files belonging to `header.series_uid`, copies just
    those into a private temp directory, and runs `dcm2niix` on that
    directory alone. That also sidesteps the fact that `dcm2niix` names its
    output from a filename template rather than an exact path: with only
    one series as input, it should produce exactly one volume, which this
    function then locates and renames to `out_path`.

    Args:
        study_dir: Root folder of the DICOM study `header` was read from.
        header: The series to convert.
        out_path: Exact destination path, e.g. `<out_dir>/t1ce.nii.gz`.
        dcm2niix: Resolved path to the `dcm2niix` binary (see
            `resolve_dcm2niix`).

    Returns:
        `out_path`, once the converted file has been moved there.

    Raises:
        RuntimeError: If no file under `study_dir` matches
            `header.series_uid`, if `dcm2niix` exits non-zero (message
            includes its stderr), if it times out, or if it produces zero
            or more than one candidate volume for the series.
    """
    import pydicom

    study_dir = Path(study_dir)
    out_path = Path(out_path)

    with tempfile.TemporaryDirectory(prefix="dicom_ingest_") as tmp:
        tmp_path = Path(tmp)
        series_input_dir = ensure_dir(tmp_path / "series_input")
        series_output_dir = ensure_dir(tmp_path / "series_output")

        matched = 0
        for path in sorted(study_dir.rglob("*")):
            if not path.is_file():
                continue
            try:
                dataset = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            except Exception:  # noqa: BLE001 - non-DICOM files are simply not this series
                continue
            if str(getattr(dataset, "SeriesInstanceUID", "")) != header.series_uid:
                continue
            # Numbered: two folders of one series may both hold an "IM0001", and the second must
            # not overwrite the first.
            shutil.copy2(path, series_input_dir / f"{matched:06d}_{path.name}")
            matched += 1

        if matched == 0:
            raise RuntimeError(
                f"convert_series: no files under {study_dir} match series_uid "
                f"{header.series_uid!r} ({header.series_description!r})."
            )

        cmd = [
            str(dcm2niix),
            "-z",
            "y",  # gzip the output, matching the project's .nii.gz convention
            "-b",
            "n",  # no BIDS JSON sidecar -- we only want the volume
            "-f",
            "series",  # fixed stem; dcm2niix appends a suffix if it splits the series
            "-o",
            str(series_output_dir),
            str(series_input_dir),
        ]
        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=_DCM2NIIX_TIMEOUT_S,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"convert_series: dcm2niix failed for series {header.series_uid!r} "
                f"({header.series_description!r}): {exc.stderr}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"convert_series: dcm2niix timed out after {_DCM2NIIX_TIMEOUT_S}s for series "
                f"{header.series_uid!r} ({header.series_description!r})."
            ) from exc

        candidates = sorted(series_output_dir.glob("series*.nii.gz"))
        if len(candidates) != 1:
            raise RuntimeError(
                f"convert_series: dcm2niix produced {len(candidates)} candidate volume(s) for "
                f"series {header.series_uid!r} ({header.series_description!r}): "
                f"{[c.name for c in candidates]}; expected exactly 1."
            )

        ensure_dir(out_path.parent)
        shutil.move(str(candidates[0]), str(out_path))

    return out_path


def _build_manifest(
    study_dir: Path,
    out_dir: Path,
    paths: Mapping[str, Path],
    missing_roles: Sequence[str],
    assignments: Mapping[str, RoleAssignment],
    rejected: Sequence[tuple[str, str]],
    warnings: Sequence[str],
    patient_age_years: float | None = None,
    identity: StudyIdentity | None = None,
) -> dict[str, Any]:
    """Build the plain-dict audit trail `ingest_study` writes as JSON.

    Pulled out of `ingest_study` as its own function so the manifest's
    shape -- in particular, that every series entry carries its
    `SeriesOutcome`, not just its role -- can be tested with plain
    `RoleAssignment` values, without needing `pydicom` or a real
    `dcm2niix` binary.

    Args:
        study_dir: Root folder of the DICOM study that was ingested.
        out_dir: Directory the converted NIfTIs and manifest were written to.
        paths: role -> the NIfTI file written for it.
        missing_roles: Roles in `ROLES` that no series was assigned to.
        assignments: series_uid -> what the rule table decided for every
            series seen, including rejected, ambiguous and losing ones.
        rejected: `(series_uid, why)` pairs for series thrown out outright.
        warnings: Non-fatal notes (ambiguous series, an override, etc.).
        patient_age_years: Patient age in years reconciled across the
            assigned series (see `_resolve_patient_age`), or `None`. A
            default so every existing caller of this internal helper still
            works unchanged.
        identity: Result of `resolve_study_identity`, or `None`.

    Returns:
        A JSON-serialisable dict: the manifest.
    """
    return {
        "study_dir": str(study_dir),
        "out_dir": str(out_dir),
        "roles_written": {role: str(path) for role, path in paths.items()},
        "missing_roles": list(missing_roles),
        "patient_age_years": patient_age_years,
        "identity": None if identity is None else identity.to_dict(),
        "series": {
            uid: {
                "role": a.role,
                "score": a.score,
                "reasons": list(a.reasons),
                # `.value`, not `str(...)` or `repr(...)`: SeriesOutcome is a
                # str Enum, so `str(a.outcome)` would give "SeriesOutcome.REJECTED"
                # -- `.value` is the plain "rejected" the manifest should read.
                "outcome": a.outcome.value,
            }
            for uid, a in assignments.items()
        },
        "rejected": [{"series_uid": uid, "reason": reason} for uid, reason in rejected],
        "warnings": list(warnings),
    }


def ingest_study(cfg: Any, study_dir: Path, out_dir: Path) -> IngestResult:
    """Turn one DICOM study folder into four named NIfTIs, plus an audit trail.

    Reads `cfg.clinical.ingest` (`dcm2niix_path`, `min_instances`,
    `role_overrides`) as written in `configs/clinical/default.yaml`. Reads
    headers, assigns roles, converts each assigned series to
    `<out_dir>/<role>.nii.gz`, and writes `<out_dir>/ingest_manifest.json`
    recording every series seen, its assignment, its score and its reasons,
    plus the missing roles -- the manifest is the audit trail that must
    make a wrong assignment explainable after the fact. Also reconciles
    `PatientAge` across the assigned series (P1.3a: a later gatekeeper
    signal enforces "adult glioma only" intended use with this, reported as
    SCOPING, never detection) -- see `_resolve_patient_age`.

    Args:
        cfg: The root config (or anything exposing `cfg.clinical.ingest`
            with the fields above).
        study_dir: Root folder of the DICOM study to ingest.
        out_dir: Directory to write the converted NIfTIs and the manifest
            into. Created if it does not exist.

    Returns:
        An `IngestResult` describing what was written and decided. Missing
        roles are reported in it, never raised (refusing a study for a
        missing sequence is E4's job). If the chosen series belong to two
        patients or two days, `identity.conflict` says so, `paths` is empty
        and nothing was converted.

    Raises:
        FileNotFoundError: If `dcm2niix` cannot be resolved (see
            `resolve_dcm2niix`).
        RuntimeError: If converting an assigned series fails (see
            `convert_series`).
        ValueError: If `cfg.clinical.ingest.role_overrides` names an
            unknown series_uid or role (see `assign_roles`).
    """
    ingest_cfg = cfg.clinical.ingest
    dcm2niix = resolve_dcm2niix(ingest_cfg.dcm2niix_path)

    study_dir = Path(study_dir)
    headers = read_series_headers(study_dir)

    overrides = dict(ingest_cfg.role_overrides) if ingest_cfg.role_overrides else None
    role_headers, assignments, rejected, warnings = assign_roles(
        headers, min_instances=ingest_cfg.min_instances, overrides=overrides
    )
    missing_roles = tuple(role for role in ROLES if role not in role_headers)

    patient_age_years, age_warning = _resolve_patient_age(role_headers)
    if age_warning is not None:
        warnings = (*warnings, age_warning)

    # Before converting: a mixed study must not leave volumes on disk that a
    # later step could read.
    chosen = {header.series_uid for header in role_headers.values()}
    unused = [
        header
        for header in headers
        if header.series_uid not in chosen and assignments[header.series_uid].role is not None
    ]
    identity = resolve_study_identity(role_headers, unused)
    warnings = (*warnings, *identity.warnings)

    out_dir = ensure_dir(out_dir)
    paths: dict[str, Path] = {}
    to_convert = {} if identity.conflict is not None else role_headers
    for role, header in to_convert.items():
        out_path = out_dir / f"{role}.nii.gz"
        paths[role] = convert_series(study_dir, header, out_path, dcm2niix)

    manifest = _build_manifest(
        study_dir,
        out_dir,
        paths,
        missing_roles,
        assignments,
        rejected,
        warnings,
        patient_age_years,
        identity,
    )
    write_json(manifest, out_dir / "ingest_manifest.json")

    return IngestResult(
        paths=paths,
        assignments=assignments,
        missing_roles=missing_roles,
        rejected=rejected,
        warnings=warnings,
        patient_age_years=patient_age_years,
        identity=identity,
    )
