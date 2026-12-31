"""The refusal gate: E5. Combine every safety signal into PROCEED / CAUTION / REFUSE.

Milestone 4, Phase E, task **E5**. `docs/research/master_plan.md` principle 2 is the
reason this module exists at all: "errors multiply in a cascade -- five stages at 95%
each is 77% end-to-end -- so every stage emits a confidence and the pipeline has an
explicit REFUSE state." This module IS that state, for a pipeline whose stages are (a)
`input_qc` (E3/E4, this project's only label-free, always-on gate), (b) the QC model's
own estimate of the mask's Dice (Phase C), (c) the conformal band width (Phase B),
(d) a case-level out-of-distribution score, and (e) how unevenly bright the images are.
Each is judged independently by its own
`judge_*` function and then combined by `run_gatekeeper` -- the same "individually
public, individually tested checks composed by one entry point" shape as
`neurovision.inference.input_qc`, and for the same reason: a composite verdict that is
the only testable thing is a gate nobody can debug.

**`Severity`, `Finding` and `InputQCReport` are reused from `input_qc`, not redefined.**
Redefining them here would let the two modules silently drift about what "REFUSE" means.

**Whether the QC-model and conformal signals may drive a REFUSE is a *scientific*
question, not an engineering one**, and it is answered in
`docs/research_docs/preregistrations/preregistration_qc.md` and `configs/clinical/default.yaml`'s
`gatekeeper.enabled_signals` comment: those signals are wired in (or left out) by
config, from the *measured* result of Gate C, never from the hope that they will work.
This module enforces the mechanics of that decision -- an enabled signal that could not
be measured is a REFUSE, never a silent pass -- but does not itself decide which
signals are enabled. There are three documented exceptions. Two are about facts a study
may simply not come with: a missing patient age follows the configured
`missing_age` policy (see `judge_intended_use`), and a question to the uploader that was
never asked passes as "not asked" (see `judge_prior_treatment` and `judge_diagnosis`).
The third is `judge_uneven_brightness`: it can never refuse, so unmeasured it cautions.

**Label-free by construction.** `calibrate_thresholds` fits absolute cut points from
QUANTILES of the calibration split's own signal distribution -- never from a
ground-truth Dice. This project has already shipped a calibration reporting mask that
WAS defined from the label; it manufactured 41-57% of a reported ECE behind a green
test suite. `tests/test_gatekeeper.py::test_calibrate_thresholds_is_label_free`
introspects every public callable's signature and enforces this structurally, the same
way `input_qc`'s label-free test does.

**Direction is not configurable and lives one place per signal.** Predicted Dice is
LOW-is-bad (a low estimated Dice is a bad mask); conformal band width, the OOD score and
the strength of the brightness field are HIGH-is-bad (a wide band, a high
unlikeness-to-calibration score or a strongly shaded image is a bad case).
Getting one backwards silently inverts the gate for that signal, so each direction is
encoded in exactly one `judge_*` function, each with its own directional test.

No CUDA, no torch: this module runs no model, reads no image, and does no inference --
it only combines numbers that were computed elsewhere. numpy, pandas and this repo's
own `input_qc` module only, all already in `requirements.txt`.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurovision.inference.input_qc import InputQCReport, Severity

logger = logging.getLogger(__name__)

# The eight signals this gate knows how to judge, in the order `run_gatekeeper`
# judges and reports them (the frontend lists signals in this order, so it is
# significant and never re-sorted). An unrecognised name in
# `cfg.clinical.gatekeeper.enabled_signals` is simply never looked at, rather
# than raising, since a typo in a config that has not been re-run through
# calibration yet should not crash a demo session.
#
# `intended_use`, `prior_treatment` and `diagnosis` come last, deliberately: they are
# SCOPING rules ("is this study within what the tool was validated for"), not
# quality measurements like the other five -- see `judge_intended_use`'s
# docstring for why that distinction matters.
SIGNAL_NAMES: tuple[str, ...] = (
    "input_qc",
    "predicted_dice",
    "conformal_band",
    "ood_score",
    "uneven_brightness",
    "intended_use",
    "prior_treatment",
    "diagnosis",
)

# What the uploader can answer to "has this patient already had surgery or
# radiotherapy?".
PRIOR_TREATMENT_ANSWERS: tuple[str, ...] = ("none", "yes", "unknown")

# What the uploader can answer to "what is known about the disease?". "glioma" means known or
# suspected.
DIAGNOSIS_ANSWERS: tuple[str, ...] = ("glioma", "other", "unknown")

# `calibrate_thresholds` warns (does not raise) when the surviving calibration
# count is at or below this -- "a handful of cases" per the spec this module was
# written against. A quantile estimated from that few points is not wrong, but
# reporting it as a frozen operating point without flagging the sample size is
# how a shaky threshold becomes an invisible one.
_MIN_STABLE_CALIBRATION_N = 10


class Decision(StrEnum):
    """The gate's three possible outcomes for one case.

    Ordered PROCEED < PROCEED_WITH_CAUTION < REFUSE. Combining verdicts (in
    `run_gatekeeper` and `GateDecision`) uses the explicit `_DECISION_RANK` map
    below, never `max()`/`sorted()` on the plain string values -- see
    `_worst_decision`'s docstring for why relying on that coincidence would be
    fragile even where it happens to hold.
    """

    PROCEED = "proceed"
    PROCEED_WITH_CAUTION = "proceed_with_caution"
    REFUSE = "refuse"


# Explicit rank, never derived from string order. `input_qc.Severity` has the
# analogous table because "REFUSE" < "WARN" alphabetically actually inverts that
# enum's true order; these three `Decision` values happen not to invert under
# plain string comparison (see the module's tests), but the fix is the same
# either way -- an ordering this important must be declared, not incidental.
_DECISION_RANK: dict[Decision, int] = {
    Decision.PROCEED: 0,
    Decision.PROCEED_WITH_CAUTION: 1,
    Decision.REFUSE: 2,
}

# input_qc's Severity maps onto Decision one level for level: OK is a pass,
# WARN is a caution, REFUSE is a refusal. Declared once here so judge_input_qc
# cannot drift from this mapping across two branches.
_SEVERITY_TO_DECISION: dict[Severity, Decision] = {
    Severity.OK: Decision.PROCEED,
    Severity.WARN: Decision.PROCEED_WITH_CAUTION,
    Severity.REFUSE: Decision.REFUSE,
}


def _worst_decision(decisions: Iterable[Decision]) -> Decision:
    """The worst (highest-ranked) `Decision` in `decisions`, or PROCEED if empty.

    Args:
        decisions: Any iterable of `Decision` values, e.g. one per `SignalVerdict`.

    Returns:
        The single worst decision, by `_DECISION_RANK`.
    """
    worst = Decision.PROCEED
    for decision in decisions:
        if _DECISION_RANK[decision] > _DECISION_RANK[worst]:
            worst = decision
    return worst


def _jsonable(value: Any) -> Any:
    """Recursively convert `value` to plain, `json.dumps`-safe Python types.

    Mirrors `input_qc._jsonable` -- a numpy `bool_` or `float32` surviving into
    a `SignalVerdict.detail` dict is exactly how a long pipeline dies at its
    very last line, so every `detail` is passed through this at `to_dict` time
    rather than trusting each `judge_*` function to remember to call `float(...)`.
    """
    if isinstance(value, Decision | Severity):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):  # a numpy scalar, e.g. np.float32, np.bool_
        return value.item()
    return value


def _is_bad_number(value: Any) -> bool:
    """True if `value` is `None`, or a float that is NaN or +/-Inf.

    A NaN compared against a threshold with `<` or `>` is `False` either way --
    the exact silent-pass trap this module must not fall into (see CLAUDE.md's
    calibration-mask trap, of which this is a cousin). Every numeric `judge_*`
    check routes a value through this before comparing it to a threshold.
    """
    if value is None:
        return True
    try:
        return not math.isfinite(float(value))
    except (TypeError, ValueError):
        return True


@dataclass(frozen=True)
class GateSignals:
    """Everything `run_gatekeeper` reads for one case. Any optional field may be `None`.

    Attributes:
        input_qc: The `InputQCReport` from `neurovision.inference.input_qc.run_input_qc`,
            or `None` if it could not be produced.
        predicted_dice: region -> the QC model's estimated Dice for that region's mask
            (Phase C), or `None` if unavailable. LOW is bad.
        conformal_band: region -> the conformal prediction band's width for that region
            (Phase B), or `None` if unavailable. HIGH is bad.
        ood_score: A single case-level out-of-distribution score, higher meaning more
            unlike the calibration set, or `None` if unavailable. HIGH is bad.
        brightness_strength: How unevenly bright the images are
            (`neurovision.data.shading.Shading.scan_strength`), or `None` if it was not
            measured. HIGH is bad.
        patient_age_years: The patient's age in years, from the DICOM `PatientAge`
            tag (`neurovision.data.dicom_ingest.IngestResult.patient_age_years`), or
            `None` if the study has no recorded age (e.g. stripped by
            de-identification). Not a quality measurement -- see `judge_intended_use`.
        prior_treatment: The uploader's answer about earlier surgery or
            radiotherapy, one of `PRIOR_TREATMENT_ANSWERS`, or `None` if the
            question was never asked -- see `judge_prior_treatment`.
        diagnosis: The uploader's answer about the disease, one of
            `DIAGNOSIS_ANSWERS`, or `None` if the question was never asked --
            see `judge_diagnosis`.
    """

    input_qc: InputQCReport | None = None
    predicted_dice: Mapping[str, float] | None = None
    conformal_band: Mapping[str, float] | None = None
    ood_score: float | None = None
    brightness_strength: float | None = None
    patient_age_years: float | None = None
    prior_treatment: str | None = None
    diagnosis: str | None = None


@dataclass(frozen=True)
class SignalVerdict:
    """One signal's judgement, always emitted -- enabled or not, measured or not.

    Attributes:
        signal: One of `SIGNAL_NAMES`.
        decision: This signal's own `Decision`. Always `Decision.PROCEED` when
            `enabled` is `False` -- a disabled signal never contributes a caution
            or a refusal, it is simply not consulted.
        available: Whether the raw signal data was actually supplied, independent
            of `enabled` -- a signal can be available but disabled (measured, not
            trusted yet) or enabled but unavailable (trusted, but missing here).
        enabled: Whether `cfg.clinical.gatekeeper.enabled_signals` names this signal
            (always `True` for `input_qc`; see `run_gatekeeper`).
        message: Actionable prose, for a human operator or the UI's refusal banner.
        detail: The numbers behind the decision, JSON-serialisable once passed
            through `GateDecision.to_dict`.
    """

    signal: str
    decision: Decision
    available: bool
    enabled: bool
    message: str
    detail: dict[str, Any]


@dataclass(frozen=True)
class GateDecision:
    """The composed outcome of `run_gatekeeper`.

    Attributes:
        decision: The worst `Decision` among `verdicts`.
        verdicts: One `SignalVerdict` per signal `run_gatekeeper` judged, in the
            order `SIGNAL_NAMES` lists them.
    """

    decision: Decision
    verdicts: tuple[SignalVerdict, ...]

    def refusals(self) -> tuple[SignalVerdict, ...]:
        """Verdicts with `decision is Decision.REFUSE`."""
        return tuple(v for v in self.verdicts if v.decision is Decision.REFUSE)

    def to_dict(self) -> dict[str, Any]:
        """This decision as a plain, JSON-serialisable dict, for the job manifest and the UI."""
        return {
            "decision": self.decision.value,
            "verdicts": [
                {
                    "signal": v.signal,
                    "decision": v.decision.value,
                    "available": bool(v.available),
                    "enabled": bool(v.enabled),
                    "message": v.message,
                    "detail": _jsonable(v.detail),
                }
                for v in self.verdicts
            ],
        }


@dataclass(frozen=True)
class Thresholds:
    """Absolute cut points for the numeric signals, derived from calibration quantiles and FROZEN.

    Produced once by `calibrate_thresholds` on the frozen calibration split, written to
    `cfg.clinical.gatekeeper.thresholds` (a JSON file path or an inline mapping), and
    read back by `load_thresholds`. Never recomputed inside `run_gatekeeper` itself --
    a threshold invented at inference time is exactly the "made-up threshold that looks
    plausible" `configs/clinical/default.yaml`'s comment on this block warns against.

    Attributes:
        predicted_dice: region -> `(refuse_below, caution_below)`. A value below
            `refuse_below` REFUSEs; below `caution_below` (and at or above
            `refuse_below`) CAUTIONs; at or above `caution_below` PROCEEDs.
        conformal_band: region -> `(caution_above, refuse_above)`. A value above
            `refuse_above` REFUSEs; above `caution_above` (and at or below
            `refuse_above`) CAUTIONs; at or below `caution_above` PROCEEDs.
        ood_score: `(caution_above, refuse_above)`, same reading as `conformal_band`
            but case-level rather than per-region.
        calibration_n: The number of calibration cases the *smallest* contributing
            column actually had (after dropping NaNs) -- see `calibrate_thresholds`.
        caution_quantile: The quantile used for every CAUTION cut point.
        refuse_quantile: The quantile used for every REFUSE cut point.
    """

    predicted_dice: dict[str, tuple[float, float]]
    conformal_band: dict[str, tuple[float, float]]
    ood_score: tuple[float, float]
    calibration_n: int
    caution_quantile: float
    refuse_quantile: float

    def to_dict(self) -> dict[str, Any]:
        """This object as a plain, JSON-serialisable dict. See `from_dict` for the inverse."""
        return {
            "predicted_dice": {
                region: [float(pair[0]), float(pair[1])]
                for region, pair in self.predicted_dice.items()
            },
            "conformal_band": {
                region: [float(pair[0]), float(pair[1])]
                for region, pair in self.conformal_band.items()
            },
            "ood_score": [float(self.ood_score[0]), float(self.ood_score[1])],
            "calibration_n": int(self.calibration_n),
            "caution_quantile": float(self.caution_quantile),
            "refuse_quantile": float(self.refuse_quantile),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Thresholds:
        """Rebuild a `Thresholds` from `to_dict`'s output (or an equivalent JSON payload)."""

        def _pair(raw: Sequence[float]) -> tuple[float, float]:
            return (float(raw[0]), float(raw[1]))

        return cls(
            predicted_dice={
                str(region): _pair(pair) for region, pair in payload["predicted_dice"].items()
            },
            conformal_band={
                str(region): _pair(pair) for region, pair in payload["conformal_band"].items()
            },
            ood_score=_pair(payload["ood_score"]),
            calibration_n=int(payload["calibration_n"]),
            caution_quantile=float(payload["caution_quantile"]),
            refuse_quantile=float(payload["refuse_quantile"]),
        )


def calibrate_thresholds(
    table: pd.DataFrame,
    *,
    regions: Sequence[str],
    caution_quantile: float,
    refuse_quantile: float,
) -> Thresholds:
    """Fit absolute `Thresholds` from quantiles of a calibration split's own signal distribution.

    Label-free by construction: this function takes no ground-truth Dice or any other
    label column, only the calibration table's OWN signal values --
    `tests/test_gatekeeper.py::test_calibrate_thresholds_is_label_free` enforces this
    structurally by introspecting every public callable's signature. Reads columns
    `predicted_dice_<R>` and `conformal_band_<R>` for every `R` in `regions`, plus a
    single `ood_score` column, all required to be present in `table`.

    Args:
        table: One row per calibration case. Must contain `predicted_dice_<R>` and
            `conformal_band_<R>` for every region in `regions`, plus `ood_score`.
        regions: The regions to fit `predicted_dice` and `conformal_band` cut points
            for, e.g. `("WT", "TC")` from `cfg.clinical.gatekeeper.regions`. Must be
            non-empty.
        caution_quantile: The quantile defining the CAUTION cut point, e.g. `0.10`.
        refuse_quantile: The quantile defining the REFUSE cut point, e.g. `0.02`. Must
            be strictly less than `caution_quantile` -- the REFUSE band is the more
            extreme tail, so a rarer quantile.

    Returns:
        The fitted, frozen `Thresholds`.

    Raises:
        ValueError: If `regions` is empty; if `caution_quantile` or `refuse_quantile`
            is outside `(0, 1)`; if `refuse_quantile >= caution_quantile` (the REFUSE
            band would swallow CAUTION); if a required column for a requested region
            (or `ood_score`) is absent from `table`; or if a required column is
            entirely NaN (a NaN threshold would make every future comparison silently
            `False` -- see `_is_bad_number`).
    """
    if not regions:
        raise ValueError("calibrate_thresholds: `regions` must not be empty.")
    if not 0.0 < caution_quantile < 1.0:
        raise ValueError(
            f"calibrate_thresholds: caution_quantile must be in (0, 1), got {caution_quantile!r}."
        )
    if not 0.0 < refuse_quantile < 1.0:
        raise ValueError(
            f"calibrate_thresholds: refuse_quantile must be in (0, 1), got {refuse_quantile!r}."
        )
    if refuse_quantile >= caution_quantile:
        raise ValueError(
            "calibrate_thresholds: refuse_quantile must be strictly less than "
            f"caution_quantile (got refuse_quantile={refuse_quantile!r}, "
            f"caution_quantile={caution_quantile!r}); otherwise the REFUSE band would "
            "swallow the CAUTION band."
        )

    def _column(name: str) -> pd.Series:
        if name not in table.columns:
            raise ValueError(f"calibrate_thresholds: required column {name!r} is absent.")
        series = table[name].dropna()
        if series.empty:
            raise ValueError(
                f"calibrate_thresholds: column {name!r} is entirely NaN; a threshold "
                "cannot be calibrated from it."
            )
        return series

    calibration_ns: list[int] = []

    predicted_dice: dict[str, tuple[float, float]] = {}
    for region in regions:
        series = _column(f"predicted_dice_{region}")
        calibration_ns.append(len(series))
        # Low tail: the REFUSE cut is the rarer, more extreme (lower) quantile.
        predicted_dice[region] = (
            float(series.quantile(refuse_quantile)),
            float(series.quantile(caution_quantile)),
        )

    conformal_band: dict[str, tuple[float, float]] = {}
    for region in regions:
        series = _column(f"conformal_band_{region}")
        calibration_ns.append(len(series))
        # High tail: mirror of predicted_dice, so the REFUSE cut is 1 - refuse_quantile.
        conformal_band[region] = (
            float(series.quantile(1.0 - caution_quantile)),
            float(series.quantile(1.0 - refuse_quantile)),
        )

    ood_series = _column("ood_score")
    calibration_ns.append(len(ood_series))
    ood_score = (
        float(ood_series.quantile(1.0 - caution_quantile)),
        float(ood_series.quantile(1.0 - refuse_quantile)),
    )

    # The smallest surviving column, not the largest: a threshold is only as
    # trustworthy as its worst-supported column, and reporting the max here
    # would hide exactly the column that most needs the "tiny calibration set"
    # warning below.
    calibration_n = min(calibration_ns)
    if calibration_n <= _MIN_STABLE_CALIBRATION_N:
        logger.warning(
            "calibrate_thresholds: calibration_n=%d is a handful of cases; a quantile "
            "estimated from that few is not a stable operating point.",
            calibration_n,
        )

    return Thresholds(
        predicted_dice=predicted_dice,
        conformal_band=conformal_band,
        ood_score=ood_score,
        calibration_n=calibration_n,
        caution_quantile=float(caution_quantile),
        refuse_quantile=float(refuse_quantile),
    )


def judge_input_qc(report: InputQCReport | None, *, enabled: bool) -> SignalVerdict:
    """Judge the input QC report: `input_qc.Severity` maps directly onto `Decision`.

    Args:
        report: The `InputQCReport` from `run_input_qc`, or `None` if it could not be
            produced.
        enabled: Whether this signal is consulted. `run_gatekeeper` always passes
            `True` here -- input QC is the only signal that can detect a study the
            model must never see at all, and cannot be turned off by config.

    Returns:
        A `"input_qc"` `SignalVerdict`. REFUSE if `enabled` and `report is None`;
        otherwise `report.verdict` mapped through `_SEVERITY_TO_DECISION`. Every
        REFUSE and WARN finding's check id and message is carried into `detail` so
        the reason survives into `GateDecision.to_dict()` for the UI's refusal banner.
    """
    if not enabled:
        return SignalVerdict(
            signal="input_qc",
            decision=Decision.PROCEED,
            available=report is not None,
            enabled=False,
            message="input_qc was not enabled; not consulted.",
            detail={},
        )
    if report is None:
        return SignalVerdict(
            signal="input_qc",
            decision=Decision.REFUSE,
            available=False,
            enabled=True,
            message=(
                "input_qc is enabled but no InputQCReport was supplied; a study cannot "
                "be admitted without it."
            ),
            detail={},
        )

    refusal_reasons = [f"{f.check}: {f.message}" for f in report.refusals()]
    warning_reasons = [f"{f.check}: {f.message}" for f in report.warnings()]
    detail = {
        "input_qc_verdict": report.verdict.value,
        "refusal_reasons": refusal_reasons,
        "warning_reasons": warning_reasons,
    }
    if refusal_reasons:
        message = f"Input QC refused: {'; '.join(refusal_reasons)}"
    elif warning_reasons:
        message = f"Input QC warned: {'; '.join(warning_reasons)}"
    else:
        message = "Input QC passed all checks."

    return SignalVerdict(
        signal="input_qc",
        decision=_SEVERITY_TO_DECISION[report.verdict],
        available=True,
        enabled=True,
        message=message,
        detail=detail,
    )


def _judge_region_signal(
    *,
    signal: str,
    values: Mapping[str, float] | None,
    thresholds: Mapping[str, tuple[float, float]] | None,
    regions: Sequence[str],
    enabled: bool,
    low_is_bad: bool,
) -> SignalVerdict:
    """Shared machinery for `judge_predicted_dice` and `judge_conformal_band`.

    Both are "the worst across a per-region mapping, judged against a per-region
    absolute threshold pair" -- the only difference is which side of the pair is
    the REFUSE cut and which direction is bad. That direction is the ONE thing
    kept out of this shared function and fixed in each public `judge_*` wrapper
    instead, so a reader auditing the low-is-bad/high-is-bad question never has
    to trace it through a shared branch -- see the module docstring.

    Args:
        signal: `"predicted_dice"` or `"conformal_band"`, for messages and the
            returned `SignalVerdict.signal`.
        values: region -> measured value, or `None` if unmeasured.
        thresholds: region -> `(low_cut, high_cut)`, or `None` if uncalibrated.
        regions: The regions to judge. Must be non-empty when `enabled`.
        enabled: Whether this signal is consulted.
        low_is_bad: `True` for predicted_dice (a REFUSE below `low_cut`, i.e. the
            first element of the pair is `refuse_below`); `False` for
            conformal_band and ood_score (a REFUSE above `high_cut`, the second
            element of the pair is `refuse_above`).

    Returns:
        A `SignalVerdict` whose decision is the worst across `regions`.

    Raises:
        ValueError: If `enabled` and `regions` is empty, or if `enabled` and any
            region in `regions` has no entry in `thresholds` (or `thresholds` is
            `None` outright) -- a missing calibrated threshold is never invented.
    """
    if not enabled:
        return SignalVerdict(
            signal=signal,
            decision=Decision.PROCEED,
            available=values is not None,
            enabled=False,
            message=f"{signal} was not enabled; not consulted.",
            detail={},
        )
    if not regions:
        raise ValueError(f"{signal}: `regions` must not be empty when this signal is enabled.")

    for region in regions:
        if thresholds is None or region not in thresholds:
            raise ValueError(
                f"{signal}: no calibrated threshold for region {region!r} (thresholds is "
                "None, or missing this region). Run calibrate_thresholds / "
                "scripts/calibrate_gatekeeper.py before enabling this signal -- a "
                "threshold is never invented at inference time."
            )

    if values is None:
        return SignalVerdict(
            signal=signal,
            decision=Decision.REFUSE,
            available=False,
            enabled=True,
            message=f"{signal} is enabled but was not measured for this case.",
            detail={"regions": list(regions)},
        )

    per_region_decision: dict[str, Decision] = {}
    per_region_detail: dict[str, dict[str, Any]] = {}
    for region in regions:
        low_cut, high_cut = thresholds[region]
        if region not in values:
            per_region_decision[region] = Decision.REFUSE
            per_region_detail[region] = {"reason": "region missing from measured values"}
            continue
        value = values[region]
        if _is_bad_number(value):
            per_region_decision[region] = Decision.REFUSE
            per_region_detail[region] = {"value": None, "reason": "value is missing or non-finite"}
            continue
        value = float(value)
        if low_is_bad:
            # predicted_dice: low_cut = refuse_below, high_cut = caution_below.
            if value < low_cut:
                decision = Decision.REFUSE
            elif value < high_cut:
                decision = Decision.PROCEED_WITH_CAUTION
            else:
                decision = Decision.PROCEED
        else:
            # conformal_band: low_cut = caution_above, high_cut = refuse_above.
            if value > high_cut:
                decision = Decision.REFUSE
            elif value > low_cut:
                decision = Decision.PROCEED_WITH_CAUTION
            else:
                decision = Decision.PROCEED
        per_region_decision[region] = decision
        per_region_detail[region] = {
            "value": value,
            "low_cut": float(low_cut),
            "high_cut": float(high_cut),
            "decision": decision.value,
        }

    worst = _worst_decision(per_region_decision.values())
    bad_regions = [r for r, d in per_region_decision.items() if d is not Decision.PROCEED]
    message = f"{signal}: worst region decision is {worst.value}"
    if bad_regions:
        message += f" ({', '.join(bad_regions)})"
    return SignalVerdict(
        signal=signal,
        decision=worst,
        available=True,
        enabled=True,
        message=message,
        detail={"per_region": per_region_detail},
    )


def judge_predicted_dice(
    values: Mapping[str, float] | None,
    thresholds: Mapping[str, tuple[float, float]] | None,
    regions: Sequence[str],
    *,
    enabled: bool,
) -> SignalVerdict:
    """Judge the QC model's per-region predicted Dice. LOW is bad.

    Args:
        values: region -> the QC model's predicted Dice, or `None` if unmeasured.
        thresholds: region -> `(refuse_below, caution_below)`, i.e.
            `Thresholds.predicted_dice`, or `None` if uncalibrated.
        regions: The regions to judge, e.g. `cfg.clinical.gatekeeper.regions`.
        enabled: Whether this signal is consulted.

    Returns:
        A `"predicted_dice"` `SignalVerdict`, worst across `regions`.
    """
    return _judge_region_signal(
        signal="predicted_dice",
        values=values,
        thresholds=thresholds,
        regions=regions,
        enabled=enabled,
        low_is_bad=True,
    )


def judge_conformal_band(
    values: Mapping[str, float] | None,
    thresholds: Mapping[str, tuple[float, float]] | None,
    regions: Sequence[str],
    *,
    enabled: bool,
) -> SignalVerdict:
    """Judge the conformal prediction band's per-region width. HIGH is bad.

    Args:
        values: region -> the band width, or `None` if unmeasured.
        thresholds: region -> `(caution_above, refuse_above)`, i.e.
            `Thresholds.conformal_band`, or `None` if uncalibrated.
        regions: The regions to judge, e.g. `cfg.clinical.gatekeeper.regions`.
        enabled: Whether this signal is consulted.

    Returns:
        A `"conformal_band"` `SignalVerdict`, worst across `regions`.
    """
    return _judge_region_signal(
        signal="conformal_band",
        values=values,
        thresholds=thresholds,
        regions=regions,
        enabled=enabled,
        low_is_bad=False,
    )


def judge_ood_score(
    value: float | None,
    thresholds: tuple[float, float] | None,
    *,
    enabled: bool,
) -> SignalVerdict:
    """Judge the case-level out-of-distribution score. HIGH is bad.

    Args:
        value: The OOD score for this case, or `None` if unmeasured.
        thresholds: `(caution_above, refuse_above)`, i.e. `Thresholds.ood_score`, or
            `None` if uncalibrated.
        enabled: Whether this signal is consulted.

    Returns:
        A `"ood_score"` `SignalVerdict`.

    Raises:
        ValueError: If `enabled` and `thresholds is None` -- a threshold is never
            invented at inference time.
    """
    signal = "ood_score"
    if not enabled:
        return SignalVerdict(
            signal=signal,
            decision=Decision.PROCEED,
            available=value is not None,
            enabled=False,
            message=f"{signal} was not enabled; not consulted.",
            detail={},
        )
    if thresholds is None:
        raise ValueError(
            f"{signal}: no calibrated threshold (thresholds is None). Run "
            "calibrate_thresholds / scripts/calibrate_gatekeeper.py before enabling "
            "this signal -- a threshold is never invented at inference time."
        )
    if value is None:
        return SignalVerdict(
            signal=signal,
            decision=Decision.REFUSE,
            available=False,
            enabled=True,
            message=f"{signal} is enabled but was not measured for this case.",
            detail={},
        )
    if _is_bad_number(value):
        return SignalVerdict(
            signal=signal,
            decision=Decision.REFUSE,
            available=True,
            enabled=True,
            message=f"{signal} is enabled but its value is non-finite.",
            detail={"value": None},
        )

    value = float(value)
    caution_above, refuse_above = thresholds
    if value > refuse_above:
        decision = Decision.REFUSE
    elif value > caution_above:
        decision = Decision.PROCEED_WITH_CAUTION
    else:
        decision = Decision.PROCEED

    return SignalVerdict(
        signal=signal,
        decision=decision,
        available=True,
        enabled=True,
        message=f"{signal}: {decision.value} (value={value}).",
        detail={
            "value": value,
            "caution_above": float(caution_above),
            "refuse_above": float(refuse_above),
            "decision": decision.value,
        },
    )


def judge_uneven_brightness(
    strength: float | None, caution_above: float, *, enabled: bool
) -> SignalVerdict:
    """Judge how unevenly bright the images are. HIGH is bad; the worst verdict is a caution.

    Many shaded scans are still outlined well, so this signal never refuses. For the same
    reason an enabled strength that could not be measured cautions, where the other numeric
    signals refuse.

    Args:
        strength: Strength of the brightness field, or `None` if unmeasured.
        caution_above: Limit, from clean validation scans
            (`docs/research_docs/protocols/shading_protocol.md`).
        enabled: Whether this signal is consulted.

    Returns:
        An `"uneven_brightness"` `SignalVerdict`.
    """
    signal = "uneven_brightness"
    if not enabled:
        return SignalVerdict(
            signal=signal,
            decision=Decision.PROCEED,
            available=strength is not None,
            enabled=False,
            message=f"{signal} was not enabled; not consulted.",
            detail={},
        )
    if _is_bad_number(strength):
        return SignalVerdict(
            signal=signal,
            decision=Decision.PROCEED_WITH_CAUTION,
            available=False,
            enabled=True,
            message=(
                "Whether the brightness is even could not be measured. Look for shading across "
                "the images before you trust the outline."
            ),
            detail={},
        )
    strength, caution_above = float(strength), float(caution_above)
    numbers = f"(strength {strength:.2f}, limit {caution_above:.2f})"
    if strength > caution_above:
        decision = Decision.PROCEED_WITH_CAUTION
        message = (
            f"The brightness changes across the images more than in nearly all scans the tool was "
            f"tested on {numbers}. On scans shaded like this the outline was often wrong without "
            "any other warning. Compare it closely with the images."
        )
    else:
        decision = Decision.PROCEED
        message = f"The brightness is even enough {numbers}."
    return SignalVerdict(
        signal=signal,
        decision=decision,
        available=True,
        enabled=True,
        message=message,
        detail={"value": strength, "caution_above": caution_above, "decision": decision.value},
    )


def judge_intended_use(
    age_years: float | None,
    *,
    min_age_years: float,
    missing_age: str,
    enabled: bool,
) -> SignalVerdict:
    """Judge whether this study is within the tool's intended use: adult glioma only.

    This is a SCOPING rule, never a detection rule -- it does not measure the
    quality of a mask or an input, it labels whether the case is the kind of
    case the tool was validated for at all. That distinction matters because a
    rule that simply refuses every child scores 100% on a paediatric cohort BY
    CONSTRUCTION, which would look like a safety win while measuring nothing;
    see the module docstring's link to `docs/research_docs/preregistrations/preregistration_qc.md`
    for the same reasoning applied to the other signals.

    `missing_age` governs the DOCUMENTED EXCEPTION (author decision
    2026-09-26) to this module's general "an enabled signal that arrives as
    `None` is a REFUSE" rule: age is routinely stripped by de-identification,
    and refusing every anonymised study for a labelling rule would make the
    tool unusable on public data, so a missing age defaults to CAUTION rather
    than REFUSE. Both policies are supported so a deployment that must be
    strict about scope (`"refuse"`) is not blocked by this module.

    Args:
        age_years: The patient's age in years (`GateSignals.patient_age_years`),
            or `None` if not recorded. A NaN or infinite value is treated the
            same as `None` -- see `_is_bad_number`.
        min_age_years: The youngest age counted as "adult", e.g. `18`, from
            `cfg.clinical.gatekeeper.intended_use.min_age_years`.
        missing_age: The policy for a missing/non-finite age: `"caution"` or
            `"refuse"`, from `cfg.clinical.gatekeeper.intended_use.missing_age`.
        enabled: Whether this signal is consulted.

    Returns:
        A `"intended_use"` `SignalVerdict`. PROCEED if `age_years >=
        min_age_years`; REFUSE if `age_years < min_age_years`; on a missing or
        non-finite age, CAUTION or REFUSE per `missing_age`.

    Raises:
        ValueError: If `enabled` and `missing_age` is neither `"caution"` nor
            `"refuse"` -- an unrecognised policy is never silently treated as
            either one.
    """
    signal = "intended_use"
    if not enabled:
        return SignalVerdict(
            signal=signal,
            decision=Decision.PROCEED,
            available=age_years is not None,
            enabled=False,
            message=f"{signal} was not enabled; not consulted.",
            detail={},
        )
    if missing_age not in ("caution", "refuse"):
        raise ValueError(
            f"{signal}: missing_age must be 'caution' or 'refuse', got {missing_age!r}."
        )

    # NaN/inf is not a real age either, so it is folded into the same "missing"
    # branch as None rather than silently comparing false against min_age_years
    # (the same trap `_is_bad_number` exists to guard against elsewhere).
    if _is_bad_number(age_years):
        decision = Decision.PROCEED_WITH_CAUTION if missing_age == "caution" else Decision.REFUSE
        return SignalVerdict(
            signal=signal,
            decision=decision,
            available=False,
            enabled=True,
            message=(
                "No patient age was given (not in the scan files, not typed in at upload). "
                "The tool is validated for adults only, so a study without an age "
                + ("needs caution." if missing_age == "caution" else "is refused.")
            ),
            detail={
                "age_years": None,
                "min_age_years": float(min_age_years),
                "missing_age_policy": missing_age,
            },
        )

    age = float(age_years)
    if age < min_age_years:
        decision = Decision.REFUSE
        message = f"outside intended use: adult glioma only (age {age:g} y < {min_age_years:g} y)."
    else:
        decision = Decision.PROCEED
        message = f"{signal}: age {age:g} y meets the adult minimum of {min_age_years:g} y."

    return SignalVerdict(
        signal=signal,
        decision=decision,
        available=True,
        enabled=True,
        message=message,
        detail={
            "age_years": age,
            "min_age_years": float(min_age_years),
            "missing_age_policy": missing_age,
        },
    )


def _judge_answer(
    signal: str,
    answer: str | None,
    *,
    policies: Mapping[str, str],
    messages: Mapping[str | None, str],
    enabled: bool,
) -> SignalVerdict:
    """The rule behind every question put to the uploader.

    Args:
        signal: Name of the signal.
        answer: The answer, or `None` if the question was never asked. `None` passes.
        policies: Answer -> `"refuse"` or `"caution"`. An answer without a policy passes.
        messages: Every allowed answer, and `None`, -> the sentence shown to the reader.
        enabled: Whether this signal is consulted.

    Returns:
        A `SignalVerdict`; `available` is `True` only for a definite answer.

    Raises:
        ValueError: If `answer` is not a known answer, or `enabled` and a policy is
            neither `"refuse"` nor `"caution"`.
    """
    if answer not in messages:
        known = [key for key in messages if key is not None]
        raise ValueError(f"{signal}: answer must be one of {known} or None, got {answer!r}.")
    available = answer not in (None, "unknown")
    if not enabled:
        return SignalVerdict(
            signal=signal,
            decision=Decision.PROCEED,
            available=available,
            enabled=False,
            message=f"{signal} was not enabled; not consulted.",
            detail={},
        )
    decisions = {"caution": Decision.PROCEED_WITH_CAUTION, "refuse": Decision.REFUSE}
    for name, policy in policies.items():
        if policy not in decisions:
            raise ValueError(f"{signal}: if_{name} must be 'refuse' or 'caution', got {policy!r}.")
    return SignalVerdict(
        signal=signal,
        decision=decisions[policies[answer]] if answer in policies else Decision.PROCEED,
        available=available,
        enabled=True,
        message=messages[answer],
        detail={"answer": answer, **{f"if_{k}_policy": v for k, v in policies.items()}},
    )


def judge_prior_treatment(
    answer: str | None,
    *,
    if_yes: str,
    if_unknown: str,
    enabled: bool,
) -> SignalVerdict:
    """Judge whether the scan was taken before any surgery or radiotherapy.

    A SCOPING rule like `judge_intended_use`: the model was trained only on
    scans from before surgery, and nothing in the images is checked for this,
    so the tool relies on what the uploader says.

    `None` is the DOCUMENTED EXCEPTION to this module's "an enabled signal that
    arrives as `None` is a REFUSE" rule. It means the question was never asked,
    which only happens when research scripts replay cases saved earlier
    (`neurovision.analysis.error_budget`). It passes with `available=False`, so
    that every published number can still be reproduced. A live upload always
    supplies an answer, `"unknown"` if the uploader gave none.

    Args:
        answer: One of `PRIOR_TREATMENT_ANSWERS`, or `None`.
        if_yes: Policy for `"yes"`: `"refuse"` or `"caution"`, from
            `cfg.clinical.gatekeeper.prior_treatment.if_yes`.
        if_unknown: Policy for `"unknown"`, same two values.
        enabled: Whether this signal is consulted.

    Returns:
        A `"prior_treatment"` `SignalVerdict`. `available` is `True` only for a
        definite answer (`"none"` or `"yes"`).

    Raises:
        ValueError: If `answer` is not a known answer, or `enabled` and either
            policy is not `"refuse"` or `"caution"`.
    """
    return _judge_answer(
        "prior_treatment",
        answer,
        policies={"yes": if_yes, "unknown": if_unknown},
        messages={
            None: "Earlier treatment was not asked about for this case.",
            "none": "This patient was marked as not having had surgery or radiotherapy.",
            "yes": (
                "This scan was marked as taken after surgery or radiotherapy. The model has only "
                "learned scans from before treatment, so its outline cannot be trusted here."
            ),
            "unknown": (
                "Nobody said whether this patient has already had surgery or radiotherapy. The "
                "model has only learned scans from before treatment."
            ),
        },
        enabled=enabled,
    )


def judge_diagnosis(
    answer: str | None,
    *,
    if_other: str,
    if_unknown: str,
    enabled: bool,
) -> SignalVerdict:
    """Judge whether the disease is the one the model has learned: glioma.

    A SCOPING rule like `judge_prior_treatment`, with the same exception for a
    question that was never asked. A hospital sees more brain metastases than
    gliomas, and nothing in the images is checked for the disease.

    Args:
        answer: One of `DIAGNOSIS_ANSWERS`, or `None`.
        if_other: Policy for `"other"`: `"refuse"` or `"caution"`, from
            `cfg.clinical.gatekeeper.diagnosis.if_other`.
        if_unknown: Policy for `"unknown"`, same two values.
        enabled: Whether this signal is consulted.

    Returns:
        A `"diagnosis"` `SignalVerdict`. `available` is `True` only for a definite
        answer (`"glioma"` or `"other"`).

    Raises:
        ValueError: If `answer` is not a known answer, or `enabled` and either
            policy is not `"refuse"` or `"caution"`.
    """
    return _judge_answer(
        "diagnosis",
        answer,
        policies={"other": if_other, "unknown": if_unknown},
        messages={
            None: "The disease was not asked about for this case.",
            "glioma": "This was marked as a glioma, known or suspected.",
            "other": (
                "This was marked as another disease than a glioma. The model has only learned "
                "gliomas, so its outline cannot be trusted here."
            ),
            "unknown": (
                "Nobody said whether this is a glioma. The model has only learned gliomas, and "
                "a metastasis, a lymphoma or an abscess can look alike."
            ),
        },
        enabled=enabled,
    )


def load_thresholds(cfg: Any) -> Thresholds | None:
    """Load calibrated `Thresholds` from `cfg.clinical.gatekeeper.thresholds`.

    Args:
        cfg: The root config, exposing `cfg.clinical.gatekeeper.thresholds` as one
            of: `None` (uncalibrated), a mapping (as `Thresholds.to_dict()` produces),
            or a string path to a JSON file holding that same mapping.

    Returns:
        The loaded `Thresholds`, or `None` if `cfg.clinical.gatekeeper.thresholds`
        is `None`.

    Raises:
        FileNotFoundError: If `cfg.clinical.gatekeeper.thresholds` is a string path
            and no file exists there. Names the path.
        TypeError: If `cfg.clinical.gatekeeper.thresholds` is neither `None`, a
            mapping, nor a string.
    """
    raw = cfg.clinical.gatekeeper.thresholds
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return Thresholds.from_dict(raw)
    if isinstance(raw, str):
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"load_thresholds: thresholds file not found: {path}")
        payload = json.loads(path.read_text())
        return Thresholds.from_dict(payload)
    raise TypeError(
        "load_thresholds: cfg.clinical.gatekeeper.thresholds must be None, a mapping, "
        f"or a path string, got {type(raw)!r}."
    )


def run_gatekeeper(
    cfg: Any,
    signals: GateSignals,
    thresholds: Thresholds | None = None,
) -> GateDecision:
    """Judge every signal and combine the worst into one `GateDecision`.

    Reads `cfg.clinical.gatekeeper` (see `configs/clinical/default.yaml`) -- NOT
    `cfg.gatekeeper`, which does not exist at the composed config path.

    `input_qc` is always judged as enabled, regardless of
    `cfg.clinical.gatekeeper.enabled_signals`: it is the only signal that can detect
    a study the model must never see at all, so omitting it from config is treated
    as an oversight, logged, and overridden rather than honoured.

    Args:
        cfg: The root config, exposing `cfg.clinical.gatekeeper` with
            `enabled_signals` and `regions`.
        signals: The measured (or unmeasured) signals for this case.
        thresholds: The calibrated `Thresholds` to judge the numeric signals
            against. If `None` (the default), loaded from `cfg` via
            `load_thresholds` -- pass an explicit `Thresholds` to bypass `cfg`
            entirely (e.g. in a test, or a calibration dry run).

    Returns:
        The combined `GateDecision`: `decision` is the worst across all
        signals' `SignalVerdict`s, `verdicts` holds one per signal in
        `SIGNAL_NAMES` order.

    Raises:
        ValueError: Propagated from a `judge_*` call -- an enabled numeric signal
            with an empty `regions` list, or with no calibrated threshold.
    """
    gk_cfg = cfg.clinical.gatekeeper
    configured = {str(name) for name in gk_cfg.enabled_signals}
    if "input_qc" not in configured:
        logger.warning(
            "run_gatekeeper: cfg.clinical.gatekeeper.enabled_signals omits 'input_qc'; "
            "enabling it anyway -- it is the only signal that can detect a study the "
            "model must never see at all."
        )

    regions = [str(r) for r in gk_cfg.regions]

    if thresholds is None:
        thresholds = load_thresholds(cfg)

    pd_thresholds = thresholds.predicted_dice if thresholds is not None else None
    cb_thresholds = thresholds.conformal_band if thresholds is not None else None
    ood_thresholds = thresholds.ood_score if thresholds is not None else None

    brightness_enabled = "uneven_brightness" in configured
    brightness_cfg = getattr(gk_cfg, "uneven_brightness", None)
    brightness_limit = None if brightness_cfg is None else brightness_cfg.caution_above
    if brightness_enabled and brightness_limit is None:
        raise ValueError(
            "run_gatekeeper: 'uneven_brightness' is in enabled_signals but "
            "cfg.clinical.gatekeeper.uneven_brightness.caution_above is not set -- a threshold "
            "is never invented at inference time."
        )

    intended_use_enabled = "intended_use" in configured
    intended_use_cfg = getattr(gk_cfg, "intended_use", None)
    if intended_use_cfg is None:
        if intended_use_enabled:
            # Same philosophy as the numeric signals' thresholds: an enabled
            # signal with no configured operating point is never given a
            # made-up one, it raises. Only a DISABLED signal may fall back to
            # a safe default, since that default is then never actually used
            # to judge anything.
            raise ValueError(
                "run_gatekeeper: 'intended_use' is in enabled_signals but "
                "cfg.clinical.gatekeeper.intended_use is missing; add the "
                "min_age_years/missing_age block to config -- a threshold is "
                "never invented at inference time."
            )
        min_age_years = 18.0
        missing_age_policy = "caution"
    else:
        min_age_years = float(intended_use_cfg.min_age_years)
        missing_age_policy = str(intended_use_cfg.missing_age)

    prior_treatment_enabled = "prior_treatment" in configured
    prior_treatment_cfg = getattr(gk_cfg, "prior_treatment", None)
    if prior_treatment_cfg is None:
        if prior_treatment_enabled:
            raise ValueError(
                "run_gatekeeper: 'prior_treatment' is in enabled_signals but "
                "cfg.clinical.gatekeeper.prior_treatment is missing; add the "
                "if_yes/if_unknown block to config."
            )
        # Never used to judge anything, since the signal is disabled.
        if_yes, if_unknown = "refuse", "caution"
    else:
        if_yes = str(prior_treatment_cfg.if_yes)
        if_unknown = str(prior_treatment_cfg.if_unknown)

    diagnosis_enabled = "diagnosis" in configured
    diagnosis_cfg = getattr(gk_cfg, "diagnosis", None)
    if diagnosis_cfg is None:
        if diagnosis_enabled:
            raise ValueError(
                "run_gatekeeper: 'diagnosis' is in enabled_signals but "
                "cfg.clinical.gatekeeper.diagnosis is missing; add the "
                "if_other/if_unknown block to config."
            )
        if_other, if_disease_unknown = "refuse", "caution"  # never used: the signal is disabled
    else:
        if_other = str(diagnosis_cfg.if_other)
        if_disease_unknown = str(diagnosis_cfg.if_unknown)

    verdicts = (
        judge_input_qc(signals.input_qc, enabled=True),
        judge_predicted_dice(
            signals.predicted_dice,
            pd_thresholds,
            regions,
            enabled="predicted_dice" in configured,
        ),
        judge_conformal_band(
            signals.conformal_band,
            cb_thresholds,
            regions,
            enabled="conformal_band" in configured,
        ),
        judge_ood_score(
            signals.ood_score,
            ood_thresholds,
            enabled="ood_score" in configured,
        ),
        judge_uneven_brightness(
            signals.brightness_strength,
            math.inf if brightness_limit is None else float(brightness_limit),
            enabled=brightness_enabled,
        ),
        judge_intended_use(
            signals.patient_age_years,
            min_age_years=min_age_years,
            missing_age=missing_age_policy,
            enabled=intended_use_enabled,
        ),
        judge_prior_treatment(
            signals.prior_treatment,
            if_yes=if_yes,
            if_unknown=if_unknown,
            enabled=prior_treatment_enabled,
        ),
        judge_diagnosis(
            signals.diagnosis,
            if_other=if_other,
            if_unknown=if_disease_unknown,
            enabled=diagnosis_enabled,
        ),
    )

    overall = _worst_decision(v.decision for v in verdicts)
    if overall is Decision.REFUSE:
        logger.warning(
            "run_gatekeeper: REFUSE -- %s",
            "; ".join(
                f"{v.signal}: {v.message}" for v in verdicts if v.decision is Decision.REFUSE
            ),
        )
    else:
        logger.debug("run_gatekeeper: decision=%s", overall.value)

    return GateDecision(decision=overall, verdicts=verdicts)
