"""M5 of the site onboarding kit: the one-page report a site reads, plus files a tool can read.

Everything printed here comes from the result tables of M1-M4 and the volume-range check. Sentences
are built by small pure functions from those tables, so no number is ever typed by hand. The report
is Markdown only.

Outputs (all in `out_dir`):
    site_report.md        the one page (summary, numbered sections, limitations, provenance)
    site_thresholds.json  thresholds and gate lambda to install, the volume-range advice, provenance
    frozen_bound.csv, recalibration.csv, gate.csv, ood_cases.csv   the four input tables
    volume_check.csv      the fifth table, only when the volume range was checked
    label_check.csv       the sixth, only when the cautious BraTS threshold was tested
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurovision.onboarding.label_check import ALARM, BAD_MASK, NO_ALARM
from neurovision.onboarding.recalibrate import UNRESTORABLE_MESSAGE
from neurovision.onboarding.shift_check import OODCheck
from neurovision.onboarding.site_cohort import SiteCohort
from neurovision.onboarding.volume_check import USE_LOCAL

logger = logging.getLogger(__name__)

__all__ = ["write_site_report"]

_DASH = "—"
_BORDERLINE_FOOTNOTE = (
    "† fitted on all k cases it meets α, but refitted on half the cases it does not reliably, "
    "so treat as borderline."
)
_GUARANTEES = ("crc", "rcps")
_HELD_BACK = "ruins the mask"
_VOLUME_NOTE = (
    "The shipped range was fitted on scans before treatment and only on preprocessed images, so "
    "it does not cover what a DICOM front end loses."
)
_LABEL_NOTE = (
    "This is the BraTS threshold fitted at half the promised miss rate. It needs no local fit, so "
    "a site can start with it. The alarm means the promise is broken here, most likely because the "
    "outlines mean something else; it sounds falsely in at most 1 of 10 sites. No alarm is not a "
    "proof: ten cases expose a changed label, not a small excess."
)
_LIMITATIONS = (
    "With k cases the intervals are wide; read them, not just the point estimates.",
    "Cross-fit estimates are retrospective, not prospective validation.",
    "Only preprocessed (BraTS-format) inputs were assessed; the DICOM front end is not assessed.",
    "The OOD check is frozen on BraTS training data.",
    "Research software, not for clinical use.",
)
_FILES = {
    "report": "site_report.md",
    "thresholds": "site_thresholds.json",
    "frozen_bound": "frozen_bound.csv",
    "recalibration": "recalibration.csv",
    "gate": "gate.csv",
    "ood_cases": "ood_cases.csv",
}
_VOLUME_FILE = "volume_check.csv"
_LABEL_FILE = "label_check.csv"


# ----------------------------------------------------------------------------- formatting


def _is_missing(value: Any) -> bool:
    """True for None and NaN (and +-inf, which is never a printable result)."""
    if value is None:
        return True
    try:
        return not math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _num(value: Any, digits: int = 3) -> str:
    """Formats a number with fixed decimals; NaN/None become an em dash."""
    return _DASH if _is_missing(value) else f"{float(value):.{digits}f}"


def _count(value: Any) -> str:
    """Formats a whole-number quantity (e.g. k_needed); NaN/None become an em dash."""
    return _DASH if _is_missing(value) else str(int(round(float(value))))


def _interval(lo: Any, hi: Any) -> str:
    """Formats a confidence interval as `[lo, hi]`; em dash if either end is missing."""
    if _is_missing(lo) or _is_missing(hi):
        return _DASH
    return f"[{_num(lo)}, {_num(hi)}]"


def _pm(value: Any, mcse: Any) -> str:
    """Formats `value ± mcse`; just the value if the standard error is missing."""
    if _is_missing(value):
        return _DASH
    return _num(value) if _is_missing(mcse) else f"{_num(value)} ± {_num(mcse)}"


def _lam(value: Any) -> str:
    """Formats a gate lambda; +inf means accept every case, so it is not a missing value."""
    if value is not None and float(value) == math.inf:
        return "∞ (accepts all)"
    return _num(value)


def _text(value: Any) -> str:
    """Formats a string cell; missing becomes an em dash."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return _DASH
    return str(value)


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Renders a GitHub-style Markdown table (no `tabulate` dependency)."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    """Converts numpy / pandas scalars and containers to plain JSON types; NaN/inf -> None."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not math.isfinite(float(value)) else float(value)
    if value is None or isinstance(value, str):
        return value
    return str(value)


# ----------------------------------------------------------------------------- summary lines


def _q1_sentence(ood: OODCheck) -> str:
    """Q1: does the site look like the training data?"""
    s = ood.summary
    parts = []
    for name, label in (("caution", "CAUTION or worse"), ("refuse", "REFUSE")):
        parts.append(
            f"{label} {_num(s[f'{name}_rate'])} {_interval(s[f'{name}_ci_lo'], s[f'{name}_ci_hi'])}"
            f" vs {_num(s[f'{name}_expected'])} on BraTS val ({s[f'{name}_verdict']})"
        )
    return (
        "Q1 Does the site look like the training data? Frozen OOD flags: " + "; ".join(parts) + "."
    )


def _q2_sentence(frozen: pd.DataFrame) -> str:
    """Q2: does the shipped bound hold? Names every VIOLATED cell with its numbers."""
    violated = frozen[frozen["verdict"] == "VIOLATED"]
    if violated.empty:
        counts = frozen["verdict"].value_counts()
        tally = ", ".join(f"{n} {v}" for v, n in counts.items())
        return (
            "Q2 Does the shipped bound hold? "
            f"It was not violated in any of {len(frozen)} cells ({tally})."
        )
    cells = [
        f"{r.region} at α={_num(r.alpha, 2)} ({str(r.guarantee).upper()}; "
        f"miss rate {_num(r.mean_miss_rate, 2)} {_interval_2(r.ci_lo, r.ci_hi)})"
        for r in violated.itertuples(index=False)
    ]
    return (
        "Q2 Does the shipped bound hold? The shipped bound was violated for "
        + "; ".join(cells)
        + "."
    )


def _interval_2(lo: Any, hi: Any) -> str:
    """Two-decimal interval, for the summary sentences."""
    if _is_missing(lo) or _is_missing(hi):
        return _DASH
    return f"[{_num(lo, 2)}, {_num(hi, 2)}]"


def _delta_from(provenance: Mapping[str, Any]) -> float | None:
    """The RCPS delta, from `provenance["delta"]` or the logged config; None if absent."""
    config = provenance.get("config")
    value = provenance.get("delta")
    if value is None and isinstance(config, Mapping):
        value = config.get("delta")
    return None if _is_missing(value) else float(value)


def _install_rows(
    recal: pd.DataFrame,
    install_guarantee: str,
    min_mask_dice: float,
    volume_ratio_range: tuple[float, float],
) -> tuple[pd.Series, pd.Series]:
    """Which rows a site should install, and which it must not although the bound holds.

    A bound on MISSED tumour can be met by drawing nearly everything, so a FEASIBLE row is only
    installed when its mask is still usable. A missing Dice or volume ratio counts as not usable.

    Returns:
        `(install, held_back)`, boolean, aligned with `recal`. Both are False for rows that are
        not of the install guarantee or not FEASIBLE.
    """
    candidate = (recal["guarantee"].astype(str).str.lower() == install_guarantee) & (
        recal["verdict"] == "FEASIBLE"
    )
    low, high = volume_ratio_range
    usable = (recal["dice_median"] >= min_mask_dice) & recal["volume_ratio_median"].between(
        low, high
    )  # NaN compares False; `between` includes both ends
    return candidate & usable, candidate & ~usable


def _row_quality(row: Any) -> str:
    """`WT/0.20 (Dice 0.90, volume x0.99)` for one recalibration row."""
    return (
        f"{row.region}/{_num(row.alpha, 2)} (Dice {_num(row.dice_median, 2)}, "
        f"volume x{_num(row.volume_ratio_median, 2)})"
    )


def _held_back_sentence(
    rows: pd.DataFrame, min_mask_dice: float, volume_ratio_range: tuple[float, float]
) -> str:
    """One sentence naming the rows whose bound holds only with an unusable mask, and why."""
    low, high = volume_ratio_range
    groups: dict[str, list[str]] = {}
    for r in rows.itertuples(index=False):
        if _is_missing(r.dice_median) or _is_missing(r.volume_ratio_median):
            reason = "has no measurable quality"
        elif r.volume_ratio_median > high:
            reason = "draws far too much"
        elif r.volume_ratio_median < low:
            reason = "draws far too little"
        else:  # size is fine, so it was the Dice that failed
            reason = f"overlaps the reference too poorly (Dice below {_num(min_mask_dice, 2)})"
        groups.setdefault(reason, []).append(_row_quality(r))
    parts = "; ".join(f"the mask {why} at {', '.join(cells)}" for why, cells in groups.items())
    return f" Do not install these, because the bound holds there only while {parts}."


def _install_sentence(
    recal: pd.DataFrame,
    install_guarantee: str,
    delta: float | None,
    min_mask_dice: float,
    volume_ratio_range: tuple[float, float],
) -> str:
    """Says plainly which rows to install (or that there are none yet), and which to hold back."""
    name = install_guarantee.upper()
    candidates = recal[recal["guarantee"].astype(str).str.lower() == install_guarantee]
    install, held = _install_rows(recal, install_guarantee, min_mask_dice, volume_ratio_range)
    held_text = (
        _held_back_sentence(recal[held], min_mask_dice, volume_ratio_range) if held.any() else ""
    )
    if not install.any():
        if held.any():  # more cases would not repair a mask that is too large
            return f" No threshold to install: no FEASIBLE {name} row gives a usable mask." + (
                held_text
            )
        return (
            f" No threshold to install yet: no {name} row is FEASIBLE. "
            "See the k needed column for how many cases each row needs."
        )
    cells = "; ".join(_row_quality(r) for r in recal[install].itertuples(index=False))
    promise = (
        f"at most a {_num(delta, 2)}-chance"
        if delta is not None
        else "a small, bounded chance"  # delta unknown: do not invent a number
    )
    return (
        f" Install the {name} thresholds marked yes in section 3: {int(install.sum())} of "
        f"{len(candidates)}: {cells}. They promise, for this site, {promise} that the miss rate "
        "exceeds alpha."
        + held_text
        + (
            " CRC rows are for reference: CRC promises the miss rate only on average over many "
            "recalibrations, and with few cases its threshold can be optimistic."
            if install_guarantee == "rcps"
            else " RCPS rows are for reference: they are the stricter, high-probability promise."
        )
    )


def _q3_sentence(
    recal: pd.DataFrame,
    install_guarantee: str,
    delta: float | None,
    min_mask_dice: float,
    volume_ratio_range: tuple[float, float],
) -> str:
    """Q3: can recalibration restore it, and at what cost?"""
    counts = recal["verdict"].value_counts()
    tally = ", ".join(f"{n} {v}" for v, n in counts.items())
    sentence = f"Q3 Can recalibration restore it? Of {len(recal)} cells: {tally}."
    needs = recal[recal["verdict"] == "NEEDS_MORE_CASES"]["k_needed"].dropna()
    if not needs.empty:
        sentence += f" Cells needing more cases need up to {_count(needs.max())}."
    return sentence + _install_sentence(
        recal, install_guarantee, delta, min_mask_dice, volume_ratio_range
    )


def _q5_sentence(volume: pd.DataFrame) -> str:
    """Q5: can a printed volume be trusted here? One clause per region."""
    parts = [
        f"{r.region}: the shipped {_num(100 * r.level, 0)}% range covered {r.shipped_covered} of "
        f"{r.k} cases ({r.shipped_verdict}), so {r.advice}."
        for r in volume.itertuples(index=False)
    ]
    return "Q5 Can a printed volume be trusted here? " + " ".join(parts)


def _q6_sentence(label: pd.DataFrame) -> str:
    """Q6: can the cautious BraTS threshold be used without a local fit?"""

    def cells(advice: str) -> str:
        hit = label[label["advice"] == advice]
        return ", ".join(f"{r.region} at {_num(r.alpha, 2)}" for r in hit.itertuples(index=False))

    return (
        "Q6 Can the cautious BraTS threshold be used without a local fit? "
        f"Yes, as a start: {cells(NO_ALARM) or 'none'}. Alarm, the promise is broken here: "
        f"{cells(ALARM) or 'none'}. Ruins the mask: {cells(BAD_MASK) or 'none'}."
    )


def _q4_sentence(gate: pd.DataFrame) -> str:
    """Q4: which refusal gate?"""
    parts = [f"β={_num(r.beta, 2)}: {r.recommendation}" for r in gate.itertuples(index=False)]
    return "Q4 Which refusal gate? " + "; ".join(parts) + "."


def _summary_lines(
    ood: OODCheck,
    frozen: pd.DataFrame,
    recal: pd.DataFrame,
    gate: pd.DataFrame,
    install_guarantee: str,
    delta: float | None,
    min_mask_dice: float,
    volume_ratio_range: tuple[float, float],
    volume: pd.DataFrame | None,
    label: pd.DataFrame | None,
) -> list[str]:
    """The Summary bullets, plus the verbatim UNRESTORABLE message when any cell needs it."""
    lines = [f"- {f(x)}" for f, x in ((_q1_sentence, ood), (_q2_sentence, frozen))]
    q3 = _q3_sentence(recal, install_guarantee, delta, min_mask_dice, volume_ratio_range)
    lines += [f"- {q3}", f"- {_q4_sentence(gate)}"]
    if volume is not None:
        lines.append(f"- {_q5_sentence(volume)}")
    if label is not None:
        lines.append(f"- {_q6_sentence(label)}")
    if (recal["verdict"] == "UNRESTORABLE").any():
        regions = sorted(set(recal.loc[recal["verdict"] == "UNRESTORABLE", "region"]))
        lines.append(f"- UNRESTORABLE ({', '.join(regions)}): {UNRESTORABLE_MESSAGE}")
    return lines


# ----------------------------------------------------------------------------- sections


def _ood_section(ood: OODCheck) -> str:
    s = ood.summary
    rows = [
        [
            label,
            _num(s[f"{name}_rate"]),
            _interval(s[f"{name}_ci_lo"], s[f"{name}_ci_hi"]),
            _num(s[f"{name}_expected"]),
            _text(s[f"{name}_verdict"]),
        ]
        for name, label in (("caution", "CAUTION or worse"), ("refuse", "REFUSE"))
    ]
    table = _md_table(["Flag", "Site rate", "95% CI", "Expected (BraTS val)", "Verdict"], rows)
    return f"Cases scored: {int(s['n'])}.\n\n{table}"


def _bound_section(frozen: pd.DataFrame) -> str:
    rows = [
        [
            _text(r.region),
            _num(r.alpha, 2),
            str(r.guarantee).upper(),
            _num(r.threshold),
            _num(r.mean_miss_rate),
            _interval(r.ci_lo, r.ci_hi),
            _text(r.verdict),
            _num(r.dice_mean),
            _num(r.volume_ratio_mean),
        ]
        for r in frozen.itertuples(index=False)
    ]
    headers = [
        "Region",
        "α",
        "Guarantee",
        "Threshold",
        "Miss rate",
        "95% CI",
        "Verdict",
        "Dice",
        "Volume ratio",
    ]
    return _md_table(headers, rows)


def _has_values(recal: pd.DataFrame, column: str) -> bool:
    """True if the optional column exists and has at least one non-NaN value."""
    return column in recal.columns and bool(recal[column].notna().any())


def _is_install_guarantee(recal: pd.DataFrame, install_guarantee: str) -> pd.Series:
    """True for rows of the install guarantee (any verdict); used only to order the table."""
    return recal["guarantee"].astype(str).str.lower() == install_guarantee


def _floor_range(row: Mapping[str, Any]) -> str:
    """`floor_lo–floor_hi` to 3 decimals; a dash if either column is missing or NaN."""
    lo, hi = row.get("floor_lo"), row.get("floor_hi")
    if _is_missing(lo) or _is_missing(hi):
        return "-"
    return f"{_num(lo)}–{_num(hi)}"


def _recal_section(
    recal: pd.DataFrame,
    install_guarantee: str,
    min_mask_dice: float,
    volume_ratio_range: tuple[float, float],
) -> str:
    show_hours = _has_values(recal, "hours_k_needed")
    show_ref = _has_values(recal, "reference_k_min")
    show_ref_hours = _has_values(recal, "reference_hours_min")
    headers = [
        "Region", "α", "Guarantee", "Install", "Threshold", "Floor range", "Verdict", "k needed",
        "Held-out risk ± MCSE", "Restoration", "Dice", "Volume ratio", "Over-draw",
    ]  # fmt: skip
    if show_hours:
        headers.append("Hours (k needed)")
    if show_ref:
        headers.append("Reference k")
    if show_ref_hours:
        headers.append("Reference hours")
    footnote = False
    rows = []
    # Install-guarantee rows first; sort_values(kind="stable") keeps the original order otherwise.
    flags = _is_install_guarantee(recal, install_guarantee)
    ordered = recal.assign(_first=~flags).sort_values("_first", kind="stable")
    installs, held = _install_rows(ordered, install_guarantee, min_mask_dice, volume_ratio_range)
    for r, installable, held_back in zip(ordered.to_dict("records"), installs, held):
        borderline = r["verdict"] == "FEASIBLE" and r["restoration_class"] != "RESTORED"
        footnote = footnote or borderline
        row = [
            _text(r["region"]),
            _num(r["alpha"], 2),
            str(r["guarantee"]).upper(),
            "yes" if installable else f"no: {_HELD_BACK}" if held_back else "no",
            _num(r["threshold"]),
            _floor_range(r),
            _text(r["verdict"]),
            _count(r["k_needed"]),
            _pm(r["heldout_risk"], r["heldout_mcse"]),
            _text(r["restoration_class"]) + (" †" if borderline else ""),
            _num(r["dice_median"]),
            _num(r["volume_ratio_median"]),
            _num(r.get("overdraw_mean")),
        ]
        if show_hours:
            row.append(_num(r["hours_k_needed"], 1))
        if show_ref:
            row.append(f"{_count(r['reference_k_min'])}–{_count(r['reference_k_max'])}")
        if show_ref_hours:
            row.append(f"{_num(r['reference_hours_min'], 1)}–{_num(r['reference_hours_max'], 1)}")
        rows.append(row)
    text = _md_table(headers, rows)
    return text + (f"\n\n{_BORDERLINE_FOOTNOTE}" if footnote else "")


def _gate_section(gate: pd.DataFrame) -> str:
    headers = [
        "β", "Site fit (λ, coverage)", "Cross-fit (coverage, risk)", "Shipped gate on this site",
        "Recommendation", "k needed",
    ]  # fmt: skip
    rows = []
    for r in gate.to_dict("records"):
        site = (
            f"λ={_lam(r['site_lam'])}, cov {_num(r['site_coverage'])}"
            if r["site_feasible"]
            else "infeasible"
        )
        cross = f"cov {_num(r['cv_coverage'])}, risk {_num(r['cv_risk'])}"
        shipped = (
            f"{_text(r['shipped_verdict'])}: λ={_lam(r['shipped_lam'])}, "
            f"cov {_num(r['shipped_coverage'])}, risk {_num(r['shipped_risk'])} "
            f"{_interval(r['shipped_cp_lo'], r['shipped_cp_hi'])}"
        )
        rows.append(
            [
                _num(r["beta"], 2),
                site,
                cross,
                shipped,
                _text(r["recommendation"]),
                _count(r["k_needed"]),
            ]
        )
    return _md_table(headers, rows)


def _volume_section(volume: pd.DataFrame) -> str:
    headers = [
        "Region", "Shipped range covers", "95% CI", "Verdict", "Misses: too small / too large",
        "Upper/lower factor", "Local factor", "Held-out share of the local range", "Advice",
    ]  # fmt: skip
    rows = [
        [
            _text(r.region),
            f"{_num(r.shipped_share)} ({r.shipped_covered} of {r.k})",
            _interval(r.shipped_ci_lo, r.shipped_ci_hi),
            _text(r.shipped_verdict),
            # "Too small": the reference lies above the range, the tool measured too little.
            f"{r.n_reference_above} / {r.n_reference_below}",
            _num(r.shipped_factor, 2),
            _num(r.local_factor, 2),
            _pm(r.local_heldout_share, r.local_heldout_mcse),
            _text(r.advice),
        ]
        for r in volume.itertuples(index=False)
    ]
    return _md_table(headers, rows) + f"\n\n{_VOLUME_NOTE}"


def _label_section(label: pd.DataFrame) -> str:
    headers = [
        "Region", "α", "Cases", "Threshold", "Miss rate", "Evidence (alarm at 10)", "Dice",
        "Volume ratio", "Advice",
    ]  # fmt: skip
    rows = [
        [
            _text(r.region),
            _num(r.alpha, 2),
            _count(r.k),
            _num(r.threshold),
            _num(r.mean_miss_rate),
            _num(r.e_value, 2) if _is_missing(r.e_value) or r.e_value < 1000 else "over 1000",
            _num(r.dice_median),
            _num(r.volume_ratio_median),
            _text(r.advice),
        ]
        for r in label.itertuples(index=False)
    ]
    return _md_table(headers, rows) + f"\n\n{_LABEL_NOTE}"


def _frozen_hashes(
    cohort: SiteCohort, ood: OODCheck, provenance: Mapping[str, Any]
) -> dict[str, str]:
    """Name -> SHA-256 (or count string) of every frozen input the kit read."""
    hashes = {f"cohort: {k}": str(v) for k, v in cohort.sha256_inputs.items()}
    for key in ("model_sha256", "thresholds_sha256"):
        if key in ood.summary:
            hashes[f"ood: {key}"] = str(ood.summary[key])
    for name, digest in (provenance.get("frozen_files") or {}).items():
        hashes[str(name)] = str(digest)
    return hashes


def _provenance_section(
    site_name: str, cohort: SiteCohort, ood: OODCheck, provenance: Mapping[str, Any]
) -> str:
    lines = [
        f"- Site: {site_name}",
        f"- Model: {cohort.model}",
        f"- k (cases): {len(cohort.case_ids)}",
        f"- Case ids: {len(cohort.case_ids)}",
        f"- Git SHA: {_text(provenance.get('git_sha'))}",
        f"- UTC time: {_text(provenance.get('utc_time'))}",
        "- Frozen inputs (SHA-256 or count):",
    ]
    lines += [
        f"  - {name}: `{digest}`"
        for name, digest in _frozen_hashes(cohort, ood, provenance).items()
    ]
    return "\n".join(lines)


def _limitations(install_guarantee: str) -> tuple[str, ...]:
    """The fixed limitations plus the line saying which guarantee is installed."""
    other = "RCPS" if install_guarantee == "crc" else "CRC"
    kind = (
        "high-probability, per site"
        if install_guarantee == "rcps"
        else "on average over many recalibrations"
    )
    return _LIMITATIONS + (
        f"{other} thresholds are shown for reference only; the installed thresholds are "
        f"{install_guarantee.upper()} ({kind}).",
    )


def _render_report(
    site_name: str,
    cohort: SiteCohort,
    ood: OODCheck,
    frozen: pd.DataFrame,
    recal: pd.DataFrame,
    gate: pd.DataFrame,
    provenance: Mapping[str, Any],
    install_guarantee: str,
    min_mask_dice: float,
    volume_ratio_range: tuple[float, float],
    volume: pd.DataFrame | None,
    label: pd.DataFrame | None,
) -> str:
    """Assembles the Markdown page in its fixed section order."""
    delta = _delta_from(provenance)
    summary = _summary_lines(
        ood,
        frozen,
        recal,
        gate,
        install_guarantee,
        delta,
        min_mask_dice,
        volume_ratio_range,
        volume,
        label,
    )
    sections = [
        f"# Site onboarding report: {site_name}",
        "## Summary\n\n" + "\n".join(summary),
        "## 1. Shift check\n\n" + _ood_section(ood),
        "## 2. Shipped bound\n\n" + _bound_section(frozen),
        "## 3. Recalibration\n\n"
        + _recal_section(recal, install_guarantee, min_mask_dice, volume_ratio_range),
        "## 4. Refusal gate\n\n" + _gate_section(gate),
        *([] if volume is None else ["## 5. Volume range\n\n" + _volume_section(volume)]),
        *([] if label is None else ["## 6. Cautious start\n\n" + _label_section(label)]),
        "## Limitations\n\n" + "\n".join(f"- {t}" for t in _limitations(install_guarantee)),
        "## Provenance\n\n" + _provenance_section(site_name, cohort, ood, provenance),
    ]
    return "\n\n".join(sections) + "\n"


# ----------------------------------------------------------------------------- JSON


def _gate_lambda(row: Mapping[str, Any]) -> Any:
    """Site lambda if the recommendation is the site gate, else the shipped lambda."""
    return row["site_lam"] if row["recommendation"] == "use site gate" else row["shipped_lam"]


def _build_thresholds(
    site_name: str,
    cohort: SiteCohort,
    ood: OODCheck,
    recal: pd.DataFrame,
    gate: pd.DataFrame,
    provenance: Mapping[str, Any],
    install_guarantee: str,
    min_mask_dice: float,
    volume_ratio_range: tuple[float, float],
    volume: pd.DataFrame | None,
) -> dict[str, Any]:
    """The machine-readable bundle. `threshold` is set only on rows to install (the install
    guarantee AND FEASIBLE AND a usable mask); the fitted value of every row is in
    `fitted_threshold_not_for_install`.
    """
    rules = recal["verdict_rule"].dropna().unique() if "verdict_rule" in recal.columns else []
    installs, held = _install_rows(recal, install_guarantee, min_mask_dice, volume_ratio_range)
    bundle = {
        "site": site_name,
        "model": cohort.model,
        "install_guarantee": install_guarantee,
        "verdict_rule": str(rules[0]) if len(rules) else None,
        "thresholds": [
            {
                "region": r["region"],
                "alpha": r["alpha"],
                "guarantee": r["guarantee"],
                # Install-safety: only an install row exposes a threshold to install. The fitted
                # value of any other row is kept under a name that says not to install it.
                "install": bool(installable),
                "threshold": r["threshold"] if installable else None,
                "fitted_threshold_not_for_install": r["threshold"],
                "verdict": r["verdict"],
                # Older recal frames have no floor columns; None keeps the schema stable.
                "floor_lo": r.get("floor_lo"),
                "floor_hi": r.get("floor_hi"),
                **({"held_back": _HELD_BACK} if held_back else {}),
            }
            for r, installable, held_back in zip(recal.to_dict("records"), installs, held)
        ],
        "gates": [
            {
                "beta": r["beta"],
                "recommendation": r["recommendation"],
                # +inf (accept every case) must not read as "no gate", so it gets its own flag.
                "lam": _gate_lambda(r),
                "accept_all": bool(_gate_lambda(r) == math.inf),
            }
            for r in gate.to_dict("records")
        ],
        "provenance": {
            "k": len(cohort.case_ids),
            "n_case_ids": len(cohort.case_ids),
            "git_sha": provenance.get("git_sha"),
            "utc_time": provenance.get("utc_time"),
            "frozen_hashes": _frozen_hashes(cohort, ood, provenance),
            "extra": {
                k: v
                for k, v in provenance.items()
                if k not in ("git_sha", "utc_time", "frozen_files")
            },
        },
    }
    if volume is not None:
        bundle["volume_interval"] = {
            r["region"]: {
                "advice": r["advice"],
                "level": r["level"],
                # A number to use only when the advice says so.
                "local_q": r["local_q"] if r["advice"] == USE_LOCAL else None,
                "k": r["k"],
            }
            for r in volume.to_dict("records")
        }
    return bundle


# ----------------------------------------------------------------------------- entry point


def write_site_report(
    out_dir: Path,
    *,
    site_name: str,
    cohort: SiteCohort,
    ood: OODCheck,
    frozen: pd.DataFrame,
    recal: pd.DataFrame,
    gate: pd.DataFrame,
    provenance: Mapping[str, Any],
    overwrite: bool = False,
    install_guarantee: str = "rcps",
    min_mask_dice: float = 0.70,
    volume_ratio_range: tuple[float, float] = (0.75, 1.25),
    volume: pd.DataFrame | None = None,
    label: pd.DataFrame | None = None,
) -> dict[str, Path]:
    """Writes the Markdown report, the JSON bundle and the four input tables as CSV.

    Args:
        out_dir: Output directory (created if missing); comes from config.
        site_name: Name shown in the report title.
        cohort: The M1 site cohort (model, case ids, input hashes).
        ood: M2 `ood_check` result.
        frozen: M2 `frozen_bound_check` table.
        recal: M3 `recalibrate_site` table.
        gate: M4 `site_gate` table.
        provenance: `git_sha`, `utc_time` and optionally `frozen_files` (name -> SHA-256);
            anything else is copied into the JSON under `provenance.extra`.
        overwrite: Replace existing output files instead of raising.
        install_guarantee: `"rcps"` (default) or `"crc"`: the guarantee whose FEASIBLE rows a
            site should install. Other rows stay in the report for reference.
        min_mask_dice: A FEASIBLE row is installed only if the median Dice of its mask is at
            least this.
        volume_ratio_range: ... and its median mask/reference volume ratio lies in this range
            (both ends included).
        volume: `volume_check` table, or None to leave section 5, Q5, the CSV and the JSON key out.
        label: `label_check` table, or None to leave section 6, Q6 and its CSV out.

    Returns:
        Keys `report`, `thresholds`, `frozen_bound`, `recalibration`, `gate`, `ood_cases` (and
        `volume_check`, `label_check` when those tables are given) mapped to the written paths.

    Raises:
        ValueError: `install_guarantee` is not "crc" or "rcps".
        FileExistsError: An output file exists and `overwrite` is False. Nothing is written then.
    """
    if install_guarantee not in _GUARANTEES:
        raise ValueError(
            f"install_guarantee must be one of {_GUARANTEES}, got {install_guarantee!r}"
        )
    out_dir = Path(out_dir)
    paths = {key: out_dir / name for key, name in _FILES.items()}
    if volume is not None:
        paths["volume_check"] = out_dir / _VOLUME_FILE
    if label is not None:
        paths["label_check"] = out_dir / _LABEL_FILE
    existing = [p for p in paths.values() if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"refusing to overwrite {[p.name for p in existing]}; pass overwrite=True."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    rule = (install_guarantee, min_mask_dice, volume_ratio_range, volume)
    paths["report"].write_text(
        _render_report(site_name, cohort, ood, frozen, recal, gate, provenance, *rule, label),
        encoding="utf-8",
    )
    # allow_nan=False makes any NaN that slipped past `_jsonable` an error instead of invalid JSON.
    bundle = _jsonable(_build_thresholds(site_name, cohort, ood, recal, gate, provenance, *rule))
    paths["thresholds"].write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")
    frozen.to_csv(paths["frozen_bound"], index=False)
    recal.to_csv(paths["recalibration"], index=False)
    gate.to_csv(paths["gate"], index=False)
    ood.table.to_csv(paths["ood_cases"], index=False)
    if volume is not None:
        volume.to_csv(paths["volume_check"], index=False)
    else:  # a table from an earlier run would no longer belong to this report
        (out_dir / _VOLUME_FILE).unlink(missing_ok=True)
    if label is not None:
        label.to_csv(paths["label_check"], index=False)
    else:
        (out_dir / _LABEL_FILE).unlink(missing_ok=True)
    logger.info("site report written to %s", out_dir)
    return paths
