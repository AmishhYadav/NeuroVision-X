"""M5 of the site onboarding kit: the one-page report a site reads, plus files a tool can read.

Everything printed here comes from the result tables of M1-M4. Sentences are built by small pure
functions from those tables, so no number is ever typed by hand. The report is Markdown only.

Outputs (all in `out_dir`):
    site_report.md        the one page (summary, four numbered sections, limitations, provenance)
    site_thresholds.json  thresholds and gate lambda to install, plus provenance
    frozen_bound.csv, recalibration.csv, gate.csv, ood_cases.csv   the four input tables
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

from neurovision.onboarding.recalibrate import UNRESTORABLE_MESSAGE
from neurovision.onboarding.shift_check import OODCheck
from neurovision.onboarding.site_cohort import SiteCohort

logger = logging.getLogger(__name__)

__all__ = ["write_site_report"]

_DASH = "—"
_BORDERLINE_FOOTNOTE = (
    "† fitted on all k cases it meets α; refitted on half the cases it does not reliably "
    "— treat as borderline."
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


def _q3_sentence(recal: pd.DataFrame) -> str:
    """Q3: can recalibration restore it, and at what cost?"""
    counts = recal["verdict"].value_counts()
    tally = ", ".join(f"{n} {v}" for v, n in counts.items())
    sentence = f"Q3 Can recalibration restore it? Of {len(recal)} cells: {tally}."
    feasible = recal[recal["verdict"] == "FEASIBLE"]
    if not feasible.empty:
        sentence += (
            f" Where feasible, the median mask Dice at the recommended threshold is "
            f"{_num(feasible['dice_median'].median(skipna=True), 2)} and the median volume ratio "
            f"is {_num(feasible['volume_ratio_median'].median(skipna=True), 2)}."
        )
    needs = recal[recal["verdict"] == "NEEDS_MORE_CASES"]["k_needed"].dropna()
    if not needs.empty:
        sentence += f" Cells needing more cases need up to {_count(needs.max())}."
    return sentence


def _q4_sentence(gate: pd.DataFrame) -> str:
    """Q4: which refusal gate?"""
    parts = [f"β={_num(r.beta, 2)}: {r.recommendation}" for r in gate.itertuples(index=False)]
    return "Q4 Which refusal gate? " + "; ".join(parts) + "."


def _summary_lines(
    ood: OODCheck, frozen: pd.DataFrame, recal: pd.DataFrame, gate: pd.DataFrame
) -> list[str]:
    """The Summary bullets, plus the verbatim UNRESTORABLE message when any cell needs it."""
    lines = [f"- {f(x)}" for f, x in ((_q1_sentence, ood), (_q2_sentence, frozen))]
    lines += [f"- {_q3_sentence(recal)}", f"- {_q4_sentence(gate)}"]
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


def _recal_section(recal: pd.DataFrame) -> str:
    show_hours = _has_values(recal, "hours_k_needed")
    show_ref = _has_values(recal, "reference_k_min")
    show_ref_hours = _has_values(recal, "reference_hours_min")
    headers = [
        "Region", "α", "Guarantee", "Threshold", "Verdict", "k needed",
        "Held-out risk ± MCSE", "Restoration", "Dice", "Volume ratio",
    ]  # fmt: skip
    if show_hours:
        headers.append("Hours (k needed)")
    if show_ref:
        headers.append("Reference k")
    if show_ref_hours:
        headers.append("Reference hours")
    footnote = False
    rows = []
    for r in recal.to_dict("records"):
        borderline = r["verdict"] == "FEASIBLE" and r["restoration_class"] != "RESTORED"
        footnote = footnote or borderline
        row = [
            _text(r["region"]),
            _num(r["alpha"], 2),
            str(r["guarantee"]).upper(),
            _num(r["threshold"]),
            _text(r["verdict"]),
            _count(r["k_needed"]),
            _pm(r["heldout_risk"], r["heldout_mcse"]),
            _text(r["restoration_class"]) + (" †" if borderline else ""),
            _num(r["dice_median"]),
            _num(r["volume_ratio_median"]),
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


def _render_report(
    site_name: str,
    cohort: SiteCohort,
    ood: OODCheck,
    frozen: pd.DataFrame,
    recal: pd.DataFrame,
    gate: pd.DataFrame,
    provenance: Mapping[str, Any],
) -> str:
    """Assembles the Markdown page in its fixed section order."""
    sections = [
        f"# Site onboarding report: {site_name}",
        "## Summary\n\n" + "\n".join(_summary_lines(ood, frozen, recal, gate)),
        "## 1. Shift check\n\n" + _ood_section(ood),
        "## 2. Shipped bound\n\n" + _bound_section(frozen),
        "## 3. Recalibration\n\n" + _recal_section(recal),
        "## 4. Refusal gate\n\n" + _gate_section(gate),
        "## Limitations\n\n" + "\n".join(f"- {t}" for t in _LIMITATIONS),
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
) -> dict[str, Any]:
    """The machine-readable bundle. `threshold` is the fit on all k cases, even when the verdict
    is not FEASIBLE; consumers must read `verdict` before installing it."""
    return {
        "site": site_name,
        "model": cohort.model,
        "thresholds": [
            {
                "region": r["region"],
                "alpha": r["alpha"],
                "guarantee": r["guarantee"],
                # Install-safety: only a FEASIBLE row exposes a threshold to install. The fitted
                # value of any other row is kept under a name that says not to install it.
                "threshold": r["threshold"] if r["verdict"] == "FEASIBLE" else None,
                "fitted_threshold_not_for_install": r["threshold"],
                "verdict": r["verdict"],
            }
            for r in recal.to_dict("records")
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

    Returns:
        Keys `report`, `thresholds`, `frozen_bound`, `recalibration`, `gate`, `ood_cases`
        mapped to the written paths.

    Raises:
        FileExistsError: An output file exists and `overwrite` is False. Nothing is written then.
    """
    out_dir = Path(out_dir)
    paths = {key: out_dir / name for key, name in _FILES.items()}
    existing = [p for p in paths.values() if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"refusing to overwrite {[p.name for p in existing]}; pass overwrite=True."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    paths["report"].write_text(
        _render_report(site_name, cohort, ood, frozen, recal, gate, provenance), encoding="utf-8"
    )
    # allow_nan=False makes any NaN that slipped past `_jsonable` an error instead of invalid JSON.
    bundle = _jsonable(_build_thresholds(site_name, cohort, ood, recal, gate, provenance))
    paths["thresholds"].write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")
    frozen.to_csv(paths["frozen_bound"], index=False)
    recal.to_csv(paths["recalibration"], index=False)
    gate.to_csv(paths["gate"], index=False)
    ood.table.to_csv(paths["ood_cases"], index=False)
    logger.info("site report written to %s", out_dir)
    return paths
