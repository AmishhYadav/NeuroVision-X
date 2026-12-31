"""Hydra entry point: paper tables, one per entry of `tables` in the config.

Every table is built from small files committed to the repository (result files under
`results/`, split files and analysis settings under `configs/`), so a number in a generated
table is never typed by hand. Output is byte-deterministic (no timestamps), so a clean
clone regenerates identical files. Add a table by writing `run_<name>(cfg)` and registering
it in TABLES.

Example usage:

    python scripts/paper_tables.py
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import itertools
import logging
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from neurovision.data import corruptions
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


def _figures_module():
    """Imports scripts/plot_paper_figures.py so the table uses the figure's exact loader.

    `scripts/` is not a package, so its directory is put on sys.path first.
    """
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("plot_paper_figures")


def registered_verdict(ci_lo: float, ci_hi: float, alpha: float) -> str:
    """The registered verdict rule for a miss-rate interval against alpha.

    `holds` iff the interval's upper bound is at most alpha (equality holds);
    `VIOLATED` iff its lower bound is above alpha; otherwise `inconclusive`. A missing
    (NaN) interval cannot be judged and returns `n/a`.

    Args:
        ci_lo: Lower end of the 95% interval.
        ci_hi: Upper end of the 95% interval.
        alpha: Nominal miss-rate target.

    Returns:
        One of `holds`, `VIOLATED`, `inconclusive`, `n/a`.
    """
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "n/a"
    if ci_hi <= alpha:
        return "holds"
    if ci_lo > alpha:
        return "VIOLATED"
    return "inconclusive"


def _fmt(x: float) -> str:
    """Three decimals, or `--` for a missing value."""
    return "--" if pd.isna(x) else f"{x:.3f}"


def _cell(row: pd.Series) -> str:
    """`0.083 [0.072, 0.095]` for one realised-miss-rate row."""
    return f"{_fmt(row['mean_miss_rate'])} [{_fmt(row['ci_lo'])}, {_fmt(row['ci_hi'])}]"


def build_indist_table(
    df: pd.DataFrame,
    models: Sequence[str],
    regions: Sequence[str],
    alpha: float,
    model_labels: Mapping[str, str],
    caption: str,
    label: str,
    header_comment: str = "",
) -> str:
    """Builds the in-distribution `table*` (LaTeX, booktabs) from the filtered realised rows.

    Args:
        df: Rows of the BraTS-test cohort at `alpha`, one per (model, region, guarantee)
            (from `load_realised` plus a cohort and alpha filter).
        models: Model keys, in row order.
        regions: Region names, in row order within a model.
        alpha: Nominal alpha, used for the registered verdict.
        model_labels: Model key -> printed name.
        caption: LaTeX caption text.
        label: LaTeX label.
        header_comment: Lines written as LaTeX comments at the top.

    Returns:
        The LaTeX source, ending in a newline.

    Raises:
        ValueError: A (model, region, guarantee) row is missing or repeated.
    """
    index = df.set_index(["model", "region", "guarantee"])
    if index.index.duplicated().any():
        raise ValueError("duplicate (model, region, guarantee) rows")
    lines = [f"% {c}" if c else "%" for c in header_comment.splitlines()]
    lines += [
        r"\begin{table*}[t]",
        r"\centering\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}llllccc@{}}",
        r"\toprule",
        r"Model & Region & CRC miss rate [CI] & RCPS miss rate [CI] & Verdict & "
        r"Dice (CRC) & Dice (RCPS) \\",
        r"\midrule",
    ]
    for m, model in enumerate(models):
        for region in regions:
            try:
                crc, rcps = index.loc[(model, region, "crc")], index.loc[(model, region, "rcps")]
            except KeyError as err:
                raise ValueError(f"missing row for {model}/{region}: {err}") from err
            verdicts = " / ".join(
                registered_verdict(float(r["ci_lo"]), float(r["ci_hi"]), alpha) for r in (crc, rcps)
            )
            lines.append(
                f"{model_labels.get(model, model)} & {region} & {_cell(crc)} & {_cell(rcps)} & "
                f"{verdicts} & {_fmt(crc['dice_median'])} & {_fmt(rcps['dice_median'])} \\\\"
            )
        if m < len(models) - 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def write_table(text: str, out_dir: str | Path, stem: str) -> Path:
    """Writes `<stem>.tex` with Unix newlines (byte-deterministic)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stem}.tex"
    path.write_bytes(text.encode("utf-8"))
    return path


def run_indist(cfg: DictConfig) -> list[Path]:
    """Loads the realised-risk CSVs, builds `tab_indist` and writes it."""
    tc = cfg.indist
    sources = [str(s) for s in tc.sources]
    empty = OmegaConf.to_container(tc.empty)
    df = _figures_module().load_realised([_resolve(s) for s in sources], empty, str(tc.grid))
    alpha = float(tc.alpha)
    df = df[(df["cohort"] == tc.cohort) & ((df["alpha"] - alpha).abs() < 1e-9)]
    header = (
        "Generated by scripts/paper_tables.py from results/; do not edit by hand.\n"
        + "\n".join(
            f"source: {s}  sha256={hashlib.sha256(_resolve(s).read_bytes()).hexdigest()}"
            for s in sources
        )
    )
    text = build_indist_table(
        df, list(tc.models), list(tc.regions), alpha,
        OmegaConf.to_container(tc.model_labels), str(tc.caption), str(tc.label), header,
    )  # fmt: skip
    return [write_table(text, _resolve(cfg.out_dir), str(tc.stem))]


def _sha_line(path: str) -> str:
    """`source: <path>  sha256=<hex>` for the header comment of a generated table."""
    return f"source: {path}  sha256={hashlib.sha256(_resolve(path).read_bytes()).hexdigest()}"


def build_simple_table(
    colspec: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[str]],
    caption: str,
    label: str,
    source_lines: Sequence[str] = (),
    one_column: bool = False,
) -> str:
    """Builds a float (LaTeX, booktabs) from already formatted cells.

    Args:
        colspec: The `tabular` column specification.
        columns: Header cells.
        rows: Body rows, each with as many cells as `columns`.
        caption: LaTeX caption text.
        label: LaTeX label.
        source_lines: `source: ...` lines written as LaTeX comments at the top.
        one_column: A `table` in small type for one IEEE column; by default a full-width
            `table*`, because most tables overflow a column.

    Returns:
        The LaTeX source, ending in a newline.

    Raises:
        ValueError: A row does not have as many cells as the header.
    """
    if any(len(row) != len(columns) for row in rows):
        raise ValueError(f"every row of {label} needs {len(columns)} cells")
    lines = ["% Generated by scripts/paper_tables.py from tracked files; do not edit by hand."]
    lines += [f"% {s}" for s in source_lines]
    env = "table" if one_column else "table*"
    style = [r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}"]
    lines += [
        rf"\begin{{{env}}}[t]",
        *(style if one_column else [r"\centering\small"]),
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        " & ".join(columns) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
    return "\n".join(lines) + "\n"


def cohort_rows(rows: Sequence[Mapping[str, str]]) -> list[list[str]]:
    """Rows of the cohort table, with `n` counted from each frozen split file.

    Args:
        rows: Per row `name, split_file, split, role, notes`. `split_file` is a split YAML
            and `split` the list in it to count. `{seed}` in `notes` is replaced by the
            file's `meta.seed`.

    Returns:
        `[name, n, role, notes]` cells per row.

    Raises:
        ValueError: The split is missing or empty.
    """
    out = []
    for row in rows:
        splits = OmegaConf.load(_resolve(row["split_file"]))
        cases = splits.get(row["split"])
        if not cases:
            raise ValueError(f"split {row['split']!r} of {row['split_file']} is missing or empty")
        notes = row["notes"]
        if "{seed}" in notes:
            notes = notes.replace("{seed}", str(splits.meta.seed))
        out.append([row["name"], str(len(cases)), row["role"], notes])
    return out


def composition_rows(summary: pd.DataFrame, cohorts: Mapping[str, str]) -> list[list[str]]:
    """Rows of the reference-mask composition table.

    Args:
        summary: `summary.csv` of `scripts/label_composition.py`.
        cohorts: Cohort key (the CSV's `name`) -> printed name, in row order.

    Returns:
        `[cohort, n, NCR/NET, oedema, ET, TC/WT, % of cases with little oedema]` per row;
        shares are medians with two decimals, the last cell a whole-number percentage.

    Raises:
        ValueError: A cohort does not have exactly one `reference` row, or a value is missing.
    """
    shares = ["median_ncr_share", "median_ed_share", "median_et_share", "median_tc_wt"]
    fraction = "frac_ed_share_below_low_ed_share"
    reference = summary[summary["kind"] == "reference"]
    out = []
    for key, printed in cohorts.items():
        match = reference[reference["name"] == key]
        if len(match) != 1:
            raise ValueError(f"expected one reference row for {key!r}, found {len(match)}")
        row = match.iloc[0]
        if row[["n", *shares, fraction]].isna().any():
            raise ValueError(f"reference row {key!r} has a missing value")
        out.append(
            [printed, str(int(row["n"]))]
            + [f"{row[c]:.2f}" for c in shares]
            + [f"{100 * row[fraction]:.0f}\\%"]
        )
    return out


def corruption_rows(
    kinds: Mapping[str, Sequence[float]], rows: Mapping[str, Mapping[str, str]]
) -> list[list[str]]:
    """Rows of the corruption table: the registered severity of every kind at every level.

    The polynomial degree and the share of k-space lines are read from the defaults of the
    functions that produced the corrupted images (`corrupt_image` passes neither).

    Args:
        kinds: Kind -> severity per level (level 1 first), the ladder config.
        rows: Kind -> `parameter` (printed description, may use `{degree}` and
            `{line_pct}`) and `fmt` (format spec of its levels), in row order.

    Returns:
        `[kind, parameter, level 1, ..., level L]` cells per row.

    Raises:
        ValueError: The two mappings name different kinds, or `fmt` would round a level.
    """
    if set(kinds) != set(rows):
        raise ValueError(f"corruption kinds differ: ladder {sorted(kinds)}, table {sorted(rows)}")
    degree = inspect.signature(corruptions.bias_field).parameters["degree"].default
    fraction = inspect.signature(corruptions.kspace_motion).parameters["fraction"].default
    out = []
    for kind, spec in rows.items():
        parameter = spec["parameter"].replace("{degree}", str(degree))
        parameter = parameter.replace("{line_pct}", f"{100 * fraction:g}")
        levels = []
        for value in kinds[kind]:
            text = format(value, spec["fmt"])
            if float(text) != float(value):
                raise ValueError(f"format {spec['fmt']!r} would round {kind} level {value}")
            levels.append(text)
        name = kind.replace("_", r"\_")
        out.append([rf"\texttt{{{name}}}", parameter, *levels])
    return out


def run_cohorts(cfg: DictConfig) -> list[Path]:
    """Builds `tab_cohorts` from the frozen split files and writes it."""
    tc = cfg.cohorts
    rows = OmegaConf.to_container(tc.rows)
    sources = dict.fromkeys(r["split_file"] for r in rows)  # unique, in order
    text = build_simple_table(
        "@{}lrll@{}", ["Cohort", "$n$", "Role", "Notes"], cohort_rows(rows),
        str(tc.caption), str(tc.label), [_sha_line(s) for s in sources],
    )  # fmt: skip
    return [write_table(text, _resolve(cfg.out_dir), str(tc.stem))]


def run_composition(cfg: DictConfig) -> list[Path]:
    """Builds `tab_composition` from the label-composition summary and writes it."""
    tc = cfg.composition
    rows = composition_rows(
        pd.read_csv(_resolve(str(tc.source))), OmegaConf.to_container(tc.cohorts)
    )
    # The oedema threshold in the header is the one the summary was computed with.
    analysis = OmegaConf.load(_resolve(str(tc.analysis_config)))
    low = float(analysis.label_composition.low_ed_share)
    columns = [
        "Cohort", "$n$", "NCR/NET", "Oedema", "ET", "TC/WT",
        rf"Oedema $<{100 * low:g}\%$ of cases",
    ]  # fmt: skip
    # No hash for the analysis config: it is shared, so unrelated edits would change it.
    sources = [
        _sha_line(str(tc.source)),
        f"source: {tc.analysis_config}  key label_composition.low_ed_share",
    ]
    text = build_simple_table(
        "@{}lrrrrrr@{}", columns, rows, str(tc.caption), str(tc.label), sources
    )
    return [write_table(text, _resolve(cfg.out_dir), str(tc.stem))]


def run_corruptions(cfg: DictConfig) -> list[Path]:
    """Builds `tab_corruptions` from the severity-ladder config and writes it."""
    tc = cfg.corruptions
    ladder = OmegaConf.load(_resolve(str(tc.analysis_config)))
    kinds = OmegaConf.to_container(ladder.severity_ladder.kinds)
    rows = corruption_rows(kinds, OmegaConf.to_container(tc.rows))
    n_levels = len(rows[0]) - 2
    columns = ["Kind", "Parameter", *(str(i) for i in range(1, n_levels + 1))]
    sources = [
        f"source: {tc.analysis_config}  key severity_ladder.kinds",
        "source: src/neurovision/data/corruptions.py  defaults of bias_field, kspace_motion",
    ]
    text = build_simple_table(
        "@{}ll" + "c" * n_levels + "@{}", columns, rows, str(tc.caption), str(tc.label), sources
    )
    return [write_table(text, _resolve(cfg.out_dir), str(tc.stem))]


# ---------------------------------------------------------------------------
# Appendix D: full per-cell tables
# ---------------------------------------------------------------------------


def _num(x: float, spec: str = ".3f") -> str:
    """Formats a number, or `--` for a missing value."""
    return "--" if pd.isna(x) else format(x, spec)


def _interval(value: float, lo: float, hi: float, scale: float = 1.0, spec: str = ".3f") -> str:
    """`value [lo, hi]`, each multiplied by `scale`."""
    a, b, c = (_num(scale * x, spec) for x in (value, lo, hi))
    return f"{a} [{b}, {c}]"


def _fmt_p(p: float) -> str:
    """A p-value: three decimals, scientific notation below 0.001, `0` if stored as zero."""
    if pd.isna(p):
        return "--"
    if p == 0:
        return "0"
    if p >= 0.001:
        return f"{p:.3f}"
    mantissa, exponent = f"{p:.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def _only(values: pd.Series, what: str) -> float:
    """The single value shared by every entry of `values`; raises if there is not exactly one."""
    unique = values.dropna().unique()
    if len(unique) != 1:
        raise ValueError(f"{what} should have one value, found {sorted(unique)}")
    return unique[0]


def _escape(text: str) -> str:
    """Escapes underscores for LaTeX text."""
    return text.replace("_", r"\_")


def exact_rows(
    df: pd.DataFrame, keys: Sequence[str], expected: Sequence[tuple], what: str
) -> dict[tuple, pd.Series]:
    """Exactly one row of `df` per expected key, and no other rows.

    Args:
        df: The rows, already filtered to what the table shows.
        keys: Key column names.
        expected: Key tuples the table needs.
        what: Table name, for the error message.

    Returns:
        Key tuple -> row.

    Raises:
        ValueError: A key is repeated, missing or not expected.
    """
    found: dict[tuple, pd.Series] = {}
    for _, row in df.iterrows():
        key = tuple(row[k] for k in keys)
        if key in found:
            raise ValueError(f"{what}: duplicate row {key}")
        found[key] = row
    missing = [k for k in expected if k not in found]
    extra = [k for k in found if k not in set(expected)]
    if missing or extra:
        raise ValueError(f"{what}: missing rows {missing}; unexpected rows {extra}")
    return found


def _line(cells: Sequence[str]) -> str:
    """One LaTeX table row."""
    return " & ".join(cells) + r" \\"


def _group(n_columns: int, text: str) -> str:
    """A full-width sub-heading row inside a table."""
    return rf"\multicolumn{{{n_columns}}}{{@{{}}l}}{{\emph{{{text}}}}} \\"


def build_wide_table(
    colspec: str,
    header: Sequence[str],
    body: Sequence[str],
    caption: str,
    label: str,
    source_lines: Sequence[str] = (),
) -> str:
    """Builds a full-width `table*` float in small type from ready-made LaTeX rows.

    `longtable` is not used: it does not work in the two-column MELBA layout. Long results
    are split into several tables instead.

    Args:
        colspec: The `tabular` column specification.
        header: Header lines (rows and rules) between the top and middle rule.
        body: Body lines between the middle and bottom rule.
        caption: LaTeX caption text.
        label: LaTeX label.
        source_lines: `source: ...` lines written as LaTeX comments at the top.

    Returns:
        The LaTeX source, ending in a newline.
    """
    lines = ["% Generated by scripts/paper_tables.py from tracked files; do not edit by hand."]
    lines += [f"% {s}" for s in source_lines]
    lines += [
        r"\begin{table*}[!tp]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        *header,
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def _fill(template: str, values: Mapping[str, object]) -> str:
    """Replaces `{name}` placeholders; `str.format` would trip over LaTeX braces."""
    for name, value in values.items():
        template = template.replace("{" + name + "}", str(value))
    return template


def _read_all(paths: Sequence[str]) -> pd.DataFrame:
    """Concatenates the result CSVs."""
    return pd.concat([pd.read_csv(_resolve(p)) for p in paths], ignore_index=True)


def _filter_empty(df: pd.DataFrame, empty: Mapping[str, str]) -> pd.DataFrame:
    """Keeps, per region, the rows under that region's empty-reference convention."""
    # df["empty"], not df.empty: the latter is the pandas "no rows" flag.
    return df[df["empty"] == df["region"].map(empty)]


def conformal_frozen_body(
    df: pd.DataFrame,
    cohort: str,
    models: Sequence[str],
    regions: Sequence[str],
    alphas: Sequence[float],
    guarantees: Sequence[str],
    model_labels: Mapping[str, str],
    derive_verdict: bool,
) -> tuple[list[str], int]:
    """Body rows of one cohort's frozen-application table.

    Args:
        df: `realised.csv` rows of this cohort, filtered to the grid and empty convention.
        cohort: Cohort key, for error messages.
        models: Model keys, in order.
        regions: Region names, in order.
        alphas: Nominal levels, in order.
        guarantees: `crc` / `rcps`, in order.
        model_labels: Model key -> printed name.
        derive_verdict: True to recompute the verdict with `registered_verdict` and ignore
            the file's column (BraTS test, claim C34 verdict-rule note). Otherwise the
            file's verdict is printed, after checking that it agrees with that rule.

    Returns:
        The LaTeX body lines and the number of cases behind every feasible cell.

    Raises:
        ValueError: A row is missing or repeated, an infeasible cell has a number (or the
            reverse), a file verdict contradicts the rule, or `n` is not constant.
    """
    expected = [(m, r, a, g) for m in models for r in regions for a in alphas for g in guarantees]
    what = f"conformal frozen/{cohort}"
    rows = exact_rows(df, ["model", "region", "alpha", "guarantee"], expected, what)
    body: list[str] = []
    for model in models:
        if body:
            body.append(r"\addlinespace")
        body.append(_group(8, model_labels[model]))
        for key in (k for k in expected if k[0] == model):
            row, (_, region, alpha, guarantee) = rows[key], key
            infeasible = row["verdict"] == "infeasible"
            if infeasible != pd.isna(row["mean_miss_rate"]):
                raise ValueError(f"{what}: verdict and miss rate disagree on feasibility at {key}")
            if infeasible:
                verdict = "infeasible"
            else:
                verdict = registered_verdict(float(row["ci_lo"]), float(row["ci_hi"]), alpha)
                if verdict == "n/a":
                    raise ValueError(f"{what}: no interval at {key}")
                if not derive_verdict and verdict != row["verdict"]:
                    raise ValueError(
                        f"{what}: file verdict {row['verdict']!r} at {key}, rule says {verdict!r}"
                    )
            body.append(
                _line(
                    [
                        region,
                        f"{alpha:.2f}",
                        guarantee.upper(),
                        (
                            "--"
                            if infeasible
                            # Four decimals: at three, a bound just past alpha prints as alpha.
                            else _interval(
                                row["mean_miss_rate"], row["ci_lo"], row["ci_hi"], spec=".4f"
                            )
                        ),
                        verdict,
                        _num(row["precision_median"]),
                        _num(row["dice_median"]),
                        _num(row["volume_ratio_median"], ".2f"),
                    ]
                )
            )
    return body, int(_only(df["n"], f"{what} n"))


def run_conformal_frozen(cfg: DictConfig) -> list[Path]:
    """Builds one frozen-application table per cohort."""
    tc = cfg.conformal_frozen
    sources = list(tc.sources)
    df = _read_all(sources)
    df = _filter_empty(df[df["grid"] == tc.grid], OmegaConf.to_container(tc.empty))
    labels = OmegaConf.to_container(cfg.model_labels)
    header = [
        _line(
            ["Region", r"$\alpha$", "Bound", "Miss rate [95\\% CI]", "Verdict",
             "Precision", "Dice", "Vol.\\ ratio"]
        )
    ]  # fmt: skip
    paths = []
    for cohort, printed in OmegaConf.to_container(cfg.cohort_labels).items():
        derive = cohort in tc.derived_verdict_cohorts
        body, n = conformal_frozen_body(
            df[df["cohort"] == cohort], cohort, list(tc.models), list(tc.regions),
            list(tc.alphas), list(tc.guarantees), labels, derive,
        )  # fmt: skip
        note = tc.derived_note if derive else tc.file_note
        caption = _fill(str(tc.caption), {"cohort": printed, "n": n, "verdict_note": note})
        text = build_wide_table(
            "@{}lllccccc@{}", header, body, caption, f"{tc.label}-{cohort}",
            [_sha_line(s) for s in sources],
        )  # fmt: skip
        paths.append(write_table(text, _resolve(cfg.out_dir), f"{tc.stem}_{cohort}"))
    return paths


def conformal_resplit_body(
    df: pd.DataFrame,
    models: Sequence[str],
    regions: Sequence[str],
    alphas: Sequence[float],
    model_labels: Mapping[str, str],
) -> list[str]:
    """Body rows of the in-distribution re-split table (CRC and RCPS side by side).

    Args:
        df: `resplits.csv` rows, filtered to each region's empty convention.
        models: Model keys, in order.
        regions: Region names, in order.
        alphas: Nominal levels, in order.
        model_labels: Model key -> printed name.

    Returns:
        The LaTeX body lines. The verdict is the file's own.

    Raises:
        ValueError: A row is missing or repeated, or a verdict is unknown.
    """
    expected = [
        (m, r, a, g) for m in models for r in regions for a in alphas for g in ("crc", "rcps")
    ]
    rows = exact_rows(df, ["model", "region", "alpha", "guarantee"], expected, "resplits")
    bad = set(df["verdict"]) - {"holds", "FAILS"}
    if bad:
        raise ValueError(f"resplits: unknown verdicts {sorted(map(str, bad))}")
    body: list[str] = []
    for model in models:
        if body:
            body.append(r"\addlinespace")
        body.append(_group(9, model_labels[model]))
        for region in regions:
            for alpha in alphas:
                crc = rows[(model, region, alpha, "crc")]
                rcps = rows[(model, region, alpha, "rcps")]
                body.append(
                    _line(
                        [
                            region,
                            f"{alpha:.2f}",
                            str(int(crc["n_feasible"])),
                            f"{_num(crc['mean_realised'], '.4f')} "
                            f"({_num(crc['mcse_mean'], '.4f')})",
                            crc["verdict"],
                            str(int(rcps["n_feasible"])),
                            _num(rcps["mean_realised"], ".4f"),
                            f"{_num(rcps['p_exceed'])} ({_num(rcps['mcse_p'])})",
                            rcps["verdict"],
                        ]
                    )
                )
    return body


def read_by_model(sources: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Concatenates result CSVs, keeping from each only the models it is the source for.

    Needed where a file still holds superseded rows of another model and has no column
    that tells them apart.

    Args:
        sources: Per file `path` and `models`.

    Returns:
        The selected rows.

    Raises:
        ValueError: A model is claimed by two files, or a file has no row for one.
    """
    claimed: list[str] = []
    frames = []
    for source in sources:
        df = pd.read_csv(_resolve(str(source["path"])))
        models = list(source["models"])
        absent = [m for m in models if m not in set(df["model"])]
        if absent or set(models) & set(claimed):
            raise ValueError(
                f"{source['path']}: models absent {absent}; "
                f"claimed twice {sorted(set(models) & set(claimed))}"
            )
        claimed += models
        frames.append(df[df["model"].isin(models)])
    return pd.concat(frames, ignore_index=True)


def run_conformal_resplits(cfg: DictConfig) -> list[Path]:
    """Builds the in-distribution re-split table."""
    tc = cfg.conformal_resplits
    sources = OmegaConf.to_container(tc.sources)
    df = _filter_empty(read_by_model(sources), OmegaConf.to_container(tc.empty))
    body = conformal_resplit_body(
        df, list(tc.models), list(tc.regions), list(tc.alphas),
        OmegaConf.to_container(cfg.model_labels),
    )  # fmt: skip
    header = [
        r" & & \multicolumn{3}{c}{CRC} & \multicolumn{4}{c}{RCPS} \\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-9}",
        _line(
            ["Region", r"$\alpha$", "Feasible", "Mean risk (MCSE)", "Verdict", "Feasible",
             "Mean risk", r"$\hat P(\text{risk}>\alpha)$ (MCSE)", "Verdict"]
        ),
    ]  # fmt: skip
    caption = _fill(
        str(tc.caption),
        {
            "n_resplits": int(_only(df["n_resplits"], "n_resplits")),
            "delta": f"{_only(df['delta'], 'delta'):g}",
        },
    )
    text = build_wide_table(
        "@{}llrccrccc@{}", header, body, caption, str(tc.label),
        [_sha_line(s["path"]) for s in sources],
    )  # fmt: skip
    return [write_table(text, _resolve(cfg.out_dir), str(tc.stem))]


def ladder_body(
    primary: pd.DataFrame,
    verdicts: pd.DataFrame,
    kinds: Mapping[str, Sequence[str]],
    regions: Sequence[str],
    model_labels: Mapping[str, str],
) -> list[str]:
    """Body rows of the severity-ladder primary table, grouped by corruption kind.

    Args:
        primary: `primary.csv`.
        verdicts: `kind_verdicts.csv`.
        kinds: Corruption kind -> models run on it (two for kinds cut by Amendment 3).
        regions: Region names, in order.
        model_labels: Model key -> printed name.

    Returns:
        The LaTeX body lines. Cell and kind verdicts are the files' own.

    Raises:
        ValueError: A row is missing or repeated, a verdict is unknown, or the number of
            models of a kind differs between the two files.
    """
    expected = [(k, m, r) for k, models in kinds.items() for m in models for r in regions]
    cells = exact_rows(primary, ["kind", "model", "region"], expected, "ladder primary")
    by_kind = exact_rows(verdicts, ["kind"], [(k,) for k in kinds], "ladder kind verdicts")
    body: list[str] = []
    for kind, models in kinds.items():
        summary = by_kind[(kind,)]
        if int(summary["models_measured"]) != len(models):
            raise ValueError(f"ladder: {kind} measured on {summary['models_measured']} models")
        verdict = str(summary["verdict"])
        if verdict not in {"GRADED", "NOT GRADED", "GRADED_ON_MEASURED_MODELS_ONLY"}:
            raise ValueError(f"ladder: unknown kind verdict {verdict!r}")
        graded = summary["graded_regions"]
        graded = "none" if pd.isna(graded) else str(graded).replace(",", ", ")
        if body:
            body.append(r"\addlinespace")
        name = rf"\texttt{{{_escape(kind)}}}"
        body.append(
            _group(
                8,
                f"{name}: {verdict.replace('_', ' ')} ({len(models)} models; "
                f"graded regions: {graded})",
            )
        )
        for model in models:
            for region in regions:
                row = cells[(kind, model, region)]
                if row["verdict"] not in {"GRADED", "NOT GRADED"}:
                    raise ValueError(f"ladder: unknown cell verdict {row['verdict']!r}")
                body.append(
                    _line(
                        [
                            model_labels[model],
                            region,
                            _num(row["L"], ".1f"),
                            _num(row["mean_l0"], ".4f"),
                            _num(row["mean_l4"], ".4f"),
                            # Four decimals so that "excludes zero" can be read off.
                            _interval(row["diff"], row["ci_lo"], row["ci_hi"], spec=".4f"),
                            _fmt_p(row["p_holm"]),
                            row["verdict"],
                        ]
                    )
                )
    return body


def run_ladder(cfg: DictConfig) -> list[Path]:
    """Builds the severity-ladder primary-family table."""
    tc = cfg.ladder
    primary = pd.read_csv(_resolve(str(tc.primary)))
    body = ladder_body(
        primary, pd.read_csv(_resolve(str(tc.kind_verdicts))),
        OmegaConf.to_container(tc.kinds), list(tc.regions),
        OmegaConf.to_container(cfg.model_labels),
    )  # fmt: skip
    header = [
        _line(
            ["Model", "Region", "Page's $L$", "Miss, level 0", "Miss, level 4",
             "Level 4 $-$ 0 [95\\% CI]", r"$p_{\mathrm{Holm}}$", "Verdict"]
        )
    ]  # fmt: skip
    caption = _fill(
        str(tc.caption),
        {
            "n": int(_only(primary["n_cases"], "ladder n_cases")),
            "n_levels": int(_only(primary["n_levels"], "ladder n_levels")),
            "n_cells": len(primary),
        },
    )
    sources = [_sha_line(str(tc.primary)), _sha_line(str(tc.kind_verdicts))]
    text = build_wide_table("@{}llrccccl@{}", header, body, caption, str(tc.label), sources)
    return [write_table(text, _resolve(cfg.out_dir), str(tc.stem))]


def detection_family_body(
    df: pd.DataFrame,
    targets: Sequence[str],
    cohorts: Mapping[str, str],
    signals: Sequence[str],
) -> list[str]:
    """Body rows of the failure-detection family (each signal contrasted with entropy).

    Args:
        df: `family.csv`.
        targets: Failure targets, in order.
        cohorts: Cohort key -> printed name, in order.
        signals: Contrasted signals, in order.

    Returns:
        The LaTeX body lines. The verdict is the file's own.

    Raises:
        ValueError: A row is missing or repeated, a row is not an estimable AUROC contrast,
            a verdict is unknown, or the case counts differ within a group.
    """
    expected = [(t, c, s) for t in targets for c in cohorts for s in signals]
    rows = exact_rows(df, ["target", "cohort", "signal"], expected, "detection family")
    if (df["metric"] != "auroc").any() or not df["estimable"].all():
        raise ValueError("detection family: every row must be an estimable AUROC contrast")
    bad = set(df["verdict"]) - {"better", "worse", "inconclusive"}
    if bad:
        raise ValueError(f"detection family: unknown verdicts {sorted(map(str, bad))}")
    body: list[str] = []
    for target in targets:
        for cohort, printed in cohorts.items():
            group = df[(df["target"] == target) & (df["cohort"] == cohort)]
            n = int(_only(group["n"], "detection n"))
            n_pos = int(_only(group["n_pos"], "detection n_pos"))
            if body:
                body.append(r"\addlinespace")
            body.append(_group(4, f"{target}, {printed}: $n={n}$, {n_pos} unusable"))
            for signal in signals:
                row = rows[(target, cohort, signal)]
                body.append(
                    _line(
                        [
                            signal,
                            _interval(row["delta"], row["lo"], row["hi"]),
                            _fmt_p(row["p_holm"]),
                            row["verdict"],
                        ]
                    )
                )
    return body


def detection_metrics_body(
    df: pd.DataFrame,
    targets: Sequence[str],
    cohorts: Mapping[str, str],
    signals: Sequence[str],
) -> list[str]:
    """Body rows of the single-signal metrics table.

    Args:
        df: `metrics.csv`.
        targets: Failure targets, in order.
        cohorts: Cohort key -> printed name, in order.
        signals: All signals including entropy, in order.

    Returns:
        The LaTeX body lines.

    Raises:
        ValueError: A row is missing, repeated or not estimable, or the oracle or random
            AURC differs within a group.
    """
    expected = [(t, c, s) for t in targets for c in cohorts for s in signals]
    rows = exact_rows(df, ["target", "cohort", "signal"], expected, "detection metrics")
    if not df["estimable"].all():
        raise ValueError("detection metrics: every row must be estimable")
    body: list[str] = []
    for target in targets:
        for cohort, printed in cohorts.items():
            group = df[(df["target"] == target) & (df["cohort"] == cohort)]
            n = int(_only(group["n"], "metrics n"))
            n_bad = int(_only(group["n_unusable"], "metrics n_unusable"))
            oracle = _only(group["oracle_aurc"], "oracle AURC")
            random = _only(group["random_aurc"], "random AURC")
            if body:
                body.append(r"\addlinespace")
            body.append(
                _group(
                    3,
                    f"{target}, {printed}: $n={n}$, {n_bad} unusable; AURC oracle "
                    f"{_num(oracle)}, random {_num(random)}",
                )
            )
            for signal in signals:
                row = rows[(target, cohort, signal)]
                body.append(_line([signal, _num(row["auroc"]), _num(row["aurc"])]))
    return body


def run_detection(cfg: DictConfig) -> list[Path]:
    """Builds the failure-detection family table and the metrics table."""
    tc = cfg.detection
    cohorts = OmegaConf.to_container(cfg.cohort_labels)
    family = pd.read_csv(_resolve(str(tc.family.source)))
    body = detection_family_body(family, list(tc.targets), cohorts, list(tc.family.signals))
    header = [
        _line(["Signal", r"$\Delta$AUROC vs ENT [95\% CI]", r"$p_{\mathrm{Holm}}$", "Verdict"])
    ]
    caption = _fill(
        str(tc.family.caption),
        {
            "n_cells": len(family),
            "n_boot": int(_only(family["n_boot_valid"], "n_boot_valid")),
        },
    )
    text = build_wide_table(
        "@{}lccl@{}", header, body, caption, str(tc.family.label),
        [_sha_line(str(tc.family.source))],
    )  # fmt: skip
    paths = [write_table(text, _resolve(cfg.out_dir), str(tc.family.stem))]

    metrics = pd.read_csv(_resolve(str(tc.metrics.source)))
    body = detection_metrics_body(metrics, list(tc.targets), cohorts, list(tc.metrics.signals))
    header = [_line(["Signal", "AUROC", "AURC"])]
    text = build_wide_table(
        "@{}lcc@{}", header, body, str(tc.metrics.caption), str(tc.metrics.label),
        [_sha_line(str(tc.metrics.source))],
    )  # fmt: skip
    return [*paths, write_table(text, _resolve(cfg.out_dir), str(tc.metrics.stem))]


def risk_gate_body(
    df: pd.DataFrame,
    pipelines: Mapping[str, str],
    betas: Sequence[float],
    cohorts: Mapping[str, str],
) -> list[str]:
    """Body rows of the risk-gate cells table.

    Args:
        df: `cells.csv`.
        pipelines: Pipeline key -> printed name, in order.
        betas: Selective-risk targets, in order.
        cohorts: Cohort key -> printed name, in order.

    Returns:
        The LaTeX body lines. The verdict is the file's own, checked against
        `registered_verdict` on the Clopper--Pearson interval (the registered cell rule).

    Raises:
        ValueError: A row is missing or repeated, or a verdict contradicts the rule.
    """
    expected = [(p, b, c) for p in pipelines for b in betas for c in cohorts]
    rows = exact_rows(df, ["pipeline", "beta", "cohort"], expected, "risk gate")
    body: list[str] = []
    for pipeline, name in pipelines.items():
        if body:
            body.append(r"\addlinespace")
        body.append(_group(10, name))
        for beta in betas:
            for cohort, printed in cohorts.items():
                key = (pipeline, beta, cohort)
                row = rows[key]
                if row["verdict"] == "gate_infeasible":
                    if not pd.isna(row["lam"]):
                        raise ValueError(f"risk gate: infeasible gate with a threshold at {key}")
                    cells = ["--"] * 7 + ["gate infeasible"]
                else:
                    rule = registered_verdict(float(row["cp_lo"]), float(row["cp_hi"]), beta)
                    if rule != row["verdict"]:
                        raise ValueError(
                            f"risk gate: file verdict {row['verdict']!r} at {key}, rule {rule!r}"
                        )
                    cells = [
                        _num(row["lam"], ".4f"),
                        f"{int(row['n_accepted'])}/{int(row['n'])}",
                        _num(row["coverage"]),
                        str(int(row["k_unusable_accepted"])),
                        _interval(row["selective_risk"], row["cp_lo"], row["cp_hi"]),
                        _num(row["silent_failure"]),
                        _num(row["over_refusal"]),
                        row["verdict"],
                    ]
                body.append(_line([f"{beta:.2f}", printed, *cells]))
    return body


def run_risk_gate(cfg: DictConfig) -> list[Path]:
    """Builds the risk-gate cells table."""
    tc = cfg.risk_gate
    body = risk_gate_body(
        pd.read_csv(_resolve(str(tc.source))), OmegaConf.to_container(tc.pipelines),
        list(tc.betas), OmegaConf.to_container(cfg.cohort_labels),
    )  # fmt: skip
    header = [
        _line(
            [r"$\beta$", "Cohort", r"$\hat\lambda$", "Accepted", "Coverage", "Unusable",
             "Selective risk [95\\% CI]", "Silent", "Over-ref.", "Verdict"]
        )
    ]  # fmt: skip
    text = build_wide_table(
        "@{}llcccccccl@{}", header, body, str(tc.caption), str(tc.label),
        [_sha_line(str(tc.source))],
    )  # fmt: skip
    return [write_table(text, _resolve(cfg.out_dir), str(tc.stem))]


def recalibration_body(
    df: pd.DataFrame,
    models: Sequence[str],
    cohorts: Sequence[str],
    regions: Sequence[str],
    alphas: Sequence[float],
    model_labels: Mapping[str, str],
) -> list[str]:
    """Body rows of the k-needed table; one cell per cohort and method.

    Args:
        df: `k_needed.csv`.
        models: Model keys, in order.
        cohorts: Cohort keys, in column order (CRC then RCPS within each).
        regions: Region names, in order.
        alphas: Nominal levels, in order.
        model_labels: Model key -> printed name.

    Returns:
        The LaTeX body lines. A cell is `k (Dice, volume ratio)`, or `none` when the file
        marks it not restorable on the registered grid.

    Raises:
        ValueError: A row is missing or repeated, or `restorable` contradicts `k_needed`.
    """
    methods = ("crc", "rcps")
    expected = [
        (m, c, r, a, g)
        for m in models
        for c in cohorts
        for r in regions
        for a in alphas
        for g in methods
    ]
    rows = exact_rows(df, ["model", "cohort", "region", "alpha", "method"], expected, "k needed")

    def cell(key: tuple) -> str:
        row = rows[key]
        if bool(row["restorable"]) == pd.isna(row["k_needed"]):
            raise ValueError(f"k needed: restorable and k_needed disagree at {key}")
        if not row["restorable"]:
            return "none"
        k = float(row["k_needed"])
        if k != int(k):
            raise ValueError(f"k needed: non-integer k {k} at {key}")
        return (
            f"{int(k)} ({_num(row['dice_median'], '.2f')}, "
            f"{_num(row['volume_ratio_median'], '.2f')})"
        )

    body: list[str] = []
    for model in models:
        if body:
            body.append(r"\addlinespace")
        body.append(_group(2 + len(cohorts) * len(methods), model_labels[model]))
        for region in regions:
            for alpha in alphas:
                cells = [cell((model, c, region, alpha, g)) for c in cohorts for g in methods]
                body.append(_line([region, f"{alpha:.2f}", *cells]))
    return body


def run_recalibration(cfg: DictConfig) -> list[Path]:
    """Builds the k-needed table."""
    tc = cfg.recalibration
    cohorts = OmegaConf.to_container(cfg.cohort_labels)
    body = recalibration_body(
        pd.read_csv(_resolve(str(tc.source))), list(tc.models), list(cohorts),
        list(tc.regions), list(tc.alphas), OmegaConf.to_container(cfg.model_labels),
    )  # fmt: skip
    top = " & ".join(rf"\multicolumn{{2}}{{c}}{{{name}}}" for name in cohorts.values())
    rules = "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(cohorts)))
    header = [
        rf" & & {top} \\",
        rules,
        _line(["Region", r"$\alpha$", *(["CRC", "RCPS"] * len(cohorts))]),
    ]
    text = build_wide_table(
        "@{}ll" + "cc" * len(cohorts) + "@{}", header, body, str(tc.caption), str(tc.label),
        [_sha_line(str(tc.source))],
    )  # fmt: skip
    return [write_table(text, _resolve(cfg.out_dir), str(tc.stem))]


def error_budget_body(
    frames: Mapping[str, pd.DataFrame],
    cohorts: Mapping[str, str],
    bars: Sequence[float],
) -> list[str]:
    """Body rows of the end-to-end error budget, one block per pipeline.

    Args:
        frames: Printed pipeline name -> its `summary.csv`, in order.
        cohorts: Cohort key -> printed name, in order.
        bars: Usable Dice bars, in order.

    Returns:
        The LaTeX body lines; probabilities are percentages with one decimal.

    Raises:
        ValueError: A row is missing or repeated, or the four outcome counts do not sum
            to the cohort's `n`.
    """
    expected = [(c, b) for c in cohorts for b in bars]
    outcomes = ["n_correct_accept", "n_silent_failure", "n_over_refusal", "n_correct_refusal"]
    probabilities = ["p_accepted", "p_usable", "p_accepted_and_usable", "p_usable_given_accepted"]
    body: list[str] = []
    for pipeline, df in frames.items():
        rows = exact_rows(df, ["cohort", "bar"], expected, f"error budget/{pipeline}")
        if body:
            body.append(r"\addlinespace")
        body.append(_group(10, pipeline))
        for cohort, printed in cohorts.items():
            for bar in bars:
                row = rows[(cohort, bar)]
                n = int(row["n"])
                correct, silent, over, refused = (int(row[c]) for c in outcomes)
                if correct + silent + over + refused != n:
                    raise ValueError(f"error budget: outcomes of {cohort}/{bar} do not sum to {n}")
                intervals = [
                    _interval(row[p], row[f"{p}_lo"], row[f"{p}_hi"], 100.0, ".1f")
                    for p in probabilities
                ]
                body.append(
                    _line(
                        [
                            f"{printed} ({n})",
                            f"{bar:.1f}",
                            *intervals,
                            str(correct),
                            f"{silent} ({100 * silent / n:.1f})",
                            str(over),
                            str(refused),
                        ]
                    )
                )
    return body


def run_error_budget(cfg: DictConfig) -> list[Path]:
    """Builds the error-budget table for both pipelines."""
    tc = cfg.error_budget
    pipelines = OmegaConf.to_container(tc.pipelines)
    bars = [OmegaConf.load(_resolve(p["run_config"])).usable_bar for p in pipelines]
    if len(set(bars)) != 1:
        raise ValueError(f"error budget: the pipelines used different usable bars {bars}")
    frames = {p["name"]: pd.read_csv(_resolve(p["summary"])) for p in pipelines}
    body = error_budget_body(frames, OmegaConf.to_container(cfg.cohort_labels), list(tc.bars))
    header = [
        _line(
            ["Cohort ($n$)", "Bar", "Accepted", "Usable", "Acc.\\ and usable",
             "Usable $\\mid$ acc.", "CA", "SF (\\%)", "OR", "CR"]
        )
    ]  # fmt: skip
    caption = _fill(str(tc.caption), {"bar": f"{bars[0]:g}"})
    sources = [_sha_line(p[k]) for p in pipelines for k in ("summary", "run_config")]
    text = build_wide_table("@{}lcccccrrrr@{}", header, body, caption, str(tc.label), sources)
    return [write_table(text, _resolve(cfg.out_dir), str(tc.stem))]


def volume_interval_body(
    df: pd.DataFrame,
    models: Sequence[str],
    model_labels: Mapping[str, str],
    regions: Sequence[str],
    cohorts: Sequence[str],
    fits: Sequence[str],
    width_cohorts: Sequence[str],
) -> list[str]:
    """Body rows of the volume-interval table: coverage and verdict per cohort, then the width.

    Args:
        df: `coverage.csv` rows of one level and one method.
        models: Model keys, in row order.
        model_labels: Model key -> printed name.
        regions: Region names, in row order.
        cohorts: Cohort keys, in column order.
        fits: Two or more fit names; every cell lists them in this order, separated by "/".
        width_cohorts: Cohorts over which the last column gives the range of the median factor
            between the interval's ends.

    Returns:
        LaTeX rows, with extra space between models.
    """
    keys = ("model", "region", "cohort", "fit")
    wanted = [(m, g, c, f) for m in models for g in regions for c in cohorts for f in fits]
    part = df[df["cohort"].isin(cohorts) & df["fit"].isin(fits) & df["model"].isin(models)]
    rows = exact_rows(part, keys, wanted, "volume interval")
    body: list[str] = []
    for i, model in enumerate(models):
        if i:
            body.append(r"\addlinespace")
        for region in regions:
            cells = [model_labels[model], region]
            for cohort in cohorts:
                found = [rows[(model, region, cohort, f)] for f in fits]
                cells.append(
                    " / ".join(f"{1 - x['miscoverage']:.2f} {x['verdict'][0]}" for x in found)
                )
            spans = []
            for fit in fits:
                widths = [
                    float(rows[(model, region, c, fit)]["median_width_factor"])
                    for c in width_cohorts
                ]
                digits = 1 if max(widths) < 10 else 0
                low, high = (f"{v:.{digits}f}" for v in (min(widths), max(widths)))
                spans.append(low if low == high else f"{low}--{high}")
            body.append(_line([*cells, " / ".join(spans)]))
    return body


def run_volume_interval(cfg: DictConfig) -> list[Path]:
    """Builds the table of the volume interval's coverage in every cohort."""
    tc = cfg.volume_interval
    df = pd.read_csv(_resolve(tc.source))
    df = df[(df["level"] == float(tc.level)) & (df["method"] == str(tc.method))]
    labels = OmegaConf.to_container(tc.cohort_labels)
    body = volume_interval_body(
        df,
        list(cfg.indist.models),
        OmegaConf.to_container(cfg.model_labels, resolve=True),
        list(cfg.indist.regions),
        list(labels),
        list(tc.fits),
        list(tc.width_cohorts),
    )
    header = [_line(["Model", "Region", *labels.values(), "Factor"])]
    text = build_wide_table(
        "@{}ll" + "c" * len(labels) + "r@{}",
        header,
        body,
        str(tc.caption),
        str(tc.label),
        [_sha_line(str(tc.source))],
    )
    return [write_table(text, _resolve(cfg.out_dir), str(tc.stem))]


_VERDICT_LETTERS = {"violated": "V", "holds": "H", "inconclusive": "I", "better": "B", "worse": "W"}


def format_cell(row: Mapping[str, object], template: str, verdict: str | None) -> str:
    """One table cell: `template` filled from the row, then the verdict's letter.

    Args:
        row: Column name -> value.
        template: `str.format` template, e.g. `"{miss:.3f} [{lo:.3f}, {hi:.3f}]"`.
        verdict: Column with the verdict, or None for none.

    Returns:
        The cell, or `--` where the verdict is "infeasible" or a printed number is missing.

    Raises:
        KeyError: The verdict has no letter.
    """
    word = "" if verdict is None else str(row[verdict]).lower()
    text = template.format(**row)
    if word == "infeasible" or "nan" in text:
        return "--"
    return text if verdict is None else f"{text} {_VERDICT_LETTERS[word]}"


def cell_table_body(
    df: pd.DataFrame,
    rows: Mapping[str, Mapping[object, str]],
    columns: Mapping[str, Mapping[object, str]],
    template: str,
    verdict: str | None,
    what: str,
) -> list[str]:
    """Rows of a table with one cell per combination of keys.

    Args:
        df: Result rows, already filtered.
        rows: Key column -> {value: printed label}; the printed rows are all combinations, the
            first key changing slowest. A little space separates its values.
        columns: The same for the printed columns.
        template: See `format_cell`.
        verdict: See `format_cell`.
        what: Table name, for error messages.

    Returns:
        LaTeX rows.
    """
    row_keys = list(itertools.product(*rows.values()))
    column_keys = list(itertools.product(*columns.values()))
    found = exact_rows(
        df, [*rows, *columns], [(*r, *c) for r in row_keys for c in column_keys], what
    )
    body: list[str] = []
    for i, key in enumerate(row_keys):
        if i and len(rows) > 1 and key[0] != row_keys[i - 1][0]:
            body.append(r"\addlinespace")
        labels = [labels[k] for k, labels in zip(key, rows.values(), strict=True)]
        cells = [format_cell(found[(*key, *c)].to_dict(), template, verdict) for c in column_keys]
        body.append(_line([*labels, *cells]))
    return body


def run_cell_tables(cfg: DictConfig) -> list[Path]:
    """Builds every table of `cfg.cell_tables`: one cell per row and column key, nothing derived."""
    written = []
    for tc in cfg.cell_tables:
        df = _read_all(list(tc.sources))
        rows = OmegaConf.to_container(tc.rows, resolve=True)
        columns = OmegaConf.to_container(tc.columns, resolve=True)
        for column, value in dict(tc.where).items():
            df = df[df[column] == value]
        for column, labels in {**rows, **columns}.items():
            df = df[df[column].isin(list(labels))]
        body = cell_table_body(df, rows, columns, str(tc.cell), tc.verdict, str(tc.stem))
        heads = [", ".join(c) for c in itertools.product(*(v.values() for v in columns.values()))]
        text = build_wide_table(
            "@{}" + "l" * len(rows) + "c" * len(heads) + "@{}",
            [_line([*tc.row_heads, *heads])],
            body,
            str(tc.caption),
            str(tc.label),
            [_sha_line(str(p)) for p in tc.sources],
        )
        written.append(write_table(text, _resolve(cfg.out_dir), str(tc.stem)))
    return written


def read_shift_cells(source: Mapping[str, object], keys: Sequence[str]) -> pd.DataFrame:
    """One row per cell of a result file, in common column names.

    Args:
        source: `paths` (CSV files), `where` (column -> value or list of values to keep), the
            column names `miss`, `lo`, `hi`, and `n` (columns that add up to the cases).
        keys: Columns that identify a cell.

    Returns:
        A frame indexed by `keys` with `miss`, `lo`, `hi`, `n`.

    Raises:
        ValueError: Nothing is left after filtering, or a cell appears twice.
    """
    df = _read_all(list(source["paths"]))
    for column, wanted in source["where"].items():
        wanted = wanted if isinstance(wanted, list) else [wanted]
        df = df[df[column].isin(wanted)]
    out = pd.DataFrame({c: df[source[c]] for c in ("miss", "lo", "hi")})
    out["n"] = df[list(source["n"])].sum(axis=1)
    out = out.set_index(pd.MultiIndex.from_frame(df[list(keys)].round({"alpha": 6})))
    if out.empty or not out.index.is_unique:
        raise ValueError(f"no rows, or a cell twice: {dict(source['where'])}")
    return out


def shift_row(cells: pd.DataFrame, half: pd.DataFrame | None) -> dict[str, object]:
    """What one kind of change did to the bound, over all its cells.

    Args:
        cells: Output of `read_shift_cells`: the published thresholds.
        half: The same cells for thresholds fitted at half the level, or None if not measured.

    Returns:
        `n` cases, `n_cells`, `n_violated` (registered rule: the interval lies above alpha),
        smallest and largest miss rate over alpha, and `n_repaired`: violated cells whose mean
        miss rate is at most alpha at half the level (None without `half`).

    Raises:
        ValueError: A cell has no miss rate, or `half` holds other cells.
    """
    alpha = cells.index.get_level_values("alpha").to_numpy(dtype=float)
    if cells["miss"].isna().any():
        raise ValueError("a published cell has no miss rate")
    verdicts = [
        registered_verdict(lo, hi, a)
        for lo, hi, a in zip(cells["lo"], cells["hi"], alpha, strict=True)
    ]
    violated = pd.Series(verdicts, index=cells.index) == "VIOLATED"
    ratio = cells["miss"] / alpha
    repaired = None
    if half is not None:
        if set(half.index) != set(cells.index):
            raise ValueError("the halved level was read on other cells")
        # A missing miss rate (no threshold at half the level) compares False: not repaired.
        repaired = int((violated & (half["miss"].reindex(cells.index) <= alpha)).sum())
    return {
        "n": int(cells["n"].max()),
        "n_cells": len(cells),
        "n_violated": int(violated.sum()),
        "ratio_min": float(ratio.min()),
        "ratio_max": float(ratio.max()),
        "n_repaired": repaired,
    }


def run_kinds(cfg: DictConfig) -> list[Path]:
    """The summary table of the main text: one row per kind of change and cohort."""
    tc = OmegaConf.to_container(cfg.kinds, resolve=True)
    rows, sources = [], []
    for spec in tc["rows"]:
        read = {}
        for part in ("cells", "half"):
            if part not in spec:
                continue
            source = {**tc["sources"][spec[part]["source"]]}
            source["where"] = {**tc["where"], **source["where"], **spec[part]["where"]}
            read[part] = read_shift_cells(source, spec.get("keys", tc["keys"]))
            sources += [p for p in source["paths"] if p not in sources]
        found = shift_row(read["cells"], read.get("half"))
        repaired = found["n_repaired"]
        rows.append(
            [
                spec["change"],
                _fill(spec["data"], found),
                f"{found['n_violated']} of {found['n_cells']}",
                f"{found['ratio_min']:.2f}--{found['ratio_max']:.2f}",
                (
                    "--"
                    if repaired is None or found["n_violated"] == 0
                    else f"{repaired} of {found['n_violated']}"
                ),
            ]
        )
    text = build_simple_table(
        "@{}llccc@{}",
        tc["heads"],
        rows,
        tc["caption"],
        tc["label"],
        [_sha_line(str(p)) for p in sources],
        one_column=True,
    )
    return [write_table(text, _resolve(cfg.out_dir), tc["stem"])]


# Later tables plug in here: name -> function(cfg) returning the written paths.
TABLES: dict[str, Callable[[DictConfig], list[Path]]] = {
    "kinds": run_kinds,
    "indist": run_indist,
    "cohorts": run_cohorts,
    "composition": run_composition,
    "corruptions": run_corruptions,
    "conformal_resplits": run_conformal_resplits,
    "conformal_frozen": run_conformal_frozen,
    "ladder": run_ladder,
    "detection": run_detection,
    "risk_gate": run_risk_gate,
    "recalibration": run_recalibration,
    "error_budget": run_error_budget,
    "volume_interval": run_volume_interval,
    "cell_tables": run_cell_tables,
}


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/paper_tables")
def main(cfg: DictConfig) -> None:
    """Builds every table named in `cfg.tables`."""
    setup_logging(level="INFO")
    for name in cfg.tables:
        if name not in TABLES:
            raise ValueError(f"unknown table {name!r}; known: {sorted(TABLES)}")
        for p in TABLES[name](cfg):
            logger.info("wrote %s", p)


if __name__ == "__main__":
    main()
