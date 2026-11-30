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
) -> str:
    """Builds a one-column `table` float (LaTeX, booktabs) from already formatted cells.

    Args:
        colspec: The `tabular` column specification.
        columns: Header cells.
        rows: Body rows, each with as many cells as `columns`.
        caption: LaTeX caption text.
        label: LaTeX label.
        source_lines: `source: ...` lines written as LaTeX comments at the top.

    Returns:
        The LaTeX source, ending in a newline.

    Raises:
        ValueError: A row does not have as many cells as the header.
    """
    if any(len(row) != len(columns) for row in rows):
        raise ValueError(f"every row of {label} needs {len(columns)} cells")
    lines = ["% Generated by scripts/paper_tables.py from tracked files; do not edit by hand."]
    lines += [f"% {s}" for s in source_lines]
    lines += [
        r"\begin{table}[t]",
        r"\centering\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        " & ".join(columns) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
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


# Later tables plug in here: name -> function(cfg) returning the written paths.
TABLES: dict[str, Callable[[DictConfig], list[Path]]] = {
    "indist": run_indist,
    "cohorts": run_cohorts,
    "composition": run_composition,
    "corruptions": run_corruptions,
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
