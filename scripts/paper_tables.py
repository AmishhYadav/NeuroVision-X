"""Hydra entry point: paper tables, one per entry of `tables` in the config.

Every table is built from small result files committed under `results/`, so a number in
the paper is never typed by hand. Output is byte-deterministic (no timestamps), so a clean
clone regenerates identical files. Add a table by writing `run_<name>(cfg)` and registering
it in TABLES.

Example usage:

    python scripts/paper_tables.py
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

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


# Later tables plug in here: name -> function(cfg) returning the written paths.
TABLES: dict[str, Callable[[DictConfig], list[Path]]] = {
    "indist": run_indist,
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
