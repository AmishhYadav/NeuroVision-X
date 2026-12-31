"""Hydra entry point: paper figures, one per entry of `figures` in the config.

Every figure is drawn from small result files already committed under
`results/` -- this script runs no model and needs no GPU. Today it holds one
figure; add another by writing `run_<name>(cfg)` and registering it in FIGURES.

Example usage:

    python scripts/plot_paper_figures.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
import matplotlib
import matplotlib.patches
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

# Headless backend; must be chosen before pyplot is imported.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from neurovision.utils.logging import setup_logging  # noqa: E402
from neurovision.visualization.figures import MODEL_COLOR_CYCLE, paper_rc  # noqa: E402

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")

REQUIRED_COLUMNS: tuple[str, ...] = (
    "model",
    "cohort",
    "region",
    "alpha",
    "guarantee",
    "empty",
    "grid",
    "verdict",
    "mean_miss_rate",
    "n",
    "ci_lo",
    "ci_hi",
)
_CELL_KEY: list[str] = ["model", "cohort", "region", "alpha", "guarantee"]

_COHORT_TITLE = {"test": "BraTS test", "ssa": "BraTS-Africa (SSA)", "ped": "Paediatric (PED)"}
# One marker shape per model so the figure survives greyscale printing.
_MODEL_MARKERS = ("o", "s", "^", "D", "v", "P")
# Horizontal dodge (in alpha units) so the six points per alpha do not overlap.
_DODGE_STEP = 0.0045
_X_MARGIN = 0.03


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


def load_realised(paths: Sequence[str | Path], empty: Mapping[str, str], grid: str) -> pd.DataFrame:
    """Loads realised-risk CSVs and keeps one row per (model, cohort, region, alpha, guarantee).

    Args:
        paths: CSV files with the shared realised.csv schema.
        empty: Region -> `empty` variant to keep (it differs by region).
        grid: The `grid` variant to keep.

    Returns:
        The concatenated, filtered frame.

    Raises:
        ValueError: A required column is missing, a region has no `empty` entry,
            or two rows share one cell after filtering.
    """
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{p}: missing required columns {missing}")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["grid"] == grid]
    unknown = sorted(set(df["region"]) - set(empty))
    if unknown:
        raise ValueError(f"no `empty` setting given for regions {unknown}")
    df = df[df["empty"] == df["region"].map(empty)].reset_index(drop=True)
    dup = df.duplicated(_CELL_KEY, keep=False)
    if dup.any():
        raise ValueError(f"duplicate cells after filtering:\n{df.loc[dup, _CELL_KEY]}")
    return df


def plot_realised_vs_nominal(
    df: pd.DataFrame,
    models: Sequence[str],
    cohorts: Sequence[str] = ("test", "ssa", "ped"),
    regions: Sequence[str] = ("WT", "TC", "ET"),
    model_labels: Mapping[str, str] | None = None,
) -> Figure:
    """Draws realised vs nominal miss rate: rows = region, columns = cohort.

    Filled marker = CRC, open marker = RCPS. Infeasible cells get a small x at
    the bottom of the panel and no error bar. The dashed diagonal y = x is the
    bound: a point above it violates its nominal alpha.

    Args:
        df: Output of `load_realised`.
        models: Models to draw, in legend order.
        cohorts: Column order.
        regions: Row order.
        model_labels: Optional model key -> legend text (defaults to the key).

    Returns:
        The Figure (9 axes for 3 regions x 3 cohorts).
    """
    alphas = sorted(df["alpha"].unique())
    labels = dict(model_labels or {})
    height = 0.6 + 1.6 * len(regions)  # inches: rows of one size, plus the legend
    with plt.rc_context(paper_rc(8.0)):
        fig, axes = plt.subplots(
            len(regions),
            len(cohorts),
            figsize=(7.0, height),
            sharex=True,
            sharey="row",  # PED sits far above the others; keep each row comparable, never clip
            squeeze=False,
        )
        guarantees = ("crc", "rcps")
        n_slots = len(models) * len(guarantees)
        any_infeasible = False
        for r, region in enumerate(regions):
            for c, cohort in enumerate(cohorts):
                ax = axes[r][c]
                ax.plot([0, 0.25], [0, 0.25], ls="--", color="0.3", lw=1.0, zorder=1)
                sub = df[(df["region"] == region) & (df["cohort"] == cohort)]
                infeasible_x: list[float] = []
                for m, model in enumerate(models):
                    colour = MODEL_COLOR_CYCLE[m % len(MODEL_COLOR_CYCLE)]
                    marker = _MODEL_MARKERS[m % len(_MODEL_MARKERS)]
                    for g, guarantee in enumerate(guarantees):
                        slot = m * len(guarantees) + g
                        dx = (slot - (n_slots - 1) / 2) * _DODGE_STEP
                        rows = sub[(sub["model"] == model) & (sub["guarantee"] == guarantee)]
                        for _, row in rows.iterrows():
                            x = row["alpha"] + dx
                            if row["verdict"] == "infeasible" or pd.isna(row["mean_miss_rate"]):
                                # No bound exists at this alpha: mark it ON the x-axis
                                # line (y = 0, axis bottom is 0), draw no bar.
                                ax.plot(
                                    [x],
                                    [0.0],
                                    marker="x",
                                    ls="",
                                    color=colour,
                                    ms=4,
                                    mew=1.0,
                                    clip_on=False,
                                    zorder=4,
                                )
                                infeasible_x.append(x)
                                continue
                            y = row["mean_miss_rate"]
                            ax.errorbar(
                                [x],
                                [y],
                                yerr=[[y - row["ci_lo"]], [row["ci_hi"] - y]],
                                fmt=marker,
                                color=colour,
                                mfc=colour if guarantee == "crc" else "white",
                                ms=4,
                                elinewidth=0.9,
                                capsize=1.5,
                                zorder=3,
                            )
                if infeasible_x:
                    any_infeasible = True
                    ax.annotate(
                        "infeasible",
                        xy=(min(infeasible_x) - 0.0035, 0.02),
                        xycoords=("data", "axes fraction"),
                        ha="center",  # vertical text left of the x marks: fits the gap
                        va="bottom",
                        rotation=90,
                        zorder=5,
                        bbox={"fc": "white", "ec": "none", "pad": 0.5},
                        fontsize=5.5,
                        color="0.25",
                    )
                ax.set_xticks(alphas)
                ax.set_xlim(min(alphas) - _X_MARGIN, max(alphas) + _X_MARGIN)
                if r == 0:
                    ax.set_title(_COHORT_TITLE.get(cohort, cohort))
                if c == 0:
                    ax.set_ylabel(f"{region}\nrealised miss rate")
                if r == len(regions) - 1:
                    ax.set_xlabel("nominal $\\alpha$")
        for row_axes in axes:
            row_axes[0].set_ylim(bottom=0.0)  # axis starts at 0; infeasible x sits on it

        handles = [
            Line2D(
                [],
                [],
                marker=_MODEL_MARKERS[m % len(_MODEL_MARKERS)],
                color=MODEL_COLOR_CYCLE[m % len(MODEL_COLOR_CYCLE)],
                ls="",
                ms=4,
                label=labels.get(model, model),
            )
            for m, model in enumerate(models)
        ]
        handles += [
            Line2D([], [], marker="o", color="0.2", ls="", ms=4, label="CRC (filled)"),
            Line2D([], [], marker="o", color="0.2", mfc="white", ls="", ms=4, label="RCPS (open)"),
            Line2D([], [], ls="--", color="0.3", label="bound (realised = $\\alpha$)"),
        ]
        if any_infeasible:
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="x",
                    color="0.2",
                    ls="",
                    ms=4,
                    label="infeasible at this $\\alpha$",
                )
            )
        fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.432 / height, 1, 1))
    return fig


def save_figure(
    fig: Figure, out_dir: str | Path, stem: str, dpi: int, sidecar_text: str
) -> list[Path]:
    """Writes `<stem>.pdf` (vector), `<stem>.png` (raster) and `<stem>.txt` (sidecar).

    Args:
        fig: Figure to save.
        out_dir: Output directory, created if missing.
        stem: File name without extension.
        dpi: Resolution of the PNG.
        sidecar_text: Contents of the .txt provenance file.

    Returns:
        The three written paths.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{stem}.pdf", out / f"{stem}.png"]
    # Byte-identical regeneration: matplotlib stamps a CreationDate into the PDF and its
    # version into both files unless told to leave them out.
    fig.savefig(paths[0], format="pdf", metadata={"CreationDate": None, "Producer": None})
    fig.savefig(paths[1], format="png", dpi=dpi, metadata={"Software": None})
    txt = out / f"{stem}.txt"
    txt.write_text(sidecar_text)
    return [*paths, txt]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sidecar_header(command: str, sources: Sequence[str]) -> list[str]:
    """First lines of every sidecar: the command and each source with its SHA-256."""
    lines = [f"command: {command}", "sources:"]
    for s in sources:
        p = _resolve(s)
        digest = _sha256(p) if p.exists() else "FILE NOT FOUND"
        lines.append(f"  {s}  sha256={digest}")
    return lines


def _command_line() -> str:
    """The command that is running now, with Hydra overrides, repo-relative script path."""
    return "python " + " ".join(["scripts/" + Path(sys.argv[0]).name, *sys.argv[1:]])


def build_sidecar(
    df: pd.DataFrame,
    command: str,
    sources: Sequence[str],
    grid: str,
    empty: Mapping[str, str],
    ci_note: str,
) -> str:
    """Builds the provenance text: command, sources + SHA-256, filter, n, draft caption."""
    lines = _sidecar_header(command, sources)
    lines.append(f"filter: grid={grid}; empty={dict(empty)}")
    lines.append("n per cohort (cases scored; range over models/alphas, by region):")
    for cohort, sub in df.groupby("cohort"):
        parts = []
        for region, rsub in sub.groupby("region"):
            ns = rsub["n"].dropna().astype(int)
            parts.append(f"{region}={ns.min()}" + (f"-{ns.max()}" if ns.max() != ns.min() else ""))
        lines.append(f"  {cohort}: " + ", ".join(parts))
    lines += [
        "",
        "draft caption:",
        "Realised mean miss rate at the frozen BraTS-val threshold against the nominal alpha, "
        "by region (rows) and cohort (columns). Filled markers: conformal risk control (CRC); "
        "open markers: RCPS. Dashed line: y = x, the bound; points above it violate the nominal "
        f"alpha. Error bars: {ci_note} A cross at the bottom marks an alpha at which no feasible "
        "threshold exists (no bar). Points are dodged horizontally for legibility; each sits at "
        "its nominal alpha. Source: " + "; ".join(sources) + ".",
    ]
    return "\n".join(lines) + "\n"


def run_realised_vs_nominal(cfg: DictConfig) -> list[Path]:
    """Loads the CSVs, draws Figure 1 and saves it with its sidecar."""
    fc = cfg.realised_vs_nominal
    sources = list(fc.sources)
    empty = OmegaConf.to_container(fc.empty)
    df = load_realised([_resolve(s) for s in sources], empty, fc.grid)
    df = df[df["cohort"].isin(list(fc.cohorts)) & df["model"].isin(list(fc.models))]
    logger.info("n per cohort/model:\n%s", df.groupby(["cohort", "model"])["n"].max())
    meta = json.loads(_resolve(fc.run_meta).read_text())["config"]
    ci_note = (
        f"95% bootstrap confidence interval over cases ({meta['n_boot']} resamples, "
        f"seed {meta['boot_seed']}), as given in ci_lo/ci_hi of the source CSV."
    )
    model_labels = OmegaConf.to_container(fc.get("model_labels", {}))
    fig = plot_realised_vs_nominal(
        df, list(fc.models), list(fc.cohorts), list(fc.regions), model_labels
    )
    text = build_sidecar(df, _command_line(), sources, fc.grid, empty, ci_note)
    paths = save_figure(fig, _resolve(cfg.out_dir), fc.stem, int(cfg.dpi), text)
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- #
# Figure 2 -- risk-gate outcomes
# --------------------------------------------------------------------------- #
# Stack order bottom -> top. Colour-blind-safe (Okabe-Ito).
_OUTCOMES: tuple[tuple[str, str, str], ...] = (
    ("accepted_usable", "Accepted, usable", "#009E73"),
    ("accepted_unusable", "Accepted, unusable (silent failure)", "#D55E00"),
    ("refused_unusable", "Refused, unusable", "#999999"),
    ("refused_usable", "Refused, usable (over-refusal)", "#E69F00"),
)
_GATE_COLUMNS = ["gate", "cohort", "n", "selective_risk", "cp_lo", "cp_hi", "verdict"]
_TOL = 1e-9


def load_gate_outcomes(
    cells_path: str | Path,
    deployed_path: str | Path,
    pipelines: Sequence[str],
    deployed_model: str,
    beta: float,
) -> pd.DataFrame:
    """Builds the four-outcome fractions for the deployed gate and risk-targeted pipelines.

    The four outcomes partition the n cases of a cohort:
    accepted & usable = (n_accepted - k)/n; accepted & unusable = k/n (must equal
    `silent_failure`); refused & usable = `over_refusal`; refused & unusable is the
    remainder (n - n_accepted)/n - over_refusal.

    Rows are selected at the configured `beta`. The deployed gate's numbers do not
    depend on beta but its verdict does, so selecting the beta (not de-duplicating
    across betas) keeps the verdict that matches the risk-targeted bars.

    Args:
        cells_path: `cells.csv` of risk-targeted pipelines.
        deployed_path: `deployed.csv` (pipeline = deployed, one row per model/cohort/beta).
        pipelines: Pipeline names to draw after the deployed gate.
        deployed_model: Which model's deployed gate to draw.
        beta: Selective-risk target to select.

    Returns:
        One row per (gate, cohort) with columns gate, cohort, n, the four outcome
        fractions, selective_risk, cp_lo, cp_hi and verdict.

    Raises:
        ValueError: Missing columns, a (gate, cohort) cell that is not exactly one row,
            silent_failure != k/n, an over-refusal larger than the refused share, or
            fractions that do not sum to 1.
    """
    need = [
        *_GATE_COLUMNS[2:],
        "pipeline",
        "model",
        "beta",
        "n_accepted",
        "k_unusable_accepted",
        "silent_failure",
        "over_refusal",
    ]
    cells = pd.read_csv(cells_path)
    deployed = pd.read_csv(deployed_path)
    for name, frame in (("cells", cells), ("deployed", deployed)):
        missing = [c for c in need if c not in frame.columns]
        if missing:
            raise ValueError(f"{name}: missing required columns {missing}")
    at_beta = lambda f: f[(f["beta"] - beta).abs() < _TOL]  # noqa: E731
    dep = at_beta(deployed)
    dep = dep[dep["model"] == deployed_model].assign(gate="deployed")
    rt = at_beta(cells)
    rt = rt[rt["pipeline"].isin(list(pipelines))].assign(gate=lambda f: f["pipeline"])
    df = pd.concat([dep, rt], ignore_index=True)
    dup = df.duplicated(["gate", "cohort"], keep=False)
    if dup.any():
        raise ValueError(f"duplicate (gate, cohort) rows:\n{df.loc[dup, ['gate', 'cohort']]}")
    wanted = {"deployed", *pipelines}
    if set(df["gate"]) != wanted:
        raise ValueError(f"gates found {sorted(set(df['gate']))}, wanted {sorted(wanted)}")

    n = df["n"].astype(float)
    k = df["k_unusable_accepted"].astype(float)
    n_acc = df["n_accepted"].astype(float)
    # gate_infeasible rows have no accepted count: their fractions stay NaN.
    if ((k / n - df["silent_failure"]).abs() > _TOL).any():
        raise ValueError("silent_failure != k_unusable_accepted / n")
    df["accepted_usable"] = (n_acc - k) / n
    df["accepted_unusable"] = k / n
    df["refused_usable"] = df["over_refusal"]
    df["refused_unusable"] = (n - n_acc) / n - df["over_refusal"]
    outcome_cols = [c for c, _, _ in _OUTCOMES]
    if (df[outcome_cols].min(axis=1) < -_TOL).any():
        raise ValueError("a negative outcome fraction: over_refusal exceeds the refused share")
    ok = df[outcome_cols].notna().all(axis=1)
    if ((df.loc[ok, outcome_cols].sum(axis=1) - 1.0).abs() > _TOL).any():
        raise ValueError("outcome fractions do not sum to 1")
    return df[[*_GATE_COLUMNS[:3], *outcome_cols, *_GATE_COLUMNS[3:]]].reset_index(drop=True)


def plot_risk_gate_outcomes(
    df: pd.DataFrame,
    gates: Sequence[str],
    cohorts: Sequence[str] = ("test", "ssa", "ped"),
    gate_labels: Mapping[str, str] | None = None,
) -> Figure:
    """Draws stacked four-outcome bars: one panel per cohort, one bar per gate.

    Each bar is the fraction of that cohort's n cases in each outcome. Above each bar:
    the verdict and the selective risk (unusable share of accepted) with its
    Clopper-Pearson interval.

    Args:
        df: Output of `load_gate_outcomes`.
        gates: Gate names, left to right.
        cohorts: Panel order.
        gate_labels: Optional gate -> tick label.

    Returns:
        The Figure (one axes per cohort).
    """
    labels = dict(gate_labels or {})
    with plt.rc_context(paper_rc(8.0)):
        fig, axes = plt.subplots(1, len(cohorts), figsize=(7.0, 3.6), sharey=True, squeeze=False)
        for c, cohort in enumerate(cohorts):
            ax = axes[0][c]
            sub = df[df["cohort"] == cohort].set_index("gate")
            for x, gate in enumerate(gates):
                row = sub.loc[gate]
                bottom = 0.0
                for col, _, colour in _OUTCOMES:
                    h = row[col]
                    if pd.isna(h):
                        continue
                    ax.bar(x, h, bottom=bottom, width=0.7, color=colour, lw=0)
                    bottom += h
                if pd.isna(row["selective_risk"]):
                    note = f"{row['verdict']}"
                else:
                    note = (
                        f"{row['verdict']}\n{row['selective_risk']:.3f}\n"
                        f"[{row['cp_lo']:.3f}, {row['cp_hi']:.3f}]"
                    )
                ax.text(x, 1.02, note, ha="center", va="bottom", fontsize=5.5)
            ax.set_xticks(range(len(gates)))
            ax.set_xticklabels([labels.get(g, g) for g in gates], rotation=30, ha="right")
            ax.set_ylim(0, 1.25)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            n_val = int(sub["n"].iloc[0])
            ax.set_title(f"{_COHORT_TITLE.get(cohort, cohort)} (n={n_val})", pad=2)
            ax.grid(axis="x", visible=False)
            if c == 0:
                ax.set_ylabel("fraction of cases")
        handles = [
            matplotlib.patches.Patch(color=colour, label=label) for _, label, colour in _OUTCOMES
        ]
        fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.14, 1, 1))
    return fig


def run_risk_gate_outcomes(cfg: DictConfig) -> list[Path]:
    """Loads the risk-gate CSVs, draws Figure 2 and saves it with its sidecar."""
    fc = cfg.risk_gate_outcomes
    sources = [fc.cells, fc.deployed]
    pipelines = list(fc.pipelines)
    df = load_gate_outcomes(
        _resolve(fc.cells), _resolve(fc.deployed), pipelines, fc.deployed_model, float(fc.beta)
    )
    gates = ["deployed", *pipelines]
    gate_labels = OmegaConf.to_container(fc.get("gate_labels", {}))
    fig = plot_risk_gate_outcomes(df, gates, list(fc.cohorts), gate_labels)
    lines = _sidecar_header(_command_line(), sources)
    lines.append(
        f"filter: beta={fc.beta}; pipelines={pipelines}; deployed model={fc.deployed_model}"
    )
    lines.append("n per cohort:")
    for cohort, sub in df.groupby("cohort"):
        lines.append(f"  {cohort}: {int(sub['n'].iloc[0])}")
    lines += [
        "",
        "draft caption:",
        "Outcome of each gate on every case, as a fraction of the cohort's n. Green: accepted "
        "and usable; vermillion: accepted but unusable (silent failure); grey: refused and "
        "unusable; orange: refused but usable (over-refusal). 'Unusable' is as defined in the "
        "risk-gate run (results/risk_gate/run_summary.json, dice_bar). Above each bar: the "
        "verdict against the selective-risk target "
        f"beta={fc.beta}, the selective risk (silent failures / accepted) and its 95% "
        "Clopper-Pearson interval. The deployed gate is the "
        f"{fc.deployed_model} gate; the other bars are Learn-then-Test risk-targeted gates. "
        "Source: " + "; ".join(sources) + ".",
    ]
    paths = save_figure(fig, _resolve(cfg.out_dir), fc.stem, int(cfg.dpi), "\n".join(lines) + "\n")
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- #
# Figure 3 -- cost of local recalibration
# --------------------------------------------------------------------------- #
_SPLIT_COLUMNS: tuple[str, ...] = (
    "model", "cohort", "region", "alpha", "method", "k", "feasible_rate",
    "mean_realised_risk", "dice_median",
)  # fmt: skip
_KNEEDED_COLUMNS: tuple[str, ...] = (
    "model", "cohort", "region", "alpha", "method", "k_needed", "restorable",
    "frozen_dice_median",
)  # fmt: skip
_SPLIT_KEY = ["model", "cohort", "region", "alpha", "method", "k"]
_KNEEDED_KEY = ["model", "cohort", "region", "alpha", "method"]
_COHORT_SHORT = {"test": "BraTS test", "ssa": "SSA", "ped": "PED"}
_METHOD_STYLE = {"crc": "-", "rcps": "--"}


def load_recalibration(
    splits_path: str | Path, k_needed_path: str | Path, alpha: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Loads the recalibration-cost tables at one alpha and checks one row per cell.

    Args:
        splits_path: `splits_summary.csv` (one row per model/cohort/region/alpha/method/k).
        k_needed_path: `k_needed.csv` (one row per model/cohort/region/alpha/method).
        alpha: Nominal alpha to keep.

    Returns:
        `(splits, k_needed)`, both filtered to `alpha`.

    Raises:
        ValueError: A required column is missing or a cell has more than one row.
    """
    out = []
    for path, cols, key in (
        (splits_path, _SPLIT_COLUMNS, _SPLIT_KEY),
        (k_needed_path, _KNEEDED_COLUMNS, _KNEEDED_KEY),
    ):
        df = pd.read_csv(path)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{path}: missing required columns {missing}")
        df = df[(df["alpha"] - alpha).abs() < 1e-9].reset_index(drop=True)
        dup = df.duplicated(key, keep=False)
        if dup.any():
            raise ValueError(f"{path}: duplicate cells:\n{df.loc[dup, key]}")
        out.append(df)
    return out[0], out[1]


def plot_recalibration_cost(
    splits: pd.DataFrame,
    k_needed: pd.DataFrame,
    models: Sequence[str],
    panels: Sequence[tuple[str, str]],
    alpha: float,
    model_labels: Mapping[str, str] | None = None,
    min_feasible_rate: float = 0.9,
) -> Figure:
    """Draws held-out miss rate (row 1) and mask Dice (row 2) against local cases k.

    Colour = model, solid = CRC, dashed = RCPS. A point is hollow when fewer than
    `min_feasible_rate` of the random splits gave a feasible threshold (its mean is
    then over a biased subset). A vertical tick marks k_needed on each curve; a thin
    horizontal line is the frozen-threshold Dice. A panel where no model/method is
    restorable at any k is annotated "not restorable".

    Args:
        splits: From `load_recalibration`.
        k_needed: From `load_recalibration`.
        models: Models to draw, in legend order.
        panels: `(cohort, region)` per column.
        alpha: Nominal alpha (horizontal dashed line in row 1).
        model_labels: Optional model key -> legend text.
        min_feasible_rate: Feasibility below which a point is drawn hollow.

    Returns:
        The Figure (2 rows x len(panels) columns).
    """
    labels = dict(model_labels or {})
    with plt.rc_context(paper_rc(8.0)):
        fig, axes = plt.subplots(
            2, len(panels), figsize=(7.0, 4.4), sharex="col", sharey="row", squeeze=False
        )
        for c, (cohort, region) in enumerate(panels):
            top, bottom = axes[0][c], axes[1][c]
            top.axhline(alpha, ls="--", color="0.3", lw=1.0, zorder=1)
            panel = splits[(splits["cohort"] == cohort) & (splits["region"] == region)]
            kn_panel = k_needed[(k_needed["cohort"] == cohort) & (k_needed["region"] == region)]
            for m, model in enumerate(models):
                colour = MODEL_COLOR_CYCLE[m % len(MODEL_COLOR_CYCLE)]
                for method, ls in _METHOD_STYLE.items():
                    cell = panel[(panel["model"] == model) & (panel["method"] == method)]
                    cell = cell.dropna(subset=["mean_realised_risk"]).sort_values("k")
                    kn = kn_panel[(kn_panel["model"] == model) & (kn_panel["method"] == method)]
                    if not kn.empty and pd.notna(kn["frozen_dice_median"].iloc[0]):
                        bottom.axhline(
                            kn["frozen_dice_median"].iloc[0], color=colour, ls=ls, lw=0.5, alpha=0.6
                        )
                    if cell.empty:
                        continue
                    for ax, col in ((top, "mean_realised_risk"), (bottom, "dice_median")):
                        ax.plot(cell["k"], cell[col], color=colour, ls=ls, lw=1.1, zorder=3)
                        for _, row in cell.iterrows():
                            solid = row["feasible_rate"] >= min_feasible_rate
                            ax.plot(
                                [row["k"]], [row[col]], marker="o", ms=3, color=colour,
                                mfc=colour if solid else "white", zorder=4,
                            )  # fmt: skip
                        if not kn.empty and pd.notna(kn["k_needed"].iloc[0]):
                            at_k = cell[cell["k"] == kn["k_needed"].iloc[0]]
                            if not at_k.empty:
                                ax.plot(
                                    [at_k["k"].iloc[0]], [at_k[col].iloc[0]], marker="|",
                                    ms=11, mew=1.6, color=colour, zorder=5,
                                )  # fmt: skip
            if not kn_panel["restorable"].astype(bool).any():
                note = "not restorable"
                if panel["mean_realised_risk"].isna().all():
                    # Every random split was infeasible, so there is no curve to draw.
                    note += "\n(no feasible threshold\nat any $k$)"
                top.text(0.5, 0.93, note, transform=top.transAxes, ha="center",
                         va="top", fontsize=7, style="italic")  # fmt: skip
            top.set_title(f"{_COHORT_SHORT.get(cohort, cohort)} {region}")
            bottom.set_xlabel("local labelled cases $k$")
            if c == 0:
                top.set_ylabel("held-out realised\nmiss rate")
                bottom.set_ylabel("median Dice of\nrecalibrated mask")
        # Same k range everywhere, so a panel with no curve (all infeasible) is still scaled.
        in_panels = pd.Series(False, index=splits.index)
        for cohort, region in panels:
            in_panels |= (splits["cohort"] == cohort) & (splits["region"] == region)
        k_all = splits.loc[in_panels, "k"]
        for ax in axes.ravel():  # sharex is per column, so set every axes
            ax.set_xlim(k_all.min() - 2, k_all.max() + 2)
        top_row_max = splits["mean_realised_risk"].max()
        axes[0][0].set_ylim(0, max(top_row_max * 1.05, alpha * 1.2))
        axes[1][0].set_ylim(0, 1.0)
        handles = [
            Line2D([], [], color=MODEL_COLOR_CYCLE[m % len(MODEL_COLOR_CYCLE)],
                   label=labels.get(model, model))
            for m, model in enumerate(models)
        ]  # fmt: skip
        handles += [
            Line2D([], [], color="0.2", ls="-", label="CRC"),
            Line2D([], [], color="0.2", ls="--", label="RCPS"),
            Line2D([], [], color="0.3", ls="--", lw=1.0, label="target $\\alpha$"),
            Line2D([], [], marker="o", color="0.2", mfc="white", ls="",
                   label=f"feasible in < {min_feasible_rate:.0%} of splits"),
            Line2D([], [], marker="|", color="0.2", ls="", ms=9, mew=1.6, label="$k$ needed"),
            Line2D([], [], color="0.2", lw=0.5, label="frozen-threshold Dice"),
        ]  # fmt: skip
        fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.13, 1, 1))
    return fig


def run_recalibration_cost(cfg: DictConfig) -> list[Path]:
    """Loads the recalibration-cost CSVs, draws Figure 3 and saves it with its sidecar."""
    fc = cfg.recalibration_cost
    sources = [fc.splits, fc.k_needed]
    alpha = float(fc.alpha)
    splits, k_needed = load_recalibration(_resolve(fc.splits), _resolve(fc.k_needed), alpha)
    panels = [(p.cohort, p.region) for p in fc.panels]
    model_labels = OmegaConf.to_container(fc.get("model_labels", {}))
    meta = json.loads(_resolve(fc.run_meta).read_text())
    minutes = meta["config"]["minutes_per_case"]
    fig = plot_recalibration_cost(
        splits, k_needed, list(fc.models), panels, alpha, model_labels,
        float(meta["config"]["min_feasible_rate"]),
    )  # fmt: skip
    lines = _sidecar_header(_command_line(), sources)
    lines.append(f"filter: alpha={alpha}; panels={panels}; models={list(fc.models)}")
    lines.append(f"n_splits per cell: {sorted(splits['n_splits'].unique().tolist())}")
    lines += [
        "",
        "draft caption:",
        "Counterfactual, not external validation: for each cohort, k of its own cases are drawn "
        "at random (1000 random splits), the conformal threshold is refit on them, and the "
        "miss rate and mask quality are read on the held-out remainder. Top: mean held-out miss "
        f"rate against k; dashed horizontal line: target alpha = {alpha}. Bottom: median Dice of "
        "the recalibrated mask; thin horizontal lines: Dice at the frozen BraTS-val threshold. "
        "Colour: model; solid: CRC; dashed: RCPS. Hollow points: a feasible threshold existed in "
        "fewer than 90% of splits. Vertical ticks: smallest k that restores the bound. "
        f"Annotator time is k x {minutes / 60:g} h/case, a literature rate (Lotan et al., AJNR "
        "2022), not measured here. Source: " + "; ".join(sources) + ".",
    ]
    paths = save_figure(fig, _resolve(cfg.out_dir), fc.stem, int(cfg.dpi), "\n".join(lines) + "\n")
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- #
# Figure 4 -- severity dose-response
# --------------------------------------------------------------------------- #
_CLEAN_KIND = "none"  # descriptive.csv stores the clean (level 0) shard under this kind
_SEV_COLUMNS: tuple[str, ...] = (
    "model", "kind", "level_index", "quantity", "region", "alpha", "method", "n",
    "value", "ci_lo", "ci_hi",
)  # fmt: skip
_VERDICT_COLUMNS: tuple[str, ...] = ("kind", "graded_regions", "verdict")
_SEV_KEY = ["model", "kind", "level_index", "region"]


def load_severity(
    descriptive_path: str | Path,
    kind_verdicts_path: str | Path,
    alpha: float,
    method: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Loads the severity-ladder realised risk per (model, kind, level, region).

    Keeps `quantity == realised_risk` rows of the given conformal `method` at `alpha`
    (the same selection `scripts/severity_ladder_analysis.py` plots). The clean level-0
    shard is stored once per model under kind `none`; it is copied onto every corruption
    kind so each kind's ladder starts at level 0.

    Args:
        descriptive_path: `descriptive.csv`.
        kind_verdicts_path: `kind_verdicts.csv`.
        alpha: Nominal alpha (the analysis' primary alpha).
        method: Conformal method label, e.g. `crc_v1`.

    Returns:
        `(risk, verdicts)`: risk has one row per (model, kind, level_index, region).

    Raises:
        ValueError: A required column is missing, no rows survive, or a cell is duplicated.
    """
    desc = pd.read_csv(descriptive_path)
    verdicts = pd.read_csv(kind_verdicts_path)
    for name, frame, cols in (
        ("descriptive", desc, _SEV_COLUMNS),
        ("kind_verdicts", verdicts, _VERDICT_COLUMNS),
    ):
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ValueError(f"{name}: missing required columns {missing}")
    risk = desc[
        (desc["quantity"] == "realised_risk")
        & (desc["method"] == method)
        & ((desc["alpha"] - alpha).abs() < 1e-9)
    ]
    clean = risk[risk["kind"] == _CLEAN_KIND]
    kinds = sorted(set(risk["kind"]) - {_CLEAN_KIND})
    if not kinds or clean.empty:
        raise ValueError(f"no realised_risk rows for method={method!r}, alpha={alpha}")
    risk = pd.concat(
        [risk[risk["kind"] != _CLEAN_KIND], *[clean.assign(kind=k) for k in kinds]],
        ignore_index=True,
    )
    dup = risk.duplicated(_SEV_KEY, keep=False)
    if dup.any():
        raise ValueError(f"duplicate cells:\n{risk.loc[dup, _SEV_KEY]}")
    return risk, verdicts


def plot_severity_dose_response(
    risk: pd.DataFrame,
    verdicts: pd.DataFrame,
    models: Sequence[str],
    kinds: Sequence[str],
    regions: Sequence[str],
    alpha: float,
    model_labels: Mapping[str, str] | None = None,
    kind_labels: Mapping[str, str] | None = None,
) -> Figure:
    """Draws frozen-threshold miss rate vs severity level: rows = region, columns = kind.

    One line per model with its 95% CI. The x positions are the ladder levels that exist
    (0 = clean, then 2, 3, 4), evenly spaced. Each panel is labelled with the registered
    verdict for that kind and region: GRADED when the region is in the kind's
    `graded_regions`, otherwise NOT GRADED. A model with no rows for a kind (the baseline
    for bias and gamma) simply has no line.

    Args:
        risk: From `load_severity`.
        verdicts: Kind verdicts from `load_severity`.
        models: Models, in legend order.
        kinds: Column order.
        regions: Row order.
        alpha: Nominal alpha (horizontal dashed line).
        model_labels: Optional model key -> legend text.
        kind_labels: Optional kind key -> column title.

    Returns:
        The Figure (len(regions) x len(kinds) axes).
    """
    m_labels = dict(model_labels or {})
    k_labels = dict(kind_labels or {})
    levels = sorted(risk["level_index"].unique())
    pos = {lvl: i for i, lvl in enumerate(levels)}
    vrow = verdicts.set_index("kind")
    with plt.rc_context(paper_rc(8.0)):
        fig, axes = plt.subplots(
            len(regions), len(kinds), figsize=(7.2, 3.3), sharex=True, sharey="row", squeeze=False
        )
        for r, region in enumerate(regions):
            for c, kind in enumerate(kinds):
                ax = axes[r][c]
                ax.axhline(alpha, ls="--", color="0.3", lw=1.0, zorder=1)
                sub = risk[(risk["kind"] == kind) & (risk["region"] == region)]
                for m, model in enumerate(models):
                    cell = sub[sub["model"] == model].sort_values("level_index")
                    if cell.empty:
                        continue
                    x = [
                        pos[lvl] + (m - (len(models) - 1) / 2) * 0.06 for lvl in cell["level_index"]
                    ]
                    y = cell["value"].to_numpy(float)
                    err = [y - cell["ci_lo"].to_numpy(float), cell["ci_hi"].to_numpy(float) - y]
                    ax.errorbar(
                        x, y, yerr=err, color=MODEL_COLOR_CYCLE[m % len(MODEL_COLOR_CYCLE)],
                        marker=_MODEL_MARKERS[m % len(_MODEL_MARKERS)], ms=3.5, capsize=1.5,
                        elinewidth=0.8, lw=1.1, zorder=3,
                    )  # fmt: skip
                graded = region in str(vrow.loc[kind, "graded_regions"]).split(",")
                verdict = "GRADED" if graded else "NOT GRADED"
                ax.text(
                    0.04, 0.96, verdict, transform=ax.transAxes, ha="left", va="top",
                    fontsize=6, fontweight="bold" if graded else "normal",
                    color="0.1" if graded else "0.45",
                )  # fmt: skip
                if r == 0:
                    ax.set_title(k_labels.get(kind, kind))
                if c == 0:
                    ax.set_ylabel(f"{region}\nmiss rate")
                if r == len(regions) - 1:
                    ax.set_xlabel("level")
        axes[0][0].set_xticks(list(pos.values()))
        axes[0][0].set_xticklabels([str(lvl) for lvl in levels])
        axes[0][0].set_ylim(bottom=0.0)
        handles = [
            Line2D([], [], color=MODEL_COLOR_CYCLE[m % len(MODEL_COLOR_CYCLE)],
                   marker=_MODEL_MARKERS[m % len(_MODEL_MARKERS)], ms=4,
                   label=m_labels.get(model, model))
            for m, model in enumerate(models)
        ]  # fmt: skip
        handles.append(Line2D([], [], ls="--", color="0.3", label="target $\\alpha$"))
        fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def run_severity_dose_response(cfg: DictConfig) -> list[Path]:
    """Loads the severity-ladder CSVs, draws Figure 4 and saves it with its sidecar."""
    fc = cfg.severity_dose_response
    sources = [fc.descriptive, fc.kind_verdicts]
    alpha = float(fc.alpha)
    risk, verdicts = load_severity(
        _resolve(fc.descriptive), _resolve(fc.kind_verdicts), alpha, fc.method
    )
    models = list(fc.models)
    kinds = list(fc.kinds)
    regions = list(fc.regions)
    fig = plot_severity_dose_response(
        risk, verdicts, models, kinds, regions, alpha,
        OmegaConf.to_container(fc.get("model_labels", {})),
        OmegaConf.to_container(fc.get("kind_labels", {})),
    )  # fmt: skip
    lines = _sidecar_header(_command_line(), sources)
    lines.append(f"filter: quantity=realised_risk; method={fc.method}; alpha={alpha}")
    lines.append(f"n cases per cell: {sorted(risk['n'].unique().tolist())}")
    lines.append(f"levels: {sorted(risk['level_index'].unique().tolist())} (no level 1)")
    lines += [
        "",
        "draft caption:",
        f"Realised miss rate of the frozen BraTS-val threshold (v1 conformal risk control, nominal "
        f"alpha = {alpha}, dashed line) on the test cases corrupted at increasing severity, by "
        "corruption kind (columns) and region (rows). Level 0 is the clean data; the ladder has "
        "levels 0, 2, 3 and 4. Error bars: 95% intervals as given in the source CSV. "
        "Colour: model. "
        "The label in each panel is the registered verdict of the severity-ladder analysis "
        "(GRADED: the miss rate rises with severity in that region for every measured model). "
        "The baseline U-Net was not run for bias and gamma (cut by Amendment 3), so those panels "
        "show two models by design. Thick slices are not graded: the models over-segment under "
        "that corruption, which the miss-rate bound cannot see. Source: "
        + "; ".join(sources)
        + ".",
    ]
    paths = save_figure(fig, _resolve(cfg.out_dir), fc.stem, int(cfg.dpi), "\n".join(lines) + "\n")
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- #
# Figure 5 -- real-DICOM front-end cost (W3.4)
# --------------------------------------------------------------------------- #
_DICOM_GROUPS: tuple[tuple[str, str], ...] = (
    ("research", "#0072B2"),
    ("atlas", "#E69F00"),
    ("carried", "#009E73"),
    ("overridden", "#D55E00"),
)
_E3_ROWS: tuple[tuple[str, str, str], ...] = (
    ("p_accepted_and_usable", "accepted and usable", "#009E73"),
    ("p_silent_failure", "silent failure", "#D55E00"),
)
_E3_COLUMNS: tuple[str, ...] = ("atlas", "carried", "overridden")
_TOL_E1 = 1e-9


def load_real_dicom(
    per_case_path: str | Path,
    e1_path: str | Path,
    e2_path: str | Path,
    e3_path: str | Path,
    region: str = "WT",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Builds the Figure 5 populations and checks them against the registered endpoints.

    The paired population mirrors E1: studies the deployed run produced a mask for (they
    have a carry-QC Dice) minus those whose carry-QC Dice is below the threshold. The
    overridden population mirrors E2: thick-slice refusals run with the refusal overridden
    whose carry-QC Dice passed. Both are recomputed here and compared with `e1.json` /
    `e2.json` before anything is drawn.

    Args:
        per_case_path: `per_case.csv`.
        e1_path: `e1.json` (population size, exclusion list, per-region median/mean diff).
        e2_path: `e2.json` (carried n and the excluded case ids).
        e3_path: `e3_table.csv`.
        region: Region whose Dice is shown.

    Returns:
        `(paired, overridden, e3)`. `paired` has case_id, research, atlas, carried (one row
        per study); `overridden` has case_id, value; `e3` is the two E3 rows per column.

    Raises:
        ValueError: A required column is missing, a case id repeats, or the recomputed n,
            exclusion set or median/mean difference does not match e1.json / e2.json.
    """
    pc = pd.read_csv(per_case_path)
    e1 = json.loads(Path(e1_path).read_text())
    e2 = json.loads(Path(e2_path).read_text())
    e3 = pd.read_csv(e3_path)
    cols = [
        "case_id", "carry_qc_dice", "thick_slice_refusal", "override_carry_qc_dice",
        f"research_dice_{region}", f"atlas_dice_{region}", f"carried_dice_{region}",
        f"override_carried_dice_{region}",
    ]  # fmt: skip
    missing = [c for c in cols if c not in pc.columns]
    if missing:
        raise ValueError(f"per_case: missing required columns {missing}")
    if pc["case_id"].duplicated().any():
        raise ValueError("per_case: duplicate case_id")

    thr = float(e1["carry_qc_threshold"])
    has_mask = pc[pc["carry_qc_dice"].notna()]
    excluded = set(has_mask.loc[has_mask["carry_qc_dice"] < thr, "case_id"])
    if excluded != set(e1["excluded_carry_qc_case_ids"]):
        raise ValueError("carry-QC exclusion set differs from e1.json")
    pop = has_mask[~has_mask["case_id"].isin(excluded)]
    if len(pop) != e1["n_population"]:
        raise ValueError(f"E1 n is {len(pop)}, e1.json says {e1['n_population']}")
    paired = pd.DataFrame(
        {
            "case_id": pop["case_id"],
            "research": pop[f"research_dice_{region}"],
            "atlas": pop[f"atlas_dice_{region}"],
            "carried": pop[f"carried_dice_{region}"],
        }
    ).reset_index(drop=True)
    diff = paired["carried"] - paired["research"]
    reg = next(r for r in e1["per_region"] if r["region"] == region)
    if (
        abs(diff.median() - reg["median_diff"]) > _TOL_E1
        or abs(diff.mean() - reg["mean_diff"]) > _TOL_E1
        or int(diff.notna().sum()) != reg["n"]
    ):
        raise ValueError(f"{region} carried-minus-research median/mean/n differs from e1.json")

    thick = pc[pc["thick_slice_refusal"].astype(bool)]
    passed = thick[thick["override_carry_qc_dice"] >= float(e2["carry_qc_threshold"])]
    over = passed[passed[f"override_carried_dice_{region}"].notna()]
    if len(over) != e2["carried"]["n"]:
        raise ValueError(f"E2 n is {len(over)}, e2.json says {e2['carried']['n']}")
    if set(thick["case_id"]) - set(over["case_id"]) != set(e2["excluded_case_ids"]):
        raise ValueError("thick-slice exclusion set differs from e2.json")
    overridden = pd.DataFrame(
        {"case_id": over["case_id"], "value": over[f"override_carried_dice_{region}"]}
    ).reset_index(drop=True)

    rows = e3[e3["row"].isin([r for r, _, _ in _E3_ROWS]) & e3["column"].isin(_E3_COLUMNS)]
    if rows.duplicated(["row", "column"]).any() or len(rows) != len(_E3_ROWS) * len(_E3_COLUMNS):
        raise ValueError("e3_table: expected one row per (row, column)")
    return paired, overridden, rows.reset_index(drop=True)


def plot_real_dicom(
    paired: pd.DataFrame,
    overridden: pd.DataFrame,
    e3: pd.DataFrame,
    group_labels: Mapping[str, str] | None = None,
    e3_labels: Mapping[str, str] | None = None,
    usable_bar: float = 0.7,
    region: str = "WT",
) -> Figure:
    """Draws (a) paired Dice per study in four groups and (b) the E3 outcome bars.

    Panel (a): research, atlas and carried points of the same study are joined by thin
    grey lines; the overridden thick-slice studies are different studies, so they have no
    lines. Short horizontal bars are group medians; the dashed line is the usable bar.
    Panel (b): P(accepted and usable) and P(silent failure) with the 95% CI of e3_table.csv.

    Args:
        paired: Paired population from `load_real_dicom`.
        overridden: Overridden thick-slice population from `load_real_dicom`.
        e3: E3 rows from `load_real_dicom`.
        group_labels: Optional group key -> tick label for panel (a) (may contain newlines).
        e3_labels: Optional column key -> tick label for panel (b).
        usable_bar: Dice below which a mask is unusable.
        region: Region name for the axis label.

    Returns:
        The Figure with two axes.
    """
    labels = dict(group_labels or {})
    labels_b = dict(e3_labels or {})
    with plt.rc_context(paper_rc(8.0)):
        fig, (ax, bx) = plt.subplots(
            1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [1.6, 1]}
        )
        ax.axhline(usable_bar, ls="--", color="0.3", lw=1.0, zorder=1)
        trio = ("research", "atlas", "carried")
        for _, row in paired.iterrows():
            ax.plot(range(3), [row[g] for g in trio], color="0.75", lw=0.5, zorder=2)
        values = {g: paired[g].to_numpy(float) for g in trio}
        values["overridden"] = overridden["value"].to_numpy(float)
        for i, (group, colour) in enumerate(_DICOM_GROUPS):
            y = values[group]
            x = np.full(len(y), float(i))
            if group == "overridden":  # different studies, no joining lines: spread by rank
                x = i + np.linspace(-0.15, 0.15, len(y))[np.argsort(np.argsort(y))]
            ax.plot(x, y, "o", ms=3, color=colour, alpha=0.85, zorder=3)
            ax.plot([i - 0.3, i + 0.3], [np.median(y)] * 2, color="black", lw=1.6, zorder=4)
            ax.text(i + 0.33, np.median(y), f"{np.median(y):.2f}", fontsize=6, va="center")
        ax.set_xticks(range(len(_DICOM_GROUPS)))
        ax.set_xticklabels(
            [f"{labels.get(g, g)}\n(n={len(values[g])})" for g, _ in _DICOM_GROUPS], fontsize=6.5
        )
        ax.set_xlim(-0.5, len(_DICOM_GROUPS) - 0.1)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(f"{region} Dice")
        ax.set_title("(a) Dice per study", loc="left")
        ax.grid(axis="x", visible=False)

        width = 0.36
        for j, (row_name, label, colour) in enumerate(_E3_ROWS):
            sub = e3[e3["row"] == row_name].set_index("column").loc[list(_E3_COLUMNS)]
            y = sub["value"].to_numpy(float)
            err = [y - sub["ci_lo"].to_numpy(float), sub["ci_hi"].to_numpy(float) - y]
            bx.bar(
                np.arange(len(_E3_COLUMNS)) + (j - 0.5) * width, y, width, color=colour,
                yerr=err, error_kw={"elinewidth": 0.8, "capsize": 1.5}, label=label,
            )  # fmt: skip
        n_by_col = e3.groupby("column")["n"].first()
        bx.set_xticks(range(len(_E3_COLUMNS)))
        bx.set_xticklabels(
            [f"{labels_b.get(c, c)}\n(n={int(n_by_col[c])})" for c in _E3_COLUMNS], fontsize=6.5
        )
        bx.set_ylim(0, 1.0)
        bx.set_ylabel("fraction of studies")
        bx.set_title("(b) E3 outcomes", loc="left")
        bx.grid(axis="x", visible=False)
        bx.legend(loc="upper left", fontsize=6)
        fig.tight_layout()
    return fig


def run_real_dicom_three_column(cfg: DictConfig) -> list[Path]:
    """Loads the real-DICOM results, draws Figure 5 and saves it with its sidecar."""
    fc = cfg.real_dicom_three_column
    sources = [fc.per_case, fc.e1, fc.e2, fc.e3]
    paired, overridden, e3 = load_real_dicom(*[_resolve(p) for p in sources], region=fc.region)
    e1 = json.loads(_resolve(fc.e1).read_text())
    e2 = json.loads(_resolve(fc.e2).read_text())
    fig = plot_real_dicom(
        paired, overridden, e3, OmegaConf.to_container(fc.get("group_labels", {})),
        OmegaConf.to_container(fc.get("e3_labels", {})), float(e2["usable_threshold"]), fc.region,
    )  # fmt: skip
    lines = _sidecar_header(_command_line(), sources)
    lines.append(f"region: {fc.region}; usable bar: {e2['usable_threshold']}")
    lines.append("n per group:")
    lines.append(
        f"  research / atlas / carried (same studies, paired): {len(paired)} "
        f"(E1 population; {e1['n_excluded_carry_qc']} studies with a mask excluded for carry-QC "
        f"Dice < {e1['carry_qc_threshold']}; here the same 37 are shown in all three paired "
        "groups so the lines are paired, whereas in E3 carry QC drops studies from the carried "
        "column only)"
    )
    lines.append(
        f"  overridden thick-slice: {len(overridden)} of {e2['n_thick']} thick-slice refusals "
        f"({e2['n_excluded']} excluded: carry-QC Dice < {e2['carry_qc_threshold']} or unscored)"
    )
    lines += [
        "",
        "draft caption:",
        "NOT external validation: BraTS 2021 test-split patients via their original RSNA DICOM. "
        f"(a) {fc.region} Dice of the same model on each study: the research path (the "
        "BraTS-preprocessed input), our clinical front end scored in atlas space, and our "
        "front end scored against the carried reference; grey lines join one study. Studies "
        f"are the {len(paired)} that produced a mask and passed carry QC. The right-hand group "
        f"is the {len(overridden)} thick-slice refusals run with the refusal overridden and "
        "scored on the carried reference (different studies, no joining lines). Black bars: "
        f"medians; dashed line: the {e2['usable_threshold']} usable bar. (b) E3: probability a "
        "study is accepted and usable, and probability of silent failure (accepted but "
        "unusable), with 95% intervals from e3_table.csv; the denominators differ by column "
        "(see n). Source: " + "; ".join(sources) + ".",
    ]
    paths = save_figure(fig, _resolve(cfg.out_dir), fc.stem, int(cfg.dpi), "\n".join(lines) + "\n")
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- #
# Figure 6 -- failure montage (needs local data/ and outputs/)
# --------------------------------------------------------------------------- #
_FLAIR = 3  # channel order of image.npy: t1, t1ce, t2, flair
_NEEDS_LOCAL_DATA = (
    "Needs local data: this figure reads volumes from data/preprocessed/ and saved logits "
    "from outputs/, which are not in a fresh clone; it is skipped there and the committed "
    "files are kept."
)


def _semester():
    """Imports scripts/plot_semester_figures.py (its example-segmentation helpers).

    `scripts/` is not a package, so its directory is put on sys.path first. Imported
    lazily because it pulls in torch, which the other figures do not need.
    """
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import importlib

    return importlib.import_module("plot_semester_figures")


def select_montage_case(
    per_case: pd.DataFrame, accepted: bool, usable: bool, pick: str, dice_col: str = "dice_WT"
) -> str | None:
    """Picks one case deterministically from a per-case table.

    Keeps rows whose `accepted` and `usable` flags equal the requested values, then:
    `pick="median"` takes the case whose Dice is closest to the median Dice of that
    group (an even-sized group has no middle case, so the closest one); `pick="min"`
    takes the lowest Dice. Ties go to the smaller case_id, so the result never depends
    on row order.

    Args:
        per_case: Table with `case_id, accepted, usable` and `dice_col`.
        accepted: Required gate outcome (True = the gate accepted the case).
        usable: Required mask usability.
        pick: `median` or `min`.
        dice_col: Dice column to rank on.

    Returns:
        The case id, or None when no case is in that group.

    Raises:
        ValueError: Unknown `pick` or a missing column.
    """
    if pick not in ("median", "min"):
        raise ValueError(f"unknown pick {pick!r}; use 'median' or 'min'")
    missing = [c for c in ("case_id", "accepted", "usable", dice_col) if c not in per_case.columns]
    if missing:
        raise ValueError(f"per-case table: missing columns {missing}")
    group = per_case[
        (per_case["accepted"].astype(bool) == accepted)
        & (per_case["usable"].astype(bool) == usable)
    ].dropna(subset=[dice_col])
    if group.empty:
        return None
    group = group.assign(case_id=group["case_id"].astype(str))
    if pick == "median":
        rank = (group[dice_col] - group[dice_col].median()).abs()
    else:
        rank = group[dice_col]
    return str(group.assign(_rank=rank).sort_values(["_rank", "case_id"]).iloc[0]["case_id"])


def draw_montage_case(
    ax_ref: plt.Axes, ax_pred: plt.Axes, cohort: Mapping[str, str], case_id: str,
    row: pd.Series, cfg: Any,
) -> dict[str, float]:  # fmt: skip
    """Loads ONE case, checks its Dice against the table, draws reference and prediction.

    Logits become a mask exactly as the evaluation does (`postprocess_logits` with the
    `inference.postprocess` config). The recomputed Dice must match the per-case table
    to 1e-3 or an AssertionError is raised. Only this case's arrays are alive.

    Args:
        ax_ref: Axes for the reference overlay.
        ax_pred: Axes for the prediction overlay.
        cohort: Mapping with `eval_dir` and `prep_dir`.
        case_id: Case to draw.
        row: The case's row of the per-case table.
        cfg: Config with `inference.postprocess`.

    Returns:
        Region name -> recomputed Dice.
    """
    import torch

    from neurovision.analysis.replay import load_case_logits
    from neurovision.inference.postprocess import postprocess_logits
    from neurovision.metrics.segmentation import classes_to_regions

    sem = _semester()
    case_dir = Path(cohort["prep_dir"]) / case_id
    logits = load_case_logits(cohort["eval_dir"], case_id)  # (3, D, H, W), fp32
    prediction = postprocess_logits(torch.from_numpy(logits)[None], cfg)[0].numpy()
    label = np.load(case_dir / "label.npy")  # (D, H, W), values 0..3
    reference = classes_to_regions(torch.from_numpy(label.astype(np.int64)))[0].numpy()
    dice = sem.check_dice_matches_table(prediction, reference, row, case_id)
    k = sem.choose_axial_slice(reference, prediction)
    image = np.load(case_dir / "image.npy", mmap_mode="r")  # (4, D, H, W)
    flair = np.asarray(image[_FLAIR][:, :, k], dtype=np.float32)
    sem._show(ax_ref, flair, sem.regions_to_classes(reference[..., k : k + 1])[:, :, 0])
    sem._show(ax_pred, flair, sem.regions_to_classes(prediction[..., k : k + 1])[:, :, 0])
    return dice


def plot_failure_montage(
    cohorts: Sequence[Mapping[str, str]],
    selections: Sequence[Mapping[str, str | None]],
    tables: Sequence[pd.DataFrame],
    roles: Sequence[tuple[str, str]],
    cfg: Any,
) -> tuple[Figure, list[dict[str, Any]]]:
    """Draws one row per cohort and, per role, a reference | prediction pair.

    Args:
        cohorts: Per cohort `name`, `eval_dir`, `prep_dir`.
        selections: Per cohort, role name -> case id (None = no such case).
        tables: Per cohort per-case table (Dice check, gate decision).
        roles: `(role name, column title)` in column order.
        cfg: Config with `inference.postprocess`.

    Returns:
        The Figure and one record per drawn case (cohort, role, case_id, WT/TC Dice, decision).
    """
    n_rows, n_roles = len(cohorts), len(roles)
    sem = _semester()
    records: list[dict[str, Any]] = []
    with plt.rc_context(paper_rc(7.0)):
        fig = plt.figure(figsize=(7.2, 1.62 * n_rows + 0.6))
        # Per role: two image columns, then a thin spacer column before the next role.
        ratios = ([1.0, 1.0] + [0.14]) * n_roles
        grid = fig.add_gridspec(
            n_rows, len(ratios) - 1, width_ratios=ratios[:-1], wspace=0.03, hspace=0.34
        )
        for r, (cohort, selection, table) in enumerate(zip(cohorts, selections, tables)):
            for c, (role, title) in enumerate(roles):
                ax_ref = fig.add_subplot(grid[r, 3 * c])
                ax_pred = fig.add_subplot(grid[r, 3 * c + 1])
                if r == 0:
                    ax_ref.text(1.0, 1.04, title, transform=ax_ref.transAxes, ha="center",
                                va="bottom", fontsize=7.5, fontweight="bold")  # fmt: skip
                if c == 0:
                    ax_ref.text(-0.06, 0.5, cohort["name"], transform=ax_ref.transAxes,
                                rotation=90, ha="right", va="center", fontsize=8)  # fmt: skip
                case_id = selection.get(role)
                if case_id is None:
                    for ax in (ax_ref, ax_pred):
                        ax.set_xticks([])
                        ax.set_yticks([])
                        ax.grid(visible=False)
                    ax_ref.text(1.0, 0.5, "none in this cohort", transform=ax_ref.transAxes,
                                ha="center", va="center", fontsize=6.5, color="0.4")  # fmt: skip
                    continue
                row = table[table["case_id"].astype(str) == case_id].iloc[0]
                dice = draw_montage_case(ax_ref, ax_pred, cohort, case_id, row, cfg)
                decision = str(row.get("decision", ""))
                ax_ref.text(0.03, 0.97, "reference", transform=ax_ref.transAxes, ha="left",
                            va="top", fontsize=5.5, color="white")  # fmt: skip
                ax_pred.text(0.03, 0.97, "prediction", transform=ax_pred.transAxes, ha="left",
                             va="top", fontsize=5.5, color="white")  # fmt: skip
                ax_ref.text(1.0, -0.03, f"{case_id}\nWT {dice['WT']:.2f} \u00b7 TC {dice['TC']:.2f}"
                            f" \u00b7 {decision}", transform=ax_ref.transAxes, ha="center",
                            va="top", fontsize=5.5)  # fmt: skip
                records.append(
                    dict(cohort=cohort["name"], role=role, case_id=case_id,
                         dice_WT=dice["WT"], dice_TC=dice["TC"], decision=decision)
                )  # fmt: skip
        handles = [
            matplotlib.patches.Patch(color=colour, alpha=0.6, label=name)
            for name, colour in sem._EXAMPLE_CLASSES.values()
        ]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.5, -0.005))  # fmt: skip
    return fig, records


def run_failure_montage(cfg: DictConfig) -> list[Path]:
    """Selects cases from the tracked per-case tables, draws Figure 6 and saves it.

    Skips (returns `[]`) with a warning when the volumes or logits are not on disk, so a
    clean clone can still regenerate the other figures.
    """
    fc = cfg.failure_montage
    cohorts_raw = [{k: str(v) for k, v in c.items()} for c in fc.cohorts]  # repo-relative
    cohorts = [dict(c) for c in cohorts_raw]
    roles = [(str(r.name), str(r.title)) for r in fc.roles]
    required = [_resolve(c["per_case"]) for c in cohorts]
    local = [_resolve(c["prep_dir"]) for c in cohorts]
    local += [_resolve(Path(c["eval_dir"]) / "logits") for c in cohorts]
    absent = [str(p) for p in [*required, *local] if not p.exists()]
    if absent:
        logger.warning("failure_montage SKIPPED: %s Missing: %s", _NEEDS_LOCAL_DATA, absent)
        return []
    for c in cohorts:  # make the paths absolute for the loaders
        c["eval_dir"] = str(_resolve(c["eval_dir"]))
        c["prep_dir"] = str(_resolve(c["prep_dir"]))
    tables = [pd.read_csv(_resolve(c["per_case"])) for c in cohorts]
    rules = {str(r.name): r for r in fc.roles}
    selections = [
        {
            name: select_montage_case(
                t, bool(rule.accepted), bool(rule.usable), str(rule.pick), str(fc.dice_col)
            )
            for name, rule in rules.items()
        }
        for t in tables
    ]
    fig, records = plot_failure_montage(cohorts, selections, tables, roles, cfg)
    per_case_paths = [c["per_case"] for c in cohorts_raw]
    lines = _sidecar_header(_command_line(), per_case_paths)
    local_inputs = [str(Path(c["eval_dir"]) / "logits") for c in cohorts_raw]
    local_inputs += [c["prep_dir"] for c in cohorts_raw]
    lines.append("also read (local only, not hashed): " + "; ".join(local_inputs))
    lines.append(_NEEDS_LOCAL_DATA)
    lines.append("selection rules (deterministic; ties go to the smaller case_id):")
    for r in fc.roles:
        lines.append(
            f"  {r.name}: accepted={r.accepted}, usable={r.usable}, pick={r.pick} on {fc.dice_col}"
        )
    lines.append("chosen cases (Dice recomputed from the logits, matched the table to 1e-3):")
    for rec in records:
        lines.append(
            f"  {rec['cohort']} / {rec['role']}: {rec['case_id']}  WT {rec['dice_WT']:.4f}  "
            f"TC {rec['dice_TC']:.4f}  decision={rec['decision']}"
        )
    lines += [
        "",
        "draft caption:",
        "Deployed model (neurovision, seed 42), one row per cohort. Per case, left: reference; "
        "right: prediction, on the FLAIR axial slice with the largest reference whole-tumour "
        "area. Columns: a typical case (median WT Dice among accepted and usable), a silent "
        "failure (accepted but unusable; the median WT Dice among those), and a correctly "
        "refused case (refused and unusable; the lowest WT Dice). Cases are chosen by "
        "these rules from results/error_budget/per_case_*.csv, not by eye. Annotated: "
        "case id, WT and TC Dice, and the gate decision. Class colours as in the legend.",
    ]
    paths = save_figure(fig, _resolve(cfg.out_dir), fc.stem, int(cfg.dpi), "\n".join(lines) + "\n")
    plt.close(fig)
    return paths


# Later figures plug in here: name -> function(cfg) returning the written paths.
FIGURES: dict[str, Callable[[DictConfig], list[Path]]] = {
    "realised_vs_nominal": run_realised_vs_nominal,
    "risk_gate_outcomes": run_risk_gate_outcomes,
    "recalibration_cost": run_recalibration_cost,
    "severity_dose_response": run_severity_dose_response,
    "real_dicom_three_column": run_real_dicom_three_column,
    "failure_montage": run_failure_montage,
}


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/paper_figures")
def main(cfg: DictConfig) -> None:
    """Draws every figure named in `cfg.figures`."""
    setup_logging(level="INFO")
    for name in cfg.figures:
        if name not in FIGURES:
            raise ValueError(f"unknown figure {name!r}; known: {sorted(FIGURES)}")
        for p in FIGURES[name](cfg):
            logger.info("wrote %s", p)


if __name__ == "__main__":
    main()
