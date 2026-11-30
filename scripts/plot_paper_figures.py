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

import hydra
import matplotlib
import matplotlib.patches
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
    with plt.rc_context(paper_rc(8.0)):
        fig, axes = plt.subplots(
            len(regions),
            len(cohorts),
            figsize=(7.0, 6.4),
            sharex=True,
            sharey="row",  # PED sits far above the others; keep each row comparable, never clip
            squeeze=False,
        )
        guarantees = ("crc", "rcps")
        n_slots = len(models) * len(guarantees)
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
            Line2D(
                [], [], marker="x", color="0.2", ls="", ms=4, label="infeasible at this $\\alpha$"
            ),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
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
    fig.savefig(paths[0], format="pdf")
    fig.savefig(paths[1], format="png", dpi=dpi)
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


# Later figures plug in here: name -> function(cfg) returning the written paths.
FIGURES: dict[str, Callable[[DictConfig], list[Path]]] = {
    "realised_vs_nominal": run_realised_vs_nominal,
    "risk_gate_outcomes": run_risk_gate_outcomes,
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
