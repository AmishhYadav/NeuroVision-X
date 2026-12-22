"""Hydra entry point: would another calibration set change the conformal reading? (exploratory)

Conformal risk control promises a mean risk <= alpha averaged over calibration sets. The paper's
frozen cells use ONE calibration set (the validation cases). Here we bootstrap the calibration
cases, refit the CRC threshold on each resample, and look at how the risk on a shifted cohort
moves. Three 95% percentile intervals per cell:

  1. cohort only:       published threshold, cohort resampled (reproduces the published reading);
  2. calibration only:  cohort fixed, threshold refitted on each calibration resample;
  3. both:              calibration resample b paired with cohort resample b.

No inference: it reads the saved extended-grid per-case curves. Before anything else it
recomputes every published threshold and mean miss rate and raises if one differs, which proves
this script reads the same data as the paper.

Protocol: docs/research_docs/protocols/calibration_draw_protocol.md (binding; read it first).

Run:  python scripts/conformal_calibration_draw.py
Then: python scripts/sync_results.py   (mirrors outputs/conformal_calibration_draw/ into results/)
"""

from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from neurovision.uncertainty.conformal import load_curves_npz
from neurovision.utils.io import ensure_dir, write_json
from neurovision.utils.logging import setup_logging
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")
_EXTENDED_GRID_SIZE = 73  # the extended threshold grid; anything else means the wrong curves
_PROTOCOL = "docs/research_docs/protocols/calibration_draw_protocol.md"
_PUBLISHED_TOL = 1e-9  # recomputed vs published threshold / mean miss rate
_PURPOSE_CALIBRATION = 0  # stream tags: calibration resamples vs cohort resamples
_PURPOSE_COHORT = 1

# Cell columns that are NaN when CRC has no feasible threshold on the full calibration set.
_NUMERIC_COLUMNS = [
    "threshold_full",
    "risk_full",
    "cohort_lo",
    "cohort_hi",
    "cal_mean",
    "cal_lo",
    "cal_hi",
    "cal_share_above_alpha",
    "threshold_p2_5",
    "threshold_median",
    "threshold_p97_5",
    "joint_lo",
    "joint_hi",
]


def _load_v2() -> Any:
    """Loads `scripts/conformal_v2.py` by path (scripts/ is not a package); reuses a loaded copy."""
    name = "conformal_v2_script"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / "scripts" / "conformal_v2.py")
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise ImportError("conformal_calibration_draw: cannot import scripts/conformal_v2.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


def _rel(path: Path) -> str:
    """Repo-relative POSIX path when possible, so output files do not embed a home directory."""
    try:
        return path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def git_sha() -> str:
    """Returns `git rev-parse HEAD`, or "unknown" if git is unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------------------
# Loading and the vectorised maths
# ---------------------------------------------------------------------------


def load_losses(
    path: Path, regions: list[str], empty: dict[str, str]
) -> dict[str, tuple[list[str], np.ndarray, np.ndarray]]:
    """Reads one `curves.npz` into per-case miss-rate matrices.

    Args:
        path: A `curves.npz` written by conformal v2 (extended 73-point grid).
        regions: Regions to read.
        empty: `{region: "zero" | "exclude"}`, the empty-reference convention per region.

    Returns:
        `{region: (case_ids, losses, thresholds)}`. `case_ids` is sorted; `losses` has shape
        `(n, T)` (miss rate per case and threshold) and holds no NaN rows: cases excluded by
        the `"exclude"` convention are dropped together with their ids.

    Raises:
        ValueError: The file is not on the 73-point extended grid.
    """
    v2 = _load_v2()
    curves = load_curves_npz(path, regions)
    out: dict[str, tuple[list[str], np.ndarray, np.ndarray]] = {}
    for region in regions:
        items = sorted(curves[region], key=lambda c: c.case_id)
        if not items or len(items[0].thresholds) != _EXTENDED_GRID_SIZE:
            got = len(items[0].thresholds) if items else 0
            raise ValueError(
                f"{path}: grid has {got} points, expected {_EXTENDED_GRID_SIZE} "
                "(extended grid). Not recomputing from logits."
            )
        losses = v2.loss_matrix(items, empty[region])
        keep = ~np.isnan(losses).all(axis=1)  # all-NaN row = excluded empty-reference case
        ids = [c.case_id for c, k in zip(items, keep) if k]
        out[region] = (ids, losses[keep], np.asarray(items[0].thresholds, dtype=np.float64))
    return out


def crc_index(mean_risk: np.ndarray, n: int, alphas: list[float]) -> np.ndarray:
    """CRC threshold index for many calibration sets at once.

    Same rule as `fit_threshold_crc`: adjusted risk `(n * R + 1) / (n + 1)`; take the LARGEST
    grid index whose adjusted risk is at most alpha.

    Args:
        mean_risk: Mean miss rate per calibration set and threshold, shape `(B, T)`.
        n: Number of calibration cases behind each mean.
        alphas: Alpha levels (length A).

    Returns:
        Integer array `(B, A)`: the grid index, or -1 where no threshold is feasible.
    """
    adjusted = (n * np.asarray(mean_risk, dtype=np.float64) + 1.0) / (n + 1.0)  # (B, T)
    out = np.full((adjusted.shape[0], len(alphas)), -1, dtype=np.int64)
    for a, alpha in enumerate(alphas):
        ok = adjusted <= alpha  # (B, T)
        # Index of the last True per row: flip columns, argmax finds the first True.
        last = ok.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)
        out[:, a] = np.where(ok.any(axis=1), last, -1)
    return out


def boot_mean_risk(losses: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Mean miss rate of each bootstrap resample.

    Counts how often each case appears in a resample (a `(B, n)` matrix) and multiplies by the
    `(n, T)` losses. This avoids building a `(B, n, T)` array, which would be hundreds of MB.

    Args:
        losses: Per-case miss rates, shape `(n, T)`.
        indices: Case indices drawn with replacement, shape `(B, n_draw)`.

    Returns:
        Array `(B, T)`: the mean over the `n_draw` drawn cases of each resample.
    """
    b, n_draw = indices.shape
    counts = np.zeros((b, losses.shape[0]), dtype=np.float64)
    np.add.at(counts, (np.arange(b)[:, None], indices), 1.0)
    return (counts @ losses) / n_draw


def _stream(seed: int, purpose: int, cohort: str, region: str) -> np.random.Generator:
    """An independent, reproducible random stream per (purpose, cohort, region).

    `zlib.crc32` gives a fixed integer for a name (Python's `hash` is salted per process, so it
    would change between runs). `SeedSequence` mixes the integers into independent streams, so
    adding a cohort or region never shifts the draws of the others.
    """
    key = [seed, purpose, zlib.crc32(cohort.encode()), zlib.crc32(region.encode())]
    return np.random.default_rng(np.random.SeedSequence(key))


def _percentiles(values: np.ndarray, level: float) -> tuple[float, float]:
    """Two-sided percentile interval; NaN if `values` is empty."""
    if values.size == 0:
        return float("nan"), float("nan")
    tail = 100.0 * (1.0 - level) / 2.0
    lo, hi = np.percentile(values, [tail, 100.0 - tail])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------


def _verdict(
    cohort: str,
    idx_full: int,
    feasible_fraction: float,
    risk_full: float,
    lo: float,
    hi: float,
    alpha: float,
    reference_cohorts: list[str],
    min_feasible_fraction: float,
) -> str:
    """The protocol's reading rule: infeasible > not_readable > reference > published rule."""
    if idx_full < 0:
        return "infeasible"
    if feasible_fraction < min_feasible_fraction:
        return "not_readable"  # feasible resamples are the easy ones; do not read the cell
    if cohort in reference_cohorts:
        return "reference"
    return str(_load_v2().cell_verdict(cohort, risk_full, lo, hi, alpha))


def cohort_cell_rows(
    *,
    model: str,
    cohort: str,
    region: str,
    alphas: list[float],
    grid: np.ndarray,
    cal_losses: np.ndarray,
    cal_mean_boot: np.ndarray,
    coh_losses: np.ndarray,
    coh_mean_boot: np.ndarray,
    ci_level: float,
    reference_cohorts: list[str],
    min_feasible_fraction: float,
) -> list[dict[str, Any]]:
    """All alpha cells for one model x cohort x region (before the published join).

    Args:
        model: Model name.
        cohort: Cohort name.
        region: Region name.
        alphas: Alpha levels.
        grid: Threshold grid, shape `(T,)`.
        cal_losses: Calibration losses, shape `(n, T)`.
        cal_mean_boot: Mean risk of each calibration resample, shape `(B, T)`.
        coh_losses: Cohort losses, shape `(m, T)`.
        coh_mean_boot: Mean risk of each cohort resample, shape `(B, T)`.
        ci_level: Interval level, e.g. 0.95.
        reference_cohorts: Cohorts reported without a verdict.
        min_feasible_fraction: Below this share of feasible resamples a cell is not readable.

    Returns:
        One dict per alpha.
    """
    n = cal_losses.shape[0]
    full_index = crc_index(cal_losses.mean(axis=0)[None, :], n, alphas)[0]  # (A,)
    boot_index = crc_index(cal_mean_boot, n, alphas)  # (B, A)
    coh_mean_full = coh_losses.mean(axis=0)  # (T,) risk of the whole cohort at each threshold
    rows: list[dict[str, Any]] = []
    for a, alpha in enumerate(alphas):
        idx_full = int(full_index[a])
        feasible = boot_index[:, a] >= 0
        row: dict[str, Any] = {
            "model": model,
            "cohort": cohort,
            "region": region,
            "alpha": alpha,
            "n_calibration": n,
            "n_cohort": coh_losses.shape[0],
            "feasible_fraction": float(feasible.mean()),
        }
        if idx_full < 0:
            row.update({c: float("nan") for c in _NUMERIC_COLUMNS})
            row["joint_verdict"] = "infeasible"
            row["cohort_only_verdict"] = "infeasible"
            rows.append(row)
            continue

        risk_full = float(coh_mean_full[idx_full])
        # Interval 1: published threshold, cohort resampled.
        cohort_lo, cohort_hi = _percentiles(coh_mean_boot[:, idx_full], ci_level)
        # Interval 2: cohort fixed, threshold refitted on each feasible calibration resample.
        idx_b = boot_index[feasible, a]
        risk_cal = coh_mean_full[idx_b]
        cal_lo, cal_hi = _percentiles(risk_cal, ci_level)
        # Interval 3: calibration resample b paired with cohort resample b.
        risk_joint = coh_mean_boot[np.flatnonzero(feasible), idx_b]
        joint_lo, joint_hi = _percentiles(risk_joint, ci_level)
        thr_lo, thr_med, thr_hi = (
            (float("nan"),) * 3
            if idx_b.size == 0
            else tuple(float(v) for v in np.percentile(grid[idx_b], [2.5, 50.0, 97.5]))
        )
        row.update(
            {
                "threshold_full": float(grid[idx_full]),
                "risk_full": risk_full,
                "cohort_lo": cohort_lo,
                "cohort_hi": cohort_hi,
                "cal_mean": float(risk_cal.mean()) if risk_cal.size else float("nan"),
                "cal_lo": cal_lo,
                "cal_hi": cal_hi,
                "cal_share_above_alpha": (
                    float((risk_cal > alpha).mean()) if risk_cal.size else float("nan")
                ),
                "threshold_p2_5": thr_lo,
                "threshold_median": thr_med,
                "threshold_p97_5": thr_hi,
                "joint_lo": joint_lo,
                "joint_hi": joint_hi,
            }
        )
        ff = row["feasible_fraction"]
        row["joint_verdict"] = _verdict(
            cohort,
            idx_full,
            ff,
            risk_full,
            joint_lo,
            joint_hi,
            alpha,
            reference_cohorts,
            min_feasible_fraction,
        )
        # Same rule, interval 1. The readability gate is kept so the two columns are comparable.
        row["cohort_only_verdict"] = _verdict(
            cohort,
            idx_full,
            ff,
            risk_full,
            cohort_lo,
            cohort_hi,
            alpha,
            reference_cohorts,
            min_feasible_fraction,
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Published cells and the hard check
# ---------------------------------------------------------------------------


def load_published(paths: list[Path]) -> pd.DataFrame:
    """Reads the published CRC / extended-grid cells, indexed by (model, cohort, region, alpha).

    Raises:
        ValueError: Two published rows share a key.
    """
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["guarantee"] == "crc") & (df["grid"] == "extended")].copy()
    df["alpha"] = df["alpha"].astype(float).round(6)
    key = ["model", "cohort", "region", "alpha"]
    if df.duplicated(key).any():
        raise ValueError("published CSVs hold duplicate (model, cohort, region, alpha) rows")
    return df.set_index(key)


def check_against_published(row: dict[str, Any], published: pd.DataFrame) -> pd.Series:
    """Joins the published row to a cell and checks threshold and risk agree.

    Args:
        row: A cell from `cohort_cell_rows`.
        published: Output of `load_published`.

    Returns:
        The published row.

    Raises:
        ValueError: No published row, or the recomputed threshold / mean miss rate differs.
    """
    key = (row["model"], row["cohort"], row["region"], round(float(row["alpha"]), 6))
    name = f"{key[0]}/{key[1]}/{key[2]}/alpha={key[3]}"
    if key not in published.index:
        raise ValueError(f"no published CRC/extended row for cell {name}")
    pub = published.loc[key]
    mine = {"threshold": row["threshold_full"], "mean_miss_rate": row["risk_full"]}
    for col, value in mine.items():
        pub_value = pub[col]
        if pd.isna(value) and pd.isna(pub_value):
            continue  # both infeasible
        if pd.isna(value) or pd.isna(pub_value) or abs(value - pub_value) > _PUBLISHED_TOL:
            raise ValueError(
                f"cell {name}: recomputed {col}={value} differs from published {pub_value}"
            )
    return pub


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def transition_counts(
    cells: pd.DataFrame, primary_regions: list[str], reference_cohorts: list[str]
) -> pd.DataFrame:
    """Counts of cells by group x published verdict x joint verdict, shifted cohorts only.

    Shifted means the cohort is not in `reference_cohorts`. The cohort name is used, not the
    verdict, because a reference cell can also read "infeasible" or "not_readable".

    Groups: `primary` (the whole-tumour and tumour-core regions) and `ET` (reported separately).
    """
    shifted = cells[~cells["cohort"].isin(reference_cohorts)].copy()
    shifted["group"] = np.where(
        shifted["region"].isin(primary_regions),
        "primary",
        np.where(shifted["region"] == "ET", "ET", "other"),
    )
    shifted = shifted[shifted["group"] != "other"]
    counts = (
        shifted.groupby(["group", "published_verdict", "joint_verdict"]).size().rename("n_cells")
    )
    return counts.reset_index()


def _nan_to_none(value: float) -> float | None:
    return None if pd.isna(value) else float(value)


def run(cfg: DictConfig) -> list[Path]:
    """Runs the calibration-draw check and writes the outputs.

    Returns:
        Paths written (`cells.csv`, `transitions.csv`, `summary.json`).

    Raises:
        ValueError: Case ids differ across models, a grid is not the extended one, or a
            recomputed threshold / risk differs from the published one.
    """
    t0 = time.perf_counter()
    out_dir = ensure_dir(_resolve(cfg.out_dir))
    alphas = [float(a) for a in cfg.alphas]
    regions = [str(r) for r in cfg.regions]
    empty = {r: str(cfg.empty[r]) for r in regions}
    n_boot, seed = int(cfg.n_boot), int(cfg.seed)
    ci_level = float(cfg.ci_level)
    min_ff = float(cfg.min_feasible_fraction)
    reference_cohorts = [str(c) for c in cfg.reference_cohorts]
    primary_regions = [str(r) for r in cfg.primary_regions]

    published_paths = [_resolve(p) for p in cfg.published]
    published = load_published(published_paths)
    sources = [_rel(p) for p in published_paths]

    # Resample indices are drawn once per (region, n) / (cohort, region, m) and shared by every
    # model, so the models are compared on the same draws. Case ids must therefore match.
    cal_ids: dict[str, list[str]] = {}
    coh_ids: dict[tuple[str, str], list[str]] = {}
    cal_idx: dict[str, np.ndarray] = {}
    coh_idx: dict[tuple[str, str], np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    for model, mcfg in cfg.models.items():
        cal_path = _resolve(mcfg.calibration)
        sources.append(_rel(cal_path))
        cal = load_losses(cal_path, regions, empty)
        cal_boot: dict[str, np.ndarray] = {}
        for region in regions:
            ids, losses, _ = cal[region]
            if region not in cal_ids:
                cal_ids[region] = ids
                rng = _stream(seed, _PURPOSE_CALIBRATION, "calibration", region)
                cal_idx[region] = rng.integers(0, len(ids), size=(n_boot, len(ids)))
            elif ids != cal_ids[region]:
                raise ValueError(
                    f"{model}/{region}: calibration case ids differ from the first model's"
                )
            cal_boot[region] = boot_mean_risk(losses, cal_idx[region])

        for cohort, path in mcfg.cohorts.items():
            cohort_path = _resolve(path)
            sources.append(_rel(cohort_path))
            coh = load_losses(cohort_path, regions, empty)
            for region in regions:
                ids, losses, grid = coh[region]
                if not np.array_equal(grid, cal[region][2]):
                    raise ValueError(f"{model}/{cohort}/{region}: grid differs from calibration")
                ckey = (str(cohort), region)
                if ckey not in coh_ids:
                    coh_ids[ckey] = ids
                    rng = _stream(seed, _PURPOSE_COHORT, str(cohort), region)
                    coh_idx[ckey] = rng.integers(0, len(ids), size=(n_boot, len(ids)))
                elif ids != coh_ids[ckey]:
                    raise ValueError(
                        f"{model}/{cohort}/{region}: case ids differ from the first model's"
                    )
                logger.info("cells: %s / %s / %s", model, cohort, region)
                for cell in cohort_cell_rows(
                    model=model,
                    cohort=str(cohort),
                    region=region,
                    alphas=alphas,
                    grid=grid,
                    cal_losses=cal[region][1],
                    cal_mean_boot=cal_boot[region],
                    coh_losses=losses,
                    coh_mean_boot=boot_mean_risk(losses, coh_idx[ckey]),
                    ci_level=ci_level,
                    reference_cohorts=reference_cohorts,
                    min_feasible_fraction=min_ff,
                ):
                    # HARD CHECK first: proves we read the same data as the paper.
                    pub = check_against_published(cell, published)
                    cell["published_verdict"] = pub["verdict"]
                    cell["published_threshold"] = pub["threshold"]
                    cell["published_risk"] = pub["mean_miss_rate"]
                    cell["published_ci_lo"] = pub["ci_lo"]
                    cell["published_ci_hi"] = pub["ci_hi"]
                    rows.append(cell)

    cells = pd.DataFrame(rows)
    cells_path = out_dir / "cells.csv"
    cells.to_csv(cells_path, index=False)
    transitions_path = out_dir / "transitions.csv"
    transition_counts(cells, primary_regions, reference_cohorts).to_csv(
        transitions_path, index=False
    )

    # Primary count: WT/TC cells on shifted cohorts that were published as VIOLATED.
    primary = cells[
        cells["region"].isin(primary_regions) & ~cells["cohort"].isin(reference_cohorts)
    ]
    was = primary[primary["published_verdict"] == "VIOLATED"]
    still = was[was["joint_verdict"] == "VIOLATED"]
    changed = was[was["joint_verdict"] != "VIOLATED"]
    summary_path = out_dir / "summary.json"
    write_json(
        {
            "protocol": _PROTOCOL,
            "label": "exploratory",
            "sources": sources,
            "git_sha": git_sha(),
            "n_boot": n_boot,
            "seed": seed,
            "ci_level": ci_level,
            "min_feasible_fraction": min_ff,
            "wall_time_s": round(time.perf_counter() - t0, 1),
            "primary_violated_published": int(len(was)),
            "primary_violated_still": int(len(still)),
            "primary_changed_from_violated": [
                {
                    "model": r.model,
                    "cohort": r.cohort,
                    "region": r.region,
                    "alpha": float(r.alpha),
                    "joint_verdict": r.joint_verdict,
                    "joint_lo": _nan_to_none(r.joint_lo),
                }
                for r in changed.itertuples()
            ],
        },
        summary_path,
    )
    return [cells_path, transitions_path, summary_path]


@hydra.main(
    version_base="1.3",
    config_path=_CONFIG_DIR,
    config_name="analysis/conformal_calibration_draw",
)
def main(cfg: DictConfig) -> None:
    """Runs the check per `configs/analysis/conformal_calibration_draw.yaml`."""
    setup_logging(level="INFO")
    set_seed(int(cfg.seed))
    for p in run(cfg):
        logger.info("wrote %s", p)


if __name__ == "__main__":
    main()
