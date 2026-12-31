"""Scans after treatment: today's models, one model for before and after, change between visits.

Reads what scripts/severity_ladder.py wrote for the after-treatment visits (MU-Glioma-Post) and
answers the three parts of the protocol. No inference. Parts whose input is not there yet are
skipped and named in summary.json, so Part 1 can be read before the new model exists.

Protocol: docs/research_docs/protocols/after_treatment_protocol.md (binding; read it first).

Run:  python scripts/after_treatment.py
Then: python scripts/sync_results.py
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from neurovision.uncertainty.conformal import CaseLossCurve, load_curves_npz
from neurovision.uncertainty.volume_interval import (
    RatioFit,
    covered,
    log_volume,
    ratio_interval,
    weighted_error_fit,
    weighted_ratio_fit,
    width_factor,
)
from neurovision.utils.io import ensure_dir, read_json, write_json
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_DIR = str(_REPO_ROOT / "configs")
_VOXELS_PER_CM3 = 1000.0
# Label values of the source masks that make up each region (4, the cavity, is in none).
_REGION_LABELS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(str(path))
    return p if p.is_absolute() else _REPO_ROOT / p


# ---------------------------------------------------------------------------
# One patient, one vote
# ---------------------------------------------------------------------------


def patient_means(values: Sequence[float], patients: Sequence[str]) -> pd.Series:
    """Mean over the visits of each patient; NaN visits are ignored, all-NaN patients dropped.

    Args:
        values: One value per visit.
        patients: Patient id of each visit.

    Returns:
        Series indexed by patient id, sorted.
    """
    frame = pd.DataFrame({"value": np.asarray(values, dtype=float), "patient": list(patients)})
    return frame.groupby("patient")["value"].mean().dropna().sort_index()


@dataclass(frozen=True)
class Estimate:
    """A mean over patients with its bootstrap interval and draws."""

    mean: float
    ci_lo: float
    ci_hi: float
    n_patients: int
    draws: np.ndarray

    def row(self, prefix: str = "") -> dict[str, float]:
        """The numbers as table columns."""
        return {
            f"{prefix}mean": self.mean,
            f"{prefix}ci_lo": self.ci_lo,
            f"{prefix}ci_hi": self.ci_hi,
            "n_patients": self.n_patients,
        }


def bootstrap(per_patient: pd.Series, n_boot: int, seed: int) -> Estimate:
    """Mean over patients, 95% percentile interval from resampling patients."""
    x = per_patient.to_numpy(dtype=float)
    if x.size == 0:
        return Estimate(np.nan, np.nan, np.nan, 0, np.full(n_boot, np.nan))
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return Estimate(float(x.mean()), float(lo), float(hi), int(x.size), draws)


def bootstrap_p(draws: np.ndarray) -> float:
    """Two-sided p of "the mean is zero": twice the smaller tail, never exactly zero."""
    tail = min(int((draws <= 0).sum()), int((draws >= 0).sum()))
    return min(1.0, 2.0 * (1 + tail) / (draws.size + 1))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    out = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, (p.size - rank) * p[i])
        out[i] = min(1.0, running)
    return out.tolist()


def verdict(ci_lo: float, ci_hi: float, allowed: float) -> str:
    """The published rule: VIOLATED if the whole interval is above, HOLDS if none of it is."""
    if ci_lo > allowed:
        return "VIOLATED"
    return "HOLDS" if ci_hi <= allowed else "INCONCLUSIVE"


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    """One model on one set of visits."""

    table: pd.DataFrame  # per_case.csv, indexed by visit id, with a `patient` column
    curves: dict[str, list[CaseLossCurve]]


def load_scored(
    folder: Path, visits: pd.DataFrame, regions: Sequence[str], slack: float = 0.0
) -> Scored:
    """Reads one scored cohort and checks it against the visit table.

    Preprocessing crops every scan to the box of its non-zero voxels. A mask that sticks out of
    the skull-stripped image loses those voxels, so the reference the models were scored on can be
    a few voxels smaller than the authors' mask. It can never be larger.

    Args:
        folder: `<cohort>/<model>/none/level0`.
        visits: Table of all visits, indexed by id, with `patient` and `voxels_label1..3`.
        regions: Regions to load.
        slack: Largest share of a reference region that may lie outside the image.

    Raises:
        ValueError: A visit is unknown, or a reference volume differs from the authors' masks by
            more than `slack`.
    """
    table = pd.read_csv(folder / "per_case.csv").set_index("case_id").sort_index()
    unknown = sorted(set(table.index) - set(visits.index))
    if unknown or table.index.has_duplicates:
        raise ValueError(f"{folder}: unknown or repeated visits {unknown[:5]}")
    for region in regions:
        columns = [f"voxels_label{v}" for v in _REGION_LABELS[region]]
        expected = visits.loc[table.index, columns].sum(axis=1).to_numpy(dtype=float)
        got = table[f"gt_voxels_{region}"].to_numpy(dtype=float)
        lost = expected - got
        bad = table.index[(lost < 0) | (lost > slack * expected)].tolist()
        if bad:
            raise ValueError(f"{folder}: reference {region} differs from the masks for {bad[:5]}")
        for visit, n, size in zip(table.index, lost, expected, strict=True):
            if n:
                logger.info("%s %s: %d of %d reference voxels outside", visit, region, n, size)
    table["patient"] = visits.loc[table.index, "patient"]
    curves = load_curves_npz(folder / "curves.npz", list(regions))
    for region, items in curves.items():
        order = {c.case_id: c for c in items}
        curves[region] = [order[i] for i in table.index]
    return Scored(table, curves)


def concat(parts: Sequence[Scored]) -> Scored:
    """Puts several cohorts of one model together."""
    return Scored(
        pd.concat([p.table for p in parts]),
        {r: [c for p in parts for c in p.curves[r]] for r in parts[0].curves},
    )


# ---------------------------------------------------------------------------
# Part 1: today's models
# ---------------------------------------------------------------------------


def accuracy_rows(data: Scored, regions: Sequence[str], n_boot: int, seed: int) -> list[dict]:
    """Dice, volume error and the share of the cavity called tumour, one patient one vote."""
    t = data.table
    rows = []
    for region in regions:
        dice = bootstrap(patient_means(t[f"dice_{region}"], t["patient"]), n_boot, seed)
        reference = t[f"gt_voxels_{region}"] / _VOXELS_PER_CM3
        error = (t[f"pred_voxels_{region}"] / _VOXELS_PER_CM3 - reference).abs() / reference
        # A relative error needs something to be relative to.
        per_patient = patient_means(error.where(reference >= 0.5), t["patient"])
        rows.append(
            {
                "region": region,
                "n_visits": len(t),
                "n_empty_reference": int((reference == 0).sum()),
                "n_drawn_on_empty": int(
                    ((reference == 0) & (t[f"pred_voxels_{region}"] > 0)).sum()
                ),
                **dice.row("dice_"),
                "median_relative_volume_error": float(per_patient.median()),
                "share_within_25pct": float((per_patient <= 0.25).mean()),
            }
        )
    return rows


def cavity_row(data: Scored, n_boot: int, seed: int) -> dict[str, Any]:
    """How much of the resection cavity a model calls tumour (visits that have a cavity)."""
    t = data.table[data.table["cavity_voxels"] > 0]
    row: dict[str, Any] = {"n_visits_with_cavity": len(t)}
    for region in ("WT", "TC", "ET"):
        share = t[f"cavity_called_{region}"] / t["cavity_voxels"]
        est = bootstrap(patient_means(share, t["patient"]), n_boot, seed)
        row |= {f"{region}_{k}": v for k, v in est.row().items() if k != "n_patients"}
        row["n_patients"] = est.n_patients
    return row


def bound_rows(
    data: Scored,
    fits: pd.DataFrame,
    alphas: Sequence[float],
    empty: Mapping[str, str],
    n_boot: int,
    seed: int,
    guarantees: Sequence[str] = ("crc", "rcps"),
) -> list[dict]:
    """Realised miss rate at the frozen conformal thresholds.

    Args:
        data: One model's scored visits.
        fits: `fits.csv` rows of this model on the published grid.
        alphas: Risk levels.
        empty: Region -> how an empty reference counts.
        n_boot: Bootstrap draws.
        seed: Bootstrap seed.
        guarantees: Which guarantees' thresholds to read.
    """
    rows = []
    for region, curves in data.curves.items():
        grid = np.asarray(curves[0].thresholds)
        losses = np.stack([c.miss_rate_with(empty[region]) for c in curves])
        for alpha in alphas:
            for guarantee in guarantees:
                fit = fits[
                    (fits["region"] == region)
                    & np.isclose(fits["alpha"], alpha)
                    & (fits["guarantee"] == guarantee)
                    & (fits["empty"] == empty[region])
                ]
                if len(fit) != 1:
                    raise ValueError(f"{region}/{alpha}/{guarantee}: {len(fit)} frozen fits")
                base = {"region": region, "alpha": alpha, "guarantee": guarantee}
                threshold = float(fit["threshold"].iloc[0])
                if not bool(fit["feasible"].iloc[0]):
                    rows.append({**base, "verdict": "infeasible"})
                    continue
                at = int(np.argmin(np.abs(grid - threshold)))
                if abs(grid[at] - threshold) > 1e-9:
                    raise ValueError(f"threshold {threshold} is not on the curve's grid")
                est = bootstrap(patient_means(losses[:, at], data.table["patient"]), n_boot, seed)
                rows.append(
                    {
                        **base,
                        "threshold": threshold,
                        **est.row("miss_"),
                        "verdict": verdict(est.ci_lo, est.ci_hi, alpha),
                    }
                )
    return rows


def margin_fits(published: pd.DataFrame, model: str, factor: float, empty: Mapping[str, str]):
    """Thresholds fitted on BraTS at `factor` times the promised level, shaped like `fits.csv`.

    Args:
        published: `posthoc_margin.csv` of the unlabelled-site analysis (note 89).
        model: Model name.
        factor: 0.5 for "half the level".
        empty: Region -> how an empty reference counts.

    Returns:
        A table `bound_rows` can read; `alpha` is the PROMISED level the threshold is judged at.
    """
    rows = published[
        (published["model"] == model)
        & np.isclose(published["factor"], factor)
        & (published["cohort"] == "test")  # the same threshold for every cohort; one row suffices
    ]
    return rows[["region", "alpha"]].assign(
        guarantee="crc",
        empty=rows["region"].map(dict(empty)),
        threshold=rows["threshold_median"],
        feasible=rows["threshold_median"].notna(),
    )


def size_rows(
    curves: Mapping[str, Sequence[CaseLossCurve]],
    patients: Sequence[str],
    fits: pd.DataFrame,
    alpha: float,
    empty: Mapping[str, str],
    edges: Sequence[float],
    n_boot: int,
    seed: int,
) -> list[dict]:
    """Miss rate at the frozen CRC threshold by the size of the reference tumour (post hoc).

    An average miss rate rises when a cohort has more small tumours, and it rises when tumours of
    the same size are missed more. Splitting by size separates the two.

    Args:
        curves: Region -> one curve per scan.
        patients: Patient of each scan, in the same order.
        fits: `fits.csv` rows of this model on the published grid.
        alpha: Risk level of the threshold.
        empty: Region -> how an empty reference counts, only to pick the fit.
        edges: Lower ends of the size groups in cm3; a group includes its lower end.
        n_boot: Bootstrap draws.
        seed: Bootstrap seed.
    """
    rows = []
    for region, items in curves.items():
        fit = fits[
            (fits["region"] == region)
            & np.isclose(fits["alpha"], alpha)
            & (fits["guarantee"] == "crc")
            & (fits["empty"] == empty[region])
        ]
        if len(fit) != 1:
            raise ValueError(f"{region}/{alpha}/crc: {len(fit)} frozen fits")
        threshold = float(fit["threshold"].iloc[0])
        grid = np.asarray(items[0].thresholds)
        at = int(np.argmin(np.abs(grid - threshold)))
        if abs(grid[at] - threshold) > 1e-9:
            raise ValueError(f"threshold {threshold} is not on the curve's grid")
        size = np.array([c.gt_voxels for c in items], dtype=float) / _VOXELS_PER_CM3
        # An empty reference has nothing to miss and belongs to no size group.
        miss = np.stack([c.miss_rate_with("exclude") for c in items])[:, at]
        for low, high in zip(edges, [*edges[1:], np.inf], strict=True):
            inside = (size > 0) & (size >= low) & (size < high)
            base = {"region": region, "from_cm3": low, "to_cm3": high}
            base |= {"alpha": alpha, "threshold": threshold, "n_scans": int(inside.sum())}
            if not inside.any():
                rows.append({**base, "n_patients": 0})
                continue
            who = np.asarray(patients)[inside]
            est = bootstrap(patient_means(miss[inside], who), n_boot, seed)
            lost = patient_means((miss[inside] >= 1.0).astype(float), who).mean()
            rows.append({**base, **est.row("miss_"), "nothing_found_share": float(lost)})
    return rows


def gate_row(
    data: Scored, thresholds: Mapping[str, Sequence[float]], usable: float, n_boot: int, seed: int
) -> dict[str, Any]:
    """The deployed gate read as if nobody had said that the patient was treated.

    Args:
        data: One model's scored visits, with `predicted_dice_WT` and `predicted_dice_TC`.
        thresholds: Region -> (refuse below, caution below).
        usable: Dice a usable mask reaches in WT and in TC.
        n_boot: Bootstrap draws.
        seed: Bootstrap seed.
    """
    t = data.table
    refused = np.zeros(len(t), dtype=bool)
    for region, (refuse_below, _) in thresholds.items():
        predicted = t[f"predicted_dice_{region}"].to_numpy(dtype=float)
        # A missing prediction refuses, as in the gate itself.
        refused |= ~(predicted >= refuse_below)
    unusable = ((t["dice_WT"] < usable) | (t["dice_TC"] < usable)).to_numpy()
    row: dict[str, Any] = {"n_visits": len(t)}
    for name, flag in (
        ("refused", refused),
        ("unusable", unusable),
        ("silent_failure", ~refused & unusable),
        ("usable_returned", ~refused & ~unusable),
    ):
        est = bootstrap(patient_means(flag.astype(float), t["patient"]), n_boot, seed)
        row |= {f"{name}_{k}": v for k, v in est.row().items() if k != "n_patients"}
        row["n_patients"] = est.n_patients
    return row


# ---------------------------------------------------------------------------
# Part 2: one model for before and after
# ---------------------------------------------------------------------------


def paired_rows(
    new: pd.DataFrame,
    old: pd.DataFrame,
    patients: pd.Series,
    regions: Sequence[str],
    n_boot: int,
    seed: int,
) -> list[dict]:
    """New minus old Dice on the same scans, one patient one vote, Holm over the regions.

    Args:
        new: Dice columns `dice_<R>` of the new model, indexed by scan id.
        old: The same of the old model.
        patients: Patient id per scan id.
        regions: Regions to compare.
        n_boot: Bootstrap draws.
        seed: Bootstrap seed.

    Raises:
        ValueError: The two tables do not hold the same scans.
    """
    if set(new.index) != set(old.index):
        raise ValueError("the two models were not scored on the same scans")
    old = old.loc[new.index]
    who = patients.loc[new.index]
    rows = []
    for region in regions:
        name = f"dice_{region}"
        est = bootstrap(patient_means(new[name] - old[name], who), n_boot, seed)
        rows.append(
            {
                "region": region,
                "new": float(patient_means(new[name], who).mean()),
                "old": float(patient_means(old[name], who).mean()),
                **est.row("diff_"),
                "p": bootstrap_p(est.draws),
            }
        )
    for row, adjusted in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["p_holm"] = adjusted
    return rows


# ---------------------------------------------------------------------------
# Part 3: change between two visits
# ---------------------------------------------------------------------------


def visit_pairs(table: pd.DataFrame, visits: pd.DataFrame, region: str) -> pd.DataFrame:
    """Neighbouring visits of the same patient, with both volumes on the log scale.

    Args:
        table: Scored visits (index visit id; `patient`, `pred_voxels_<R>`, `gt_voxels_<R>`).
        visits: Visit table with the running `visit` number.
        region: Region name.

    Returns:
        One row per pair: `patient, first, second, pred_1, pred_2, ref_1, ref_2` (cm3) and
        `change_pred, change_ref`, the differences of ln(v + 0.5).
    """
    frame = pd.DataFrame(
        {
            "patient": table["patient"],
            "number": visits.loc[table.index, "visit"].astype(int),
            "pred": table[f"pred_voxels_{region}"] / _VOXELS_PER_CM3,
            "ref": table[f"gt_voxels_{region}"] / _VOXELS_PER_CM3,
        }
    ).sort_values(["patient", "number"])
    rows = []
    for patient, part in frame.groupby("patient", sort=True):
        ids = part.index.tolist()
        for a, b in zip(ids[:-1], ids[1:], strict=True):
            rows.append(
                {
                    "patient": patient,
                    "first": a,
                    "second": b,
                    "pred_1": part.at[a, "pred"],
                    "pred_2": part.at[b, "pred"],
                    "ref_1": part.at[a, "ref"],
                    "ref_2": part.at[b, "ref"],
                }
            )
    out = pd.DataFrame(rows)
    for side in ("pred", "ref"):
        out[f"change_{side}"] = log_volume(out[f"{side}_2"]) - log_volume(out[f"{side}_1"])
    return out


def call(change: np.ndarray, rise: float, fall: float) -> np.ndarray:
    """+1 for a rise, -1 for a fall, 0 otherwise, from changes on the log scale."""
    factor = np.exp(np.asarray(change, dtype=float))
    # The tiny slack keeps an exact 40% rise from failing on floating-point rounding.
    return np.where(factor >= rise * (1 - 1e-12), 1, np.where(factor <= fall * (1 + 1e-12), -1, 0))


def combined_limits(single: RatioFit) -> tuple[float, float]:
    """Limits of the change error implied by two single-volume intervals with this fit."""
    return single.q_lo - single.q_hi, single.q_hi - single.q_lo


def change_row(
    fit_pairs: pd.DataFrame,
    pairs: pd.DataFrame,
    single: RatioFit,
    single_strict: RatioFit,
    level: float,
    rise: float,
    fall: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Everything the protocol asks about change, for one region.

    Args:
        fit_pairs: Pairs of the calibration patients.
        pairs: Pairs of the test patients.
        single: Single-volume fit at `level`.
        single_strict: Single-volume fit whose pair keeps `level` (half the error each).
        level: Promised coverage.
        rise: Factor from which a change counts as growth.
        fall: Factor up to which a change counts as shrinkage.
        n_boot: Bootstrap draws.
        seed: Bootstrap seed.
    """
    who = pairs["patient"]

    def share(flag: np.ndarray) -> dict[str, float]:
        return bootstrap(patient_means(np.asarray(flag, dtype=float), who), n_boot, seed).row()

    direct = weighted_error_fit(
        (fit_pairs["change_ref"] - fit_pairs["change_pred"]).to_numpy(),
        fit_pairs["patient"].to_numpy(),
        level,
    )
    measured = pairs["change_pred"].to_numpy()
    truth = pairs["change_ref"].to_numpy()
    row: dict[str, Any] = {
        "n_pairs": len(pairs),
        "n_pairs_fit": len(fit_pairs),
        "n_patients_fit": direct.n,
        "q_lo": direct.q_lo,
        "q_hi": direct.q_hi,
        # A measured rise up to this percentage (or a fall) is compatible with no change.
        "no_change_rise_pct": 100.0 * (np.exp(-direct.q_lo) - 1.0),
        "no_change_fall_pct": 100.0 * (1.0 - np.exp(-direct.q_hi)),
    }
    for name, (lo, hi) in (
        ("direct", (direct.q_lo, direct.q_hi)),
        ("combined", combined_limits(single)),
        ("combined_strict", combined_limits(single_strict)),
    ):
        row[f"{name}_width_factor"] = float(np.exp(hi - lo))
        inside = (truth >= measured + lo - 1e-12) & (truth <= measured + hi + 1e-12)
        for key, value in share(inside).items():
            row["n_patients" if key == "n_patients" else f"{name}_coverage_{key}"] = value
    grown, shrunk = measured + direct.q_lo > 0, measured + direct.q_hi < 0
    decided = grown | shrunk
    row["decided_share"] = share(decided)["mean"]
    right = np.where(grown, truth > 0, truth < 0)
    row["n_decided"] = int(decided.sum())
    row["n_decided_right"] = int((decided & right).sum())
    predicted, reference = call(measured, rise, fall), call(truth, rise, fall)
    row["call_agreement"] = share(predicted == reference)["mean"]
    for value, name in ((1, "rise"), (-1, "fall")):
        row[f"n_ref_{name}"] = int((reference == value).sum())
        row[f"n_pred_{name}"] = int((predicted == value).sum())
        row[f"n_both_{name}"] = int(((reference == value) & (predicted == value)).sum())
    return row


def single_row(
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    region: str,
    level: float,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], RatioFit]:
    """Interval on one volume, fitted per patient on the calibration part, read on the test part."""
    fit = weighted_ratio_fit(
        calibration[f"pred_voxels_{region}"].to_numpy(dtype=float) / _VOXELS_PER_CM3,
        calibration[f"gt_voxels_{region}"].to_numpy(dtype=float) / _VOXELS_PER_CM3,
        calibration["patient"].to_numpy(),
        level,
    )
    lower, upper = ratio_interval(
        test[f"pred_voxels_{region}"].to_numpy(dtype=float) / _VOXELS_PER_CM3, fit
    )
    inside = covered(
        lower, upper, test[f"gt_voxels_{region}"].to_numpy(dtype=float) / _VOXELS_PER_CM3
    )
    est = bootstrap(patient_means(inside.astype(float), test["patient"]), n_boot, seed)
    row = {
        "region": region,
        "level": level,
        "q_lo": fit.q_lo,
        "q_hi": fit.q_hi,
        "n_patients_fit": fit.n,
        "width_factor": float(np.median(width_factor(lower, upper))),
        "n_visits": len(test),
        **est.row("coverage_"),
    }
    return row, fit


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _before_treatment(cfg: DictConfig, regions: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """New against old model on the cohorts from before treatment."""
    old_all = pd.read_csv(_resolve(cfg.before.old_table))
    rows: list[dict] = []
    extra: dict[str, Any] = {}
    for cohort, key in cfg.before.cohorts.items():
        folder = _resolve(cfg.scored_root) / cohort / str(cfg.new_model) / "none" / "level0"
        if not (folder / "per_case.csv").is_file():
            logger.warning("%s: the new model was not scored on it", cohort)
            continue
        new = pd.read_csv(folder / "per_case.csv").set_index("case_id").sort_index()
        for role, candidate in (
            ("old", cfg.before.old_candidate),
            ("tool", cfg.before.tool_candidate),
        ):
            part = old_all[(old_all["cohort"] == key) & (old_all["cand"] == candidate)]
            old = part.set_index("case").sort_index()
            # Every scan is its own patient here.
            own = pd.Series(new.index, index=new.index)
            for row in paired_rows(new, old, own, regions, int(cfg.n_boot), int(cfg.seed)):
                rows.append({"cohort": cohort, "against": role, "n_scans": len(new), **row})
        if cohort == cfg.before.false_core_cohort:
            empty = new["gt_voxels_TC"] == 0
            extra["false_cores"] = {
                "n_without_core": int(empty.sum()),
                "n_drawn": int((empty & (new["pred_voxels_TC"] > 0)).sum()),
                "median_volume_cm3": float(
                    new.loc[empty & (new["pred_voxels_TC"] > 0), "pred_voxels_TC"].median()
                    / _VOXELS_PER_CM3
                ),
            }
    table = pd.DataFrame(rows)
    if len(table):
        harm = table[(table["cohort"] == cfg.before.no_harm_cohort) & (table["against"] == "old")]
        extra["no_harm"] = {
            r.region: bool(r.diff_ci_lo > -float(cfg.no_harm_margin)) for r in harm.itertuples()
        }
    return table, extra


def run(cfg: DictConfig) -> dict[str, Any]:
    """Runs every part whose input exists and writes the tables and `summary.json`."""
    out = _resolve(cfg.out_dir)
    regions = [str(r) for r in cfg.regions]
    n_boot, seed = int(cfg.n_boot), int(cfg.seed)
    visits = pd.read_csv(_resolve(cfg.visits)).set_index("id")
    splits = OmegaConf.to_container(OmegaConf.load(_resolve(cfg.splits)))
    models = [*cfg.today, cfg.new_model]
    if (out / "summary.json").exists() and not cfg.overwrite:
        raise FileExistsError(f"{out} already holds a run; set overwrite=true to replace it")

    scored: dict[str, dict[str, Scored]] = {}
    for model in models:
        parts = {}
        for role, cohort in cfg.cohorts.items():
            folder = _resolve(cfg.scored_root) / cohort / model / "none" / "level0"
            if not (folder / "per_case.csv").is_file():
                break
            parts[role] = load_scored(folder, visits, regions, float(cfg.reference_slack))
            wanted = set(splits["val" if role == "calibration" else "test"])
            if set(parts[role].table.index) != wanted:
                raise ValueError(f"{model}/{cohort}: the scored visits are not the split's")
        if len(parts) == len(cfg.cohorts):
            scored[model] = parts
    missing = [m for m in models if m not in scored]
    summary: dict[str, Any] = {
        "protocol": "docs/research_docs/protocols/after_treatment_protocol.md",
        "label": "exploratory",
        "models": list(scored),
        "not_scored_yet": missing,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    names = ("accuracy", "cavity", "bound", "margin", "gate", "by_size")
    tables: dict[str, list[dict]] = {name: [] for name in names}
    gate = read_json(_resolve(cfg.gate_thresholds))["predicted_dice"]
    for model, parts in scored.items():
        both = concat(list(parts.values()))
        base = {"model": model, "part": "calibration+test"}
        for part, data in (("calibration+test", both), ("test", parts["test"])):
            for row in accuracy_rows(data, regions, n_boot, seed):
                tables["accuracy"].append({"model": model, "part": part, **row})
        tables["cavity"].append({**base, **cavity_row(both, n_boot, seed)})
        if f"predicted_dice_{next(iter(gate))}" in both.table:
            tables["gate"].append(
                {**base, **gate_row(both, gate, float(cfg.usable_dice), n_boot, seed)}
            )
        if model in cfg.conformal_fits:
            fits = pd.read_csv(_resolve(cfg.conformal_fits[model]))
            fits = fits[(fits["model"] == model) & (fits["grid"] == "extended")]
            alphas = [float(a) for a in cfg.alphas]
            published = bound_rows(both, fits, alphas, dict(cfg.empty), n_boot, seed)
            tables["bound"] += [{**base, **row} for row in published]
            half = cfg.get("margin")
            if half is not None:
                stricter = margin_fits(
                    pd.read_csv(_resolve(half.published)),
                    model,
                    float(half.factor),
                    dict(cfg.empty),
                )
                strict_rows = bound_rows(
                    both, stricter, alphas, dict(cfg.empty), n_boot, seed, ("crc",)
                )
                crc = [r for r in published if r["guarantee"] == "crc"]
                for row, was in zip(strict_rows, crc, strict=True):
                    if (row["region"], row["alpha"]) != (was["region"], was["alpha"]):
                        raise ValueError("halved level: the cells are not in the published order")
                    # The rule of note 89: VIOLATED as published, and a mean miss rate of at most
                    # alpha now. No threshold at half the level: no miss rate, not repaired.
                    repaired = was["verdict"] == "VIOLATED" and (
                        row.get("miss_mean", float("inf")) <= row["alpha"]
                    )
                    tables["margin"].append(
                        {
                            **base,
                            "factor": float(half.factor),
                            **row,
                            "published_verdict": was["verdict"],
                            "repaired": repaired,
                        }
                    )
            by_size = cfg.get("by_size")
            if by_size is not None:
                brats = load_curves_npz(_resolve(by_size.brats_curves[model]), regions)
                groups = (
                    ("after treatment", both.curves, both.table["patient"].tolist()),
                    ("BraTS test", brats, [c.case_id for c in brats[regions[0]]]),
                )
                for cohort, curves, patients in groups:
                    for row in size_rows(
                        curves, patients, fits, float(by_size.alpha), dict(cfg.empty),
                        [float(e) for e in by_size.edges_cm3], n_boot, seed,
                    ):  # fmt: skip
                        tables["by_size"].append({"model": model, "cohort": cohort, **row})

    new, old = str(cfg.new_model), str(cfg.old_model)
    if new in scored and old in scored:
        a, b = scored[new]["test"].table, scored[old]["test"].table
        tables["paired"] = paired_rows(a, b, a["patient"], regions, n_boot, seed)
        before, extra = _before_treatment(cfg, regions)
        if len(before):
            tables["before"] = before.to_dict("records")
        summary |= extra
        level = float(cfg.level)
        strict = 1.0 - (1.0 - level) / 2.0
        calibration, test = scored[new]["calibration"].table, scored[new]["test"].table
        tables["single_interval"], tables["change"], tables["pairs"] = [], [], []
        fits_out: dict[str, dict[str, Any]] = {"single": {}, "change": {}}
        for region in regions:
            row, single = single_row(calibration, test, region, level, n_boot, seed)
            row_strict, single_strict = single_row(calibration, test, region, strict, n_boot, seed)
            tables["single_interval"] += [row, row_strict]
            pairs = visit_pairs(test, visits, region)
            result = change_row(
                visit_pairs(calibration, visits, region), pairs, single, single_strict,
                level, float(cfg.rise), float(cfg.fall), n_boot, seed,
            )  # fmt: skip
            tables["change"].append({"region": region, "level": level, **result})
            fits_out["single"][region] = single.to_dict()
            fits_out["change"][region] = RatioFit(
                result["q_lo"], result["q_hi"], level, result["n_patients_fit"]
            ).to_dict()
            tables["pairs"] += pairs.assign(region=region).to_dict("records")
        # What the clinical tool needs to print these ranges (src/.../reporting/visit_change.py).
        ensure_dir(out)
        write_json(
            {
                "scale": "ln(v + 0.5 cm3)",
                "level": level,
                "prior_treatment": "yes",
                "model": new,
                **OmegaConf.to_container(cfg.tool_fits, resolve=True),
                **fits_out,
            },
            out / "tool_fits.json",
        )

    ensure_dir(out)
    for name, rows in tables.items():
        if rows:
            pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    write_json(summary, out / "summary.json")
    logger.info("wrote %s (models: %s; missing: %s)", out, list(scored), missing)
    return summary


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/after_treatment")
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/after_treatment.yaml`."""
    setup_logging(level="INFO")
    run(cfg)


if __name__ == "__main__":
    main()
