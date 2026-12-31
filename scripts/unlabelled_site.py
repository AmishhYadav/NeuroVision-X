"""Hydra entry point: can a hospital's unlabelled scans repair the miss-rate limit? (exploratory)

The conformal threshold is fitted on BraTS validation cases, and the miss-rate limit breaks at
other hospitals. Weighted conformal risk control tries to repair this without any outline drawn
at the hospital: each calibration case is counted by how much it resembles the hospital's own
scans. The "how much" is a likelihood ratio, estimated by a small logistic regression that tries
to tell the hospital's scans from BraTS test scans.

Two descriptions of a scan are tried: IMG (statistics of the input images) and OUT (volumes the
model itself predicts). Neither uses a reference outline; outlines only read the result.

Before anything else it checks that, with all weights equal to 1, the weighted threshold function
reproduces every published CRC threshold and mean miss rate, and raises if one differs.

No inference and no model: it reads saved per-case curves and saved image statistics.

Protocol: docs/research_docs/protocols/unlabelled_site_protocol.md (binding; read it first).
The checks under `posthoc` were added after the result was seen and decide nothing: other usual
settings of the weights, the same weights handed to random patients, and a stricter level that
needs no scan from the hospital at all, also beside the repair with outlined local cases.

Run:  python scripts/unlabelled_site.py
Then: python scripts/sync_results.py   (mirrors outputs/unlabelled_site/ into results/)
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy.stats import rankdata

from neurovision.uncertainty.conformal import CaseLossCurve, load_curves_npz, mask_quality
from neurovision.utils.io import ensure_dir
from neurovision.utils.logging import setup_logging
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")
_PROTOCOL = "docs/research_docs/protocols/unlabelled_site_protocol.md"
_GRADIENT_TOL = 1e-8  # the logistic fit is accepted only below this gradient norm
_MAX_NEWTON_STEPS = 100
_MAX_HALVINGS = 60
_VOXELS_PER_CM3 = 1000.0  # one voxel is 1 mm3


def _load_draw() -> Any:
    """Loads `scripts/conformal_calibration_draw.py` by path (scripts/ is not a package)."""
    name = "conformal_calibration_draw_script"
    if name in sys.modules:
        return sys.modules[name]
    path = _REPO_ROOT / "scripts" / "conformal_calibration_draw.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise ImportError("unlabelled_site: cannot import scripts/conformal_calibration_draw.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cd = _load_draw()
_resolve = cd._resolve
_rel = cd._rel
git_sha = cd.git_sha


# ---------------------------------------------------------------------------
# Descriptions of a scan
# ---------------------------------------------------------------------------


def load_feature_table(path: Path) -> pd.DataFrame:
    """Reads an image-statistics CSV, indexed by case id and sorted by it.

    Sorting makes every later result independent of the row order in the file.

    Raises:
        ValueError: A case id appears twice, or a value is missing or not finite.
    """
    table = pd.read_csv(path, dtype={"case_id": str}).set_index("case_id")
    if table.index.duplicated().any():
        raise ValueError(f"{path}: duplicated case_id")
    if not np.isfinite(table.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{path}: a feature value is missing or not finite")
    return table.sort_index()


def check_same_cases(table: pd.DataFrame, case_ids: list[str], label: str) -> None:
    """Raises unless the table and the curves hold exactly the same cases."""
    have, want = set(table.index), set(case_ids)
    if have != want:
        raise ValueError(
            f"{label}: feature table and curves disagree; missing features for "
            f"{sorted(want - have)[:5]}, no curves for {sorted(have - want)[:5]}"
        )


def image_features(
    train: pd.DataFrame, tables: dict[str, pd.DataFrame], n_components: int
) -> dict[str, np.ndarray]:
    """IMG: the first principal components of the image statistics, each with unit variance.

    Mean, standard deviation and principal directions all come from the training cases only.

    Args:
        train: Feature table of the training cases.
        tables: Feature tables to project, by name.
        n_components: Number of principal components kept.

    Returns:
        `{name: (n_cases, n_components)}`, rows in the order of each table's index.

    Raises:
        ValueError: A training column has zero standard deviation, or a table has other columns.
    """
    columns = list(train.columns)
    x_train = train.to_numpy(dtype=np.float64)
    mean = x_train.mean(axis=0)
    sd = x_train.std(axis=0)  # ddof=0
    # "All values equal" is tested directly: rounding can leave a tiny non-zero sd.
    constant = np.ptp(x_train, axis=0) == 0
    if constant.any():
        names = [columns[i] for i in np.flatnonzero(constant)]
        raise ValueError(f"zero standard deviation in train columns {names}")
    z_train = (x_train - mean) / sd
    centre = z_train.mean(axis=0)
    # SVD of the centred matrix: the rows of vt are the principal directions, largest first.
    _, _, vt = np.linalg.svd(z_train - centre, full_matrices=False)
    directions = vt[:n_components]  # (k, d)
    score_sd = ((z_train - centre) @ directions.T).std(axis=0)  # (k,)

    out: dict[str, np.ndarray] = {}
    for name, table in tables.items():
        if set(table.columns) != set(columns):
            raise ValueError(f"feature table {name!r} does not have the train columns")
        z = (table[columns].to_numpy(dtype=np.float64) - mean) / sd
        out[name] = (z - centre) @ directions.T / score_sd
    return out


def output_features(
    curves: dict[str, list[CaseLossCurve]],
    regions: list[str],
    point: float,
    low: float,
    high: float,
    offset_cm3: float,
) -> np.ndarray:
    """OUT (before standardising): what the model itself says, without any reference.

    Two columns per region: the log volume of the mask at probability `point`, and the log ratio
    of the volumes at `low` and `high` (large when the model is unsure where the edge is).

    Args:
        curves: `{region: [CaseLossCurve, ...]}`, the same cases in the same order per region.
        regions: Regions, in column order.
        point: Threshold of the ordinary mask.
        low: Threshold of the generous mask.
        high: Threshold of the strict mask.
        offset_cm3: Added to every volume so an empty mask has a finite logarithm.

    Returns:
        Array `(n_cases, 2 * len(regions))`.

    Raises:
        ValueError: A threshold is not exactly one point of the grid.
    """
    columns: list[np.ndarray] = []
    for region in regions:
        grid = np.asarray(curves[region][0].thresholds, dtype=np.float64)
        picks = []
        for value in (point, low, high):
            match = np.flatnonzero(np.isclose(grid, value))
            if match.size != 1:
                raise ValueError(f"threshold {value} matches {match.size} grid points, not 1")
            picks.append(int(match[0]))
        voxels = np.array([c.mask_voxels for c in curves[region]], dtype=np.float64)  # (n, T)
        log_volume = np.log(voxels[:, picks] / _VOXELS_PER_CM3 + offset_cm3)  # (n, 3)
        columns.append(log_volume[:, 0])
        columns.append(log_volume[:, 1] - log_volume[:, 2])
    return np.column_stack(columns)


def standardise(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """z-scores `x` with the column mean and sd (ddof=0) of `reference`.

    Raises:
        ValueError: A reference column is constant.
    """
    if (np.ptp(reference, axis=0) == 0).any():
        raise ValueError("a reference column has zero standard deviation")
    return (x - reference.mean(axis=0)) / reference.std(axis=0)


# ---------------------------------------------------------------------------
# Likelihood ratio
# ---------------------------------------------------------------------------


def logistic_objective(
    theta: np.ndarray, x: np.ndarray, y: np.ndarray, c: float
) -> tuple[float, np.ndarray, np.ndarray]:
    """Value, gradient and Hessian of the class-balanced ridge logistic loss.

    `0.5 * ||b||^2 + c * sum_i s_i * log(1 + exp(-y_i * (x_i . b + a)))`, where
    `s_i = n / (2 * n_class_of_i)` gives both classes the same total weight.

    Args:
        theta: `(d + 1,)`: the coefficients `b` followed by the intercept `a`.
        x: Features, `(n, d)`.
        y: Labels in {-1, +1}, `(n,)`.
        c: Weight of the data term.

    Returns:
        `(value, gradient (d+1,), hessian (d+1, d+1))`.
    """
    n, d = x.shape
    design = np.column_stack([x, np.ones(n)])  # last column belongs to the intercept
    s = np.where(y > 0, n / (2.0 * np.sum(y > 0)), n / (2.0 * np.sum(y < 0)))
    z = design @ theta
    margin = y * z
    penalised = np.append(np.ones(d), 0.0)  # the intercept is not penalised
    # logaddexp(0, -m) is log(1 + exp(-m)) without overflow for large |m|.
    value = 0.5 * np.sum(penalised * theta**2) + c * np.sum(s * np.logaddexp(0.0, -margin))
    prob_wrong = np.exp(-np.logaddexp(0.0, margin))  # sigmoid(-margin)
    gradient = penalised * theta - design.T @ (c * s * y * prob_wrong)
    curvature = c * s * np.exp(-np.logaddexp(0.0, z) - np.logaddexp(0.0, -z))  # p * (1 - p)
    hessian = np.diag(penalised) + (design * curvature[:, None]).T @ design
    return float(value), gradient, hessian


def fit_logistic(x: np.ndarray, y: np.ndarray, c: float) -> tuple[np.ndarray, float]:
    """Fits the class-balanced ridge logistic regression by Newton's method with step halving.

    Args:
        x: Features, `(n, d)`.
        y: Labels, +1 (hospital) or -1 (BraTS test), `(n,)`.
        c: Weight of the data term.

    Returns:
        `(b, a)`: coefficients `(d,)` and intercept.

    Raises:
        ValueError: Only one class is present.
        RuntimeError: The gradient norm is not below 1e-8 after 100 steps.
    """
    if not (np.any(y > 0) and np.any(y < 0)):
        raise ValueError("fit_logistic needs both classes")
    theta = np.zeros(x.shape[1] + 1)
    for step in range(_MAX_NEWTON_STEPS + 1):
        value, gradient, hessian = logistic_objective(theta, x, y, c)
        if np.linalg.norm(gradient) < _GRADIENT_TOL:
            return theta[:-1], float(theta[-1])
        if step == _MAX_NEWTON_STEPS:
            break
        direction = np.linalg.solve(hessian, gradient)
        size = 1.0
        for _ in range(_MAX_HALVINGS):
            candidate = theta - size * direction
            # The tiny slack stops rounding noise from blocking the last steps.
            if logistic_objective(candidate, x, y, c)[0] <= value + 1e-12 * (1.0 + abs(value)):
                break
            size *= 0.5
        theta = candidate
    raise RuntimeError(
        f"logistic fit did not converge: gradient norm {np.linalg.norm(gradient):.3g}"
    )


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Chance that a random positive scores above a random negative (ties count one half)."""
    n_pos, n_neg = len(positive), len(negative)
    ranks = rankdata(np.concatenate([positive, negative]))  # tied values share the mean rank
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def make_folds(n: int, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    """Fold number of each of `n` cases: a random permutation cut into near-equal parts."""
    folds = np.empty(n, dtype=np.int64)
    for k, members in enumerate(np.array_split(rng.permutation(n), n_folds)):
        folds[members] = k
    return folds


def cross_fit_once(
    x_site: np.ndarray,
    x_brats: np.ndarray,
    x_cal: np.ndarray,
    site_folds: np.ndarray,
    brats_folds: np.ndarray,
    n_folds: int,
    c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One fold assignment: a classifier per fold, trained on both sides' other folds.

    Args:
        x_site: Hospital scans, `(m, d)`.
        x_brats: BraTS-side scans, `(r, d)`.
        x_cal: Calibration scans, `(n, d)`.
        site_folds: Fold of each hospital scan, `(m,)`.
        brats_folds: Fold of each BraTS-side scan, `(r,)`.
        n_folds: Number of folds.
        c: Ridge parameter of the logistic regression.

    Returns:
        `(cal_log, site_log, brats_log)`: log ratios of the calibration cases under every fold's
        classifier `(n_folds, n)`, and the held-out log ratio of each hospital `(m,)` and
        BraTS-side `(r,)` scan.
    """
    cal_log = np.empty((n_folds, len(x_cal)))
    site_log = np.empty(len(x_site))
    brats_log = np.empty(len(x_brats))
    for k in range(n_folds):
        train_site = x_site[site_folds != k]
        train_brats = x_brats[brats_folds != k]
        x = np.vstack([train_site, train_brats])
        y = np.append(np.ones(len(train_site)), -np.ones(len(train_brats)))
        b, a = fit_logistic(x, y, c)
        cal_log[k] = x_cal @ b + a  # log(ratio) = x.b + a
        site_log[site_folds == k] = x_site[site_folds == k] @ b + a
        brats_log[brats_folds == k] = x_brats[brats_folds == k] @ b + a
    return cal_log, site_log, brats_log


@dataclass
class CrossFit:
    """Cross-fitted log ratios of one hospital under one description.

    Attributes:
        cal_log: Calibration log ratios per seed and classifier, `(S, K, n_cal)`.
        classifier: Which classifier each patient uses, `(S, P)`.
        patient_log: Each patient's own log ratio from that classifier, `(S, P)`.
        auroc: Held-out AUROC per seed, `(S,)`.
    """

    cal_log: np.ndarray
    classifier: np.ndarray
    patient_log: np.ndarray
    auroc: np.ndarray


def cross_fit_hospital(
    x_site: np.ndarray,
    x_brats: np.ndarray,
    x_cal: np.ndarray,
    seeds: list[int],
    n_folds: int,
    c: float,
) -> CrossFit:
    """Cross-fitting for a hospital against BraTS test, once per fold seed.

    Rows of `x_site` and `x_brats` must be in sorted case-id order. One generator per seed
    draws the hospital folds first and then the BraTS folds.
    """
    cal_logs, classifiers, patient_logs, scores = [], [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        site_folds = make_folds(len(x_site), n_folds, rng)
        brats_folds = make_folds(len(x_brats), n_folds, rng)
        cal_log, site_log, brats_log = cross_fit_once(
            x_site, x_brats, x_cal, site_folds, brats_folds, n_folds, c
        )
        cal_logs.append(cal_log)
        classifiers.append(site_folds)
        patient_logs.append(site_log)
        scores.append(auroc(site_log, brats_log))
    return CrossFit(
        np.stack(cal_logs), np.stack(classifiers), np.stack(patient_logs), np.array(scores)
    )


def cross_fit_control(
    x_brats: np.ndarray, x_cal: np.ndarray, seeds: list[int], n_folds: int, c: float
) -> CrossFit:
    """Control: BraTS test against itself, one half as the hospital, then the halves swapped.

    Every test patient gets one classifier per seed. Classifiers of the second swap are
    numbered `n_folds ... 2 * n_folds - 1`.
    """
    n = len(x_brats)
    cal_logs, classifiers, patient_logs, scores = [], [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        order = rng.permutation(n)
        halves = [np.sort(order[: n // 2]), np.sort(order[n // 2 :])]
        classifier = np.empty(n, dtype=np.int64)
        patient_log = np.empty(n)
        cal_parts, held_out_brats = [], []
        for swap in (0, 1):
            site, brats = halves[swap], halves[1 - swap]
            site_folds = make_folds(len(site), n_folds, rng)
            brats_folds = make_folds(len(brats), n_folds, rng)
            cal_log, site_log, brats_log = cross_fit_once(
                x_brats[site], x_brats[brats], x_cal, site_folds, brats_folds, n_folds, c
            )
            cal_parts.append(cal_log)
            classifier[site] = swap * n_folds + site_folds
            patient_log[site] = site_log
            held_out_brats.append(brats_log)
        cal_logs.append(np.vstack(cal_parts))
        classifiers.append(classifier)
        patient_logs.append(patient_log)
        scores.append(auroc(patient_log, np.concatenate(held_out_brats)))
    return CrossFit(
        np.stack(cal_logs), np.stack(classifiers), np.stack(patient_logs), np.array(scores)
    )


# ---------------------------------------------------------------------------
# Weighted threshold
# ---------------------------------------------------------------------------


def weighted_threshold_index(
    cal_losses: np.ndarray,
    cal_log_ratio: np.ndarray,
    patient_log_ratio: np.ndarray,
    alphas: list[float],
) -> np.ndarray:
    """Weighted conformal risk control, for all patients that share one classifier.

    For patient x: the largest grid index t with
    `(sum_i w_i L_i(t) + w(x)) / (sum_i w_i + w(x)) <= alpha`.

    Args:
        cal_losses: Miss rate of each calibration case at each threshold, `(n, T)`.
        cal_log_ratio: Log likelihood ratio of each calibration case, `(n,)`.
        patient_log_ratio: Log likelihood ratio of each patient, `(m,)`.
        alphas: Alpha levels (length A).

    Returns:
        Integer array `(m, A)`: the grid index, or -1 where no threshold qualifies.
    """
    # Only the ratios between weights matter, so subtract the largest log weight before exp:
    # nothing can then overflow, and the biggest weight is exactly 1.
    top = np.maximum(cal_log_ratio.max(), patient_log_ratio)  # (m,)
    w = np.exp(cal_log_ratio[None, :] - top[:, None])  # (m, n)
    w_x = np.exp(patient_log_ratio - top)  # (m,)
    # The patient counts as one more case whose loss is the worst possible, 1.
    risk = (w @ cal_losses + w_x[:, None]) / (w.sum(axis=1) + w_x)[:, None]  # (m, T)
    out = np.full((len(patient_log_ratio), len(alphas)), -1, dtype=np.int64)
    for a, alpha in enumerate(alphas):
        ok = risk <= alpha
        last = ok.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)  # last True in each row
        out[:, a] = np.where(ok.any(axis=1), last, -1)
    return out


def effective_size(log_weights: np.ndarray) -> np.ndarray:
    """`(sum w)^2 / sum w^2` along the last axis: how many equal-weight cases the set is worth."""
    w = np.exp(log_weights - log_weights.max(axis=-1, keepdims=True))
    return w.sum(axis=-1) ** 2 / (w**2).sum(axis=-1)


def threshold_indices(
    cal_losses: np.ndarray,
    cal_keep: np.ndarray,
    patient_keep: np.ndarray,
    fit: CrossFit,
    alphas: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Threshold index and calibration effective size for every seed and patient of one region.

    Args:
        cal_losses: Losses of the region's calibration cases, `(n_kept, T)`.
        cal_keep: Positions of those cases among all calibration cases, `(n_kept,)`.
        patient_keep: Positions of the region's patients among all patients, `(P,)`.
        fit: Cross-fitted log ratios of all patients and calibration cases.
        alphas: Alpha levels (length A).

    Returns:
        `(index (S, P, A), ess (S, P))`; index -1 means no threshold.
    """
    n_seeds = fit.patient_log.shape[0]
    index = np.empty((n_seeds, len(patient_keep), len(alphas)), dtype=np.int64)
    ess = np.empty((n_seeds, len(patient_keep)))
    for s in range(n_seeds):
        classifier = fit.classifier[s, patient_keep]
        patient_log = fit.patient_log[s, patient_keep]
        for k in np.unique(classifier):
            members = classifier == k
            cal_log = fit.cal_log[s, k, cal_keep]  # the patient's own classifier weighs all
            index[s, members] = weighted_threshold_index(
                cal_losses, cal_log, patient_log[members], alphas
            )
            ess[s, members] = effective_size(cal_log)
    return index, ess


# ---------------------------------------------------------------------------
# Reading one cell
# ---------------------------------------------------------------------------


@dataclass
class Outcomes:
    """What each patient of one (model, cohort, region) gets at every grid threshold.

    Attributes:
        keep: Positions of these patients among all the cohort's cases, `(P,)`.
        losses: Miss rate, `(P, T)`.
        dice: Dice, `(P, T)`.
        volume: Mask volume over reference volume, `(P, T)`; NaN for an empty reference.
    """

    keep: np.ndarray
    losses: np.ndarray
    dice: np.ndarray
    volume: np.ndarray


def quality_matrices(curves: list[CaseLossCurve]) -> tuple[np.ndarray, np.ndarray]:
    """Dice and volume ratio of every case at every threshold, both `(n, T)`.

    Calls `mask_quality` so the empty-reference conventions are the published ones.
    """
    per_threshold = [mask_quality(curves, t) for t in curves[0].thresholds]
    dice = np.column_stack([q["dice"] for q in per_threshold])
    volume = np.column_stack([q["volume_ratio"] for q in per_threshold])
    return dice, volume


def patient_means(index: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Each patient's value at the chosen threshold, averaged over the seeds that have one.

    Args:
        index: Chosen grid index per seed and patient, `(S, P)`; -1 means none.
        values: Value per patient and threshold, `(P, T)`.

    Returns:
        `(P,)`; NaN for a patient with no threshold in any seed (or a NaN value).
    """
    exists = index >= 0
    picked = values[np.arange(values.shape[0]), index]  # (S, P); -1 entries are masked below
    total = np.where(exists, picked, 0.0).sum(axis=0)
    count = exists.sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _median(values: np.ndarray) -> float:
    """Median of the non-NaN values; NaN if there are none."""
    finite = values[~np.isnan(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def read_cell(
    *,
    cohort: str,
    region: str,
    alpha: float,
    index: np.ndarray,
    grid: np.ndarray,
    outcomes: Outcomes,
    n_boot: int,
    seed: int,
    ci_level: float,
) -> dict[str, Any]:
    """The readings of one cell from the chosen thresholds.

    Args:
        cohort: Cohort name; decides the bootstrap stream and the verdict rule.
        region: Region name.
        alpha: Alpha level.
        index: Chosen grid index per seed and patient, `(S, P)`; -1 means none.
        grid: Threshold grid, `(T,)`.
        outcomes: Per-patient values at every threshold.
        n_boot: Bootstrap draws over patients.
        seed: Bootstrap seed.
        ci_level: Interval level.

    Returns:
        The cell's readings.
    """
    miss = patient_means(index, outcomes.losses)
    valid = miss[~np.isnan(miss)]
    threshold_by_patient = patient_means(index, np.tile(grid, (index.shape[1], 1)))
    if valid.size == 0:
        mean, lo, hi, verdict = float("nan"), float("nan"), float("nan"), "infeasible"
    else:
        mean = float(valid.mean())
        # One stream per (cohort, region): models and descriptions share the draws whenever
        # the same number of patients has a value.
        rng = cd._stream(seed, cd._PURPOSE_COHORT, cohort, region)
        draws = rng.integers(0, valid.size, size=(n_boot, valid.size))
        lo, hi = cd._percentiles(cd.boot_mean_risk(valid[:, None], draws)[:, 0], ci_level)
        verdict = str(cd._load_v2().cell_verdict(cohort, mean, lo, hi, alpha))
    return {
        "n_patients": int(index.shape[1]),
        "n_patients_with_value": int(valid.size),
        "share_with_threshold": float((index >= 0).mean()),
        "mean_miss_rate": mean,
        "ci_lo": lo,
        "ci_hi": hi,
        "verdict": verdict,
        "threshold_median": _median(threshold_by_patient),
        "volume_ratio_median": _median(patient_means(index, outcomes.volume)),
        "dice_median": _median(patient_means(index, outcomes.dice)),
    }


def add_repair_flags(cells: pd.DataFrame, min_share: float) -> pd.DataFrame:
    """Adds the `repaired` and `newly_violated` columns.

    `repaired`: published VIOLATED, at least `min_share` of patients get a threshold, and the
    mean miss rate is at most alpha. `newly_violated`: VIOLATED now but not as published.
    """
    out = cells.copy()
    was = out["published_verdict"] == "VIOLATED"
    # A NaN miss rate compares False, so an infeasible cell is never "repaired".
    out["repaired"] = (
        was & (out["share_with_threshold"] >= min_share) & (out["mean_miss_rate"] <= out["alpha"])
    )
    out["newly_violated"] = ~was & (out["verdict"] == "VIOLATED")
    return out


def _cell_keys(rows: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {"model": r.model, "cohort": r.cohort, "region": r.region, "alpha": float(r.alpha)}
        for r in rows.itertuples()
    ]


def summarise(
    cells: pd.DataFrame,
    *,
    hospitals: list[str],
    control_name: str,
    main_regions: list[str],
    paediatric_cohort: str,
    paediatric_region: str,
    min_fraction: float,
) -> dict[str, Any]:
    """Counts and the decision, per description.

    Repairs are counted on the main (WT/TC) cells of the hospitals. A newly violated cell blocks
    the decision wherever it is: the protocol says "no cell", so ET and the control count too.

    Args:
        cells: Output of `add_repair_flags`.
        hospitals: The cohorts that are hospitals (the control is not one).
        control_name: Name of the control cohort.
        main_regions: Regions whose published violations are to be repaired.
        paediatric_cohort: Cohort whose `paediatric_region` cells are counted apart.
        paediatric_region: See above.
        min_fraction: Share of the other violated cells that must be repaired.

    Returns:
        `{"descriptions": {name: {...}}, "decision": bool}`; the decision is true if one
        description alone qualifies.
    """
    descriptions: dict[str, Any] = {}
    for name, group in cells.groupby("description"):
        was = group[
            group["cohort"].isin(hospitals)
            & group["region"].isin(main_regions)
            & (group["published_verdict"] == "VIOLATED")
        ]
        is_ped = (was["cohort"] == paediatric_cohort) & (was["region"] == paediatric_region)
        n_violated = {"ped_tc": int(is_ped.sum()), "other": int((~is_ped).sum())}
        n_repaired = {
            "ped_tc": int(was[is_ped]["repaired"].sum()),
            "other": int(was[~is_ped]["repaired"].sum()),
        }
        newly = group[group["newly_violated"]]
        descriptions[str(name)] = {
            "n_violated_published": n_violated,
            "n_repaired": n_repaired,
            "newly_violated": _cell_keys(newly),
            "n_newly_violated_in_control": int((newly["cohort"] == control_name).sum()),
            "substitute": bool(
                n_repaired["other"] >= min_fraction * n_violated["other"] and newly.empty
            ),
        }
    return {
        "descriptions": descriptions,
        "decision": any(d["substitute"] for d in descriptions.values()),
    }


# ---------------------------------------------------------------------------
# Loading and the hard check
# ---------------------------------------------------------------------------


def load_case_curves(path: Path, regions: list[str]) -> tuple[list[str], dict[str, list]]:
    """All cases of a `curves.npz` (also those with an empty reference), sorted by case id.

    Returns:
        `(case_ids, {region: [CaseLossCurve, ...]})`, each list in the order of `case_ids`.

    Raises:
        ValueError: A case is duplicated, or the regions do not hold the same cases.
    """
    curves = load_curves_npz(path, regions)
    out = {r: sorted(curves[r], key=lambda c: c.case_id) for r in regions}
    ids = [c.case_id for c in out[regions[0]]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicated case_id")
    for region in regions:
        if [c.case_id for c in out[region]] != ids:
            raise ValueError(f"{path}: region {region} does not hold the same cases")
    return ids, out


def check_equal_weights(losses: dict, published: pd.DataFrame, alphas: list[float]) -> int:
    """Hard check: with all weights 1, the weighted threshold gives every published cell.

    Args:
        losses: `{model: {"calibration" | cohort: load_losses(...) output}}`.
        published: Output of `load_published`.
        alphas: Alpha levels.

    Returns:
        Number of cells checked.

    Raises:
        ValueError: A published row is missing, or a threshold or mean miss rate differs.
    """
    checked = 0
    for model, per_cohort in losses.items():
        for cohort, per_region in per_cohort.items():
            if cohort == "calibration":
                continue
            for region, (_, cohort_losses, grid) in per_region.items():
                cal_losses = per_cohort["calibration"][region][1]
                # log ratio 0 = weight 1 for every calibration case and for the patient.
                index = weighted_threshold_index(
                    cal_losses, np.zeros(len(cal_losses)), np.zeros(1), alphas
                )[0]
                for alpha, i in zip(alphas, index):
                    cd.check_against_published(
                        {
                            "model": model,
                            "cohort": cohort,
                            "region": region,
                            "alpha": alpha,
                            "threshold_full": float(grid[i]) if i >= 0 else float("nan"),
                            "risk_full": (
                                float(cohort_losses[:, i].mean()) if i >= 0 else float("nan")
                            ),
                        },
                        published,
                    )
                    checked += 1
    return checked


def load_all_losses(
    models: Any, regions: list[str], empty: dict[str, str]
) -> tuple[dict, list[Path]]:
    """Miss-rate matrices of every model and cohort, plus the files read.

    Raises:
        ValueError: A model has other case ids than the first one, or grids differ.
    """
    losses: dict[str, dict[str, Any]] = {}
    paths: list[Path] = []
    first: dict[tuple[str, str], tuple[list[str], np.ndarray]] = {}
    for model, mcfg in models.items():
        files = {"calibration": mcfg.calibration, **{str(k): v for k, v in mcfg.cohorts.items()}}
        losses[str(model)] = {}
        for cohort, file in files.items():
            path = _resolve(file)
            paths.append(path)
            per_region = cd.load_losses(path, regions, empty)
            losses[str(model)][cohort] = per_region
            for region, (ids, _, grid) in per_region.items():
                ref_ids, ref_grid = first.setdefault((cohort, region), (ids, grid))
                if ids != ref_ids:
                    raise ValueError(f"{model}/{cohort}/{region}: case ids differ between models")
                if not np.array_equal(grid, ref_grid):
                    raise ValueError(f"{model}/{cohort}/{region}: grid differs between models")
                if not np.array_equal(grid, losses[str(model)]["calibration"][region][2]):
                    raise ValueError(f"{model}/{cohort}/{region}: grid differs from calibration")
    return losses, paths


# ---------------------------------------------------------------------------
# Reading everything once
# ---------------------------------------------------------------------------


@dataclass
class Inputs:
    """Everything the readings need, joined by case id.

    Attributes:
        models: Model names.
        published: Published cells, indexed by (model, cohort, region, alpha).
        losses: `{model: {"calibration" | cohort: {region: (ids, losses, grid)}}}`.
        features: `{description: {ratio_model: {"calibration" | cohort: (n_cases, d)}}}`; the
            ratio model is "all" where every model shares the description (IMG).
        outcomes: Per-patient values, by (model, cohort, region).
        cal_keep: Positions of a region's calibration cases among all of them.
        n_checked: Published cells reproduced with equal weights.
        sources: Files read.
    """

    models: list[str]
    published: pd.DataFrame
    losses: dict[str, Any]
    features: dict[str, dict[str, dict[str, np.ndarray]]]
    outcomes: dict[tuple[str, str, str], Outcomes]
    cal_keep: dict[str, np.ndarray]
    n_checked: int
    sources: list[Path]


def load_inputs(cfg: DictConfig) -> Inputs:
    """Reads curves, image statistics and published cells; the hard check comes first.

    Raises:
        ValueError: The equal-weights check fails, or cases cannot be joined by case id.
    """
    regions = [str(r) for r in cfg.regions]
    empty = {r: str(cfg.empty[r]) for r in regions}
    reference = str(cfg.reference_cohort)
    scanned = [reference, *(str(h) for h in cfg.hospitals)]

    published_paths = [_resolve(p) for p in cfg.published]
    published = cd.load_published(published_paths)
    losses, curve_paths = load_all_losses(cfg.models, regions, empty)
    # HARD CHECK before anything else is read.
    n_checked = check_equal_weights(losses, published, [float(a) for a in cfg.alphas])
    logger.info("equal-weights check: %d published cells reproduced", n_checked)

    models = [str(m) for m in cfg.models]
    cohorts = ["calibration", *scanned]

    # --- image statistics, joined to the curves by case id ---
    feature_paths = {
        "calibration": _resolve(cfg.features.calibration),
        **{c: _resolve(cfg.features.cohorts[c]) for c in scanned},
    }
    train_path = _resolve(cfg.features.train)
    tables = {name: load_feature_table(path) for name, path in feature_paths.items()}
    case_curves: dict[tuple[str, str], dict[str, list[CaseLossCurve]]] = {}
    case_ids: dict[str, list[str]] = {}
    for model in models:
        mcfg = cfg.models[model]
        for cohort in cohorts:
            file = mcfg.calibration if cohort == "calibration" else mcfg.cohorts[cohort]
            ids, curves = load_case_curves(_resolve(file), regions)
            if ids != case_ids.setdefault(cohort, ids):
                raise ValueError(f"{model}/{cohort}: case ids differ between models")
            check_same_cases(tables[cohort], ids, f"{model}/{cohort}")
            case_curves[(model, cohort)] = curves

    # Rows of every feature matrix are in sorted case-id order.
    img = image_features(load_feature_table(train_path), tables, int(cfg.n_components))
    out_features: dict[str, dict[str, np.ndarray]] = {}
    for model in models:
        raw = {
            cohort: output_features(
                case_curves[(model, cohort)],
                regions,
                float(cfg.out_thresholds.point),
                float(cfg.out_thresholds.low),
                float(cfg.out_thresholds.high),
                float(cfg.log_offset_cm3),
            )
            for cohort in cohorts
        }
        out_features[model] = {c: standardise(x, raw[reference]) for c, x in raw.items()}
    both = {
        model: {c: np.hstack([img[c], x[c]]) for c in cohorts} for model, x in out_features.items()
    }

    # --- per-patient outcomes at every threshold (the control reads the BraTS test cases) ---
    outcomes: dict[tuple[str, str, str], Outcomes] = {}
    cal_keep: dict[str, np.ndarray] = {}
    for model in models:
        for cohort in scanned:
            for region in regions:
                ids, region_losses, _ = losses[model][cohort][region]
                position = {case: i for i, case in enumerate(case_ids[cohort])}
                keep = np.array([position[i] for i in ids], dtype=np.int64)
                curves = case_curves[(model, cohort)][region]
                dice, volume = quality_matrices([curves[i] for i in keep])
                outcomes[(model, cohort, region)] = Outcomes(keep, region_losses, dice, volume)
    for region in regions:
        position = {case: i for i, case in enumerate(case_ids["calibration"])}
        ids = losses[models[0]]["calibration"][region][0]
        cal_keep[region] = np.array([position[i] for i in ids], dtype=np.int64)

    return Inputs(
        models=models,
        published=published,
        losses=losses,
        # BOTH is not in the protocol; only the checks made afterwards use it.
        features={"IMG": {"all": img}, "OUT": out_features, "BOTH": both},
        outcomes=outcomes,
        cal_keep=cal_keep,
        n_checked=n_checked,
        sources=[*published_paths, *curve_paths, train_path, *feature_paths.values()],
    )


def _published_columns(pub: pd.Series, result: Outcomes, grid: np.ndarray) -> dict[str, Any]:
    """The published cell, with mask size and Dice at its threshold on the same patients.

    The published Dice median also counts patients without the region (71 in UCSF tumour core).
    They are left out here, as in the new readings, so that the two can be compared.
    """
    volume, dice = float("nan"), float("nan")
    if not pd.isna(pub["threshold"]):
        i = int(np.argmin(np.abs(grid - pub["threshold"])))  # equality is proven by the hard check
        volume, dice = _median(result.volume[:, i]), _median(result.dice[:, i])
    return {
        "published_verdict": pub["verdict"],
        "published_threshold": pub["threshold"],
        "published_mean_miss_rate": pub["mean_miss_rate"],
        "frozen_volume_ratio_median": volume,
        "frozen_dice_median": dice,
    }


def limit_weights(fit: CrossFit, cap: float | None, shuffle_seed: int | None) -> CrossFit:
    """The same cross-fit with capped weights, or with the weights handed to random patients.

    Args:
        fit: Cross-fitted log ratios.
        cap: Largest ratio allowed for calibration cases and patients; `None` for no cap.
        shuffle_seed: Permutes each classifier's calibration weights. Their sizes, and so the
            caution they cause, stay the same; who resembles the hospital is lost.
    """
    cal_log, patient_log = fit.cal_log, fit.patient_log
    if cap is not None:
        cal_log, patient_log = np.minimum(cal_log, np.log(cap)), np.minimum(
            patient_log, np.log(cap)
        )
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        cal_log = rng.permuted(cal_log, axis=-1)
    return CrossFit(cal_log, fit.classifier, patient_log, fit.auroc)


def weighted_cells(
    inputs: Inputs,
    cfg: DictConfig,
    description: str,
    *,
    ridge_c: float,
    n_boot: int,
    cap: float | None = None,
    shuffle_seed: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every cell of one description, plus one row about each likelihood ratio.

    Args:
        inputs: Output of `load_inputs`.
        cfg: The config (folds, alphas, cohort names).
        description: Key of `inputs.features`.
        ridge_c: Ridge parameter of the logistic regression.
        n_boot: Bootstrap draws over patients.
        cap: See `limit_weights`; `None` in the protocol's method.
        shuffle_seed: See `limit_weights`; `None` in the protocol's method.

    Returns:
        `(cell rows, ratio rows)`.
    """
    alphas = [float(a) for a in cfg.alphas]
    regions = [str(r) for r in cfg.regions]
    reference, control = str(cfg.reference_cohort), str(cfg.control_name)
    seeds, n_folds = [int(s) for s in cfg.fold_seeds], int(cfg.n_folds)
    rows: list[dict[str, Any]] = []
    ratio_rows: list[dict[str, Any]] = []
    for ratio_model, x in inputs.features[description].items():
        users = inputs.models if ratio_model == "all" else [ratio_model]  # IMG serves every model
        for cohort in [*(str(h) for h in cfg.hospitals), control]:
            source = reference if cohort == control else cohort
            if cohort == control:
                fit = cross_fit_control(x[reference], x["calibration"], seeds, n_folds, ridge_c)
            else:
                fit = cross_fit_hospital(
                    x[cohort], x[reference], x["calibration"], seeds, n_folds, ridge_c
                )
            fit = limit_weights(fit, cap, shuffle_seed)
            n_seeds, n_patients = fit.classifier.shape
            ess_all = effective_size(fit.cal_log)[
                np.arange(n_seeds)[:, None], fit.classifier
            ]  # (S, P): the set each patient's classifier gives
            ratio_rows.append(
                {
                    "description": description,
                    "model": ratio_model,
                    "cohort": cohort,
                    "n_site": n_patients,
                    "n_brats": len(x[reference]),
                    "auroc_mean": float(fit.auroc.mean()),
                    "auroc_min": float(fit.auroc.min()),
                    "auroc_max": float(fit.auroc.max()),
                    "ess_median": float(np.median(ess_all)),
                }
            )
            for model in users:
                for region in regions:
                    _, cal_losses, grid = inputs.losses[model]["calibration"][region]
                    result = inputs.outcomes[(model, source, region)]
                    index, ess = threshold_indices(
                        cal_losses, inputs.cal_keep[region], result.keep, fit, alphas
                    )
                    for a, alpha in enumerate(alphas):
                        pub = inputs.published.loc[(model, source, region, round(alpha, 6))]
                        rows.append(
                            {
                                "description": description,
                                "model": model,
                                "cohort": cohort,
                                "region": region,
                                "alpha": alpha,
                                "n_calibration": len(cal_losses),
                                **read_cell(
                                    cohort=cohort,
                                    region=region,
                                    alpha=alpha,
                                    index=index[:, :, a],
                                    grid=grid,
                                    outcomes=result,
                                    n_boot=n_boot,
                                    seed=int(cfg.seed),
                                    ci_level=float(cfg.ci_level),
                                ),
                                "ess_median": float(np.median(ess)),
                                **_published_columns(pub, result, grid),
                            }
                        )
    return rows, ratio_rows


def _summary_of(cells: pd.DataFrame, cfg: DictConfig) -> dict[str, Any]:
    return summarise(
        cells,
        hospitals=[str(h) for h in cfg.hospitals],
        control_name=str(cfg.control_name),
        main_regions=[str(r) for r in cfg.main_regions],
        paediatric_cohort=str(cfg.paediatric_cohort),
        paediatric_region=str(cfg.paediatric_region),
        min_fraction=float(cfg.substitute_min_fraction),
    )


# ---------------------------------------------------------------------------
# Checks added after the result was seen (POST HOC; see the protocol's last section)
# ---------------------------------------------------------------------------


def variant_rows(inputs: Inputs, cfg: DictConfig) -> list[dict[str, Any]]:
    """Would another usual setting of the weights change the answer, and does resemblance matter?

    One row per description x ridge x cap, and for a few of them rows with shuffled weights.
    """
    post = cfg.posthoc
    settings = [
        (str(d), float(c), None if k is None else float(k), None)
        for d in post.descriptions
        for c in post.ridge_cs
        for k in post.caps
    ]
    for item in post.shuffled:
        cap = None if item.cap is None else float(item.cap)
        settings += [
            (str(item.description), float(item.ridge_c), cap, int(s)) for s in post.shuffle_seeds
        ]
    rows = []
    for description, ridge_c, cap, shuffle_seed in settings:
        logger.info("post hoc: %s C=%g cap=%s shuffle=%s", description, ridge_c, cap, shuffle_seed)
        cells, _ = weighted_cells(
            inputs,
            cfg,
            description,
            ridge_c=ridge_c,
            n_boot=int(post.n_boot),
            cap=cap,
            shuffle_seed=shuffle_seed,
        )
        table = add_repair_flags(pd.DataFrame(cells), float(cfg.repair_min_share))
        found = _summary_of(table, cfg)["descriptions"][description]
        repaired = table[
            table["repaired"]
            & table["region"].isin([str(r) for r in cfg.main_regions])
            & table["cohort"].isin([str(h) for h in cfg.hospitals])
        ]
        rows.append(
            {
                "description": description,
                "ridge_c": ridge_c,
                "cap": cap,
                "shuffle_seed": shuffle_seed,
                "repaired_other": found["n_repaired"]["other"],
                "repaired_ped_tc": found["n_repaired"]["ped_tc"],
                "newly_violated": len(found["newly_violated"]),
                "substitute": found["substitute"],
                "repaired_volume_ratio_median": repaired["volume_ratio_median"].median(),
                "repaired_dice_change_median": (
                    repaired["dice_median"] - repaired["frozen_dice_median"]
                ).median(),
            }
        )
    return rows


def margin_rows(inputs: Inputs, cfg: DictConfig) -> list[dict[str, Any]]:
    """What a stricter level does without any scan from the hospital.

    The ordinary threshold (equal weights) is fitted at `factor * alpha` and judged at `alpha`.
    """
    alphas = [float(a) for a in cfg.alphas]
    rows = []
    for factor in (float(f) for f in cfg.posthoc.factors):
        levels = [factor * a for a in alphas]
        for model, cohort, region in inputs.outcomes:
            _, cal_losses, grid = inputs.losses[model]["calibration"][region]
            zeros = np.zeros(len(cal_losses))
            chosen = weighted_threshold_index(cal_losses, zeros, np.zeros(1), levels)[0]
            result = inputs.outcomes[(model, cohort, region)]
            for a, alpha in enumerate(alphas):
                rows.append(
                    {
                        "factor": factor,
                        "model": model,
                        "cohort": cohort,
                        "region": region,
                        "alpha": alpha,
                        **read_cell(
                            # "test" would be judged by its point estimate alone.
                            cohort=str(cfg.control_name) if cohort == "test" else cohort,
                            region=region,
                            alpha=alpha,
                            # One threshold for everybody, so one "seed".
                            index=np.full((1, len(result.keep)), chosen[a]),
                            grid=grid,
                            outcomes=result,
                            n_boot=int(cfg.n_boot),
                            seed=int(cfg.seed),
                            ci_level=float(cfg.ci_level),
                        ),
                        **_published_columns(
                            inputs.published.loc[(model, cohort, region, round(alpha, 6))],
                            result,
                            grid,
                        ),
                    }
                )
    return rows


def variants_summary(variants: pd.DataFrame) -> dict[str, Any]:
    """The best setting of the weights (most repairs, then fewest breaks) and the shuffled runs."""
    shuffled = variants["shuffle_seed"].notna()
    order = ["repaired_other", "newly_violated"]
    best = variants[~shuffled].sort_values(order, ascending=[False, True]).iloc[0]
    return {
        "n_settings": int((~shuffled).sum()),
        "best_repaired_other": int(best["repaired_other"]),
        "best_newly_violated": int(best["newly_violated"]),
        "n_shuffled_runs": int(shuffled.sum()),
        "shuffled_most_repaired_other": int(variants[shuffled]["repaired_other"].max()),
    }


def margin_summary(margin: pd.DataFrame, cfg: DictConfig) -> list[dict[str, Any]]:
    """Per factor: how many published violations it repairs, and what it costs on BraTS test."""
    main = margin[margin["region"].isin([str(r) for r in cfg.main_regions])]
    out = []
    for factor, group in main.groupby("factor"):
        was = group[
            group["cohort"].isin([str(h) for h in cfg.hospitals])
            & (group["published_verdict"] == "VIOLATED")
        ]
        is_ped = (was["cohort"] == str(cfg.paediatric_cohort)) & (
            was["region"] == str(cfg.paediatric_region)
        )
        home = group[group["cohort"] == str(cfg.reference_cohort)]
        fixed = was[~is_ped & was["repaired"]]
        out.append(
            {
                "factor": float(factor),
                "n_violated_published": {
                    "ped_tc": int(is_ped.sum()),
                    "other": int((~is_ped).sum()),
                },
                "n_repaired": {
                    "ped_tc": int(was[is_ped]["repaired"].sum()),
                    "other": int(was[~is_ped]["repaired"].sum()),
                },
                "repaired_volume_ratio_median": float(fixed["volume_ratio_median"].median()),
                "repaired_dice_change_median": float(
                    (fixed["dice_median"] - fixed["frozen_dice_median"]).median()
                ),
                "home_volume_ratio_median": float(home["volume_ratio_median"].median()),
                "home_dice_change_median": float(
                    (home["dice_median"] - home["frozen_dice_median"]).median()
                ),
            }
        )
    return out


def compare_with_labelled(
    margin: pd.DataFrame, k_table: pd.DataFrame, factor: float
) -> pd.DataFrame:
    """The stricter level beside the repair with outlined local cases, where that repair works.

    Args:
        margin: Output of `margin_rows`.
        k_table: `k_needed.csv` of the recalibration-cost analysis (CRC rows are used). Its Dice
            and volume ratio are medians at the smallest number of local cases that restored a cell.
        factor: Which stricter level to compare.

    Returns:
        One row per restored cell: labels needed, and miss rate, Dice and volume ratio of both.
    """
    labelled = k_table[(k_table["method"] == "crc") & k_table["restorable"]]
    keys = ["model", "cohort", "region", "alpha"]
    joined = labelled[[*keys, "k_needed", "dice_median", "volume_ratio_median"]].merge(
        margin[np.isclose(margin["factor"], factor)][
            [*keys, "mean_miss_rate", "dice_median", "volume_ratio_median"]
        ],
        on=keys,
        suffixes=("_labelled", "_margin"),
        validate="1:1",
    )
    return joined.assign(
        margin_keeps_promise=joined["mean_miss_rate"] <= joined["alpha"],
        margin_has_higher_dice=joined["dice_median_margin"] > joined["dice_median_labelled"],
    )


def comparison_summary(table: pd.DataFrame) -> dict[str, Any]:
    """Counts and medians of `compare_with_labelled`, over the cells where the margin works."""
    kept = table[table["margin_keeps_promise"]]
    return {
        "n_cells_restored_with_labels": len(table),
        "n_margin_keeps_promise": len(kept),
        "n_margin_has_higher_dice": int(kept["margin_has_higher_dice"].sum()),
        **{
            f"{name}_{side}": float(kept[f"{name}_{side}"].median())
            for name in ("dice_median", "volume_ratio_median")
            for side in ("margin", "labelled")
        },
    }


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> list[Path]:
    """Runs the unlabelled-site analysis and writes the outputs.

    Returns:
        Paths written (`cells.csv`, `ratios.csv`, the three post hoc tables if switched on, and
        `summary.json`).

    Raises:
        FileExistsError: `summary.json` exists and `overwrite` is false.
        ValueError: The equal-weights check fails, or cases cannot be joined by case id.
    """
    t0 = time.perf_counter()
    out_dir = ensure_dir(_resolve(cfg.out_dir))
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not bool(cfg.overwrite):
        raise FileExistsError(f"{_rel(summary_path)} exists; pass overwrite=true to replace it")

    inputs = load_inputs(cfg)
    rows: list[dict[str, Any]] = []
    ratio_rows: list[dict[str, Any]] = []
    for description in ("IMG", "OUT"):
        logger.info("weights from %s", description)
        cells, ratios = weighted_cells(
            inputs, cfg, description, ridge_c=float(cfg.ridge_c), n_boot=int(cfg.n_boot)
        )
        rows += cells
        ratio_rows += ratios

    min_share = float(cfg.repair_min_share)
    cells = add_repair_flags(pd.DataFrame(rows), min_share)
    written = {"cells.csv": cells, "ratios.csv": pd.DataFrame(ratio_rows)}
    summary = {
        "protocol": _PROTOCOL,
        "label": "exploratory",
        "sources": [_rel(p) for p in inputs.sources],
        "git_sha": git_sha(),
        "seeds": {"bootstrap": int(cfg.seed), "folds": [int(s) for s in cfg.fold_seeds]},
        "n_cells_checked_equal_weights": inputs.n_checked,
        **_summary_of(cells, cfg),
    }
    if bool(cfg.posthoc.enabled):
        variants = pd.DataFrame(variant_rows(inputs, cfg))
        written["posthoc_variants.csv"] = variants
        summary["posthoc_variants"] = variants_summary(variants)
        margin = add_repair_flags(pd.DataFrame(margin_rows(inputs, cfg)), min_share)
        written["posthoc_margin.csv"] = margin
        summary["posthoc_margin"] = margin_summary(margin, cfg)
        main = margin["region"].isin([str(r) for r in cfg.main_regions])
        hospital = margin["cohort"].isin([str(h) for h in cfg.hospitals])
        labelled = pd.read_csv(_resolve(cfg.posthoc.labelled))
        beside = compare_with_labelled(
            margin[main & hospital], labelled, float(cfg.posthoc.labelled_factor)
        )
        written["posthoc_margin_vs_labelled.csv"] = beside
        summary["posthoc_margin_vs_labelled"] = comparison_summary(beside)
        summary["sources"].append(_rel(_resolve(cfg.posthoc.labelled)))

    for name, table in written.items():
        table.to_csv(out_dir / name, index=False)
    summary["wall_time_s"] = round(time.perf_counter() - t0, 1)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return [*(out_dir / name for name in written), summary_path]


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/unlabelled_site")
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/unlabelled_site.yaml`."""
    setup_logging(level="INFO")
    set_seed(int(cfg.seed))
    for p in run(cfg):
        logger.info("wrote %s", p)


if __name__ == "__main__":
    main()
